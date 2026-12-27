"""Tests for Observation Console O2 Lane V (V0 samples, V1 Q2 real-data view, V2 architecture snapshot).

Node-free checks using Python standard library + O1 server handler, plus optional headless
Chrome browser tests (skipped cleanly when Chrome is unavailable in the test sandbox).
Run from repository root:
  pytest tests/test_console_o2_view.py -v
  python3 tests/test_console_o2_view.py -v
"""
import copy
import html.parser
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONSOLE = os.path.join(ROOT, "observation_console")
FIXTURES = os.path.join(CONSOLE, "fixtures")
STATIC = os.path.join(CONSOLE, "static")
O2_SAMPLES = os.path.join(CONSOLE, "o2_samples")
sys.path.insert(0, CONSOLE)
import serve  # noqa: E402

STATUS_VOCAB = {"recorded", "not_recorded", "not_applicable", "invalid", "unverified"}
CLASSIFICATION_VOCAB = {"synthetic", "historical", "live"}
CONTRACT_MANIFEST_SHA256 = "29f2c7e26268789159e531b4ef05bf3ee59531ca15ee901c30b025cd865b27f7"
REQUIRED_TOP_KEYS = {
    "schema_version",
    "classification",
    "sample",
    "experiment_id",
    "family",
    "source_identity",
    "data_identity",
    "time",
    "provenance",
    "configuration",
    "topology",
    "measurements",
    "missing",
}


def _check_null_rule(obj, path="root"):
    """Enforce Contract v1.1 Null Rule recursively: bare null is allowed ONLY as
    'value': null inside a status block with status != 'recorded' and non-empty 'reason'."""
    if obj is None:
        raise AssertionError(f"Forbidden bare null at {path}")
    if isinstance(obj, list):
        for i, item in enumerate(obj):
            _check_null_rule(item, f"{path}[{i}]")
        return
    if isinstance(obj, dict):
        if "status" in obj:
            st = obj["status"]
            if st not in STATUS_VOCAB:
                raise AssertionError(f"Invalid status {st!r} at {path}.status")
            if st != "recorded":
                reason = obj.get("reason")
                if not isinstance(reason, str) or not reason.strip():
                    raise AssertionError(f"Missing non-empty reason for status={st!r} at {path}")
        for k, v in obj.items():
            if v is None:
                if k != "value":
                    raise AssertionError(f"Bare null at non-value key {path}.{k}")
                st = obj.get("status")
                reason = obj.get("reason")
                if st not in STATUS_VOCAB or st == "recorded":
                    raise AssertionError(f"value=null with status={st!r} at {path}")
                if not isinstance(reason, str) or not reason.strip():
                    raise AssertionError(f"value=null missing reason at {path}")
            else:
                _check_null_rule(v, f"{path}.{k}")


# ---- s173c: the exact reply shapes of lane T (observation_console/serve.py o2_index / o2_record).
# The page trusts nothing else, so every "good reply" in this file is built here.
O2_FRESHNESS = "historical - an immutable completed record; freshness applies only to live channels"


def _verdict(doc, **extra):
    """The server's verdict on one good record; the list and the record reply carry the same one."""
    v = {"trusted": True, "contract_version": "o2.v1.3", "experiment_id": doc["experiment_id"], "family": doc["family"],
         "cache_generation": "b" * 64, "record_sha256": "a" * 64,
         "checks": {k: True for k in ("record_version", "cache_verified", "contract", "original_verified",
                                      "identity_consistent")}}
    v.update(extra)
    return v


def _lane_t_item(doc, **extra):
    it = {"path": "records/%s/%s.json" % (doc["experiment_id"], doc["family"]),
          "experiment_id": doc["experiment_id"], "family": doc["family"],
          "classification": doc.get("classification", "historical") if doc.get("classification") in ("historical", "synthetic") else "historical",
          "trusted": True, "cache_verified": True, "original_verified": True, "verdict": _verdict(doc),
          "code_label": "POST", "run": "r"}
    it.update(extra)
    return it


def _lane_t_index(items, excluded=None, **extra):
    ix = {"classification": "historical", "freshness": O2_FRESHNESS, "states": ["ok"], "error": "",
          "cache_manifest": {"sha256": "b" * 64, "verified": True, "problem": "", "built_at": "t", "builder": "b",
                             "records_listed": len(items), "cache_bytes": 1,
                             "source_manifest_sha256": CONTRACT_MANIFEST_SHA256, "source_manifest_verified": True},
          "copied_at": {"value": None, "status": "not_recorded", "reason": "no copy_receipt.json in the cache folder"},
          "read_at": "2026-12-09T00:00:00Z", "trust_rule": "both checks", "records": items, "excluded": excluded or []}
    ix.update(extra)
    return ix


def _lane_t_reply(doc, **extra):
    cls = doc.get("classification") if isinstance(doc, dict) else None
    p = {"states": ["ok"], "classification": cls if cls in ("historical", "synthetic") else "historical",
         "freshness": O2_FRESHNESS, "trusted": True, "cache_verified": True, "original_verified": True,
         "copied_at": {"value": None, "status": "not_recorded", "reason": "no copy_receipt.json in the cache folder"},
         "read_at": "2026-12-09T00:00:00Z", "record": doc}
    if isinstance(doc, dict) and "experiment_id" in doc and "family" in doc:
        p["verdict"] = _verdict(doc)
    p.update(extra)
    return p


class _HTMLNode:
    def __init__(self, tag, attrs, parent):
        self.tag = tag
        self.attrs = dict(attrs)
        self.parent = parent
        self.children = []
        self.text = ""

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()

    def all_text(self):
        return self.text + "".join(c.all_text() for c in self.children)


class _HTMLTree(html.parser.HTMLParser):
    VOID = {"meta", "link", "br", "img", "input", "hr"}

    def __init__(self, text):
        super().__init__()
        self.root = self.cur = _HTMLNode("#root", [], None)
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        n = _HTMLNode(tag, attrs, self.cur)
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


def _load_samples():
    docs = {}
    for fname in sorted(os.listdir(O2_SAMPLES)):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(O2_SAMPLES, fname)
        with open(fpath, encoding="utf-8") as fh:
            docs[fname] = json.load(fh)
    return docs


def _collect_statuses(obj, out=None):
    if out is None:
        out = set()
    if isinstance(obj, dict):
        if "status" in obj and isinstance(obj["status"], str):
            out.add(obj["status"])
        for v in obj.values():
            _collect_statuses(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect_statuses(v, out)
    return out


def _check_js_delimiters_balanced(js_text):
    """Lightweight lexer checking {}, (), [] balance ignoring strings, comments, and regex literals."""
    stack = []
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = {v: k for k, v in pairs.items()}
    i = 0
    n = len(js_text)
    line = 1
    prev_sig = ""
    while i < n:
        ch = js_text[i]
        nxt = js_text[i + 1] if i + 1 < n else ""
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch in " \t\r":
            i += 1
            continue
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and js_text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (js_text[i] == "*" and js_text[i + 1] == "/"):
                if js_text[i] == "\n":
                    line += 1
                i += 1
            i += 2
            continue
        if ch in ('"', "'", "`"):
            q = ch
            i += 1
            while i < n:
                c = js_text[i]
                if c == "\\":
                    i += 2
                    continue
                if c == "\n":
                    if q != "`":
                        raise AssertionError(f"Unterminated string literal on line {line}")
                    line += 1
                if c == q:
                    i += 1
                    break
                i += 1
            else:
                raise AssertionError(f"EOF inside string literal starting near line {line}")
            prev_sig = q
            continue
        if ch == "/" and prev_sig in ("", "(", "[", "{", ",", ";", "=", ":", "!", "&", "|", "?", "+"):
            i += 1
            in_cls = False
            while i < n:
                c = js_text[i]
                if c == "\\":
                    i += 2
                    continue
                if c == "[":
                    in_cls = True
                elif c == "]":
                    in_cls = False
                elif c == "/" and not in_cls:
                    i += 1
                    break
                elif c == "\n":
                    raise AssertionError(f"Unterminated regex literal on line {line}")
                i += 1
            prev_sig = "/"
            continue
        if ch in pairs:
            stack.append((ch, line))
        elif ch in closing:
            if not stack or stack[-1][0] != closing[ch]:
                raise AssertionError(f"Mismatched {ch!r} on line {line}, stack={stack[-3:]}")
            stack.pop()
        prev_sig = ch
        i += 1
    if stack:
        raise AssertionError(f"Unclosed delimiters: {stack}")


class SampleFixturesContractV1(unittest.TestCase):
    """V0: Contract v1.1 SAMPLE records in observation_console/o2_samples/ (outside fixtures/)."""

    @classmethod
    def setUpClass(cls):
        cls.samples = _load_samples()

    def test_samples_live_outside_fixtures_dir(self):
        self.assertFalse(os.path.exists(os.path.join(FIXTURES, "o2_samples")),
                         "o2_samples must NOT live under fixtures/ so O1 test_every_fixture_labelled_synthetic passes")
        self.assertTrue(os.path.isdir(O2_SAMPLES))

    def test_four_required_samples_exist_and_follow_contract_null_rule(self):
        self.assertGreaterEqual(len(self.samples), 4)
        for fname, doc in self.samples.items():
            with self.subTest(sample=fname):
                self.assertEqual(doc["schema_version"], "o2.v1")
                self.assertEqual(doc["classification"], "synthetic")
                self.assertIn(doc["classification"], CLASSIFICATION_VOCAB)
                self.assertIs(doc["sample"], True)
                self.assertTrue(REQUIRED_TOP_KEYS.issubset(doc.keys()),
                                f"{fname} missing keys: {REQUIRED_TOP_KEYS - set(doc.keys())}")
                _check_null_rule(doc, fname)
                for art in doc["provenance"]["original_artifacts"]:
                    self.assertEqual(art["trust_anchor"]["manifest_sha256"], CONTRACT_MANIFEST_SHA256)
                for st in ("selected", "configured", "effective", "retained"):
                    self.assertIn(st, doc["configuration"])
                    self.assertIn(doc["configuration"][st]["status"], STATUS_VOCAB)
                for m in doc["measurements"]:
                    self.assertIn("scope", m)
                    self.assertIn("unit", m)
                    self.assertIn("series_identity", m)
                    sid = m["series_identity"]
                    for k in ("phase", "trial", "fold", "fit_id", "checkpoint_state"):
                        self.assertIn(k, sid)

    def test_nn_topology_89_191_147_89_1(self):
        nn = self.samples["SYNTHETIC_nn_89_191_147_89_1.json"]
        self.assertEqual(nn["family"], "neural_net")
        self.assertIs(nn["provenance"]["original_verified"], True)
        topo = nn["topology"]
        self.assertEqual(topo["status"], "recorded")
        self.assertEqual(topo["evidence"], "checkpoint_tensor_shapes")
        layers = topo["layers"]
        self.assertEqual([l["width"] for l in layers], [89, 191, 147, 89, 1])
        params = {l["name"]: l["linear_params_incl_bias"] for l in layers[1:]}
        self.assertEqual(params["hidden_1"], 89 * 191 + 191)
        self.assertEqual(params["hidden_2"], 191 * 147 + 147)
        self.assertEqual(params["hidden_3"], 147 * 89 + 89)
        self.assertEqual(params["output"], 89 * 1 + 1)
        for l in layers[1:]:
            self.assertIn("activation", l)
            self.assertIn("normalization", l)
            self.assertIn("weights", l)
            self.assertIn("bias", l)

        # Contract v1.3: input layer has not_applicable weights/bias; hidden & output layers have 32-bin histograms
        inp = layers[0]
        self.assertEqual(inp["weights"]["status"], "not_applicable")
        self.assertIsNone(inp["weights"]["value"])
        self.assertEqual(inp["bias"]["status"], "not_applicable")
        self.assertIsNone(inp["bias"]["value"])
        self.assertIn("bins_note", layers[-1]["bias"])
        self.assertTrue(layers[-1]["bias"]["bins_note"].strip())

        for l in layers[1:]:
            w = l["weights"]
            b = l["bias"]
            self.assertEqual(w["count"] + b["count"], l["linear_params_incl_bias"], l["name"])
            for key, blk in (("weights", w), ("bias", b)):
                with self.subTest(layer=l["name"], tensor=key):
                    self.assertEqual(blk["status"], "recorded")
                    self.assertIn("saved state only (restored best epoch)", blk["source"])
                    self.assertNotIn("history", blk["source"].lower())
                    self.assertTrue(blk["tensor_key"])
                    self.assertGreater(blk["count"], 0)
                    self.assertGreaterEqual(blk["std"], 0.0)
                    self.assertGreaterEqual(blk["l2_norm"], 0.0)
                    self.assertLessEqual(blk["min"], blk["mean"])
                    self.assertLessEqual(blk["mean"], blk["max"])
                    self.assertEqual(len(blk["counts"]), 32)
                    self.assertEqual(len(blk["bins"]), 33)
                    self.assertEqual(sum(blk["counts"]), blk["count"])
                    self.assertTrue(all(isinstance(c, int) and c >= 0 for c in blk["counts"]))
                    widths = [blk["bins"][i + 1] - blk["bins"][i] for i in range(32)]
                    self.assertTrue(all(wd > 0 for wd in widths))
                    span = blk["bins"][-1] - blk["bins"][0]
                    expected_w = span / 32.0
                    self.assertTrue(all(abs(wd - expected_w) <= 1e-5 * max(1.0, span) for wd in widths))

    def test_pre_catboost_selected_vs_effective_vs_retained(self):
        cb = self.samples["SYNTHETIC_pre_catboost_mismatch.json"]
        self.assertEqual(cb["family"], "catboost")
        self.assertIs(cb["provenance"]["original_verified"], True)
        cfg = cb["configuration"]
        self.assertEqual(cfg["selected"]["value"]["iterations"], 362)
        self.assertEqual(cfg["selected"]["value"]["depth"], 8)
        self.assertEqual(cfg["configured"]["value"]["iterations"], 200)
        self.assertEqual(cfg["configured"]["value"]["depth"], 8)
        self.assertEqual(cfg["effective"]["value"]["iterations"], 200)
        self.assertEqual(cfg["effective"]["value"]["depth"], 8)
        self.assertEqual(cfg["retained"]["value"]["tree_count"], 195)
        self.assertEqual(cb["topology"]["status"], "not_applicable")
        self.assertEqual(cb["topology"]["layers"], [])
        for tree_name in (
            "SYNTHETIC_pre_catboost_mismatch.json",
            "SYNTHETIC_mixed_missing_invalid.json",
            "SYNTHETIC_unverified_lightgbm.json",
        ):
            topo = self.samples[tree_name]["topology"]
            self.assertEqual(topo["status"], "not_applicable")
            self.assertEqual(topo["weights"]["status"], "not_applicable")
            self.assertIsNone(topo["weights"]["value"])
            self.assertTrue(topo["weights"]["reason"].strip())

    def test_mixed_not_recorded_not_applicable_invalid_sample(self):
        mx = self.samples["SYNTHETIC_mixed_missing_invalid.json"]
        self.assertIs(mx["provenance"]["original_verified"], True)
        statuses = _collect_statuses(mx)
        for required in ("recorded", "not_recorded", "not_applicable", "invalid"):
            self.assertIn(required, statuses)
        invalid_pts = [
            p
            for m in mx["measurements"]
            for p in m.get("points", [])
            if p.get("valid") is False
        ]
        self.assertTrue(invalid_pts)
        self.assertEqual(invalid_pts[0]["status"], "invalid")

    def test_unverified_sample(self):
        uv = self.samples["SYNTHETIC_unverified_lightgbm.json"]
        self.assertIs(uv["provenance"]["original_verified"], False)
        self.assertIs(uv["provenance"]["original_artifacts"][0]["trust_anchor"]["match"], False)
        self.assertIn("unverified", _collect_statuses(uv))


class StaticO2AssetsAndHTML(unittest.TestCase):
    """V1/V2 static asset verification: HTML separation, CSS theme parity, JS safety and attack fixes."""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(STATIC, "index.html"), encoding="utf-8") as fh:
            cls.index_html = fh.read()
        with open(os.path.join(STATIC, "training.html"), encoding="utf-8") as fh:
            cls.training_html = fh.read()
        with open(os.path.join(STATIC, "style.css"), encoding="utf-8") as fh:
            cls.css = fh.read()
        with open(os.path.join(STATIC, "app.js"), encoding="utf-8") as fh:
            cls.js = fh.read()

    def test_html_separates_o2_from_o1_synthetic_q2_card(self):
        # V-2: #o2-q2-root sits in its own non-card section #o2-observation, never inside SYNTHETIC #q2.
        idx_tree = _HTMLTree(self.index_html).root
        o2_roots = [n for n in idx_tree.walk() if n.attrs.get("id") == "o2-q2-root"]
        self.assertEqual(len(o2_roots), 1)
        ancestors = []
        cur = o2_roots[0].parent
        while cur is not None:
            ancestors.append(cur)
            cur = cur.parent
        ancestor_ids = {n.attrs.get("id") for n in ancestors}
        ancestor_classes = {c for n in ancestors for c in (n.attrs.get("class") or "").split()}
        self.assertIn("o2-observation", ancestor_ids)
        self.assertNotIn("q2", ancestor_ids)
        self.assertNotIn("q2-body", ancestor_ids)
        self.assertNotIn("card", ancestor_classes)

        cards = [n.attrs.get("data-card") for n in idx_tree.walk() if "card" in (n.attrs.get("class") or "").split()]
        self.assertEqual(sorted(cards), ["q1", "q2", "q3", "q4", "strip", "timeline"])
        self.assertNotIn("every panel on this page shows invented fixture data", self.index_html)

        trn_tree = _HTMLTree(self.training_html).root
        self.assertIn("CD-21", self.training_html)
        self.assertIn("/api/o2/index", self.training_html)
        self.assertNotIn("/api/o2/records", self.training_html)
        self.assertEqual(len([n for n in trn_tree.walk() if n.attrs.get("id") == "o2-q2-root"]), 1)
        self.assertEqual(len([n for n in trn_tree.walk() if n.attrs.get("id") == "theme-select"]), 1)

    def test_css_theme_parity_and_o2_layout_classes(self):
        blocks = dict(re.findall(r'\[data-theme="(dark|light)"\]\s*\{([^}]*)\}', self.css))
        self.assertEqual(sorted(blocks), ["dark", "light"])
        names = {t: set(re.findall(r"(--[a-z0-9-]+)\s*:", b)) for t, b in blocks.items()}
        self.assertEqual(names["dark"], names["light"])
        for var in ("--o2-arch-selected", "--o2-arch-node", "--o2-arch-output",
                    "--o2-status-recorded", "--o2-status-na", "--o2-status-missing",
                    "--o2-status-invalid", "--o2-status-malformed",
                    "--o2-host-bg", "--o2-host-head-bg",
                    "--o2-hist-bar", "--o2-hist-zero"):
            self.assertIn(var, names["dark"])
        rest = re.sub(r'(?:\:root,\s*)?\[data-theme="(?:dark|light)"\]\s*\{[^}]*\}', "", self.css)
        self.assertEqual(re.findall(r"#[0-9a-fA-F]{3,6}\b", rest), [])
        for cls in (".o2-stages-grid", ".o2-arch-grid", ".o2-inspector-card",
                    ".o2-excluded", ".o2-host-section", ".o2-status-malformed",
                    ".o2-saved-state-tag", ".o2-hist-wrap", ".o2-hist-svg",
                    ".o2-weight-stats", ".o2-stat-chip"):
            self.assertIn(cls, self.css)

    def test_js_syntax_offline_and_v1_2_endpoints(self):
        _check_js_delimiters_balanced(self.js)
        self.assertNotIn("document.cookie", self.js)
        self.assertNotIn("innerHTML", self.js)
        self.assertNotIn("method:", self.js)
        self.assertEqual(len(re.findall(r"\blocalStorage\.", self.js)), 2)
        self.assertEqual(re.findall(r'"#[0-9a-fA-F]{3,6}"', self.js), [])

        # V-1: Must use v1.2 endpoints only, never old /api/o2/records or ?experiment= query string.
        self.assertIn('"/api/o2/index"', self.js)
        self.assertIn('"/api/o2/record/"', self.js)
        self.assertNotIn("/api/o2/records", self.js)
        self.assertNotIn("/api/o2/record?experiment=", self.js)

        for needle in (
            "O2_MANIFEST_SHA256",
            CONTRACT_MANIFEST_SHA256,
            "O2_VALID_TOPO_EVIDENCE",
            "O2_MAX_ARCH_LAYERS",
            "O2_MAX_TABLE_ROWS",
            "O2_CONTRACT_HIST_BINS",
            "O2_SAVED_STATE_LABELS",
            "O2_CONTRACT_VERSION",
            "saved state only (restored best epoch)",
            "o2MinMax",
            "o2FormatNum",
            "o2ValidateTensorStatsBlock",
            "o2WeightHistogramSvg",
            "o2TensorStatsInspectorRow",
            "o2-hist-svg",
            "o2-weight-stats",
            "o2-saved-state-tag",
            "o2-bins-note",
            "o2-topology-status",
            "bins_note",
            "absent from layer record",
            "Zero-width bin range",
            "o2EvalCatalogItem",
            "o2Trust",
            "o2Tone",
            "O2_REPLY_FORM",
            "o2RecordProblems",
            "o2CheckClassification",
            "o2CollectSchemaProblems",
            "o2SectionPart",
            "o2SyncHostChrome",
            "activeRequestSeq",
            "AbortController",
            "o2-excluded",
            "o2-config-stages",
            "o2StageMismatches",
            "o2-effective-architecture",
            "o2-layer-inspector",
            "o2-inspector-title",
            "o2InspectorRows",
            "Linear parameters",
            "Activation / norm",
            "Weight distribution",
            "Gradient history",
            "Activation history",
            "Weight evolution",
            "incl. bias",
            "Snapshot / model topology",
            "Nodes and edges are schematic, not individual measured weights.",
            "freshness applies only to live channels",
            "Timestamps (immutable historical artifact)",
            "o2MeasurementSvg",
            "Gaps (not interpolated):",
            "o2-missing",
        ):
            self.assertIn(needle, self.js, f"Missing expected JS hook/wording: {needle}")

    def test_js_hardening_invariants_against_v3_to_v15(self):
        # V-3: never backfill missing topology.evidence as checkpoint_tensor_shapes
        arch_fn = self.js[self.js.index("function o2RenderArchitectureSnapshot"):self.js.index("function o2MeasurementSvg")]
        self.assertNotIn('topo.evidence || "checkpoint_tensor_shapes"', arch_fn)
        self.assertIn("O2_VALID_TOPO_EVIDENCE.has(topo.evidence)", arch_fn)
        self.assertIn('effCfg.status !== "recorded"', arch_fn)
        self.assertIn("const layers = topo.layers;", arch_fn)
        self.assertIn('topo.status !== "recorded"', arch_fn)
        self.assertIn("Optuna selected configuration is never drawn as built.", arch_fn)
        self.assertIn("Schematic draws the built topology only, never the Optuna choice.", arch_fn)

        # V-4 / V-5 / V-6: cache_verified from wrapper only, manifest + listed sha checks, identity check
        ver_fn = self.js[self.js.index("const O2_REPLY_FORM"):self.js.index("function o2CheckClassification")]
        ver_code = re.sub(r"//.*", "", ver_fn)
        self.assertNotIn("rec.cache_verified", ver_code)
        self.assertIn("cache_verified: o2Is.yes", ver_code)
        self.assertIn("expectedItem.experiment_id", ver_code)
        self.assertIn("O2_MANIFEST_SHA256", ver_code)
        self.assertIn("listed_sha256", ver_code)

        # V-8: no Math.min(...steps) or Math.max(...steps) spread
        self.assertNotIn("Math.min(...steps)", self.js)
        self.assertNotIn("Math.max(...steps)", self.js)
        self.assertNotIn("Math.min(...vals)", self.js)
        self.assertNotIn("Math.max(...vals)", self.js)

        # V-9 / V-13: o2FormatVal does not print "not recorded" for null/undefined
        fmt_fn = self.js[self.js.index("function o2FormatVal"):self.js.index("function o2ReadStatusBlock")]
        self.assertNotIn("not recorded", fmt_fn)
        self.assertIn("malformed (absent)", fmt_fn)
        self.assertIn("malformed (bare null)", fmt_fn)

        # V-2: historical record labels must never read "stale" (Contract rule 2)
        chk_fn = self.js[self.js.index("function o2CheckClassification"):self.js.index("function o2CollectSchemaProblems")]
        id_fn = self.js[self.js.index("function o2RenderIdentity"):self.js.index("function o2RenderProvenance")]
        sync_fn = self.js[self.js.index("function o2SyncHostChrome"):self.js.index("async function initO2")]
        self.assertNotIn("stale", chk_fn.lower())
        self.assertNotIn("stale", id_fn.lower())
        self.assertNotIn("stale", sync_fn.lower())

        # V-10: refused classification returns before rendering sections
        det_fn = self.js[self.js.index("function o2RenderRecordDetail"):self.js.index("function o2SyncHostChrome")]
        cls_pos = det_fn.index("if (!view.shown)")
        ret_pos = det_fn.index("return;", cls_pos)
        id_pos = det_fn.index("o2RenderSections(")
        self.assertLess(cls_pos, ret_pos)
        self.assertLess(ret_pos, id_pos)

        # V-11: measurement SVG sorts out-of-order steps and tracks duplicates
        meas_fn = self.js[self.js.index("function o2MeasurementSvg"):self.js.index("function o2RenderMeasurements")]
        self.assertIn("dupSteps", meas_fn)
        self.assertIn("wasOutOfOrder", meas_fn)
        self.assertIn("uniqueValid.sort", meas_fn)

        # Contract v1.3: weight histogram validation & absent->words (never empty chart)
        val_ts_fn = self.js[self.js.index("function o2ValidateTensorStatsBlock"):self.js.index("function o2WeightHistogramSvg")]
        for guard in ("O2_CONTRACT_HIST_BINS",
                      "bin edges are not strictly increasing", "bin widths are not equal",
                      "l2_norm inconsistent with count, mean, and std",
                      "countSum !== blk.count", "countSum <= 0",
                      "blk.min > blk.max", "blk.std < 0", "blk.l2_norm < 0",
                      "do not bracket [min, max]", "bins_note"):
            self.assertIn(guard, val_ts_fn)
        self.assertNotIn("history", val_ts_fn.lower())

        ts_row_fn = self.js[self.js.index("function o2TensorStatsInspectorRow"):self.js.index("function o2InspectorRows")]
        self.assertIn("absent from layer record", ts_row_fn)
        self.assertIn("dupTensorKeys", ts_row_fn)
        self.assertNotIn("history", ts_row_fn.lower())
        # Histogram SVG is only appended inside `if (r.tensorStats)` and `!ts.degenerate`
        self.assertIn("if (r.tensorStats)", arch_fn)
        self.assertIn("if (ts.degenerate)", arch_fn)
        self.assertIn("o2WeightHistogramSvg(ts,", arch_fn)
        self.assertIn("o2-topology-status", arch_fn)
        self.assertIn("topology.weights", arch_fn)

    def test_o2_css_contrast_both_themes(self):
        def _lum(hexc):
            def ch(c):
                c = c / 255.0
                return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
            r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
            return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)

        def _contrast(a, b):
            la, lb = sorted([_lum(a), _lum(b)], reverse=True)
            return (la + 0.05) / (lb + 0.05)

        blocks = dict(re.findall(r'\[data-theme="(dark|light)"\]\s*\{([^}]*)\}', self.css))
        for theme, body in blocks.items():
            vars_map = dict(re.findall(r"--([\w-]+):\s*(#[0-9a-fA-F]{6})", body))
            pairs = [
                ("arch-selected", vars_map["o2-arch-selected"], vars_map["o2-card-bg"]),
                ("status-recorded", vars_map["o2-status-recorded"], vars_map["o2-callout-bg"]),
                ("status-na", vars_map["o2-status-na"], vars_map["o2-callout-bg"]),
                ("status-missing", vars_map["o2-status-missing"], vars_map["o2-callout-bg"]),
                ("status-invalid", vars_map["o2-status-invalid"], vars_map["o2-excluded-bg"]),
                ("status-malformed", vars_map["o2-status-malformed"], vars_map["o2-callout-bg"]),
                ("status-malformed-host", vars_map["o2-status-malformed"], vars_map["o2-host-bg"]),
                ("historical", vars_map["o2-historical-fg"], vars_map["o2-historical-bg"]),
                ("host-head", vars_map["fg"], vars_map["o2-host-head-bg"]),
                ("hist-bar-on-chart", vars_map["o2-hist-bar"], vars_map["chart-bg"]),
            ]
            for label, fg, bg in pairs:
                self.assertGreaterEqual(_contrast(fg, bg), 4.5, f"{theme} {label}: {fg} on {bg}")


class _MockO2ServerState:
    def __init__(self, samples, cache_override=None, slim_index=False):
        self.samples = samples
        self.cache_override = cache_override or {}
        self.slim_index = slim_index
        self.delay_by_key = {}
        self.override_record = {}


def _make_mock_handler(state):
    class MockO2Handler(serve.Handler):
        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/o2/index":
                records = []
                excluded = []
                for doc in state.samples.values():
                    key = (doc["experiment_id"], doc["family"])
                    orig_ok = doc["provenance"]["original_verified"] is True
                    cache_ok = state.cache_override.get(key, True)
                    trusted = orig_ok and cache_ok
                    if trusted:
                        entry = _lane_t_item(doc)
                        if not state.slim_index:
                            entry["sample"] = doc.get("sample", False)
                        records.append(entry)
                    else:
                        failed = []
                        reasons = []
                        if not orig_ok:
                            failed.append("original_verified")
                            reasons.append("original artifact hash mismatch")
                        if not cache_ok:
                            failed.append("cache_verified")
                            reasons.append("cache sha256 mismatch")
                        # Matches lane T's real excluded entry shape (failed_checks + reasons list)
                        excluded.append({
                            "experiment_id": doc["experiment_id"],
                            "family": doc["family"],
                            "failed_checks": failed,
                            "reasons": reasons,
                        })
                return self._json(200, _lane_t_index(records, excluded, schema_version="o2.v1"))

            if parsed.path.startswith("/api/o2/record/"):
                rest = parsed.path[len("/api/o2/record/"):]
                parts = rest.split("/")
                if len(parts) != 2 or not parts[0] or not parts[1]:
                    return self._json(404, {"error": "unknown record"})
                exp = urllib.parse.unquote(parts[0])
                fam = urllib.parse.unquote(parts[1])
                delay = state.delay_by_key.get((exp, fam), 0)
                if delay:
                    import time as _t
                    _t.sleep(delay)
                if (exp, fam) in state.override_record:
                    code, payload = state.override_record[(exp, fam)]
                    return self._json(code, payload)
                for doc in state.samples.values():
                    if doc["experiment_id"] == exp and doc["family"] == fam:
                        orig_ok = doc["provenance"]["original_verified"] is True
                        cache_ok = state.cache_override.get((exp, fam), True)
                        if not (orig_ok and cache_ok):
                            return self._json(403, {
                                "error": "record excluded: failed provenance or cache verification",
                                "original_verified": orig_ok,
                                "cache_verified": cache_ok,
                            })
                        return self._json(200, _lane_t_reply(doc))
                return self._json(404, {"error": "record not found"})

            return super().do_GET()

    return MockO2Handler


class MockO2ServerAndEndpointContract(unittest.TestCase):
    """Verify O1 compatibility and mocked O2 v1.2 endpoint behavior over HTTP on 127.0.0.1."""

    @classmethod
    def setUpClass(cls):
        cls.samples = _load_samples()
        cls.state = _MockO2ServerState(cls.samples)
        cls.srv = serve.ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_handler(cls.state))
        cls.port = cls.srv.server_address[1]
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def _get(self, path):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def test_o1_pages_and_o2_assets_served(self):
        for path in ("/", "/training", "/static/app.js", "/static/style.css", "/api/panels"):
            code, body = self._get(path)
            self.assertEqual(code, 200, path)
            if path in ("/", "/training"):
                self.assertIn(b"o2-q2-root", body)

    def test_v12_index_and_old_routes_404(self):
        self.assertEqual(self._get("/api/o2/records")[0], 404)
        self.assertEqual(self._get("/api/o2/record?experiment=SAMPLE_NN_89_191_147_89_1&family=neural_net")[0], 404)

        code, body = self._get("/api/o2/index")
        self.assertEqual(code, 200)
        doc = json.loads(body)
        trusted_ids = {(r["experiment_id"], r["family"]) for r in doc["records"]}
        excluded_ids = {(r["experiment_id"], r["family"]) for r in doc["excluded"]}
        self.assertEqual(trusted_ids, {
            ("SAMPLE_NN_89_191_147_89_1", "neural_net"),
            ("SAMPLE_PRE_CATBOOST", "catboost"),
            ("SAMPLE_MIXED_STATES", "xgboost"),
        })
        self.assertEqual(excluded_ids, {("SAMPLE_UNVERIFIED_LGBM", "lightgbm")})
        self.assertEqual(doc["excluded"][0]["failed_checks"], ["original_verified"])
        self.assertTrue(doc["excluded"][0]["reasons"])

    def test_v12_record_endpoint_serves_nn_and_catboost_and_refuses_unverified(self):
        code, body = self._get("/api/o2/record/SAMPLE_NN_89_191_147_89_1/neural_net")
        self.assertEqual(code, 200)
        nn_resp = json.loads(body)
        self.assertIs(nn_resp["cache_verified"], True)
        self.assertEqual([l["width"] for l in nn_resp["record"]["topology"]["layers"]], [89, 191, 147, 89, 1])
        h1 = nn_resp["record"]["topology"]["layers"][1]
        self.assertEqual(h1["weights"]["status"], "recorded")
        self.assertEqual(len(h1["weights"]["counts"]), 32)
        self.assertEqual(len(h1["weights"]["bins"]), 33)
        self.assertEqual(h1["bias"]["status"], "recorded")

        code, body = self._get("/api/o2/record/SAMPLE_PRE_CATBOOST/catboost")
        self.assertEqual(code, 200)
        cb_cfg = json.loads(body)["record"]["configuration"]
        self.assertEqual(cb_cfg["selected"]["value"]["iterations"], 362)
        self.assertEqual(cb_cfg["effective"]["value"]["iterations"], 200)
        self.assertEqual(cb_cfg["retained"]["value"]["tree_count"], 195)

        code, body = self._get("/api/o2/record/SAMPLE_UNVERIFIED_LGBM/lightgbm")
        self.assertEqual(code, 403)
        self.assertFalse(json.loads(body)["original_verified"])

    def test_cache_verified_false_excludes_record(self):
        self.state.cache_override[("SAMPLE_PRE_CATBOOST", "catboost")] = False
        try:
            code, body = self._get("/api/o2/index")
            self.assertEqual(code, 200)
            doc = json.loads(body)
            excluded = {(r["experiment_id"], r["family"]): r for r in doc["excluded"]}
            self.assertIn(("SAMPLE_PRE_CATBOOST", "catboost"), excluded)
            self.assertIn("cache_verified", excluded[("SAMPLE_PRE_CATBOOST", "catboost")]["failed_checks"])
            self.assertNotIn("original_verified", excluded[("SAMPLE_PRE_CATBOOST", "catboost")]["failed_checks"])
            code2, _ = self._get("/api/o2/record/SAMPLE_PRE_CATBOOST/catboost")
            self.assertEqual(code2, 403)
        finally:
            self.state.cache_override.pop(("SAMPLE_PRE_CATBOOST", "catboost"), None)


NODE = shutil.which("node")
CHROME = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")


def _tree_to_spec(node):
    if node.tag == "#root":
        return {"children": [_tree_to_spec(c) for c in node.children]}
    return {
        "tag": node.tag,
        "attrs": node.attrs,
        "text": node.text,
        "children": [_tree_to_spec(c) for c in node.children],
    }


_NODE_HARNESS_JS = r"""
const fs = require('fs');
const vm = require('vm');
const spec = JSON.parse(fs.readFileSync(0, 'utf8'));

class NodeEl {
  constructor(tag, ns) {
    this.tagName = String(tag).toLowerCase();
    this.ns = ns || null;
    this.attrs = {};
    this.children = [];
    this._text = '';
    this.style = {};
    this.listeners = {};
    this.hidden = false;
    this.disabled = false;
    this.tabIndex = -1;
    this.colSpan = 1;
    const self = this;
    this.dataset = new Proxy({}, {
      get(_, p) {
        const k = 'data-' + String(p).replace(/[A-Z]/g, m => '-' + m.toLowerCase());
        return self.attrs[k];
      },
      set(_, p, v) {
        const k = 'data-' + String(p).replace(/[A-Z]/g, m => '-' + m.toLowerCase());
        self.attrs[k] = String(v);
        return true;
      }
    });
    this.classList = {
      add: (...cls) => {
        const set = new Set((this.attrs.class || '').split(/\s+/).filter(Boolean));
        cls.forEach(c => set.add(c));
        this.attrs.class = Array.from(set).join(' ');
      },
      contains: (c) => (this.attrs.class || '').split(/\s+/).includes(c),
    };
  }
  get id() { return this.attrs.id || ''; }
  set id(v) { this.attrs.id = String(v); }
  get className() { return this.attrs.class || ''; }
  set className(v) { this.attrs.class = String(v); }
  get htmlFor() { return this.attrs.for || ''; }
  set htmlFor(v) { this.attrs.for = String(v); }
  get value() {
    if (this._value !== undefined) return this._value;
    if (this.tagName === 'select') {
      const opt = this.children.find(c => c.tagName === 'option');
      return opt ? (opt.attrs.value !== undefined ? opt.attrs.value : opt.textContent) : '';
    }
    return this.attrs.value || '';
  }
  set value(v) { this._value = String(v); this.attrs.value = String(v); }
  get textContent() {
    if (this.tagName === '#text') return this._text;
    return this._text + this.children.map(c => c.textContent).join('');
  }
  set textContent(v) {
    this.children = [];
    this._text = (v === null || v === undefined) ? '' : String(v);
  }
  get lastChild() { return this.children[this.children.length - 1] || null; }
  appendChild(c) { this.children.push(c); return c; }
  setAttribute(k, v) { this.attrs[String(k)] = String(v); }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }
  addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
  dispatchClick() {
    (this.listeners.click || []).forEach(fn => fn({currentTarget: this, preventDefault() {}}));
  }
  focus() {}
  walk(out = []) {
    out.push(this);
    for (const c of this.children) if (c.walk) c.walk(out);
    return out;
  }
  _matches(sel) {
    if (sel.startsWith('#')) return this.id === sel.slice(1);
    if (sel.startsWith('.')) return this.classList.contains(sel.slice(1));
    const am = /^\[([^=\]]+)="([^"]*)"\]$/.exec(sel);
    if (am) return this.getAttribute(am[1]) === am[2];
    return this.tagName === sel.toLowerCase();
  }
  querySelectorAll(sel) {
    return this.walk().filter(n => n !== this && n._matches(sel));
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  toHtml() {
    if (this.tagName === '#text') {
      return this._text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    }
    const attrs = Object.entries(this.attrs)
      .map(([k, v]) => ` ${k}="${String(v).replace(/&/g, '&amp;').replace(/"/g, '&quot;')}"`)
      .join('');
    const body = (this._text ? this._text.replace(/&/g, '&amp;').replace(/</g, '&lt;') : '') +
      this.children.map(c => c.toHtml()).join('');
    return `<${this.tagName}${attrs}>${body}</${this.tagName}>`;
  }
}

function buildDom(nodeSpec) {
  const el = new NodeEl(nodeSpec.tag || 'div');
  if (nodeSpec.attrs) Object.assign(el.attrs, nodeSpec.attrs);
  if (nodeSpec.text) el._text = nodeSpec.text;
  (nodeSpec.children || []).forEach(c => el.appendChild(buildDom(c)));
  return el;
}

const root = new NodeEl('#root');
(spec.html.children || []).forEach(c => root.appendChild(buildDom(c)));
const docEl = root.querySelector('html') || root;

const document = {
  documentElement: docEl,
  createElement: (t) => new NodeEl(t),
  createElementNS: (ns, t) => new NodeEl(t, ns),
  createTextNode: (txt) => { const n = new NodeEl('#text'); n._text = String(txt); return n; },
  getElementById: (id) => root.walk().find(n => n.id === id) || null,
  querySelectorAll: (sel) => root.querySelectorAll(sel),
  querySelector: (sel) => root.querySelector(sel),
};

const routes = spec.routes || {};
// s170c: a route may be {"seq": [entry, ...]} (n-th fetch gets the n-th entry, the last repeats)
// or {"network_error": true} (fetch rejects, as on a dropped connection). fetchCounts is reported.
const fetchCounts = {};
async function fakeFetch(url) {
  const path = String(url);
  fetchCounts[path] = (fetchCounts[path] || 0) + 1;
  let entry = routes[path];
  if (entry && Array.isArray(entry.seq)) entry = entry.seq[Math.min(fetchCounts[path] - 1, entry.seq.length - 1)];
  if (entry && entry.network_error) throw new TypeError('Failed to fetch');
  if (entry && entry.hang) await new Promise(() => {});  // s173c: a reply that never arrives
  if (!entry) {
    return {ok: false, status: 404, async text() { return JSON.stringify({error: 'not found'}); }};
  }
  const status = entry.status || 200;
  const body = typeof entry.body === 'string' ? entry.body : JSON.stringify(entry.body);
  return {ok: status >= 200 && status < 300, status, async text() { return body; }};
}

class FakeAbortController {
  constructor() { this.signal = {aborted: false}; }
  abort() { this.signal.aborted = true; }
}

const lsStore = new Map();
const windowObj = {
  localStorage: {
    getItem: (k) => lsStore.has(k) ? lsStore.get(k) : null,
    setItem: (k, v) => lsStore.set(k, String(v)),
  },
};

const ctx = {
  document,
  window: windowObj,
  fetch: fakeFetch,
  AbortController: FakeAbortController,
  getComputedStyle: () => ({getPropertyValue: () => '#440154'}),
  console,
  setTimeout, clearTimeout,
  encodeURIComponent, decodeURIComponent,
  Map, Set, Array, Object, Number, String, Boolean, Math, JSON, RegExp, Error, Promise, Date,
};

const appCode = fs.readFileSync(spec.app_js_path, 'utf8');
vm.createContext(ctx);
vm.runInContext(appCode, ctx);

(async () => {
  for (let i = 0; i < 40; i++) await Promise.resolve();
  await new Promise(r => setTimeout(r, 15));
  const afterLoadHtml = root.toHtml();
  const initialInspEl = document.getElementById('o2-layer-inspector');
  const initialInspectorHtml = initialInspEl ? initialInspEl.toHtml() : '';
  const snapshots = {};
  for (const action of (spec.actions || [])) {
    if (action.type === 'click_layer') {
      const btn = root.querySelectorAll('.o2-layer-btn').find(b => b.getAttribute('data-layer-index') === String(action.index));
      if (!btn) throw new Error('missing layer button ' + action.index);
      btn.dispatchClick();
      const insp = document.getElementById('o2-layer-inspector');
      snapshots[action.name] = insp ? insp.toHtml() : '';
    } else if (action.type === 'select_record') {
      const id = action.id || 'o2-record-select';  // l207a: any select, by its id
      const sel = document.getElementById(id);
      if (!sel) throw new Error('missing #' + id);
      sel.value = String(action.index);
      (sel.listeners.change || []).forEach(fn => fn({currentTarget: sel}));
      for (let i = 0; i < 40; i++) await Promise.resolve();
      await new Promise(r => setTimeout(r, 15));
      const det = document.getElementById(action.of || 'o2-record-detail');
      snapshots[action.name] = det ? det.toHtml() : '';
    } else if (action.type === 'open') {           // l232a: a fold, by its id
      const fold = document.getElementById(action.id);
      if (!fold) throw new Error('missing #' + action.id);
      fold.open = true;
      (fold.listeners.toggle || []).forEach(fn => fn({}));
      for (let i = 0; i < 40; i++) await Promise.resolve();
      await new Promise(r => setTimeout(r, 15));
      snapshots[action.name] = fold.toHtml();
    } else if (action.type === 'click_cell') {     // l209a: a number of the 000-999 map
      (root.querySelectorAll('.heat-cell')[action.index].listeners.click || []).forEach(fn => fn({}));
      snapshots[action.name] = root.querySelector('.heat-readout').textContent;
    }
  }
  const o2Obs = document.getElementById('o2-observation');
  const q2Card = document.getElementById('q2');
  const pageBanner = document.getElementById('page-banner');
  const secState = document.getElementById('o2-section-state');
  const secClass = document.getElementById('o2-section-class');
  const inspEl = document.getElementById('o2-layer-inspector');
  const topoStatusEl = document.getElementById('o2-topology-status');
  const schemaWarnEl = document.getElementById('o2-schema-warnings');
  const out = {
    fullHtml: afterLoadHtml,
    o2ObservationHtml: o2Obs ? o2Obs.toHtml() : '',
    q2CardHtml: q2Card ? q2Card.toHtml() : '',
    pageBannerText: pageBanner ? pageBanner.textContent : '',
    secStateText: secState ? secState.textContent : '',
    secClassText: secClass ? secClass.textContent : '',
    secPlainText: document.getElementById('o2-section-plain') ? document.getElementById('o2-section-plain').textContent : '',
    secPlainKey: document.getElementById('o2-section-plain') ? (document.getElementById('o2-section-plain').getAttribute('data-o2-plain-key') || '') : '',
    secTechText: document.getElementById('o2-section-tech') ? document.getElementById('o2-section-tech').textContent : '',
    inspectorHtml: inspEl ? inspEl.toHtml() : '',
    initialInspectorHtml,
    topologyStatusHtml: topoStatusEl ? topoStatusEl.toHtml() : '',
    schemaWarningsText: schemaWarnEl ? schemaWarnEl.textContent : '',
    snapshots,
    fetchCounts,
    finalHtml: root.toHtml(),
    // s173c: o2Trust asked directly. Each case: {kind, doc, index, item}.
    trust: (spec.trustCases || []).map(c => {
      const ix = ctx.o2Trust('index', c.index);
      if (c.kind === 'index') return {trusted: ix.trusted, show: ix.show, reasons: ix.reasons};
      const it = ctx.o2Trust('item', c.item, {index: ix});
      const t = c.kind === 'item' ? it : ctx.o2Trust('record', c.doc, {item: it, expectedItem: c.item});
      return {trusted: t.trusted, show: t.show, outcome: t.outcome, failedChecks: t.failedChecks,
              reasons: t.reasons, problems: t.problems};
    }),
  };
  process.stdout.write(JSON.stringify(out));
})().catch(e => {
  console.error(e && e.stack ? e.stack : String(e));
  process.exit(1);
});
"""


def _run_node_app(html_fname, routes, actions=None, trust_cases=None):
    with open(os.path.join(STATIC, html_fname), encoding="utf-8") as fh:
        tree = _HTMLTree(fh.read()).root
    payload = {
        "app_js_path": os.path.join(STATIC, "app.js"),
        "html": _tree_to_spec(tree),
        "routes": routes,
        "actions": actions or [],
        "trustCases": trust_cases or [],
    }
    res = subprocess.run(
        [NODE, "-e", _NODE_HARNESS_JS],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=30,
    )
    if res.returncode != 0:
        raise AssertionError(f"Node harness failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
    return json.loads(res.stdout)


def _make_historical_nn(base_nn, exp_id):
    rec = copy.deepcopy(base_nn)
    old_id = rec["experiment_id"]
    rec["classification"] = "historical"
    rec.pop("sample", None)
    rec["experiment_id"] = exp_id
    for m in rec.get("measurements", []):
        sid = m.get("series_identity")
        if isinstance(sid, dict) and isinstance(sid.get("fit_id"), str):
            sid["fit_id"] = sid["fit_id"].replace(old_id, exp_id)
    return rec


def _make_extractor_shaped_nn(base_nn):
    rec = copy.deepcopy(base_nn)
    for l in rec["topology"]["layers"]:
        for k in ("weight_distribution", "gradient_history", "activation_history", "weight_evolution"):
            l.pop(k, None)
    return rec


@unittest.skipUnless(NODE, "node not available in this environment")
class NodeO2AppExecutionTests(unittest.TestCase):
    """Execute static/app.js directly in Node against real HTML DOM trees and contract/attack fixtures."""

    @classmethod
    def setUpClass(cls):
        cls.samples = _load_samples()

    def _base_o1_routes(self, q2_states=None):
        st = q2_states or ["ok"]
        return {
            "/api/panel/q1_candidate_landscape": {"status": 200, "body": {"title": "Q1", "synthetic_label": "SYNTHETIC", "states": ["ok"], "source_file": "f", "sha256": "a" * 64, "sha256_at_copy": "a" * 64, "copy_time": "t", "file_mtime": "t", "data": {"pools": [], "synthetic_practice_landscape": None}}},
            "/api/panel/q2_model_diagnostics": {"status": 200, "body": {"title": "Q2", "synthetic_label": "SYNTHETIC", "states": st, "source_file": "f", "sha256": "a" * 64, "sha256_at_copy": "a" * 64, "copy_time": "t", "file_mtime": "t", "data": {"models": []}}},
            "/api/panel/q3_selfplay_activity": {"status": 200, "body": {"title": "Q3", "synthetic_label": "SYNTHETIC", "states": ["ok"], "source_file": "f", "sha256": "a" * 64, "sha256_at_copy": "a" * 64, "copy_time": "t", "file_mtime": "t", "data": {"episodes": []}}},
            "/api/panel/q4_learning_curves": {"status": 200, "body": {"title": "Q4", "synthetic_label": "SYNTHETIC", "states": ["ok"], "source_file": "f", "sha256": "a" * 64, "sha256_at_copy": "a" * 64, "copy_time": "t", "file_mtime": "t", "data": {"incumbent": "a", "challenger": "b", "random_baseline": 0.1, "decision": "none", "origins": []}}},
            "/api/panel/q4_sealed_pool_grades": {"status": 200, "body": {"title": "Q4b", "synthetic_label": "SYNTHETIC", "states": ["not available"], "source_file": "f", "sha256": "a" * 64, "sha256_at_copy": "a" * 64, "copy_time": "t", "file_mtime": "t", "data": None}},
            "/api/panel/fleet_strip": {"status": 200, "body": {"title": "Strip", "synthetic_label": "SYNTHETIC", "states": ["stale (1 of 3 hosts)"], "source_file": "f", "sha256": "a" * 64, "sha256_at_copy": "a" * 64, "copy_time": "t", "file_mtime": "t", "data": {"source_format": "jsonl", "hosts": []}}},
            "/api/panel/event_timeline": {"status": 200, "body": {"title": "Timeline", "synthetic_label": "SYNTHETIC", "states": ["ok"], "source_file": "f", "sha256": "a" * 64, "sha256_at_copy": "a" * 64, "copy_time": "t", "file_mtime": "t", "data": []}},
            "/api/panel/ch13_cycle_history": {"status": 200, "body": {"title": "CH13", "synthetic_label": "SYNTHETIC", "states": ["not available"], "source_file": "f", "sha256": "a" * 64, "sha256_at_copy": "a" * 64, "copy_time": "t", "file_mtime": "t", "data": None}},
        }

    def test_node_historical_index_page_never_reads_stale_even_when_o1_is_stale(self):
        nn = _make_historical_nn(self.samples["SYNTHETIC_nn_89_191_147_89_1.json"], "HIST_POST_1")

        routes = self._base_o1_routes(q2_states=["stale (copy is 238966 s old)"])
        routes["/api/o2/index"] = {
            "status": 200,
            "body": _lane_t_index([_lane_t_item(nn)]),
        }
        routes["/api/o2/record/HIST_POST_1/neural_net"] = {
            "status": 200,
            "body": _lane_t_reply(nn),
        }
        res = _run_node_app("index.html", routes)
        self.assertIn("stale (copy is 238966 s old)", res["q2CardHtml"])
        self.assertEqual(res["secStateText"], "verified")
        self.assertEqual(res["secClassText"], "HISTORICAL")
        self.assertNotIn("stale", res["o2ObservationHtml"].lower())
        self.assertNotIn("stale", res["pageBannerText"].lower())
        self.assertNotIn("SYNTHETIC SAMPLE", res["o2ObservationHtml"])
        self.assertIn("HISTORICAL RECORD (classification: historical)", res["o2ObservationHtml"])
        self.assertIn("freshness applies only to live channels", res["o2ObservationHtml"])

    def test_node_extractor_shaped_nn_fallback_constant_bins_note_and_layer_switch(self):
        nn = _make_historical_nn(
            _make_extractor_shaped_nn(self.samples["SYNTHETIC_nn_89_191_147_89_1.json"]),
            "HIST_EXT_1",
        )
        # Replace hidden_1.weights with an exact constant-tensor block carrying bins_note (A-6 bullet 2)
        import math
        cval = 0.1
        cnt = 16999
        edges = [-0.4 + i * (1.0 / 32.0) for i in range(33)]
        counts = [0] * 32
        counts[16] = cnt
        nn["topology"]["layers"][1]["weights"] = {
            "status": "recorded",
            "source": "checkpoint tensor network.0.weight, saved state only (restored best epoch)",
            "tensor_key": "network.0.weight",
            "bins_note": "constant tensor (0.1); bin range widened to value +- 0.5",
            "count": cnt,
            "mean": cval,
            "std": 0.0,
            "min": cval,
            "max": cval,
            "l2_norm": math.sqrt(cnt) * cval,
            "bins": edges,
            "counts": counts,
        }
        routes = {
            "/api/o2/index": {
                "status": 200,
                "body": _lane_t_index([_lane_t_item(nn)]),
            },
            "/api/o2/record/HIST_EXT_1/neural_net": {
                "status": 200,
                "body": _lane_t_reply(nn),
            },
        }
        res = _run_node_app(
            "training.html",
            routes,
            actions=[
                {"type": "click_layer", "index": 0, "name": "input_layer"},
                {"type": "click_layer", "index": 4, "name": "output_layer"},
            ],
        )
        self.assertEqual(res["schemaWarningsText"], "")
        insp = res["initialInspectorHtml"]
        # Fallback branch in o2InspectorRows when weight_distribution is omitted (A-6 bullet 4)
        self.assertIn("Checkpoint-derived (saved state only (restored best epoch))", insp)
        self.assertNotIn("Weight distribution absent", insp)
        self.assertEqual(insp.count('class="o2-hist-svg"'), 2)
        self.assertIn("saved state only (restored best epoch)", insp)
        # The explanation is built from the checked numbers; the record's own note is technical evidence only.
        self.assertIn("All 16,999 numbers here equal 0.1000", insp)
        self.assertIn("bins_note: constant tensor (0.1); bin range widened to value +- 0.5", insp)
        self.assertIn("l2_norm", insp)

        # Input layer click shows words only (not_applicable), never an empty SVG
        inp_html = res["snapshots"]["input_layer"]
        self.assertIn("not_applicable", inp_html)
        self.assertEqual(inp_html.count('class="o2-hist-svg"'), 0)

        # The output layer's one-element bias is constant too.
        out_html = res["snapshots"]["output_layer"]
        self.assertEqual(out_html.count('class="o2-hist-svg"'), 2)
        self.assertIn("All 1 numbers here equal", out_html)

    def test_node_v13_contract_guards_reject_broken_tensor_blocks(self):
        base_nn = _make_extractor_shaped_nn(self.samples["SYNTHETIC_nn_89_191_147_89_1.json"])

        def _mutate_wrong_bins(doc):
            w = doc["topology"]["layers"][1]["weights"]
            w["bins"] = w["bins"][:17]
            w["counts"] = [w["count"]] + [0] * 15

        def _mutate_unequal_bins(doc):
            doc["topology"]["layers"][1]["weights"]["bins"][-1] += 100.0

        def _mutate_equal_edges(doc):
            w = doc["topology"]["layers"][1]["weights"]
            w["bins"][5] = w["bins"][4]

        def _mutate_unbracketed(doc):
            w = doc["topology"]["layers"][1]["weights"]
            w["bins"] = [x + 1.0 for x in w["bins"]]

        def _mutate_l2_x1000(doc):
            doc["topology"]["layers"][1]["weights"]["l2_norm"] *= 1000.0

        def _mutate_std_x1000(doc):
            doc["topology"]["layers"][1]["weights"]["std"] *= 1000.0

        def _mutate_wrong_layer_key(doc):
            doc["topology"]["layers"][1]["weights"]["tensor_key"] = "network.8.weight"

        cases = [
            ("non_32_bins", _mutate_wrong_bins, "!= 32"),
            ("unequal_bins", _mutate_unequal_bins, "bin widths are not equal"),
            ("equal_edges", _mutate_equal_edges, "not strictly increasing"),
            ("unbracketed_bins", _mutate_unbracketed, "do not bracket [min, max]"),
            ("l2_norm_mismatch", _mutate_l2_x1000, "l2_norm inconsistent"),
            ("std_mismatch", _mutate_std_x1000, "l2_norm inconsistent"),
            ("wrong_layer_tensor_key", _mutate_wrong_layer_key, "duplicate tensor_key"),
        ]
        for name, mutator, expected_msg in cases:
            with self.subTest(case=name):
                nn = copy.deepcopy(base_nn)
                mutator(nn)
                routes = {
                    "/api/o2/index": {"status": 200, "body": _lane_t_index([_lane_t_item(nn)])},
                    f"/api/o2/record/{nn['experiment_id']}/neural_net": {"status": 200, "body": _lane_t_reply(nn)},
                }
                res = _run_node_app("training.html", routes)
                self.assertIn(expected_msg, res["inspectorHtml"], name)
                self.assertIn(expected_msg, res["schemaWarningsText"], name)
                # Invalid weights must render 0 weight SVG; valid bias still renders 1 SVG unless wrong_layer_key collided only on weights
                self.assertEqual(res["inspectorHtml"].count('class="o2-hist-svg"'), 1, name)

    def test_node_tree_topology_weights_na_and_invalid_recorded_guard(self):
        cb = copy.deepcopy(self.samples["SYNTHETIC_pre_catboost_mismatch.json"])
        routes = {
            "/api/o2/index": {"status": 200, "body": _lane_t_index([_lane_t_item(cb)])},
            f"/api/o2/record/{cb['experiment_id']}/catboost": {"status": 200, "body": _lane_t_reply(cb)},
        }
        res = _run_node_app("training.html", routes)
        self.assertEqual(res["schemaWarningsText"], "")
        self.assertIn("not_applicable", res["topologyStatusHtml"])
        self.assertIn("Weight histograms (topology.weights)", res["topologyStatusHtml"])
        self.assertEqual(res["fullHtml"].count('class="o2-arch-svg"'), 0)
        self.assertEqual(res["fullHtml"].count('class="o2-hist-svg"'), 0)

        # A-3g: tree record claiming recorded topology.weights must be flagged invalid
        cb_bad = copy.deepcopy(cb)
        cb_bad["topology"]["weights"] = {"status": "recorded", "source": "training history"}
        routes[f"/api/o2/record/{cb['experiment_id']}/catboost"]["body"]["record"] = cb_bad
        res_bad = _run_node_app("training.html", routes)
        self.assertIn("invalid", res_bad["topologyStatusHtml"])
        self.assertIn("topology.weights.status='recorded'", res_bad["schemaWarningsText"])

    def test_node_browser_parity_v1_to_v13_and_attack_guards(self):
        nn = _make_historical_nn(self.samples["SYNTHETIC_nn_89_191_147_89_1.json"], "HIST_POST_1")

        def run_training(rec_wrapper, exp_id="HIST_POST_1", fam="neural_net", orig_verified=True):
            routes = {
                "/api/o2/index": {"status": 200, "body": _lane_t_index([_lane_t_item(nn)])},
                f"/api/o2/record/{exp_id}/{fam}": {"status": 200, "body": rec_wrapper},
            }
            return _run_node_app("training.html", routes)

        # V-3: missing topology.evidence refuses Effective Neural Architecture SVG
        nn_no_ev = copy.deepcopy(nn)
        nn_no_ev["topology"].pop("evidence")
        nn_no_ev["configuration"]["effective"] = {"status": "not_recorded", "reason": "no checkpoint"}
        r_v3 = run_training(_lane_t_reply(nn_no_ev))
        self.assertNotIn('class="o2-arch-svg"', r_v3["fullHtml"])

        # V-4: self-certified cache_verified inside record without wrapper excluded
        nn_self = copy.deepcopy(nn)
        nn_self["cache_verified"] = True
        r_v4 = run_training({"record": nn_self})
        self.assertIn("EXCLUDED RECORD", r_v4["fullHtml"])
        self.assertNotIn("None: the index names no excluded record", r_v4["fullHtml"])

        # V-6: identity mismatch excluded
        nn_wrong_id = copy.deepcopy(nn)
        nn_wrong_id["experiment_id"] = "SOMETHING_ELSE"
        r_v6 = run_training(_lane_t_reply(nn_wrong_id))
        self.assertIn("EXCLUDED RECORD", r_v6["fullHtml"])
        self.assertIn("identity_mismatch", r_v6["fullHtml"])

        # V-7: null measurement sub-item fails locally without blanking identity/architecture
        nn_null_m = copy.deepcopy(nn)
        nn_null_m["measurements"].append(None)
        r_v7 = run_training(_lane_t_reply(nn_null_m))
        self.assertIn('id="o2-identity"', r_v7["fullHtml"])
        self.assertIn('id="o2-effective-architecture"', r_v7["fullHtml"])
        self.assertIn("malformed measurement entry", r_v7["fullHtml"])

        # V-8: large layer count bounded without O(N) SVG creation
        nn_big = copy.deepcopy(nn)
        nn_big["topology"]["layers"] = [{"name": f"h_{i}", "width": 9, "linear_params_incl_bias": 90} for i in range(60)]
        nn_big["configuration"]["effective"]["value"] = {
            "input_dim": 9,
            "hidden_layers": [9] * 58,
            "output_dim": 9,
        }
        r_v8 = run_training(_lane_t_reply(nn_big))
        self.assertIn("schematic bounded at 24 layers", r_v8["fullHtml"])
        self.assertNotIn('class="o2-arch-svg"', r_v8["fullHtml"])

        # V-9: absent fields never backfilled as not_recorded
        nn_missing_key = copy.deepcopy(nn)
        nn_missing_key["source_identity"].pop("split_seed")
        r_v9 = run_training(_lane_t_reply(nn_missing_key))
        self.assertIn("malformed (absent key)", r_v9["fullHtml"])
        self.assertIn("missing key: source_identity.split_seed", r_v9["schemaWarningsText"])

        # V-10: refused classification renders zero detail sections
        bad_cls = copy.deepcopy(nn)
        bad_cls["classification"] = "production"
        r_v10 = run_training(_lane_t_reply(bad_cls))
        self.assertIn("UNSUPPORTED CLASSIFICATION", r_v10["fullHtml"])
        self.assertNotIn('id="o2-identity"', r_v10["fullHtml"])

        # V-11: out-of-order steps sorted before gap detection (no backward polyline)
        nn_ooo = copy.deepcopy(nn)
        nn_ooo["measurements"][0]["points"] = [
            {"step": 1, "step_kind": "epoch", "value": 1.0, "valid": True},
            {"step": 2, "step_kind": "epoch", "value": 0.9, "valid": True},
            {"step": 10, "step_kind": "epoch", "value": 0.5, "valid": True},
            {"step": 3, "step_kind": "epoch", "value": 0.8, "valid": True},
        ]
        r_v11 = run_training(_lane_t_reply(nn_ooo))
        self.assertIn("out of step order and sorted by step", r_v11["fullHtml"])
        self.assertIn("Gaps (not interpolated): steps 3..10 unrecorded", r_v11["fullHtml"])

        # Contract v1.3 BrowserO2View parity: valid, absent, invalid counts, and mismatched prefix/count
        r_w = run_training(_lane_t_reply(nn))
        self.assertEqual(r_w["fullHtml"].count('class="o2-hist-svg"'), 2)
        self.assertIn("saved state only (restored best epoch)", r_w["fullHtml"])
        self.assertIn("l2_norm", r_w["fullHtml"])

        nn_no_w = copy.deepcopy(nn)
        for l in nn_no_w["topology"]["layers"]:
            l.pop("weights", None)
            l.pop("bias", None)
        r_abs = run_training(_lane_t_reply(nn_no_w))
        self.assertIn("absent from layer record", r_abs["fullHtml"])
        self.assertNotIn('class="o2-hist-svg"', r_abs["fullHtml"])

        nn_bad_w = copy.deepcopy(nn)
        nn_bad_w["topology"]["layers"][1]["weights"]["counts"] = [0] * 32
        r_bad = run_training(_lane_t_reply(nn_bad_w))
        self.assertIn("histogram counts sum to 0", r_bad["fullHtml"])
        self.assertEqual(r_bad["fullHtml"].count('class="o2-hist-svg"'), 1)

        # A-3b: mismatched weights vs bias prefix & linear_params_incl_bias rejects both
        nn_swap = copy.deepcopy(nn)
        nn_swap["topology"]["layers"][1]["weights"]["tensor_key"] = "network.99.weight"
        r_swap = run_training(_lane_t_reply(nn_swap))
        self.assertIn("belong to different layers", r_swap["fullHtml"])
        self.assertEqual(r_swap["fullHtml"].count('class="o2-hist-svg"'), 0)


CHROME = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")


@unittest.skipUnless(CHROME, "no headless Chrome usable in this environment")
class BrowserO2View(unittest.TestCase):
    """Real headless Chrome verification of app.js against attack scenarios V-1..V-15."""

    def _dump(self, state, path="/training"):
        srv = serve.ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_handler(state))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        prof = tempfile.mkdtemp(prefix="o2_chrome_")
        try:
            r = subprocess.run(
                [CHROME, "--headless=new", "--disable-gpu", "--no-first-run",
                 "--no-default-browser-check", "--user-data-dir=" + prof,
                 "--virtual-time-budget=6000", "--dump-dom",
                 f"http://127.0.0.1:{srv.server_address[1]}{path}"],
                capture_output=True, text=True, timeout=60,
            )
            return r.stdout
        finally:
            srv.shutdown()
            srv.server_close()
            shutil.rmtree(prof, ignore_errors=True)

    def test_browser_historical_separated_and_attack_guards(self):
        samples = _load_samples()
        nn = _make_historical_nn(samples["SYNTHETIC_nn_89_191_147_89_1.json"], "HIST_POST_1")
        state = _MockO2ServerState({"nn": nn}, slim_index=True)

        dom_root = self._dump(state, "/")
        self.assertIn("HIST_POST_1 / neural_net", dom_root)
        self.assertNotIn("[not available]", dom_root)
        self.assertIn("HISTORICAL RECORD (classification: historical)", dom_root)
        # V-2: #o2-observation must never read stale or SYNTHETIC for historical (Contract rule 2)
        obs_m = re.search(r'<section[^>]*\bid="o2-observation"[^>]*>.*?</section>', dom_root, re.S)
        self.assertIsNotNone(obs_m)
        obs_html = obs_m.group(0)
        self.assertNotIn("stale", obs_html.lower())
        self.assertNotIn("SYNTHETIC SAMPLE", obs_html)
        obs_tree = _HTMLTree(obs_html).root
        sec_state = [n for n in obs_tree.walk() if n.attrs.get("id") == "o2-section-state"]
        sec_class = [n for n in obs_tree.walk() if n.attrs.get("id") == "o2-section-class"]
        self.assertEqual(len(sec_state), 1)
        self.assertEqual(sec_state[0].all_text().strip(), "verified")
        self.assertEqual(len(sec_class), 1)
        self.assertEqual(sec_class[0].all_text().strip(), "HISTORICAL")

        # V-3: missing topology.evidence must NOT draw Effective Neural Architecture SVG
        nn_no_ev = copy.deepcopy(nn)
        nn_no_ev["topology"].pop("evidence")
        nn_no_ev["configuration"]["effective"] = {"status": "not_recorded", "reason": "no checkpoint"}
        state.override_record[("HIST_POST_1", "neural_net")] = (200, _lane_t_reply(nn_no_ev))
        dom_v3 = self._dump(state, "/training")
        self.assertNotIn('class="o2-arch-svg"', dom_v3)

        # V-4: self-certified cache_verified inside record without wrapper must be excluded
        nn_self = copy.deepcopy(nn)
        nn_self["cache_verified"] = True
        state.override_record[("HIST_POST_1", "neural_net")] = (200, {"record": nn_self})
        dom_v4 = self._dump(state, "/training")
        self.assertIn("EXCLUDED RECORD", dom_v4)
        self.assertNotIn("None: the index names no excluded record", dom_v4)

        # V-10: refused classification must render zero detail sections
        bad_cls = copy.deepcopy(nn)
        bad_cls["classification"] = "production"
        state.override_record[("HIST_POST_1", "neural_net")] = (200, _lane_t_reply(bad_cls))
        dom_v10 = self._dump(state, "/training")
        self.assertIn("UNSUPPORTED CLASSIFICATION", dom_v10)
        self.assertNotIn('id="o2-identity"', dom_v10)

        # Contract v1.3: weight histogram + norms rendered for recorded layers; absent/invalid -> words only, no empty SVG
        state.override_record.pop(("HIST_POST_1", "neural_net"), None)
        dom_w = self._dump(state, "/training")
        self.assertIn('class="o2-hist-svg"', dom_w)
        self.assertIn("saved state only (restored best epoch)", dom_w)
        self.assertIn("l2_norm", dom_w)

        nn_no_weights = copy.deepcopy(nn)
        for l in nn_no_weights["topology"]["layers"]:
            l.pop("weights", None)
            l.pop("bias", None)
        state.override_record[("HIST_POST_1", "neural_net")] = (200, _lane_t_reply(nn_no_weights))
        dom_absent = self._dump(state, "/training")
        self.assertIn("absent from layer record", dom_absent)
        self.assertNotIn('class="o2-hist-svg"', dom_absent)

        nn_bad_weights = copy.deepcopy(nn)
        nn_bad_weights["topology"]["layers"][1]["weights"]["counts"] = [0] * 32
        state.override_record[("HIST_POST_1", "neural_net")] = (200, _lane_t_reply(nn_bad_weights))
        dom_bad_w = self._dump(state, "/training")
        self.assertIn("histogram counts sum to 0", dom_bad_w)
        self.assertEqual(dom_bad_w.count('class="o2-hist-svg"'), 1)  # bias only, never weights empty chart

    def test_browser_extractor_shape_bins_note_and_tree_na(self):
        samples = _load_samples()
        nn_ext = _make_historical_nn(
            _make_extractor_shaped_nn(samples["SYNTHETIC_nn_89_191_147_89_1.json"]),
            "HIST_EXT_BROWSER",
        )
        cval = 0.1
        cnt = 16999
        nn_ext["topology"]["layers"][1]["weights"] = {
            "status": "recorded",
            "source": "checkpoint tensor network.0.weight, saved state only (restored best epoch)",
            "tensor_key": "network.0.weight",
            "bins_note": "constant tensor (0.1); bin range widened to value +- 0.5",
            "count": cnt,
            "mean": cval,
            "std": 0.0,
            "min": cval,
            "max": cval,
            "l2_norm": (cnt ** 0.5) * cval,
            "bins": [-0.4 + i * (1.0 / 32.0) for i in range(33)],
            "counts": [0] * 16 + [cnt] + [0] * 15,
        }
        cb = copy.deepcopy(samples["SYNTHETIC_pre_catboost_mismatch.json"])
        state = _MockO2ServerState({"nn": nn_ext})
        dom_ext = self._dump(state, "/training")
        self.assertIn("Checkpoint-derived (saved state only (restored best epoch))", dom_ext)
        self.assertIn("All 16,999 numbers here equal 0.1000", dom_ext)
        self.assertEqual(dom_ext.count('class="o2-hist-svg"'), 2)

        state_cb = _MockO2ServerState({"cb": cb})
        dom_cb = self._dump(state_cb, "/training")
        self.assertIn('id="o2-topology-status"', dom_cb)
        self.assertIn("not_applicable", dom_cb)
        self.assertEqual(dom_cb.count('class="o2-arch-svg"'), 0)
        self.assertEqual(dom_cb.count('class="o2-hist-svg"'), 0)


def _o2_state_class(full_html):
    m = re.search(r'<[^>]*id="o2-section-state"[^>]*>', full_html)
    if not m:
        return None
    c = re.search(r'class="([^"]*)"', m.group(0))
    return c.group(1) if c else ""


def _o2_select_options(full_html):
    m = re.search(r'<select[^>]*id="o2-record-select".*?</select>', full_html, re.S)
    if not m:
        return []
    return [re.sub(r"<[^>]+>", "", o) for o in re.findall(r"<option[^>]*>(.*?)</option>", m.group(0), re.S)]


def _o2_excluded_html(full_html):
    i = full_html.find('id="o2-excluded-host"')
    return full_html[i:] if i >= 0 else ""


@unittest.skipUnless(NODE, "node not available in this environment")
class NodeO2AttackS165cFixes(unittest.TestCase):
    """s166a: one test per s165c finding F-1 to F-6 (owner rule 2026-12-08: a record that is not
    original_verified must never look trusted). Scenarios mirror s165c attack_evidence/harness.py."""

    @classmethod
    def setUpClass(cls):
        cls.samples = _load_samples()

    def _hist(self, exp_id):
        return _make_historical_nn(self.samples["SYNTHETIC_nn_89_191_147_89_1.json"], exp_id)

    def _run(self, records):
        """records: list of (record_doc, reply_body). Index lists each record as trusted."""
        routes = {"/api/o2/index": {"status": 200, "body": _lane_t_index([_lane_t_item(d) for d, _ in records])}}
        for d, body in records:
            routes[f"/api/o2/record/{d['experiment_id']}/{d['family']}"] = {"status": 200, "body": body}
        return _run_node_app("training.html", routes)

    @staticmethod
    def _wrap(doc, **extra):
        return _lane_t_reply(doc, **extra)

    def _assert_not_trusted(self, res, exp_id, reason):
        html_ = res["fullHtml"]
        self.assertEqual(res["secStateText"], "excluded")
        self.assertIn("state-warn", _o2_state_class(html_))
        opts = _o2_select_options(html_)
        self.assertTrue(opts, "record select present")
        self.assertTrue(all(("EXCLUDED" in o) for o in opts if exp_id in o), opts)
        ex = _o2_excluded_html(html_)
        self.assertNotIn("None: the index names no excluded record", ex)
        self.assertIn(exp_id, ex)
        self.assertIn(reason, ex)
        self.assertNotIn('id="o2-provenance"', html_)

    def test_f1_record_time_server_exclusion_moves_to_excluded_table(self):
        d = self._hist("RACE_EXCLUDED")
        reason = "original checkpoint sha256 differs from manifest"
        body = {"states": ["excluded"], "record": None, "excluded": {
            "experiment_id": d["experiment_id"], "family": d["family"], "trusted": False,
            "cache_verified": True, "original_verified": False, "failed_checks": ["original_verified"],
            "reasons": [reason], "reason": reason}}
        res = self._run([(d, body)])
        self._assert_not_trusted(res, "RACE_EXCLUDED", reason)
        self.assertIn("original_verified", _o2_excluded_html(res["fullHtml"]))
        # states ["excluded"] alone, no excluded block, is still an exclusion
        res2 = self._run([(d, {"states": ["excluded"], "record": None})])
        self.assertEqual(res2["secStateText"], "excluded")
        self.assertNotIn("None: the index names no excluded record", _o2_excluded_html(res2["fullHtml"]))

    def test_f2_server_wrapper_verdict_beats_record_provenance(self):
        d = self._hist("WRAP_UNTRUSTED")
        self.assertTrue(d["provenance"]["original_verified"])
        reason = "original artifact sha256 mismatch (server)"
        for extra in ({"states": ["excluded"], "trusted": False, "original_verified": False,
                       "failed_checks": ["original_verified"], "reason": reason},
                      {"trusted": False, "reason": reason},
                      {"original_verified": False, "reason": reason},
                      {"states": ["excluded"], "reason": reason}):
            with self.subTest(extra=sorted(extra)):
                res = self._run([(d, self._wrap(d, **extra))])
                self._assert_not_trusted(res, "WRAP_UNTRUSTED", reason)
                self.assertNotIn('class="o2-arch-svg"', res["fullHtml"])

    def test_f3_wrong_schema_version_warns_and_is_not_green(self):
        d = self._hist("SCHEMA_BOGUS")
        d["schema_version"] = "o9.totally_unknown"
        res = self._run([(d, self._wrap(d))])
        self.assertIn("schema_version is o9.totally_unknown", res["schemaWarningsText"])
        self.assertNotIn("state-ok", _o2_state_class(res["fullHtml"]))
        self.assertNotEqual(res["secStateText"], "verified")

    def test_f4_schema_warnings_never_show_green(self):
        full = self._hist("SKELETON")
        d = {k: full[k] for k in ("experiment_id", "family", "classification", "provenance")}
        res = self._run([(d, self._wrap(d))])
        self.assertIn("missing top-level key: topology", res["schemaWarningsText"])
        self.assertIn("schema warnings", res["secStateText"])
        self.assertIn("state-warn", _o2_state_class(res["fullHtml"]))
        self.assertNotIn("state-ok", _o2_state_class(res["fullHtml"]))
        # control: a complete record is still green
        ok = self._hist("COMPLETE_OK")
        res_ok = self._run([(ok, self._wrap(ok))])
        self.assertEqual(res_ok["secStateText"], "verified")
        self.assertIn("state-ok", _o2_state_class(res_ok["fullHtml"]))

    def test_f6_runtime_excluded_record_marked_in_trusted_list(self):
        a = self._hist("A_FAILS_DETAIL")
        a["provenance"]["original_artifacts"][0]["trust_anchor"]["match"] = False
        b = self._hist("B_OK")
        res = self._run([(a, self._wrap(a)), (b, self._wrap(b))])
        opts = _o2_select_options(res["fullHtml"])
        self.assertEqual(len(opts), 2, opts)
        self.assertIn("EXCLUDED", opts[0])
        self.assertIn("A_FAILS_DETAIL", opts[0])
        self.assertNotIn("EXCLUDED", opts[1])
        self.assertIn("A_FAILS_DETAIL", _o2_excluded_html(res["fullHtml"]))


# ---- s168d: plain language first, technical detail on request (owner ruling 2026-12-08,
# logs/e2e_session/OWNER_RULING_console_plain_language_20261208.txt).
# A plain sentence that says or implies the record can be relied on. Only the green "verified"
# state may use these words.
_TRUST_WORDS_RE = re.compile(r"\b(trust\w*|pass(?:ed|es)?|verified|checks? out|confirmed|valid)\b", re.I)


def _blocks_with_class(full_html, cls):
    """Every element whose class list holds `cls`, as _HTMLNode objects."""
    tree = _HTMLTree(full_html).root
    return [n for n in tree.walk() if cls in (n.attrs.get("class") or "").split()]


def _plain_then_tech(node):
    """(plain text, tech text) for a plain/tech block; asserts the plain child comes first."""
    kids = [c for c in node.children if c.tag != "#text"]
    plain_i = next((i for i, c in enumerate(kids) if "o2-plain" in (c.attrs.get("class") or "").split()), None)
    tech_i = next((i for i, c in enumerate(kids) if c.tag == "details" and "o2-tech" in (c.attrs.get("class") or "").split()), None)
    return plain_i, tech_i, (kids[plain_i].all_text() if plain_i is not None else ""), \
        (kids[tech_i].all_text() if tech_i is not None else "")


def _plain_state_table():
    """O2_PLAIN_STATE as written in app.js (read from the live file, not restated here)."""
    with open(os.path.join(STATIC, "app.js"), encoding="utf-8") as fh:
        js = fh.read()
    m = re.search(r"const O2_PLAIN_STATE = \{(.*?)\n\};", js, re.S)
    assert m, "O2_PLAIN_STATE not found in app.js"
    return dict(re.findall(r'^\s*(\w+):\s*"((?:[^"\\]|\\.)*)",?\s*$', m.group(1), re.M))


@unittest.skipUnless(NODE, "node not available in this environment")
class NodeO2PlainLanguageS168d(unittest.TestCase):
    """s168d: every O2 state, banner, warning and table heading reads first as one plain sentence;
    the technical text stays reachable behind a "technical details" toggle; no state that is not
    the green "verified" says or implies trusted / passed."""

    @classmethod
    def setUpClass(cls):
        cls.samples = _load_samples()
        cls.plain = _plain_state_table()

    def _hist(self, exp_id):
        return _make_historical_nn(self.samples["SYNTHETIC_nn_89_191_147_89_1.json"], exp_id)

    @staticmethod
    def _wrap(doc, **extra):
        return _lane_t_reply(doc, **extra)

    def _run(self, doc, reply, status=200, page="training.html"):
        routes = {"/api/o2/index": {"status": 200, "body": _lane_t_index([_lane_t_item(doc)])},
            f"/api/o2/record/{doc['experiment_id']}/{doc['family']}": {"status": status, "body": reply}}
        return _run_node_app(page, routes)

    def _assert_host(self, res, key, tech_fragment):
        self.assertEqual(res["secPlainKey"], key)
        self.assertEqual(res["secPlainText"], self.plain[key])
        self.assertIn("technical details", res["secTechText"])
        self.assertIn(tech_fragment, res["secTechText"])
        # the plain sentence precedes the state chip and the technical toggle in the host head
        h = res["fullHtml"]
        self.assertLess(h.index('id="o2-section-plain"'), h.index('id="o2-section-state"'))
        self.assertLess(h.index('id="o2-section-state"'), h.index('id="o2-section-tech"'))

    def _assert_block(self, res, cls, tech_fragment):
        """Some element of class `cls` opens with a plain sentence and keeps `tech_fragment` in its toggle."""
        found = []
        for n in _blocks_with_class(res["fullHtml"], cls):
            pi, ti, ptxt, ttxt = _plain_then_tech(n)
            if ti is not None and tech_fragment in ttxt:
                found.append((pi, ti, ptxt, ttxt))
        self.assertTrue(found, f"no .{cls} block keeps {tech_fragment!r} behind the toggle")
        pi, ti, ptxt, ttxt = found[0]
        self.assertIsNotNone(pi, "plain sentence missing")
        self.assertLess(pi, ti, "plain sentence must come before the technical toggle")
        self.assertTrue(ptxt.strip())
        self.assertNotIn(tech_fragment, ptxt, "technical text leaked into the plain sentence")
        self.assertTrue(ttxt.startswith("technical details"), ttxt[:40])
        return ptxt

    def _assert_no_trust_words(self, res):
        """No plain text on the page says or implies trusted/passed (state is not green verified)."""
        texts = [res["secPlainText"]] + [n.all_text() for n in _blocks_with_class(res["fullHtml"], "o2-plain")]
        for t in texts:
            self.assertIsNone(_TRUST_WORDS_RE.search(t), f"plain text implies trust: {t!r}")

    def test_plain_state_table_only_verified_may_claim_trust(self):
        self.assertIn("verified", self.plain)
        self.assertRegex(self.plain["verified"], _TRUST_WORDS_RE)
        for key, text in self.plain.items():
            if key == "verified":
                continue
            with self.subTest(key=key):
                self.assertIsNone(_TRUST_WORDS_RE.search(text), text)
        with open(os.path.join(STATIC, "app.js"), encoding="utf-8") as fh:
            js = fh.read()
        m = re.search(r"const O2_PLAIN_FAILED_CHECK = \{(.*?)\n\};", js, re.S)
        texts = re.findall(r':\s*"([^"]*)"', m.group(1))
        # Beta R2 Q2 fixes these two sentences word for word; both deny.
        for fixed in ("Older record, not verified", "Record version could not be verified"):
            texts.remove(fixed)
        for text in texts:
            self.assertIsNone(_TRUST_WORDS_RE.search(text), text)

    def test_verified_state_plain_first_and_technical_reachable(self):
        d = self._hist("PLAIN_OK")
        res = self._run(d, self._wrap(d))
        self.assertEqual(res["secStateText"], "verified")
        self.assertIn("state-ok", _o2_state_class(res["fullHtml"]))
        self._assert_host(res, "verified", "O2 section state: verified")
        # the section headings open with a plain line; the old technical heading is behind the toggle
        for tech in ("Identity and timing", "Provenance line (two separate trust checks)",
                     "Measurements with scope and series identity",
                     "Missing, inapplicable, and invalid items (in words)", "Effective Neural Architecture"):
            with self.subTest(tech=tech):
                self._assert_block(res, "o2-plain-block", tech)
        # provenance pills: plain yes first, technical VERIFIED (true) in the toggle
        pills = _blocks_with_class(res["fullHtml"], "o2-trust-pill")
        self.assertEqual(len(pills), 2)
        for p in pills:
            txt = p.all_text()
            self.assertLess(txt.index("yes"), txt.index("technical details"))
            self.assertIn("VERIFIED (true)", txt)

    def test_historical_banner_plain_first(self):
        d = self._hist("PLAIN_HIST")
        res = self._run(d, self._wrap(d))
        ptxt = self._assert_block(res, "o2-banner-historical", "HISTORICAL RECORD (classification: historical)")
        self.assertIn("finished training run", ptxt)
        self.assertNotIn("stale", ptxt.lower())
        # index page banner too
        res_i = self._run(d, self._wrap(d), page="index.html")
        self.assertTrue(res_i["pageBannerText"].startswith("The cards marked SYNTHETIC use made-up test data."))
        self.assertIn("HISTORICAL observation records", res_i["pageBannerText"])

    def test_excluded_state_plain_first_no_trust_words(self):
        d = self._hist("PLAIN_EXCL")
        d["provenance"]["original_artifacts"][0]["trust_anchor"]["match"] = False
        res = self._run(d, self._wrap(d))
        self.assertEqual(res["secStateText"], "excluded")
        self.assertIn("state-warn", _o2_state_class(res["fullHtml"]))
        self._assert_host(res, "excluded", "O2 section state: excluded")
        ptxt = self._assert_block(res, "o2-banner-excluded", "EXCLUDED RECORD")
        self.assertIn("left out", ptxt)
        self.assertIn("original training files could not be matched", ptxt)
        self._assert_block(res, "o2-plain-block", "Excluded records (unverified provenance or cache copy")
        ex = _o2_excluded_html(res["fullHtml"])
        self.assertIn("original files match?", ex)
        self.assertIn("original_verified", ex)  # technical column name still reachable
        self.assertNotIn("None: the index names no excluded record", ex)
        self._assert_no_trust_words(res)
        # the server-excluded (record: null) path
        res2 = self._run(d, {"states": ["excluded"], "record": None,
                             "excluded": {"trusted": False, "original_verified": False,
                                          "failed_checks": ["original_verified"], "reason": "sha differs"}})
        self._assert_host(res2, "excluded", "O2 section state: excluded")
        ptxt2 = self._assert_block(res2, "o2-banner-excluded", "EXCLUDED RECORD — refused, so it is not shown")
        self.assertIn("the server itself set this record aside", ptxt2)
        self._assert_no_trust_words(res2)

    def test_excluded_403_and_refused_classification(self):
        d = self._hist("PLAIN_403")
        res = self._run(d, {"error": "refused", "failed_checks": ["original_verified"]}, status=403)
        self.assertEqual(res["secStateText"], "excluded (HTTP 403)")
        self._assert_host(res, "excluded_403", "excluded (HTTP 403)")
        self._assert_block(res, "state-warn", "O2 record unavailable (HTTP 403)")
        self._assert_no_trust_words(res)
        d2 = self._hist("PLAIN_LIVE")
        d2["classification"] = "live"
        res2 = self._run(d2, self._wrap(d2))
        self.assertEqual(res2["secStateText"], "refused")
        self._assert_host(res2, "refused", "O2 section state: refused")
        self._assert_block(res2, "o2-banner-excluded", "UNSUPPORTED CLASSIFICATION IN O2")
        self._assert_no_trust_words(res2)

    def test_unavailable_states_plain_first_no_trust_words(self):
        d = self._hist("PLAIN_UNAV")
        res = self._run(d, {"error": "boom"}, status=500)
        self.assertEqual(res["secStateText"], "unavailable (HTTP 500)")
        self._assert_host(res, "unavailable", "unavailable (HTTP 500)")
        self._assert_block(res, "state-warn", "O2 record unavailable (HTTP 500)")
        self._assert_no_trust_words(res)
        # record null with a state that reads "verified": the plain text must not echo it
        # s170c (s168c finding 2): a state word that reads as good is never echoed without a record
        res2 = self._run(d, {"states": ["verified"], "record": None, "error": "gone"})
        self.assertEqual(res2["secStateText"], "not available")
        self.assertIn("state-warn", _o2_state_class(res2["fullHtml"]))
        self._assert_host(res2, "unavailable", "O2 section state: not available")
        self._assert_block(res2, "o2-callout", "O2 record not available: gone")
        self._assert_no_trust_words(res2)
        # unreadable reply body
        res3 = self._run(d, "not json")
        self._assert_host(res3, "unreadable", "O2 section state: unreadable")
        self._assert_block(res3, "state-warn", "O2 record: unreadable")
        self._assert_no_trust_words(res3)
        # index endpoint not active
        res4 = _run_node_app("training.html", {})
        self._assert_host(res4, "not_active", "not active (HTTP 404)")
        self._assert_block(res4, "note", "endpoint /api/o2/index not active")
        self._assert_no_trust_words(res4)

    def test_schema_warnings_plain_first_no_trust_words(self):
        full = self._hist("PLAIN_SKEL")
        d = {k: full[k] for k in ("experiment_id", "family", "classification", "provenance")}
        res = self._run(d, self._wrap(d))
        self.assertEqual(res["secStateText"], "not trusted (schema warnings)")
        self.assertIn("state-warn", _o2_state_class(res["fullHtml"]))
        self._assert_host(res, "shown_with_warnings", "not trusted (schema warnings)")
        ptxt = self._assert_block(res, "o2-callout", "RECORD SCHEMA WARNINGS")
        self.assertIn("missing or badly formed", ptxt)
        self.assertIn("missing top-level key: topology", res["schemaWarningsText"])
        self._assert_no_trust_words(res)

    def test_status_badges_plain_label_with_technical_name_and_glossary(self):
        d = self._hist("PLAIN_BADGE")
        res = self._run(d, self._wrap(d))
        badges = _blocks_with_class(res["fullHtml"], "o2-status")
        self.assertTrue(badges)
        seen = set()
        for b in badges:
            tech = b.attrs.get("data-o2-tech")
            self.assertTrue(tech, b.attrs)
            self.assertEqual(b.attrs.get("title"), "technical status: " + tech)
            seen.add((b.all_text(), tech))
        self.assertIn(("saved", "recorded"), seen)
        self.assertTrue(any(t == "never saved" and k == "not_recorded" for t, k in seen) or
                        any(k != "recorded" for _, k in seen), seen)
        gl = _blocks_with_class(res["fullHtml"], "o2-glossary")
        self.assertEqual(len(gl), 1)
        gtxt = gl[0].all_text()
        for plain, tech in (("never saved", "not_recorded"), ("does not apply", "not_applicable"),
                            ("bad value", "invalid"), ("not checked", "unverified")):
            self.assertIn(plain, gtxt)
            self.assertIn(tech, gtxt)


# ---- s170c: fix round 2, answering the s168c re-attack findings 1-6 (owner rules: an untrusted
# record must never look trusted; plain language first). Scenarios mirror s168c
# attack_evidence/attack_s168c.py and attack_extra_checks.py (S1-S7, R1-R7, L3-L5, E1-E4).
def _o2_option_tags(full_html):
    m = re.search(r'<select[^>]*id="o2-record-select".*?</select>', full_html, re.S)
    return re.findall(r"<option[^>]*>.*?</option>", m.group(0), re.S) if m else []


def _o2_select_label(full_html):
    m = re.search(r'<label[^>]*for="o2-record-select"[^>]*>(.*?)</label>', full_html, re.S)
    return re.sub(r"<[^>]+>", "", m.group(1)) if m else None


@unittest.skipUnless(NODE, "node not available in this environment")
class NodeO2AttackS168cFixes(unittest.TestCase):
    REASON = "s170c server reason"

    @classmethod
    def setUpClass(cls):
        cls.samples = _load_samples()
        cls.plain = _plain_state_table()

    def _hist(self, exp_id):
        return _make_historical_nn(self.samples["SYNTHETIC_nn_89_191_147_89_1.json"], exp_id)

    @staticmethod
    def _wrap(doc, **extra):
        return _lane_t_reply(doc, **extra)

    def _run(self, docs_and_routes, index_extra=None, items=None, excluded=None, page="training.html", actions=None):
        """docs_and_routes: list of (doc, route entry). Index lists each doc as trusted unless `items` given."""
        idx = _lane_t_index(items if items is not None else [_lane_t_item(d) for d, _ in docs_and_routes],
                            excluded, **(index_extra or {}))
        routes = {"/api/o2/index": {"status": 200, "body": idx}}
        for d, entry in docs_and_routes:
            routes[f"/api/o2/record/{d['experiment_id']}/{d['family']}"] = entry
        return _run_node_app(page, routes, actions=actions)

    def _assert_never_green(self, res):
        html_ = res["fullHtml"]
        self.assertNotIn("state-ok", _o2_state_class(html_) or "")
        self.assertFalse(res["secStateText"].startswith("verified") and "(" not in res["secStateText"],
                         res["secStateText"])
        self.assertNotIn('id="o2-provenance"', html_)

    def _assert_label_no_trust_claim(self, res):
        self.assertNotEqual(_o2_select_label(res["fullHtml"]), "Trusted record:")

    def _assert_left_out(self, res, exp_id, reason=None):
        ex = _o2_excluded_html(res["fullHtml"])
        self.assertNotIn("No records were left out", ex)
        self.assertNotIn("None: the index names no excluded record", ex)
        self.assertIn(exp_id, ex)
        if reason:
            self.assertIn(reason, ex)
        self._assert_label_no_trust_claim(res)

    def _assert_option_marked(self, res, exp_id, prefix):
        tags = [t for t in _o2_option_tags(res["fullHtml"]) if exp_id in t]
        self.assertTrue(tags, _o2_option_tags(res["fullHtml"]))
        for t in tags:
            self.assertIn(prefix, t)
            self.assertIn('disabled="disabled"', t)

    # Finding 1: every untrusted shape on the record reply, the index item and the index itself.
    def test_s168c_f1_record_reply_untrusted_shapes_excluded(self):
        R = self.REASON
        shapes = {
            "S1_failed_checks_only": {"failed_checks": ["original_verified"], "reason": R},
            "S2_excluded_true": {"excluded": True, "reason": R},
            "S2b_excluded_array": {"excluded": ["original_verified"], "reason": R},
            "S3_states_uppercase": {"states": ["EXCLUDED"], "reason": R},
            "S3c_states_unverified": {"states": ["unverified"], "reason": R},
            "S3b_status_ok_verified_verdict": {"status": "excluded", "ok": False, "verified": False,
                                               "verdict": "excluded", "reason": R},
            "S4_null_and_string_flags": {"original_verified": None, "trusted": "false", "reason": R},
            "cache_verified_zero": {"cache_verified": 0, "reason": R},
            "states_unreadable_with_record": {"states": ["unreadable"], "reason": R},
            "failed_checks_non_string": {"failed_checks": [{"x": 1}], "reason": R},
        }
        for name, extra in shapes.items():
            with self.subTest(shape=name):
                d = self._hist("F1_" + name.split("_")[0].upper())
                res = self._run([(d, {"status": 200, "body": self._wrap(d, **extra)})])
                self._assert_never_green(res)
                self.assertEqual(res["secStateText"], "excluded")
                self.assertEqual(res["secPlainKey"], "excluded")
                self._assert_option_marked(res, d["experiment_id"], "EXCLUDED")
                self._assert_left_out(res, d["experiment_id"], R)

    def test_s168c_f1_index_item_and_index_manifest_signals_exclude(self):
        d = self._hist("F1_IDX")
        good = (d, {"status": 200, "body": self._wrap(d)})
        base = _lane_t_item(d)
        item_shapes = {
            "S4b_str_and_zero": dict(base, original_verified="false", cache_verified=0),
            "E2_excluded_true": dict(base, excluded=True, states=["excluded"], original_verified=None),
            "failed_checks_only": dict(base, failed_checks=["cache_verified"]),
            "status_word": dict(base, status="rejected"),
        }
        index_shapes = {
            "S6_manifest_unverified": {"states": ["unreadable"], "cache_manifest_verified": False,
                                       "cache_manifest": {"verified": False, "source_manifest_verified": False}},
            "laneT_manifest_verified_false": {"cache_manifest": {"verified": False, "source_manifest_verified": True,
                                                                 "problem": "sha differs"}},
            "laneT_source_manifest_false": {"cache_manifest": {"verified": True, "source_manifest_verified": False}},
            "index_state_word": {"states": ["stale"]},
        }
        cases = [(n, {"items": [it]}, "excluded only") for n, it in item_shapes.items()] + \
                [(n, {"index_extra": ix}, "index not in order") for n, ix in index_shapes.items()]
        for name, kw, state in cases:
            with self.subTest(shape=name):
                res = self._run([good], **kw)
                self._assert_never_green(res)
                # s173c: an index that is itself not in order is named as the problem
                self.assertTrue(res["secStateText"].startswith(state), res["secStateText"])
                self.assertFalse([o for o in _o2_select_options(res["fullHtml"]) if "F1_IDX" in o])
                self._assert_left_out(res, "F1_IDX")
                self.assertNotIn(f"/api/o2/record/F1_IDX/neural_net", res["fetchCounts"])
        # E1: on index.html the page banner never claims the console shows historical records
        res_i = self._run([(d, {"status": 200, "body": self._wrap(d, failed_checks=["original_verified"])})],
                          page="index.html")
        self.assertNotIn("HISTORICAL observation records", res_i["pageBannerText"])
        self.assertEqual(res_i["secStateText"], "excluded")

    def test_s168c_f1_control_lane_t_shaped_good_reply_stays_green(self):
        d = self._hist("F1_LANE_T_OK")
        item = {"path": "records/x.json", "experiment_id": d["experiment_id"], "family": d["family"],
                "classification": "historical", "trusted": True, "cache_verified": True,
                "original_verified": True, "verdict": _verdict(d), "code_label": "c", "run": "r"}
        body = self._wrap(d, classification="historical", freshness=O2_FRESHNESS, trusted=True,
                          original_verified=True,
                          copied_at={"value": "2026-12-08T20:00:00Z", "status": "recorded"}, read_at="t")
        res = self._run([(d, {"status": 200, "body": body})], items=[item], index_extra={
            "classification": "historical", "error": "",
            "cache_manifest": {"sha256": "b" * 64, "verified": True, "problem": "", "built_at": "t",
                               "builder": "b", "records_listed": 1, "cache_bytes": 1,
                               "source_manifest_sha256": CONTRACT_MANIFEST_SHA256, "source_manifest_verified": True}})
        self.assertEqual(res["secStateText"], "verified")
        self.assertIn("state-ok", _o2_state_class(res["fullHtml"]))
        self.assertIn('id="o2-provenance"', res["fullHtml"])
        self.assertIn("No records were left out", _o2_excluded_html(res["fullHtml"]))

    # Finding 2: a record that fails to load shows as not loaded, never as trusted.
    def test_s168c_f2_record_load_failures_show_not_loaded(self):
        shapes = {
            "R2_404": {"status": 404, "body": {"error": "unknown record", "states": ["not available"]}},
            "R500_html": {"status": 500, "body": "<html>boom</html>"},
            "E4_422": {"status": 422, "body": {"error": "bad checksum", "original_verified": False}},
            "L4_truncated_json": {"status": 200, "body": '{"states": ["ok"], "record": {"experiment_id": "x"'},
            "L5_network_drop": {"network_error": True},
            "L3_null_states_ok": {"status": 200, "body": {"states": ["ok"], "cache_verified": True, "record": None}},
            "L3b_null_bare": {"status": 200, "body": {"record": None}},
            "R1_laneT_unreadable": {"status": 200, "body": {"states": ["unreadable"],
                                                           "error": "cache_manifest.json absent", "record": None}},
        }
        for name, entry in shapes.items():
            with self.subTest(shape=name):
                d = self._hist("F2_" + name.split("_")[0].upper())
                res = self._run([(d, entry)])
                self._assert_never_green(res)
                self.assertNotIn(res["secStateText"].strip().lower(), ("ok", "verified", "trusted"))
                self.assertIn(res["secPlainKey"], ("unavailable", "unreadable"))
                self.assertEqual(res["secPlainText"], self.plain[res["secPlainKey"]])
                self._assert_option_marked(res, d["experiment_id"], "NOT LOADED")
                self._assert_left_out(res, d["experiment_id"], "the record could not be loaded")

    # Finding 3: exclusion dominates an index that lists a record both ways.
    def test_s168c_f3_record_in_excluded_and_records_shows_excluded(self):
        d = self._hist("R7_DUP")
        ok = (d, {"status": 200, "body": self._wrap(d)})
        res = self._run([ok], excluded=[{"experiment_id": "R7_DUP", "family": "neural_net", "trusted": False,
                                         "original_verified": False, "failed_checks": ["original_verified"],
                                         "reason": self.REASON}])
        self._assert_never_green(res)
        self.assertEqual(res["secStateText"], "excluded only")
        self.assertFalse([o for o in _o2_select_options(res["fullHtml"]) if "R7_DUP" in o])
        self.assertEqual(_o2_excluded_html(res["fullHtml"]).count("<td>R7_DUP</td>"), 1)
        self._assert_left_out(res, "R7_DUP", self.REASON)
        # the same key twice in records, one copy failing: excluded, never offered
        base = _lane_t_item(d)
        res2 = self._run([ok], items=[base, dict(base, trusted=False, reason=self.REASON)])
        self._assert_never_green(res2)
        self.assertFalse([o for o in _o2_select_options(res2["fullHtml"]) if "R7_DUP" in o])
        self._assert_left_out(res2, "R7_DUP", self.REASON)

    # Finding 4: label, disabled options, no verified view of an excluded option, duplicate options.
    def test_s168c_f4_dropdown_label_and_excluded_option_cannot_show_verified(self):
        a = self._hist("R6_FLIPFLOP")
        bad = json.loads(json.dumps(a))
        bad["provenance"]["original_artifacts"][0]["trust_anchor"]["match"] = False
        b = self._hist("R6_OK")
        res = self._run([(a, {"seq": [{"status": 200, "body": self._wrap(bad)},
                                      {"status": 200, "body": self._wrap(a)}]}),
                         (b, {"status": 200, "body": self._wrap(b)})],
                        actions=[{"type": "select_record", "index": 1, "name": "sel_b"},
                                 {"type": "select_record", "index": 0, "name": "reselect_a"}])
        html_ = res["fullHtml"]
        self.assertEqual(_o2_select_label(html_), "Choose a record:")
        self.assertNotIn("Trusted record", html_)
        self._assert_option_marked(res, "R6_FLIPFLOP", "EXCLUDED")
        self.assertEqual(res["secStateText"], "excluded")
        self.assertNotIn("state-ok", _o2_state_class(html_))
        self.assertNotIn('id="o2-provenance"', res["snapshots"]["reselect_a"])
        self.assertIn('id="o2-provenance"', res["snapshots"]["sel_b"])
        self.assertEqual(res["fetchCounts"]["/api/o2/record/R6_FLIPFLOP/neural_net"], 1)
        # E3: the same record listed twice is offered once, and marked once it fails
        res3 = self._run([(a, {"status": 200, "body": self._wrap(bad)})], items=[
            _lane_t_item(a), _lane_t_item(a)])
        opts = _o2_select_options(res3["fullHtml"])
        self.assertEqual(len(opts), 1, opts)
        self._assert_option_marked(res3, "R6_FLIPFLOP", "EXCLUDED")

    # Finding 5: the 403 handler goes through the verdict function and keeps the exclusion details.
    def test_s168c_f5_http_403_keeps_nested_exclusion_details(self):
        d = self._hist("S5_403_NESTED")
        body = {"states": ["excluded"], "excluded": {"original_verified": False, "cache_verified": True,
                                                     "failed_checks": ["original_verified"],
                                                     "reason": "nested 403 reason"}}
        res = self._run([(d, {"status": 403, "body": body})])
        self._assert_never_green(res)
        self.assertEqual(res["secStateText"], "excluded (HTTP 403)")
        self.assertEqual(res["secPlainKey"], "excluded_403")
        self._assert_option_marked(res, "S5_403_NESTED", "EXCLUDED")
        ex = _o2_excluded_html(res["fullHtml"])
        self._assert_left_out(res, "S5_403_NESTED", "nested 403 reason")
        self.assertIn("FAILED (false)", ex)
        self.assertIn("original_verified", ex)
        self.assertIn("server_refused_403", ex)
        # plain-text 403: still an exclusion, never an unmarked option
        d2 = self._hist("S5B_403_TXT")
        res2 = self._run([(d2, {"status": 403, "body": "Forbidden"})])
        self._assert_never_green(res2)
        self.assertEqual(res2["secStateText"], "excluded (HTTP 403)")
        self._assert_option_marked(res2, "S5B_403_TXT", "EXCLUDED")
        self._assert_left_out(res2, "S5B_403_TXT")

    # Finding 6, now s174a: the backfill fields are gone; a reply that still carries them is refused.
    def test_backfill_fields_are_refused(self):
        for extra in ({"contract_gaps": ["measurements"]}, {"contract_complete": False},
                      {"contract_complete": True, "contract_gaps": []}):
            with self.subTest(extra=extra):
                d = self._hist("S7_GAPS")
                res = self._run([(d, {"status": 200, "body": self._wrap(d, **extra)})])
                self._assert_never_green(res)
                self.assertEqual(res["secStateText"], "excluded")


# ---- s173c: fix round 3, deny by default. One function (o2Trust) decides trust from an allow list of
# the exact lane T reply form; answers the s172c re-attack. Scenarios mirror evidence_s172c/repro_s172c.py.
def _paths(node, at=()):
    """Every (path, value) below node, parents first."""
    items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
    for k, v in items:
        yield at + (k,), v
        yield from _paths(v, at + (k,))


def _at(node, path):
    for k in path:
        node = node[k]
    return node


def _changed(doc, path, value=None, delete=False):
    d = copy.deepcopy(doc)
    parent = _at(d, path[:-1])
    if delete:
        del parent[path[-1]]
    else:
        parent[path[-1]] = value
    return d


def _visible_text(node):
    """Text a reader sees without opening any "technical details" toggle."""
    if "o2-tech" in (node.attrs.get("class") or "").split() or node.tag in ("title", "select"):
        return ""
    return " ".join([node.text] + [_visible_text(c) for c in node.children])


def _by_id(full_html, id_):
    return next((n for n in _HTMLTree(full_html).root.walk() if n.attrs.get("id") == id_), None)


@unittest.skipUnless(NODE, "node not available in this environment")
class NodeO2DenyByDefaultS173c(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = _load_samples()
        cls.plain = _plain_state_table()

    def _hist(self, exp_id, sample="SYNTHETIC_nn_89_191_147_89_1.json"):
        return _make_historical_nn(self.samples[sample], exp_id)

    def _page(self, doc, reply=None, entry=None, items=None, excluded=None, page="training.html", index=None, **kw):
        ix = index if index is not None else _lane_t_index(items if items is not None else [_lane_t_item(doc)], excluded)
        return _run_node_app(page, {
            "/api/o2/index": {"status": 200, "body": ix},
            f"/api/o2/record/{doc['experiment_id']}/{doc['family']}":
                entry or {"status": 200, "body": reply if reply is not None else _lane_t_reply(doc)}}, **kw)

    def _ask(self, cases):
        """o2Trust asked directly; each case (kind, doc, index, item)."""
        out = _run_node_app("training.html", {}, trust_cases=[
            {"kind": k, "doc": d, "index": ix, "item": it} for k, d, ix, it in cases])["trust"]
        self.assertEqual(len(out), len(cases))
        return out

    def _assert_not_green(self, res):
        html_ = res["fullHtml"]
        self.assertNotIn("state-ok", _o2_state_class(html_))
        self.assertNotIn("state-ok", res["o2ObservationHtml"])
        self.assertNotIn("o2-detail-trusted", html_)
        self.assertNotEqual(res["secPlainKey"], "verified")
        self.assertNotIn(self.plain["verified"], html_)

    # ---- the trust function itself
    def test_s173c_good_lane_t_reply_is_trusted_and_green(self):
        """Control: without this every deny test below would pass on a page that trusts nothing."""
        for name in ("SYNTHETIC_nn_89_191_147_89_1.json", "SYNTHETIC_pre_catboost_mismatch.json"):
            d = self._hist("S173_OK", name)
            got = self._ask([(k, _lane_t_reply(d), _lane_t_index([_lane_t_item(d)]), _lane_t_item(d))
                             for k in ("index", "item", "record")])
            for g in got:
                self.assertTrue(g["trusted"], g)
            res = self._page(d)
            self.assertEqual(res["secStateText"], "verified")
            self.assertEqual(res["secPlainKey"], "verified")
            self.assertIn("state-ok", _o2_state_class(res["fullHtml"]))
            self.assertEqual(res["schemaWarningsText"], "")

    def test_s173c_reply_index_item_every_field_deviation_is_not_trusted(self):
        """Every field of the lane T form, missing or with any other value, and any field lane T does not
        send, is refused. The values are generic: nothing here is a listed bad shape."""
        d = self._hist("S173_FORM")
        good = {"index": _lane_t_index([_lane_t_item(d)]), "item": _lane_t_item(d), "record": _lane_t_reply(d)}
        # informational fields lane T sends that carry no trust; leaving one out is accepted
        optional = {"index": {"freshness", "copied_at", "read_at", "trust_rule"},
                    "item": {"path", "code_label", "run"}, "record": {"freshness", "copied_at", "read_at"}}
        text_ok = {"item": {"path", "code_label", "run"}, "record": {"read_at"}, "index": {"read_at", "trust_rule"}}
        bad_values = [None, False, 0, 1, "true", "ok", "", "some_new_word", [], ["ok", "new"], {}, {"status": "new"}]
        cases, names = [], []

        def add(kind, doc, name):
            use = dict(good)
            use[kind] = doc
            # a deviating index or item must also stop the record behind it
            for ask in ("record", kind) if kind != "record" else ("record",):
                if ask == "item" and name.startswith("experiment_id='") and len(name) > 16:
                    continue   # another well-formed name: wrong only against the record (asked above)
                cases.append((ask, use["record"], use["index"], use["item"]))
                names.append((kind, ask, name))

        for kind, base in good.items():
            for key in base:
                if key not in optional[kind]:
                    add(kind, _changed(base, (key,), delete=True), "missing " + key)
                for v in bad_values:
                    if v == base[key] and type(v) is type(base[key]):
                        continue
                    if isinstance(v, str) and key in text_ok[kind] and (v or key in ("code_label", "run")):
                        continue
                    if kind == "index" and key in ("records", "excluded") and isinstance(v, list):
                        continue
                    add(kind, _changed(base, (key,), v), "%s=%r" % (key, v))
            for key, v in (("error", "cache sha mismatch"), ("untrusted", True), ("valid", False), ("rejected", True),
                           ("failed_checks", []), ("a_field_nobody_has_thought_of", "x")):
                if key not in base:
                    add(kind, dict(base, **{key: v}), "unknown %s=%r" % (key, v))
        for key in list(good["index"]["cache_manifest"]):
            vals = [None, False, "true", {}] if key not in ("built_at", "builder", "records_listed", "cache_bytes") else [None, {}]
            for v in vals:
                add("index", _changed(good["index"], ("cache_manifest", key), v), "cache_manifest.%s=%r" % (key, v))
        add("index", _changed(good["index"], ("cache_manifest", "problem"), "sha differs"), "manifest problem only")
        add("index", _changed(good["index"], ("cache_manifest", "other"), 1), "manifest unknown field")
        self.assertGreater(len(cases), 300)
        self.maxDiff = None
        wrong = [n for n, g in zip(names, self._ask(cases)) if g["trusted"] is not False]
        self.assertEqual(wrong, [])

    def test_s173c_non_object_replies_are_not_trusted(self):
        d = self._hist("S173_NONOBJ")
        ix, it = _lane_t_index([_lane_t_item(d)]), _lane_t_item(d)
        cases = [("record", v, ix, it) for v in (None, True, 1, "ok", [], [_lane_t_reply(d)], {})]
        cases += [("item", None, ix, v) for v in (None, True, 1, "ok", [], {})]
        cases += [("index", None, v, it) for v in (None, True, 1, "ok", [], {})]
        self.assertEqual([c[0] for c, g in zip(cases, self._ask(cases)) if g["trusted"] is not False], [])

    def test_s173c_any_null_unknown_status_or_unknown_field_in_the_record_is_not_trusted(self):
        """Walks the whole record: a null anywhere, an unknown status word at any status, and an unknown
        field in any contract object are each enough. Covers s172c findings 1 and 2 without listing them."""
        for name in ("SYNTHETIC_nn_89_191_147_89_1.json", "SYNTHETIC_mixed_missing_invalid.json"):
            d = self._hist("S173_WALK", name)
            ix, it = _lane_t_index([_lane_t_item(d)]), _lane_t_item(d)
            cases, names = [("record", _lane_t_reply(d), ix, it)], ["control"]

            def add(doc, what):
                cases.append(("record", _lane_t_reply(doc), ix, it))
                names.append(what)

            seen = set()
            for path, v in _paths(d):
                # one representative per list position is enough; bins and counts have 32 equal ones
                shape = tuple("[]" if isinstance(k, int) and k > 1 else k for k in path)
                if shape in seen:
                    continue
                seen.add(shape)
                free = "value" in path[:-1]   # free-form settings inside a status block
                if v is not None:
                    add(_changed(d, path, None), "null at %s" % (path,))
                if path[-1] == "status":
                    for w in ("bogus_status", "", "RECORDED", "ok", 1, True, "unverified"):
                        add(_changed(d, path, w), "status %r at %s" % (w, path))
                if isinstance(v, dict) and not free and path[-1] != "value":
                    add(_changed(d, path + ("trusted",), False), "unknown field in %s" % (path,))
            add(dict(d, trusted=True), "unknown top-level field")
            got = self._ask(cases)
            self.assertTrue(got[0]["trusted"], got[0])
            self.assertGreater(len(cases), 150)
            wrong = [n for n, g in list(zip(names, got))[1:] if g["trusted"] is not False]
            self.assertEqual(wrong, [], name)

    def test_s173c_removing_any_contract_field_is_not_trusted(self):
        d = self._hist("S173_DEL")
        ix, it = _lane_t_index([_lane_t_item(d)]), _lane_t_item(d)
        # Fields a record may leave out: the source/value of a status block, and fields lane T calls optional.
        may = {"source", "value", "reference", "bins_note", "activation", "normalization", "linear_params_incl_bias",
               "kind", "layer"}
        cases, names = [], []
        for path, v in _paths(d):
            if not isinstance(path[-1], str) or "value" in path[:-1]:
                continue
            needed = path[-1] not in may and path not in (("topology", "layers", 0, "weights"), ("topology", "layers", 0, "bias"))
            if path[-1] in ("source", "value") and isinstance(_at(d, path[:-1]), dict):
                holder = _at(d, path[:-1])
                needed = (path[0] == "measurements" and "points" in path) or \
                    (path[0] == "measurements" and path[-1] == "source") or \
                    (path[-1] == "value" and holder.get("status") == "recorded")
            if needed:
                cases.append(("record", _lane_t_reply(_changed(d, path, delete=True)), ix, it))
                names.append(path)
        self.assertGreater(len(cases), 150)
        self.assertEqual([n for n, g in zip(names, self._ask(cases)) if g["trusted"] is not False], [])

    def test_s173c_green_is_reachable_only_through_the_trust_function(self):
        with open(os.path.join(STATIC, "app.js"), encoding="utf-8") as fh:
            js = fh.read()
        o2 = re.sub(r"//.*", "", js[js.index("const O2_STATUSES"):])
        self.assertEqual(o2.count("state-ok"), 1, "only o2Tone may name the green class")
        tone = js[js.index("function o2Tone("):js.index("function o2ReadRecordReply")]
        self.assertIn("trust.trusted === true", tone)
        self.assertEqual(len(re.findall(r"\.trusted = (?!false)", o2)), 1, "trusted is computed in one place")
        self.assertEqual(re.findall(r"trusted: true", o2), [])
        with open(os.path.join(STATIC, "style.css"), encoding="utf-8") as fh:
            css = fh.read()
        green = [l for l in css.splitlines() if "var(--o2-status-recorded)" in l]
        self.assertEqual(len(green), 1)
        self.assertTrue(green[0].startswith(".o2-detail-trusted "), green)
        # the green layer highlight is switched off wherever the record is not trusted
        self.assertIn("#o2-record-detail:not(.o2-detail-trusted) { --o2-arch-selected: var(--fg); "
                      "--o2-arch-edge-active: var(--muted); }", css)

    def test_s173c_a_check_that_throws_is_not_trusted(self):
        """A record nested so deep that the check itself runs out of stack is left out, not waved through."""
        d = self._hist("S173_DEEP")
        d["measurements"][0]["value"] = "@@DEEP@@"
        body = json.dumps(_lane_t_reply(d)).replace('"@@DEEP@@"', "[" * 60000 + "1" + "]" * 60000)
        res = self._page(d, entry={"status": 200, "body": body})
        self._assert_not_green(res)
        self.assertEqual(res["secStateText"], "excluded")
        self.assertIn("the check itself failed", _o2_excluded_html(res["fullHtml"]))

    # ---- s172c finding 1
    def test_s172c_f1_refused_architecture_is_never_green(self):
        def eff(key, v):
            return lambda d: d["configuration"]["effective"]["value"].__setitem__(key, v)

        def big(d, bad):
            base = {"weights": {"status": "not_recorded", "reason": "r"}, "bias": {"status": "not_recorded", "reason": "r"}}
            d["topology"]["layers"] = [dict(copy.deepcopy(base), name="h_%d" % i, width=9, linear_params_incl_bias=90)
                                       for i in range(26)]
            d["configuration"]["effective"]["value"] = {"input_dim": 9, "hidden_layers": [9] * 24, "output_dim": 9}
            if bad == "hist":
                w = copy.deepcopy(self.samples["SYNTHETIC_nn_89_191_147_89_1.json"]["topology"]["layers"][1]["weights"])
                w["counts"] = [0] * 32
                d["topology"]["layers"][12]["weights"] = w
            elif bad == "null":
                d["topology"]["layers"][12]["linear_params_incl_bias"] = None

        cases = {
            "effective_hidden": (eff("hidden_layers", [64, 32]), "disagrees with checkpoint topology"),
            "effective_input": (eff("input_dim", 7), "disagrees with checkpoint topology input width"),
            "effective_output": (eff("output_dim", 3), "disagrees with checkpoint topology output width"),
            "effective_layers": (eff("layers", [1, 2]), "effective.layers disagrees"),
            "topology_bad_word": (lambda d: d["topology"].update(status="broken", reason="corrupt checkpoint"), "corrupt checkpoint"),
            "topology_no_reason": (lambda d: d["topology"].update(status="invalid"), "checkpoint topology not recorded"),
            "one_layer": (lambda d: d["topology"].update(layers=d["topology"]["layers"][:1]), "snapshot unavailable"),
            "effective_no_reason": (lambda d: d["configuration"].update(effective={"value": None, "status": "not_recorded"}),
                                       "configuration.effective is"),
            "over24_bad_histogram": (lambda d: big(d, "hist"), "histogram counts sum to 0"),
            "over24_null_params": (lambda d: big(d, "null"), "linear_params_incl_bias"),
        }
        for name, (mut, words) in cases.items():
            with self.subTest(case=name):
                d = self._hist("F1_ARCH")
                mut(d)
                res = self._page(d)
                self._assert_not_green(res)
                self.assertEqual(res["secStateText"], "not trusted (schema warnings)")
                self.assertIn(words, res["schemaWarningsText"])
        # s176a finding 5: a gap the record states itself, with its reason, is not a fault of the record (server: trusted)
        for part, block in (("topology", {"status": "invalid", "reason": "corrupt checkpoint"}),
                            ("effective", {"value": None, "status": "not_recorded", "reason": "r"})):
            with self.subTest(stated=part):
                d = self._hist("F1_ARCH")
                d["configuration"]["effective"] = {"value": None, "status": "not_recorded", "reason": "r"}
                if part == "topology":
                    d["topology"].update(block)
                res = self._page(d)
                self.assertEqual(res["secStateText"], "verified", res["schemaWarningsText"])
                self.assertIn("The network diagram cannot be drawn", res["fullHtml"])
        # control: a large but well-formed network is not refused
        d = self._hist("F1_ARCH")
        big(d, "")
        res = self._page(d)
        self.assertEqual(res["secStateText"], "verified", res["schemaWarningsText"])

    # ---- s172c finding 2
    def test_s172c_f2_malformed_measurements_and_missing_entries_are_never_green(self):
        def m0(**kw):
            return lambda d: d["measurements"][0].update(kw)

        def drop_reason(d):
            d["measurements"][0].update(status="not_recorded")
            d["measurements"][0].pop("reason", None)

        cases = {
            "bogus_status": (m0(status="bogus_status"), "malformed measurement status: bogus_status"),
            "no_reason": (drop_reason, "malformed: missing reason"),
            "null_point": (m0(points=[None]), "points[0]"),
            "null_phase": (lambda d: d["measurements"][0]["series_identity"].update(phase=None), "series_identity"),
            "unknown_phase": (lambda d: d["measurements"][0]["series_identity"].update(phase="warmup"), "warmup"),
            "point_says_two_things": (lambda d: d["measurements"][0]["points"][0].update(valid=False), "does not say one thing"),
            "recorded_but_empty": (m0(points=[]), "without points or a value"),
            "missing_bogus": (lambda d: d["missing"].append({"name": "x", "status": "bogus_miss", "reason": "r"}), "bogus_miss"),
            "missing_no_reason": (lambda d: d["missing"].append({"name": "x", "status": "not_recorded"}), "missing["),
            "missing_null_name": (lambda d: d["missing"].append({"name": None, "status": "not_recorded", "reason": "r"}), "missing["),
        }
        for name, (mut, words) in cases.items():
            with self.subTest(case=name):
                d = self._hist("F2_MEAS")
                mut(d)
                res = self._page(d)
                self._assert_not_green(res)
                self.assertEqual(res["secStateText"], "not trusted (schema warnings)")
                self.assertIn(words, res["schemaWarningsText"])

    def test_s173c_a_section_that_cannot_be_drawn_is_never_green(self):
        """A part the page itself fails to draw is a problem of the record (s172c finding 2, try/catch)."""
        with open(os.path.join(STATIC, "app.js"), encoding="utf-8") as fh:
            js = fh.read()
        part = js[js.index("function o2SectionPart("):js.index("function o2RenderSections(")]
        self.assertIn("if (problems) problems.push(", part)
        probs = js[js.index("function o2RecordProblems("):js.index("function o2CheckClassification")]
        self.assertIn("o2RenderSections(", probs)

    # ---- s172c finding 3 on the page
    def test_s172c_f3_error_flags_and_index_signals_leave_the_record_out(self):
        d = self._hist("F3_BYPASS")
        for name, extra in {
            "error": {"error": "cache sha mismatch"}, "untrusted": {"untrusted": True}, "valid_false": {"valid": False},
            "manifest_flag": {"cache_manifest_verified": False}, "manifest_block": {"cache_manifest": {"verified": False}},
        }.items():
            with self.subTest(reply=name):
                res = self._page(d, _lane_t_reply(d, **extra))
                self._assert_not_green(res)
                self.assertEqual(res["secStateText"], "excluded")
                self.assertNotIn('id="o2-provenance"', res["fullHtml"])
                self.assertIn("F3_BYPASS", _o2_excluded_html(res["fullHtml"]))
                self.assertIn(next(iter(extra)), _o2_excluded_html(res["fullHtml"]))
        for name, extra in {
            "manifest_null": {"cache_manifest": None}, "manifest_word": {"cache_manifest": "ok"}, "manifest_list": {"cache_manifest": []},
            "error": {"error": "manifest tampered"}, "failed_checks": {"failed_checks": ["cache_verified"]},
            "excluded_true": {"excluded": True}, "trusted_false": {"trusted": False}, "cache_manifest_verified_false": {"cache_manifest_verified": False},
            "manifest_problem_only": {"cache_manifest": dict(_lane_t_index([])["cache_manifest"], problem="sha differs")},
        }.items():
            with self.subTest(index=name):
                res = self._page(d, index=_lane_t_index([_lane_t_item(d)], **extra))
                self._assert_not_green(res)
                self.assertEqual(res["secStateText"], "index not in order")
                self.assertEqual(res["secPlainKey"], "index_problem")
                self.assertNotIn("/api/o2/record/F3_BYPASS/neural_net", res["fetchCounts"])
                self.assertEqual(_o2_select_options(res["fullHtml"]), ["no records to show"])

    # ---- s172c finding 4
    def test_s172c_f4_missing_or_corrupt_lane_t_index_is_shown_as_such(self):
        note = {"value": None, "status": "not_recorded", "reason": "cache not available"}
        for state, err in (("unreadable", "cache_manifest.json absent"), ("unreadable", "cache_manifest.json is not an o2.v1 manifest"),
                           ("not available", "no cache folder (--cache)")):
            for page in ("training.html", "index.html"):
                with self.subTest(state=state, err=err, page=page):
                    body = _lane_t_index([], states=[state], error=err, cache_manifest={}, copied_at=note)
                    res = _run_node_app(page, {"/api/o2/index": {"status": 200, "body": body}})
                    self._assert_not_green(res)
                    self.assertEqual(res["secStateText"], "index not in order (%s)" % state)
                    self.assertEqual(res["secPlainText"], self.plain["index_problem"])
                    html_ = res["fullHtml"]
                    self.assertNotIn(self.plain["no_records"], html_)
                    self.assertNotIn("No records were left out", html_)
                    self.assertIn("It is not known which records were left out", html_)
                    self.assertIn(err, html_)
                    callouts = [n for n in _blocks_with_class(html_, "o2-callout") if err in n.all_text()]
                    self.assertEqual(len(callouts), 1)
                    self.assertIn("missing, damaged or reported a problem", res["pageBannerText"])
        # control: a good index that is simply empty keeps the old sentence
        res = _run_node_app("training.html", {"/api/o2/index": {"status": 200, "body": _lane_t_index([])}})
        self.assertEqual((res["secStateText"], res["secPlainKey"]), ("no records", "no_records"))
        self.assertIn("No records were left out", res["fullHtml"])
        self.assertIn("no records to show yet", res["pageBannerText"])
        self._assert_not_green(res)

    # ---- s172c finding 5
    def test_s172c_f5_unreadable_record_uses_the_unreadable_sentence(self):
        d = self._hist("F5_R1")
        res = self._page(d, {"states": ["unreadable"], "error": "cache_manifest.json absent", "record": None})
        self.assertEqual(res["secStateText"], "unreadable")
        self.assertEqual(res["secPlainKey"], "unreadable")
        self.assertEqual(res["secPlainText"], self.plain["unreadable"])
        self.assertNotIn(self.plain["unavailable"], res["fullHtml"])
        self.assertIn("cache_manifest.json absent", res["fullHtml"])
        self._assert_not_green(res)

    # ---- s172c finding 6
    TECH_WORDS = re.compile(
        r"not_recorded|not_applicable|malformed|bare null|topology|fit_id|checkpoint_state|series identity|"
        r"state_dict|tensor|l2_norm|contract|schema|unverified|non-neural|histogram|interpolat|not checked: |"
        r"linear_params|reason: |source: |effective widths|phase=", re.I)

    def _scenarios(self):
        """(name, page result) over every kind of O2 view."""
        nn = self._hist("F6_VIEW")
        mixed = self._hist("F6_VIEW", "SYNTHETIC_mixed_missing_invalid.json")
        cb = self._hist("F6_VIEW", "SYNTHETIC_pre_catboost_mismatch.json")

        def mut(base, fn):
            d = copy.deepcopy(base)
            fn(d)
            return d
        docs = {
            "nn": nn, "mixed": mixed, "catboost": cb,
            "nn_bare": _make_extractor_shaped_nn(nn),
            "fit_id": mut(nn, lambda d: d["measurements"][0]["series_identity"].update(fit_id="OTHER/neural_net/final_fit")),
            "no_series_identity": mut(nn, lambda d: d["measurements"][0].pop("series_identity")),
            "meas_bogus": mut(nn, lambda d: d["measurements"][0].update(status="bogus")),
            "meas_no_reason": mut(nn, lambda d: d["measurements"][0].update(status="not_recorded")),
            "meas_null": mut(nn, lambda d: d["measurements"].append(None)),
            "meas_dup_points": mut(nn, lambda d: d["measurements"][0]["points"].append(dict(d["measurements"][0]["points"][0]))),
            "missing_null": mut(nn, lambda d: d["missing"].append(None)),
            "missing_bad": mut(nn, lambda d: d["missing"].append({"name": None, "status": "x", "reason": None})),
            "bad_hist": mut(nn, lambda d: d["topology"]["layers"][1]["weights"].update(counts=[0] * 32)),
            "arch_refused": mut(nn, lambda d: d["configuration"]["effective"]["value"].update(hidden_layers=[1])),
            "cb_recorded_weights": mut(cb, lambda d: d["topology"].update(weights={"status": "recorded", "source": "x"})),
            "cb_recorded_topology": mut(cb, lambda d: d["topology"].update(status="recorded")),
            "cb_no_weights": mut(cb, lambda d: d["topology"].pop("weights")),
            "cb_no_topology": mut(cb, lambda d: d.pop("topology")),
            "stage_bare_null": mut(nn, lambda d: d["configuration"].update(retained=None)),
            "identity_null": mut(nn, lambda d: d["source_identity"].update(run=None, split_seed=None)),
            "no_extractor": mut(nn, lambda d: d["provenance"].pop("extractor")),
        }
        for name, d in docs.items():
            yield name, self._page(d)
        yield "excluded", self._page(nn, _lane_t_reply(nn, trusted=False))
        yield "refused", self._page(dict(nn, classification="live"))
        yield "http_500", self._page(nn, entry={"status": 500, "body": "x"})
        yield "http_403", self._page(nn, entry={"status": 403, "body": "x"})
        yield "unreadable", self._page(nn, {"states": ["unreadable"], "error": "e", "record": None})
        yield "network", self._page(nn, entry={"network_error": True})
        yield "loading", self._page(nn, entry={"hang": True})
        yield "index_bad", self._page(nn, index=_lane_t_index([], states=["unreadable"], error="e", cache_manifest={}))
        yield "index_empty", self._page(nn, index=_lane_t_index([]))
        yield "not_active", _run_node_app("training.html", {})
        yield "sample", self._page(self.samples["SYNTHETIC_nn_89_191_147_89_1.json"])

    def test_s172c_f6_every_view_opens_with_plain_words(self):
        """In every view: each callout, banner and warning is a plain sentence followed by its toggle, and no
        technical word is visible outside a toggle (record data, options and table cells in [..] aside)."""
        green = []
        for name, res in self._scenarios():
            with self.subTest(view=name):
                tree = _HTMLTree(res["o2ObservationHtml"]).root
                for cls in ("o2-callout", "o2-banner", "state-warn"):
                    for n in tree.walk():
                        if cls not in (n.attrs.get("class") or "").split() or n.tag == "span":
                            continue
                        pi, ti, ptxt, _ = _plain_then_tech(n)
                        self.assertIsNotNone(pi, n.all_text()[:120])
                        self.assertIsNotNone(ti, n.all_text()[:120])
                        self.assertLess(pi, ti)
                        self.assertTrue(ptxt.strip())
                # text the page writes itself; names, units and reasons that come from the record are data
                for n in tree.walk():
                    c = (n.attrs.get("class") or "").split()
                    if {"note", "o2-plain", "o2-inspector-detail", "o2-inspector-val", "o2-series-meta", "o2-arch-sub",
                            "o2-inspector-label", "prov"} & set(c) and not self._inside_tech(n):
                        seen = _visible_text(n)
                        self.assertIsNone(self.TECH_WORDS.search(seen), seen[:200])
                if res["secStateText"] == "verified":
                    green.append(name)
                else:
                    self._assert_not_green(res)
        self.assertEqual(sorted(green), ["catboost", "mixed", "nn", "nn_bare"])

    @staticmethod
    def _inside_tech(n):
        while n is not None:
            if {"o2-tech", "o2-glossary"} & set((n.attrs.get("class") or "").split()):
                return True
            n = n.parent
        return False

    def test_s172c_f6_fit_id_callout_is_plain_first_and_not_green(self):
        d = self._hist("F6_FIT")
        d["measurements"][0]["series_identity"]["fit_id"] = "OTHER_EXP/neural_net/final_fit"
        res = self._page(d)
        self._assert_not_green(res)
        box = [n for n in _blocks_with_class(res["fullHtml"], "o2-callout") if "Series identity warning" in n.all_text()]
        self.assertEqual(len(box), 1)
        _, _, ptxt, ttxt = _plain_then_tech(box[0])
        self.assertIn("different run", ptxt)
        self.assertIn("fit_id 'OTHER_EXP/neural_net/final_fit'", ttxt)

    def test_s173c_recorded_single_value_is_shown(self):
        """Lane T sends most numbers as one value with no points (kind scalar, table, label)."""
        d = self._hist("S173_SCALAR")
        base = {k: v for k, v in d["measurements"][0].items() if k != "points"}
        d["measurements"] = [dict(base, name="best_val_round", kind="scalar", value=52, points=[]),
                             dict(base, name="feature_column_classes", kind="table", value=list(range(200)), points=[])]
        res = self._page(d)
        self.assertEqual(res["secStateText"], "verified", res["schemaWarningsText"])
        self.assertIn("Value: 52", res["fullHtml"])
        self.assertIn("This is a table of values", res["fullHtml"])
        self.assertNotIn("no usable saved points", res["fullHtml"])

    # ---- s172c finding 7
    def test_s172c_f7_page_banner_follows_every_state_on_both_pages(self):
        d = self._hist("F7_BANNER")
        syn = self.samples["SYNTHETIC_nn_89_191_147_89_1.json"]
        warn = _changed(d, ("measurements", 0, "points", 0, "valid"), "yes")
        idx = _lane_t_index([_lane_t_item(d)])
        rec = "/api/o2/record/F7_BANNER/neural_net"
        cases = {
            "historical": ({"/api/o2/index": {"body": idx}, rec: {"body": _lane_t_reply(d)}}, "saved record of a finished training run."),
            "historical_warn": ({"/api/o2/index": {"body": idx}, rec: {"body": _lane_t_reply(warn)}},
                                "do not rely on it"),
            "synthetic": ({"/api/o2/index": {"body": _lane_t_index([_lane_t_item(syn)])},
                           "/api/o2/record/%s/neural_net" % syn["experiment_id"]: {"body": _lane_t_reply(syn)}}, "made-up sample data"),
            "excluded": ({"/api/o2/index": {"body": idx}, rec: {"body": _lane_t_reply(d, trusted=False)}}, "none of their contents are shown"),
            "refused": ({"/api/o2/index": {"body": idx}, rec: {"body": _lane_t_reply(dict(d, classification="live"))}}, "none of their contents are shown"),
            "not_loaded": ({"/api/o2/index": {"body": idx}, rec: {"status": 500, "body": "x"}}, "none of their contents are shown"),
            "loading": ({"/api/o2/index": {"body": idx}, rec: {"hang": True}}, "still loading"),
            "index_loading": ({"/api/o2/index": {"hang": True}}, "still loading"),
            "not_active": ({}, "is not running on this server"),
            "index_bad": ({"/api/o2/index": {"body": "not json"}}, "missing, damaged or reported a problem"),
        }
        for page in ("training.html", "index.html"):
            for name, (routes, words) in cases.items():
                with self.subTest(page=page, state=name):
                    res = _run_node_app(page, routes)
                    banner = _by_id(res["finalHtml"], "page-banner")
                    pi, ti, ptxt, ttxt = _plain_then_tech(banner)
                    self.assertIsNotNone(pi)
                    self.assertIsNotNone(ti)
                    self.assertIn(words, ptxt)
                    if name not in ("historical", "historical_warn"):
                        self.assertNotIn("saved record", ptxt)
                        self.assertNotIn("HISTORICAL", ttxt)
                    if name not in ("synthetic",):
                        self.assertNotIn("SYNTHETIC SAMPLE", ttxt)
                    if page == "index.html":
                        self.assertTrue(ptxt.startswith("The cards marked SYNTHETIC use made-up test data."))
                    else:
                        self.assertNotIn("cards marked", ptxt)

    def test_s172c_f7_no_stale_claim_while_the_next_record_loads(self):
        a, b = self._hist("F7_A"), self._hist("F7_B")
        for page in ("training.html", "index.html"):
            res = _run_node_app(page, {
                "/api/o2/index": {"body": _lane_t_index([_lane_t_item(a), _lane_t_item(b)])},
                "/api/o2/record/F7_A/neural_net": {"body": _lane_t_reply(a)},
                "/api/o2/record/F7_B/neural_net": {"hang": True}},
                actions=[{"type": "select_record", "index": 1, "name": "b"}])
            self.assertIn("state-ok", _o2_state_class(res["fullHtml"]))
            self.assertEqual(res["secStateText"], "loading")
            self.assertNotIn("state-ok", _o2_state_class(res["finalHtml"]))
            self.assertNotIn("HISTORICAL", res["pageBannerText"])
            self.assertNotIn("saved record", res["pageBannerText"])
            self.assertNotIn("o2-detail-trusted", res["finalHtml"])

    def test_s173c_static_banners_claim_nothing_before_the_script_runs(self):
        for page in ("training.html", "index.html"):
            with open(os.path.join(STATIC, page), encoding="utf-8") as fh:
                html_ = fh.read()
            _, ti, ptxt, _ = _plain_then_tech(_by_id(html_, "page-banner"))
            self.assertIsNotNone(ti, page)
            self.assertIn("still loading", ptxt)
            self.assertNotIn("state-ok", _o2_state_class(html_))

    # ---- s172c finding 8
    def test_s172c_f8_incomplete_extractor_is_named_and_not_green(self):
        for ext in ({}, {"script": "x.py"}, {"script": "x.py", "git_commit": "", "script_sha256": "a" * 64},
                    {"script": "x.py", "git_commit": "g", "script_sha256": "short"}):
            with self.subTest(ext=ext):
                d = self._hist("F8_EXT")
                d["provenance"]["extractor"] = dict(ext, contract_version="o2.v1.3")
                res = self._page(d)
                self._assert_not_green(res)
                self.assertIn("provenance.extractor", res["schemaWarningsText"])
                if not ext.get("git_commit"):
                    self.assertIn("does not fully say which program", res["fullHtml"])
                    self.assertNotIn("by the program named under technical details", res["fullHtml"])

    def test_s172c_f8_left_out_table_does_not_contradict_itself(self):
        d = self._hist("F8_TAB")
        bad_manifest = dict(_lane_t_index([])["cache_manifest"], verified=False, problem="sha mismatch")
        cases = {
            "index_untrusted": ({"index": _lane_t_index([_lane_t_item(d)], cache_manifest=bad_manifest)}, "not checked: the list itself is not in order"),
            "http_500": ({"entry": {"status": 500, "body": "x"}}, "not checked: could not be loaded"),
            "http_404": ({"entry": {"status": 404, "body": {"error": "unknown record"}}}, "not checked: could not be loaded"),
        }
        for name, (kw, words) in cases.items():
            with self.subTest(case=name):
                ex = _o2_excluded_html(self._page(d, **kw)["fullHtml"])
                self.assertEqual(ex.count(words), 2)
                for wrong in ("VERIFIED (true)", "not listed in failed_checks", ">yes ["):
                    self.assertNotIn(wrong, ex)
        # lane T says a file check was not evaluated: that is "not checked", not "no"
        row = {"path": "records/F8_TAB/neural_net.json", "experiment_id": "F8_GONE", "family": "neural_net", "classification": "",
               "trusted": False, "cache_verified": False, "original_verified": False,
               "original_check": "not evaluated: the record could not be read", "failed_checks": ["cache_verified"],
               "reasons": ["listed but absent"], "reason": "listed but absent"}
        ex = _o2_excluded_html(self._page(d, excluded=[row])["fullHtml"])
        self.assertIn("<td>not checked</td>", ex)
        self.assertIn("<td>no</td>", ex)
        self.assertIn("original_verified: not checked: not evaluated: the record could not be read; cache_verified: FAILED (false)", ex)
        self.assertEqual(ex.count("listed but absent"), 1)
        # the heading covers every kind of row, not only a failed file check
        self.assertIn("it could not be loaded, or the list of records has a problem", ex)
        # a file the manifest does not list has no experiment or family: its path is shown
        row2 = dict(row, path="records/unlisted.json", experiment_id="", family="", reason="present but not listed", reasons=[])
        ex2 = _o2_excluded_html(self._page(d, excluded=[row2])["fullHtml"])
        self.assertIn("records/unlisted.json", ex2)
        self.assertNotIn("malformed_catalog_entry", ex2)

    # ---- s173c: things found while building
    def test_s173c_provenance_identity_flags_are_read_where_lane_t_writes_them(self):
        for key, v in (("identity_consistent", False), ("identity_checks", [{"check": "x", "ok": False}]), ("identity_checks", [])):
            with self.subTest(key=key, v=v):
                d = self._hist("S173_IDENT")
                d["provenance"][key] = v
                res = self._page(d)
                self._assert_not_green(res)
                self.assertEqual(res["secStateText"], "excluded")
                self.assertIn(key, _o2_excluded_html(res["fullHtml"]))

    def test_s173c_sample_is_shown_but_never_green(self):
        syn = self.samples["SYNTHETIC_nn_89_191_147_89_1.json"]
        res = self._page(syn)
        self._assert_not_green(res)
        self.assertEqual(res["secStateText"], "sample data, not trusted")
        self.assertEqual(res["secPlainKey"], "sample")
        self.assertIn('id="o2-provenance"', res["fullHtml"])

    def test_s172c_unprotected_s170c_fixes(self):
        d = self._hist("UNPROT")
        # M02: one reason is written once
        res = self._page(d, items=[_lane_t_item(d, excluded=True, reason="ONE_REASON")])
        self.assertEqual(_o2_excluded_html(res["fullHtml"]).count("ONE_REASON"), 1)
        # M22, M21, M13: excluded only / empty list words and the index.html banner
        self.assertEqual((res["secStateText"], res["secPlainKey"]), ("excluded only", "excluded_only"))
        self.assertEqual(_o2_select_options(res["fullHtml"]), ["no records to show"])
        res_i = self._page(d, _lane_t_reply(d, trusted=False), page="index.html")
        self.assertIn("none of their contents are shown", res_i["pageBannerText"])
        # M04b: the index problem is named in a callout with a plain sentence
        res_x = self._page(d, index=_lane_t_index([_lane_t_item(d)], states=["stale"]))
        box = [n for n in _blocks_with_class(res_x["fullHtml"], "o2-callout") if "Index states: stale" in n.all_text()]
        self.assertEqual(len(box), 1)
        self.assertIn(self.plain["index_problem"], box[0].all_text())
        # M18b: every failed check name the page can produce has its own plain words
        with open(os.path.join(STATIC, "app.js"), encoding="utf-8") as fh:
            js = fh.read()
        table = re.search(r"const O2_PLAIN_FAILED_CHECK = \{(.*?)\n\};", js, re.S).group(1)
        named = set(re.findall(r"^\s*(\w+):", table, re.M))
        used = set(re.findall(r'(?:fail|addFc)\("(\w+)"', js)) | set(re.findall(r'out\.push\(\["(\w+)"', js))
        self.assertGreater(len(used), 10)
        self.assertEqual(used - named, set())


if __name__ == "__main__":
    unittest.main()
