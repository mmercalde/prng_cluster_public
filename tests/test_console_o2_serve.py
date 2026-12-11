"""Observation Console O2, lane T, item T3 (s157c): serve.py historical source.

Synthetic records only (built here, in a private temp cache). Contract: O2_OBSERVATION_CONTRACT_v1.md v1.1.
Run: python3 -m pytest tests/test_console_o2_serve.py -q
"""
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONSOLE = os.path.join(ROOT, "observation_console")
sys.path.insert(0, CONSOLE)
import serve  # noqa: E402
import o2_validate as o2v  # noqa: E402  (the module object serve.py loaded)

RECORDING = threading.Event()
OPENED = []


def _audit(event, args):
    if RECORDING.is_set() and event == "open" and args and isinstance(args[0], (str, bytes)):
        p = args[0].decode() if isinstance(args[0], bytes) else args[0]
        OPENED.append(os.path.realpath(p))


sys.addaudithook(_audit)


def make_record(exp="SYN_1", fam="neural_net"):
    """A minimal record that passes contract v1.3 (classification historical, synthetic content)."""
    sid = {"phase": "final_fit", "trial": {"value": None, "status": "not_applicable", "reason": "final fit"},
           "fold": {"value": None, "status": "not_applicable", "reason": "no CV"},
           "fit_id": "%s/%s/final_fit" % (exp, fam), "checkpoint_state": "intermediate"}
    nn = fam in o2v.LAYERED_FAMILIES
    if nn:
        vals = [-1.0 + i * (2.0 / 63.0) for i in range(64)]
        s2 = sum(v * v for v in vals)
        bvals = [-1.0, -0.9, -0.84, -0.78, 0.78, 0.84, 0.9, 1.0]
        bs2 = sum(v * v for v in bvals)
        edges = [-1.0 + i / 16 for i in range(33)]
        c_edges = [-0.5 + i / 32 for i in range(33)]
        topo = {
            "status": "recorded", "evidence": "checkpoint_tensor_shapes",
            "layers": [
                {"name": "input", "width": 8,
                 "weights": {"value": None, "status": "not_applicable", "reason": "input layer"},
                 "bias": {"value": None, "status": "not_applicable", "reason": "input layer"}},
                {"name": "hidden_1", "width": 8, "in_width": 8, "state_dict_index": 0,
                 "weights": {"status": "recorded", "tensor_key": "network.0.weight",
                             "source": "best_model.pth: checkpoint tensor network.0.weight, saved state only "
                                       "(restored best epoch); one snapshot, not a history",
                             "shape": [8, 8], "count": 64, "mean": 0.0, "std": (s2 / 64.0) ** 0.5,
                             "min": -1.0, "max": 1.0, "l2_norm": s2 ** 0.5, "bins": edges, "counts": [2] * 32},
                 "bias": {"status": "recorded", "tensor_key": "network.0.bias",
                          "source": "best_model.pth: checkpoint tensor network.0.bias, saved state only "
                                    "(restored best epoch); one snapshot, not a history",
                          "shape": [8], "count": 8, "mean": 0.0, "std": (bs2 / 8.0) ** 0.5,
                          "min": -1.0, "max": 1.0, "l2_norm": bs2 ** 0.5, "bins": edges,
                          "counts": [1] * 4 + [0] * 24 + [1] * 4}},
                {"name": "output", "width": 1, "in_width": 8, "state_dict_index": 4,
                 "weights": {"status": "recorded", "tensor_key": "network.4.weight",
                             "source": "best_model.pth: checkpoint tensor network.4.weight, saved state only "
                                       "(restored best epoch); one snapshot, not a history",
                             "shape": [1, 8], "count": 8, "mean": 0.0, "std": (bs2 / 8.0) ** 0.5,
                             "min": -1.0, "max": 1.0, "l2_norm": bs2 ** 0.5, "bins": edges,
                             "counts": [1] * 4 + [0] * 24 + [1] * 4},
                 "bias": {"status": "recorded", "tensor_key": "network.4.bias",
                          "source": "best_model.pth: checkpoint tensor network.4.bias, saved state only "
                                    "(restored best epoch); one snapshot, not a history",
                          "shape": [1], "count": 1, "mean": 0.0, "std": 0.0,
                          "min": 0.0, "max": 0.0, "l2_norm": 0.0, "bins": c_edges,
                          "counts": [0] * 16 + [1] + [0] * 15,
                          "bins_note": "all 1 values equal 0.0; numpy.histogram widened the range to value +- 0.5"}},
            ],
        }
    else:
        topo = {"status": "not_applicable", "reason": "tree ensemble", "evidence": "none", "layers": [],
                "weights": {"value": None, "status": "not_applicable", "reason": "tree ensemble"}}
    return {
        "schema_version": "o2.v1", "classification": "historical", "experiment_id": exp, "family": fam,
        "source_identity": {"run": "synthetic/" + exp, "code_commit": "0000000", "code_label": "POST",
                            "checkpoint_file": o2v.CHECKPOINTS[fam],
                            "fit": {"value": "final_fit", "status": "recorded", "source": "test"},
                            "trial": {"value": None, "status": "not_applicable", "reason": "final fit"},
                            "split_seed": {"value": 1, "status": "recorded", "source": "test"}},
        "data_identity": {"survivor_file_sha256": "5" * 64, "n_features": 8, "split": "train/val/test as recorded"},
        "time": {"measured_at": {"value": None, "status": "not_recorded", "reason": "no timestamps"},
                 "artifact_completed_at": {"value": "2026-12-08T00:00:00Z", "status": "recorded", "source": "test"},
                 "extracted_at": {"value": "2026-12-08T00:00:00Z", "status": "recorded", "source": "test"},
                 "copied_at": {"value": None, "status": "not_recorded", "reason": "copy receipt"}},
        "provenance": {"original_artifacts": [{"role": "checkpoint", "source_path": "/synthetic/%s/%s" % (exp, o2v.CHECKPOINTS[fam]),
                                               "sha256": "0" * 64,
                                               "trust_anchor": {"manifest": o2v.CONTRACT_MANIFEST_NAME,
                                                                "manifest_sha256": o2v.CONTRACT_MANIFEST_SHA256,
                                                                "listed_sha256": "0" * 64, "match": True}}],
                       "original_verified": True, "identity_checks": [{"check": "c", "ok": True}],
                       "identity_consistent": True,
                       "extractor": {"script": "observation_console/ingest/extract_step5.py",
                                     "git_commit": "0" * 40, "script_sha256": "0" * 64,
                                     "contract_version": "o2.v1.3"}},
        "configuration": {
            "selected": {"value": {"epochs": 128, "dropout": 0.5} if nn else {"iterations": 362, "depth": 8} if fam == "catboost"
                         else {"n_estimators": 362, "max_depth": 8}, "status": "recorded", "source": "sidecar"},
            "configured": {"value": None, "status": "not_recorded", "reason": "PRE code wrote none"},
            "effective": {"value": {"hidden_layers": [8], "input_features": 8, "output_width": 1} if nn
                          else {"iterations": 200, "depth": 8} if fam == "catboost"
                          else {"num_iterations": 200, "max_depth": 8} if fam == "lightgbm"
                          else {"booster": "gbtree", "num_feature": 8}, "status": "recorded", "source": "model"},
            "retained": {"value": None, "status": "not_applicable", "reason": "no trimming stage"} if nn
            else {"value": {o2v.KEPT_TREES[fam]: 195}, "status": "recorded", "source": "model"}},
        "topology": topo,
        "measurements": [
            {"name": "val_loss", "kind": "series", "unit": "mse", "scope": "last 3 of 9", "series_identity": sid,
             "points": [{"step": 6, "step_kind": "epoch" if nn else "round", "value": 1.0, "valid": True},
                        {"step": 8, "step_kind": "epoch" if nn else "round", "value": None, "status": "invalid",
                         "reason": "non-finite", "valid": False}],
             "status": "recorded", "source": "diag"},
            {"name": "best_iteration", "kind": "scalar", "unit": "round", "scope": "kept model",
             "series_identity": sid, "points": [], "status": "not_recorded", "value": None,
             "reason": "null in report", "source": "diag"}],
        "missing": [{"name": "gradient_history", "status": "not_applicable", "reason": "tree ensemble"},
                    {"name": "full_round_history", "status": "not_recorded", "reason": "last 10 only"}],
    }


def write_cache(root, records, manifest_tweak=None, sha_override=None, receipt=True):
    """records: {(exp, fam): record-or-bytes}. Writes records, cache_manifest.json (+ .sha256)."""
    entries = []
    for (exp, fam), rec in records.items():
        data = rec if isinstance(rec, bytes) else (json.dumps(rec, indent=1) + "\n").encode()
        rel = "records/%s/%s.json" % (exp, fam)
        os.makedirs(os.path.join(root, "records", exp), exist_ok=True)
        with open(os.path.join(root, rel), "wb") as fh:
            fh.write(data)
        entries.append({"path": rel, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    man = {"schema_version": "o2.v1", "contract_version": "o2.v1.3", "built_at": "2026-12-08T00:00:00Z", "builder": "test",
           "source_manifest": {"name": o2v.CONTRACT_MANIFEST_NAME, "sha256": o2v.CONTRACT_MANIFEST_SHA256, "matches_contract": True},
           "records": entries}
    if manifest_tweak:
        manifest_tweak(man)
    mb = (json.dumps(man) + "\n").encode()
    with open(os.path.join(root, "cache_manifest.json"), "wb") as fh:
        fh.write(mb)
    with open(os.path.join(root, "cache_manifest.json.sha256"), "w") as fh:
        fh.write("%s  cache_manifest.json\n" % (sha_override or hashlib.sha256(mb).hexdigest()))
    if receipt:
        with open(os.path.join(root, "copy_receipt.json"), "w") as fh:
            json.dump({"copied_at": "2026-12-08T20:00:00Z",
                       "cache_manifest_sha256": hashlib.sha256(mb).hexdigest()}, fh)


class O2Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = serve.make_server(0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="s157c_o2serve_")
        self.cache = os.path.join(self.tmp, "tfm_observation_cache")
        os.makedirs(self.cache)
        self._old = serve.O2_CACHE_DIR
        serve.O2_CACHE_DIR = self.cache

    def tearDown(self):
        serve.O2_CACHE_DIR = self._old
        shutil.rmtree(self.tmp)

    def get(self, path):
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d%s" % (self.port, path), timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            body = e.read()
            try:
                return e.code, json.loads(body)
            except ValueError:
                return e.code, body

    def index(self):
        code, body = self.get("/api/o2/index")
        self.assertEqual(code, 200)
        return body

    def excluded(self, exp, fam):
        ex = [e for e in self.index()["excluded"] if e["experiment_id"] == exp and e["family"] == fam]
        self.assertEqual(len(ex), 1, self.index())
        code, body = self.get("/api/o2/record/%s/%s" % (exp, fam))
        self.assertEqual(code, 200)
        self.assertEqual(body["states"], ["excluded"])
        self.assertIsNone(body["record"], "an excluded record's data must not be served (O2-D)")
        return ex[0]


class TrustedPath(O2Base):
    def test_trusted_record_served_with_both_checks(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")})
        idx = self.index()
        self.assertEqual(idx["states"], ["ok"])
        self.assertTrue(idx["cache_manifest"]["verified"])
        self.assertEqual([(r["experiment_id"], r["family"], r["cache_verified"], r["original_verified"])
                          for r in idx["records"]], [("SYN_1", "catboost", True, True)])
        self.assertEqual(idx["excluded"], [])
        code, body = self.get("/api/o2/record/SYN_1/catboost")
        self.assertEqual(code, 200)
        self.assertTrue(body["cache_verified"] and body["original_verified"])
        self.assertEqual(body["record"]["configuration"]["selected"]["value"], {"iterations": 362, "depth": 8})
        self.assertEqual(body["record"]["configuration"]["effective"]["value"], {"iterations": 200, "depth": 8})
        self.assertEqual(body["record"]["configuration"]["retained"]["value"], {"tree_count": 195})
        self.assertEqual(body["record"]["configuration"]["configured"]["status"], "not_recorded")
        self.assertEqual((body["copied_at"]["value"], body["copied_at"]["status"]),
                         ("2026-12-08T20:00:00Z", "recorded"))
        self.assertIn(idx["cache_manifest"]["sha256"], body["copied_at"]["source"])
        self.assertEqual(body["verdict"], idx["records"][0]["verdict"])
        self.assertEqual(body["verdict"]["cache_generation"], idx["cache_manifest"]["sha256"])

    def test_historical_never_stale(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")})
        old = serve.CLOCK
        serve.CLOCK = lambda: 4102444800.0  # 2100-01-01: any freshness rule would fire here
        try:
            idx = self.index()
            _, body = self.get("/api/o2/record/SYN_1/catboost")
        finally:
            serve.CLOCK = old
        for doc in (idx, body):
            text = json.dumps(doc)
            self.assertNotIn(serve.STALE, json.dumps(doc.get("states")))
            self.assertNotIn('"stale"', text)
        self.assertIn("historical", idx["freshness"])
        self.assertEqual(body["classification"], "historical")

    def test_status_words_passed_unchanged(self):
        write_cache(self.cache, {("SYN_1", "lightgbm"): make_record("SYN_1", "lightgbm")})
        rec = self.get("/api/o2/record/SYN_1/lightgbm")[1]["record"]
        self.assertEqual({m["name"]: m["status"] for m in rec["missing"]},
                         {"gradient_history": "not_applicable", "full_round_history": "not_recorded"})
        pts = rec["measurements"][0]["points"]
        self.assertEqual([p.get("status", "recorded") for p in pts], ["recorded", "invalid"])
        self.assertEqual([p["valid"] for p in pts], [True, False])
        self.assertEqual(rec["measurements"][1]["status"], "not_recorded")

    def test_receipt_absent_is_not_recorded(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")}, receipt=False)
        self.assertEqual(self.index()["copied_at"]["status"], "not_recorded")

    def test_no_cache_folder_is_not_available_and_o1_still_works(self):
        serve.O2_CACHE_DIR = os.path.join(self.tmp, "absent")
        idx = self.index()
        self.assertEqual(idx["states"], [serve.NOT_AVAILABLE])
        self.assertEqual(idx["records"], [])
        code, body = self.get("/api/o2/record/SYN_1/catboost")
        self.assertEqual(body["states"], [serve.NOT_AVAILABLE])
        code, body = self.get("/api/panels")
        self.assertEqual(code, 200)
        self.assertIn("q2_model_diagnostics", [p["panel"] for p in body["panels"]])

    def test_opens_only_the_cache(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost"),
                                 ("SYN_1", "neural_net"): make_record("SYN_1", "neural_net")})
        del OPENED[:]
        RECORDING.set()
        try:
            self.index()
            self.get("/api/o2/record/SYN_1/catboost")
            self.get("/api/o2/record/SYN_1/neural_net")
            self.get("/api/o2/record/SYN_1/nope")
        finally:
            RECORDING.clear()
        root = os.path.realpath(self.cache)
        self.assertTrue(OPENED)
        self.assertEqual([p for p in OPENED if os.path.commonpath([p, root]) != root], [])
        self.assertFalse([p for p in OPENED if p.endswith((".pth", ".cbm", ".db", ".txt"))])


class Exclusions(O2Base):
    def test_cache_hash_mismatch_excluded(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")})
        with open(os.path.join(self.cache, "records/SYN_1/catboost.json"), "ab") as fh:
            fh.write(b" ")
        ex = self.excluded("SYN_1", "catboost")
        self.assertEqual(ex["failed_checks"], [o2v.CHECK_CACHE])
        self.assertIn("differ from cache_manifest.json", ex["detail"])

    def test_manifest_sha_mismatch_excludes_all(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost"),
                                 ("SYN_2", "catboost"): make_record("SYN_2", "catboost")}, sha_override="f" * 64)
        idx = self.index()
        self.assertFalse(idx["cache_manifest"]["verified"])
        self.assertEqual(idx["records"], [])
        self.assertEqual(sorted(e["experiment_id"] for e in idx["excluded"]), ["SYN_1", "SYN_2"])
        self.assertTrue(all(o2v.CHECK_CACHE in e["failed_checks"] for e in idx["excluded"]))

    def test_manifest_sha_file_absent_excludes_all(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")})
        os.remove(os.path.join(self.cache, "cache_manifest.json.sha256"))
        ex = self.excluded("SYN_1", "catboost")
        self.assertIn("cache_manifest.json.sha256 absent", ex["detail"])

    def test_original_unverified_excluded_separately(self):
        rec = make_record("SYN_1", "catboost")
        rec["provenance"]["original_verified"] = False
        rec["provenance"]["original_artifacts"][0]["trust_anchor"].update(match=False, reason="sha256 differs")
        write_cache(self.cache, {("SYN_1", "catboost"): rec})
        ex = self.excluded("SYN_1", "catboost")
        self.assertEqual(ex["failed_checks"], [o2v.CHECK_ORIGINAL])  # cache check passed; shown apart
        self.assertIn("sha256 differs", ex["detail"])

    def test_original_verified_true_but_artifact_mismatch_is_contract_failure(self):
        rec = make_record("SYN_1", "catboost")
        rec["provenance"]["original_artifacts"][0]["trust_anchor"]["match"] = False
        write_cache(self.cache, {("SYN_1", "catboost"): rec})
        ex = self.excluded("SYN_1", "catboost")
        self.assertIn(o2v.CHECK_CONTRACT, ex["failed_checks"])

    def test_identity_mismatch_excluded(self):
        rec = make_record("SYN_1", "catboost")
        rec["provenance"]["identity_consistent"] = False
        rec["provenance"]["identity_checks"] = [{"check": "archived checkpoint == stage checkpoint", "ok": False}]
        write_cache(self.cache, {("SYN_1", "catboost"): rec})
        ex = self.excluded("SYN_1", "catboost")
        self.assertEqual(ex["failed_checks"], [o2v.CHECK_IDENTITY])
        self.assertIn("archived checkpoint", ex["detail"])

    def test_record_path_mismatch_excluded(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_9", "catboost")})
        ex = self.excluded("SYN_1", "catboost")
        self.assertIn(o2v.CHECK_CONTRACT, ex["failed_checks"])

    def test_unlisted_file_never_served(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")})
        os.makedirs(os.path.join(self.cache, "records", "SYN_2"))
        with open(os.path.join(self.cache, "records/SYN_2/catboost.json"), "w") as fh:
            json.dump(make_record("SYN_2", "catboost"), fh)
        idx = self.index()
        self.assertEqual([r["experiment_id"] for r in idx["records"]], ["SYN_1"])
        self.assertTrue(any("not listed" in e["detail"] for e in idx["excluded"]))
        code, _ = self.get("/api/o2/record/SYN_2/catboost")
        self.assertEqual(code, 404)

    def test_listed_but_absent(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")})
        os.remove(os.path.join(self.cache, "records/SYN_1/catboost.json"))
        self.assertIn("listed but absent", self.excluded("SYN_1", "catboost")["detail"])

    def test_symlink_record_refused(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")})
        p = os.path.join(self.cache, "records/SYN_1/catboost.json")
        outside = os.path.join(self.tmp, "outside.json")
        shutil.move(p, outside)
        os.symlink(outside, p)
        self.assertIn("symlink", self.excluded("SYN_1", "catboost")["detail"])

    def test_bad_manifest_paths_refused(self):
        def tweak(m):
            m["records"].append({"path": "../escape.json", "sha256": "0" * 64, "bytes": 1})
            m["records"].append({"path": "records/SYN_1/catboost.json", "sha256": "0" * 64, "bytes": 1})
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")}, manifest_tweak=tweak)
        reasons = [e["detail"] for e in self.index()["excluded"]]
        self.assertTrue(any("refused" in r for r in reasons))
        self.assertTrue(any("listed twice" in r for r in reasons))

    def test_traversal_routes_404(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")})
        for path in ("/api/o2/record/../catboost", "/api/o2/record/SYN_1/../../serve",
                     "/api/o2/record/%2e%2e/catboost", "/api/o2/record/SYN_1", "/api/o2/record/a/b/c"):
            code, _ = self.get(path)
            self.assertEqual(code, 404, path)


class ContractRules(O2Base):
    def _one(self, rec_or_bytes):
        write_cache(self.cache, {("SYN_1", "catboost"): rec_or_bytes})
        return self.excluded("SYN_1", "catboost")

    def test_bare_null_refused(self):
        rec = make_record("SYN_1", "catboost")
        rec["data_identity"]["n_features"] = None
        ex = self._one(rec)
        self.assertEqual(ex["failed_checks"], [o2v.CHECK_CONTRACT])
        self.assertIn("null rule", ex["detail"])

    def test_null_in_recorded_block_refused(self):
        rec = make_record("SYN_1", "catboost")
        rec["configuration"]["effective"]["value"] = None
        self.assertIn("null rule", self._one(rec)["detail"])

    def test_non_recorded_needs_reason(self):
        rec = make_record("SYN_1", "catboost")
        del rec["configuration"]["configured"]["reason"]
        self.assertIn("without a reason", self._one(rec)["detail"])

    def test_unknown_status_word_refused(self):
        rec = make_record("SYN_1", "catboost")
        rec["configuration"]["configured"]["status"] = "stale"
        self.assertIn("vocabulary", self._one(rec)["detail"])

    def test_missing_stage_refused(self):
        rec = make_record("SYN_1", "catboost")
        del rec["configuration"]["retained"]
        self.assertIn("configuration.retained", self._one(rec)["detail"])

    def test_series_identity_required(self):
        rec = make_record("SYN_1", "catboost")
        rec["measurements"][0]["series_identity"]["phase"] = "merged"
        self.assertIn("phase", self._one(rec)["detail"])
        rec = make_record("SYN_1", "catboost")
        del rec["measurements"][0]["series_identity"]
        self.assertIn("series_identity", self._one(rec)["detail"])

    def test_non_finite_json_refused(self):
        rec = make_record("SYN_1", "catboost")
        data = json.dumps(rec).replace('"value": 1.0', '"value": NaN').encode()
        self.assertIn("strict JSON", self._one(data)["detail"])

    def test_not_json_refused(self):
        self.assertIn("strict JSON", self._one(b"\xff\xfe not json")["detail"])

    def test_calibrated_probability_refused(self):
        rec = make_record("SYN_1", "catboost")
        rec["measurements"][0]["calibrated_probability"] = 0.4
        self.assertIn("unrecognised key", self._one(rec)["detail"])

    def test_candidate_level_data_refused(self):
        rec = make_record("SYN_1", "catboost")
        rec["data_identity"]["survivor_seeds"] = [1, 2, 3]
        self.assertIn("unrecognised key", self._one(rec)["detail"])

    def test_wrong_schema_version_refused(self):
        rec = make_record("SYN_1", "catboost")
        rec["schema_version"] = "o2.v0"
        self.assertIn("schema_version", self._one(rec)["detail"])


class SizeLimits(O2Base):
    def test_record_over_2mb_refused(self):
        rec = make_record("SYN_1", "catboost")
        rec["data_identity"]["padding"] = "x" * (o2v.RECORD_MAX_BYTES + 10)
        ex = self._ex(rec)
        self.assertIn("over the", ex["detail"])

    def _ex(self, rec):
        write_cache(self.cache, {("SYN_1", "catboost"): rec})
        return self.excluded("SYN_1", "catboost")

    def test_cache_over_limit_refused_locally(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")})
        old = o2v.CACHE_MAX_BYTES
        o2v.CACHE_MAX_BYTES = 1000
        try:
            idx = self.index()
        finally:
            o2v.CACHE_MAX_BYTES = old
        self.assertEqual(idx["states"], [serve.UNREADABLE])
        self.assertIn("rule 7", idx["error"])
        self.assertEqual(idx["records"], [])
        code, body = self.get("/api/panels")  # unrelated panels unaffected (O2-I)
        self.assertEqual(code, 200)

    def test_receiver_data_does_not_count_toward_the_cache_limits(self):
        """s275a (attack s271a, part E): a busy receiver must not hide the historical records. The same bytes or files
        anywhere else in the cache folder are still refused, also in a folder named live further down."""
        self.addCleanup(setattr, serve, "O2_MAX_FILES", serve.O2_MAX_FILES)
        serve.O2_MAX_FILES = 20

        def big(folder):
            with open(os.path.join(folder, "day.jsonl"), "wb") as fh:
                fh.truncate(o2v.CACHE_MAX_BYTES + 1)

        def many(folder):
            for i in range(serve.O2_MAX_FILES + 1):
                open(os.path.join(folder, "%d.jsonl" % i), "w").close()
        for fill, word in ((big, "rule 7"), (many, "more than 20 files")):
            for rel, counted in (("live/proxmox/n", False), ("other/live", True), ("records/live", True), ("Live", True)):
                with self.subTest(fill=fill.__name__, folder=rel):
                    write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")})
                    folder = os.path.join(self.cache, rel)
                    os.makedirs(folder)
                    fill(folder)
                    idx = self.index()
                    self.assertEqual(len(idx["records"]), 0 if counted else 1)
                    if counted:
                        self.assertIn(word, idx["error"])
                    else:
                        self.assertLess(idx["cache_manifest"]["cache_bytes"], o2v.CACHE_MAX_BYTES)
                    shutil.rmtree(os.path.join(self.cache, rel.split("/")[0]))

    def test_manifest_over_limit_refused(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")})
        with open(os.path.join(self.cache, "cache_manifest.json"), "ab") as fh:
            fh.write(b" " * (serve.O2_MANIFEST_MAX_BYTES + 1))
        idx = self.index()
        self.assertEqual(idx["states"], [serve.UNREADABLE])

    def test_limits_are_contract_values(self):
        self.assertEqual(o2v.RECORD_MAX_BYTES, 2 * 1024 * 1024)
        self.assertEqual(o2v.CACHE_MAX_BYTES, 100 * 1024 * 1024)


class ContractFunction(unittest.TestCase):
    def test_minimal_record_passes(self):
        self.assertEqual(o2v.record_problems(make_record()), [])

    def test_every_required_key(self):
        for k in o2v.KEYS["record"][0]:
            rec = make_record()
            del rec[k]
            self.assertIn("missing key %r" % k, o2v.record_problems(rec))

    def test_null_inside_non_recorded_block_allowed_only_as_value(self):
        rec = make_record()
        rec["time"]["measured_at"]["extra"] = None
        self.assertTrue(any("null rule" in p for p in o2v.record_problems(rec)))

    def _weights_record(self, **change):
        """s162t (contract v1.3): valid NN record with tweaks applied to hidden_1 weights."""
        rec = make_record()
        rec["topology"]["layers"][1]["weights"].update(change)
        return rec

    @staticmethod
    def _tree_record(**topo_change):
        rec = make_record(fam="catboost")
        rec["topology"].update(topo_change)
        return rec

    def test_s164t_a3_contract_breaks_refused(self):
        """Attack s163a A-3 (a)-(f): each break gives a named problem."""
        src8 = ("best_model.pth: checkpoint tensor network.8.weight, saved state only (restored best epoch); "
                "one snapshot, not a history")
        edges = [-1.0 + i / 16 for i in range(33)]
        cases = {
            "weights missing": None,                                                       # (a)
            "is not this layer's tensor": {"tensor_key": "network.8.weight", "source": src8},  # (b)
            "equal-width bins": {"bins": edges[:-1] + [edges[-1] + 100]},                  # (c)
            "do not span [min, max]": {"bins": [e + 1.0 for e in edges]},                  # (d)
            "l2_norm^2": {"l2_norm": 4000.0},                                              # (f)
            "std larger than (max - min) / 2": {"std": 500.0},                             # (f), s167a
        }
        for expect, change in cases.items():
            if change is None:
                rec = self._weights_record()
                del rec["topology"]["layers"][1]["weights"]
            else:
                rec = self._weights_record(**change)
            probs = o2v.record_problems(rec)
            self.assertTrue(any(expect in p for p in probs), (expect, probs))
        probs = o2v.record_problems(self._weights_record(history=[1, 2]))
        self.assertTrue(any("unrecognised key" in p for p in probs), probs)

    def test_constant_tensor_is_checked_by_its_numbers_not_its_note(self):
        const = {"count": 64, "mean": 0.1, "std": 0.0, "min": 0.1, "max": 0.1, "l2_norm": 0.8,
                 "bins": [-0.4 + i / 32 for i in range(33)], "counts": [0] * 16 + [64] + [0] * 15}
        for ok in (const, dict(const, bins_note="any technical text")):
            self.assertEqual(o2v.record_problems(self._weights_record(**ok)), [])
        for expect, bad in (("mean must equal it", {"mean": 0.1000001}), ("std must be 0", {"std": 1e-9}),
                            ("must span its value", {"bins": [-0.9 + i / 16 for i in range(33)]}),
                            ("does not contain the constant value", {"counts": [64] + [0] * 31})):
            probs = o2v.record_problems(self._weights_record(**dict(const, **bad)))
            self.assertTrue(any(expect in p for p in probs), (expect, probs))

    def test_s164t_a3g_tree_topology_weights(self):
        """Attack s163a A-3 (g): tree families carry topology.weights = not_applicable, nothing recorded."""
        self.assertEqual(o2v.record_problems(self._tree_record()), [])
        bad = self._tree_record(weights={"status": "recorded", "source": "training history"})
        self.assertTrue(any("topology.weights" in p for p in o2v.record_problems(bad)))
        rec = self._tree_record()
        del rec["topology"]["weights"]
        self.assertTrue(any("topology.weights missing" in p for p in o2v.record_problems(rec)))
        rec = self._tree_record()
        rec["topology"]["layers"] = self._weights_record()["topology"]["layers"]
        self.assertTrue(any("must be an empty list on a tree family" in p for p in o2v.record_problems(rec)))
        nn = self._weights_record()
        nn["topology"]["weights"] = {"status": "recorded", "source": "x"}
        self.assertTrue(any("topology.weights: unrecognised key" in p for p in o2v.record_problems(nn)))

    def test_v13_weight_block_well_formed_passes(self):
        self.assertEqual(o2v.record_problems(self._weights_record()), [])

    def test_v13_weight_block_malformed(self):
        cases = {"counts sum": {"count": 65}, "increasing edges": {"bins": [0.0] * 33},
                 "32 non-negative": {"counts": [2] * 31}, "source is not non-empty text": {"source": " "},
                 "mean outside": {"mean": 3.0}, "not a finite number": {"l2_norm": "4"}}
        for expect, change in cases.items():
            probs = o2v.record_problems(self._weights_record(**change))
            self.assertTrue(any(expect in p for p in probs), (expect, probs))

    def test_v13_non_recorded_weight_block_not_shape_checked(self):
        rec = self._weights_record()
        rec["topology"]["layers"][1]["weights"] = {"value": None, "status": "invalid",
                                                   "reason": "1 non-finite of 64 values"}
        self.assertEqual(o2v.record_problems(rec), [])

    def test_does_not_mutate(self):
        rec = make_record()
        before = copy.deepcopy(rec)
        o2v.record_problems(rec)
        self.assertEqual(rec, before)

    def test_main_accepts_cache_flag(self):
        import argparse  # noqa: F401  (main parses argv; we only check the flag is defined)
        src = open(os.path.join(CONSOLE, "serve.py"), encoding="utf-8").read()
        self.assertIn('"--cache", default="~/tfm_observation_cache"', src)


class AttackS160t(O2Base):
    """s161t: one test per s160t attack finding on serve.py (findings 1-4, 6-8)."""

    def _two(self, bad):
        write_cache(self.cache, {("SYN_1", "catboost"): bad, ("SYN_2", "neural_net"): make_record("SYN_2", "neural_net")})

    # Finding 1: the routes are the contract v1.2 Endpoints; the excluded entry carries both booleans + reason.
    def test_f1_endpoints_v1_2(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")})
        self.assertEqual(self.get("/api/o2/index")[0], 200)
        code, body = self.get("/api/o2/record/SYN_1/catboost")
        self.assertEqual((code, body["trusted"], body["cache_verified"]), (200, True, True))
        item = self.index()["records"][0]
        self.assertEqual((item["classification"], item["trusted"]), ("historical", True))

    def test_f1_excluded_shape_cache_only(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")})
        with open(os.path.join(self.cache, "records/SYN_1/catboost.json"), "ab") as fh:
            fh.write(b" ")
        ex = self.excluded("SYN_1", "catboost")
        self.assertEqual((ex["trusted"], ex["cache_verified"], ex["original_verified"]), (False, False, True))
        self.assertEqual(ex["classification"], "historical")
        self.assertEqual((ex["reason_codes"], ex["reason"]), (["cache_changed"], o2v.REASONS["cache_changed"][1]))
        self.assertIn("differ from cache_manifest.json", ex["detail"])

    def test_f1_excluded_shape_identity_only(self):
        rec = make_record("SYN_1", "catboost")
        rec["provenance"].update(identity_consistent=False, identity_checks=[{"check": "c", "ok": False}])
        write_cache(self.cache, {("SYN_1", "catboost"): rec})
        ex = self.excluded("SYN_1", "catboost")
        self.assertEqual((ex["trusted"], ex["cache_verified"], ex["original_verified"]), (False, True, True))
        self.assertEqual(ex["failed_checks"], [o2v.CHECK_IDENTITY])

    def test_f1_excluded_shape_unreadable_record(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")})
        os.remove(os.path.join(self.cache, "records/SYN_1/catboost.json"))
        ex = self.excluded("SYN_1", "catboost")
        self.assertFalse(ex["cache_verified"])
        self.assertFalse(ex["original_verified"])
        self.assertIn("not evaluated", ex["original_check"])

    # Finding 2: the anchor cannot be moved.
    def test_f2_cache_manifest_names_other_preservation_manifest(self):
        def tweak(m):
            m["source_manifest"] = {"name": "M", "sha256": "f" * 64, "matches_contract": True}
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")}, manifest_tweak=tweak)
        ex = self.excluded("SYN_1", "catboost")
        self.assertIn(o2v.CHECK_ORIGINAL, ex["failed_checks"])
        self.assertFalse(self.index()["cache_manifest"]["source_manifest_verified"])

    def test_f2_matches_contract_false_or_absent(self):
        for sm in ({"name": "M", "sha256": o2v.CONTRACT_MANIFEST_SHA256, "matches_contract": False}, None):
            def tweak(m, sm=sm):
                if sm is None:
                    del m["source_manifest"]
                else:
                    m["source_manifest"] = sm
            write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")}, manifest_tweak=tweak)
            self.assertEqual(self.excluded("SYN_1", "catboost")["failed_checks"], 
                             [o2v.CHECK_ORIGINAL] if sm else [o2v.CHECK_CONTRACT, o2v.CHECK_ORIGINAL])

    def test_f2_record_anchor_names_other_manifest(self):
        rec = make_record("SYN_1", "catboost")
        rec["provenance"]["original_artifacts"][0]["trust_anchor"]["manifest_sha256"] = "f" * 64
        write_cache(self.cache, {("SYN_1", "catboost"): rec})
        ex = self.excluded("SYN_1", "catboost")
        self.assertIn(o2v.CHECK_ORIGINAL, ex["failed_checks"])
        self.assertIn("not the contract preservation manifest", ex["detail"])

    # Finding 3: booleans are cross-checked.
    def test_f3_match_true_but_hashes_differ(self):
        rec = make_record("SYN_1", "catboost")
        a = rec["provenance"]["original_artifacts"][0]
        a["sha256"], a["trust_anchor"]["listed_sha256"] = "0" * 64, "1" * 64
        write_cache(self.cache, {("SYN_1", "catboost"): rec})
        self.assertIn(o2v.CHECK_CONTRACT, self.excluded("SYN_1", "catboost")["failed_checks"])

    def test_f3_identity_absent(self):
        rec = make_record("SYN_1", "catboost")
        del rec["provenance"]["identity_consistent"], rec["provenance"]["identity_checks"]
        write_cache(self.cache, {("SYN_1", "catboost"): rec})
        self.assertEqual(self.excluded("SYN_1", "catboost")["failed_checks"], [o2v.CHECK_CONTRACT, o2v.CHECK_IDENTITY])

    def test_f3_identity_summary_disagrees_with_checks(self):
        rec = make_record("SYN_1", "catboost")
        rec["provenance"]["identity_checks"] = [{"check": "c", "ok": False}]
        write_cache(self.cache, {("SYN_1", "catboost"): rec})
        ex = self.excluded("SYN_1", "catboost")
        self.assertEqual(ex["failed_checks"], [o2v.CHECK_IDENTITY])
        self.assertIn("disagrees", ex["detail"])

    # Finding 4: one malformed record is excluded; the others are still served.
    def test_f4_malformed_record_does_not_take_the_source_down(self):
        cases = []
        r = make_record("SYN_1", "catboost"); r["source_identity"] = "x"; cases.append(r)
        r = make_record("SYN_1", "catboost"); r["provenance"]["original_verified"] = False
        r["provenance"]["original_artifacts"][0]["trust_anchor"] = "x"; cases.append(r)
        r = make_record("SYN_1", "catboost"); r["provenance"]["original_verified"] = False
        r["provenance"]["original_artifacts"][0]["trust_anchor"]["match"] = False
        r["provenance"]["original_artifacts"][0]["source_path"] = 5; cases.append(r)
        r = make_record("SYN_1", "catboost"); r["provenance"]["original_artifacts"] = ["x"]; cases.append(r)
        r = make_record("SYN_1", "catboost"); r["time"] = []; cases.append(r)
        for bad in cases:
            self._two(bad)
            idx = self.index()
            self.assertEqual(idx["states"], ["ok"])
            self.assertEqual([x["experiment_id"] for x in idx["records"]], ["SYN_2"])
            self.assertIn(o2v.CHECK_CONTRACT, self.excluded("SYN_1", "catboost")["failed_checks"])
            code, body = self.get("/api/o2/record/SYN_2/neural_net")
            self.assertEqual((code, body["states"]), (200, ["ok"]))

    def test_f4_unexpected_exception_becomes_exclusion(self):
        write_cache(self.cache, {("SYN_1", "catboost"): make_record("SYN_1", "catboost")})
        old = o2v.record_problems
        o2v.record_problems = lambda *a: 1 / 0
        try:
            ex = self.excluded("SYN_1", "catboost")
        finally:
            o2v.record_problems = old
        self.assertIn("ZeroDivisionError", ex["detail"])

    # Finding 6: status vocabulary and reason rule on any object with a status key.
    def test_f6_status_word_without_value_or_reason(self):
        for st in ("bogus", "not_recorded"):
            rec = make_record("SYN_1", "catboost")
            m = rec["measurements"][1]
            del m["value"], m["reason"]
            m["status"] = st
            write_cache(self.cache, {("SYN_1", "catboost"): rec})
            self.assertIn(o2v.CHECK_CONTRACT, self.excluded("SYN_1", "catboost")["failed_checks"], st)

    # Finding 7: fit_id belongs to its record.
    def test_f7_foreign_fit_id(self):
        rec = make_record("SYN_1", "catboost")
        rec["measurements"][0]["series_identity"] = dict(rec["measurements"][0]["series_identity"],
                                                         fit_id="POST_3/neural_net/final_fit")
        write_cache(self.cache, {("SYN_1", "catboost"): rec})
        self.assertIn("fit_id", self.excluded("SYN_1", "catboost")["detail"])

    # Finding 8: the historical cache serves historical records only.
    def test_f8_synthetic_record_in_historical_cache(self):
        rec = make_record("SYN_1", "catboost")
        rec["classification"] = "synthetic"
        write_cache(self.cache, {("SYN_1", "catboost"): rec})
        ex = self.excluded("SYN_1", "catboost")
        self.assertIn(o2v.CHECK_CONTRACT, ex["failed_checks"])
        self.assertEqual(ex["classification"], "synthetic")


class OlderAndUnknownVersions(O2Base):
    """s174a (Beta R2 Q2): no backfill. A record of another contract version is excluded with a plain sentence."""

    def check(self, label, check, manifest_version, record_version, rec=None):
        rec = rec or make_record(fam="catboost")
        ext = rec["provenance"]["extractor"]
        ext.pop("contract_version", None)
        if record_version is not None:
            ext["contract_version"] = record_version

        def tweak(m):
            m.pop("contract_version", None)
            if manifest_version is not None:
                m["contract_version"] = manifest_version
        write_cache(self.cache, {("SYN_1", rec["family"]): rec}, manifest_tweak=tweak)
        self.assertEqual(self.index()["records"], [])
        ex = self.excluded("SYN_1", rec["family"])
        self.assertEqual(ex["failed_checks"], [check], ex)
        self.assertEqual(ex["reason"], label)
        self.assertNotIn("contract_gaps", ex)
        return ex

    def test_recognised_older_versions(self):
        for v in ("o2.v1.1", "o2.v1.2"):
            self.check("Older record, not verified", "older_version", v, v)

    def test_older_record_without_weights_is_not_filled(self):
        rec = _good_nn()
        for layer in rec["topology"]["layers"]:
            layer.pop("weights", None)
            layer.pop("bias", None)
        self.check("Older record, not verified", "older_version", "o2.v1.2", "o2.v1.2", rec)

    def test_absent_unknown_or_conflicting_version(self):
        for man, own in ((None, None), ("o2.v1.4", "o2.v1.4"), ("o2.v2", "o2.v2"), ("o2.v1.3", None),
                         (None, "o2.v1.3"), ("o2.v1.3", "o2.v1.2"), ("o2.v1.2", "o2.v1.3"), ("o2.v1.1", "o2.v1.2"),
                         (None, "o2.v1.2"), ("o2.v1.3", "o2.v1.3\n"), (13, 13), (["o2.v1.3"], "o2.v1.3")):
            self.check("Record version could not be verified", "record_version", man, own)


def _good_nn():
    return ContractFunction._weights_record(ContractFunction())


def _second_layer(rec):
    """Insert a second hidden layer (state_dict_index 4) before output (shifted to state_dict_index 8)."""
    h2 = copy.deepcopy(rec["topology"]["layers"][1])
    h2.update(name="hidden_2", state_dict_index=4)
    for k, part in (("weights", "weight"), ("bias", "bias")):
        h2[k]["tensor_key"] = "network.4.%s" % part
        h2[k]["source"] = "best_model.pth: checkpoint tensor network.4.%s, saved state only" % part
    out = rec["topology"]["layers"][-1]
    out["state_dict_index"] = 8
    for k, part in (("weights", "weight"), ("bias", "bias")):
        out[k]["tensor_key"] = "network.8.%s" % part
        out[k]["source"] = ("best_model.pth: checkpoint tensor network.8.%s, saved state only "
                            "(restored best epoch); one snapshot, not a history" % part)
    rec["topology"]["layers"].insert(-1, h2)
    rec["configuration"]["effective"]["value"]["hidden_layers"] = [8, 8]
    return rec


class S167aContractFixes(unittest.TestCase):
    """s167a: fixes for attack s165d findings 3-6 at the contract function."""

    def probs(self, rec=None, **change):
        return o2v.record_problems(rec if rec is not None else _good_nn() if not change
                                          else ContractFunction._weights_record(ContractFunction(), **change))

    def has(self, probs, words):
        self.assertTrue(any(words in p for p in probs), (words, probs))

    # Finding 3: finite large values never raise; an overflowing span is refused.
    def test_f3_finite_1e200_block_checked_without_overflow(self):
        ok = dict(mean=0.0, std=1e200, min=-1e200, max=1e200, l2_norm=8e200,
                  bins=[-1e200 + i * (2e200 / 32) for i in range(33)], counts=[32] + [0] * 30 + [32])
        self.assertEqual(self.probs(**ok), [])
        self.has(self.probs(**dict(ok, l2_norm=9e200)), "l2_norm^2 != count*(std^2+mean^2)")
        big = dict(mean=0.0, std=1e300, min=-1e300, max=1e300, l2_norm=8e300,
                   bins=[-1e300 + i * (2e300 / 32) for i in range(33)], counts=[32] + [0] * 30 + [32])
        self.assertEqual(self.probs(**big), [])                            # no OverflowError on squares
        self.has(self.probs(**dict(big, std=1.9e300, l2_norm=8 * 1.9e300)), "std larger than (max - min) / 2")

    def test_f3_unequal_bins_with_overflowing_span_refused(self):
        edges = [-1e308 + i * 1e306 for i in range(32)] + [1e308]
        self.has(self.probs(min=-1e308, max=1e308, mean=0.0, std=1e307, l2_norm=8e307, bins=edges),
                 "equal-width bins")

    # Finding 4: free text decides nothing; a history cannot be stored, whatever its key is called.
    def test_f4_no_place_for_a_weight_history(self):
        for k in ("weight_history", "weightHistory", "series", "note"):
            self.has(self.probs(**{k: [1, 2, 3]}), "unrecognised key")

    # Finding 5: topology placement.
    def test_f5_topology_checks(self):
        rec = _good_nn()
        rec["topology"]["layers"] = []
        self.has(self.probs(rec), "must list at least an input and an output layer")
        rec = _second_layer(_good_nn())
        rec["topology"]["layers"][2]["state_dict_index"] = 0
        for k in ("weights", "bias"):
            rec["topology"]["layers"][2][k] = copy.deepcopy(rec["topology"]["layers"][1][k])
        self.has(self.probs(rec), "state_dict_index 0 does not follow 0")
        inp = copy.deepcopy(_good_nn()["topology"]["layers"][1])
        inp["name"] = "input"
        rec = _good_nn()
        rec["topology"]["layers"][0] = inp
        p = self.probs(rec)
        self.has(p, "topology.layers[0].state_dict_index: unrecognised key")
        self.has(p, "topology.layers[0].weights")
        rec = _good_nn()
        rec["topology"]["layers"][1]["state_dict_index"] = -1
        for k, part in (("weights", "weight"), ("bias", "bias")):
            rec["topology"]["layers"][1][k]["tensor_key"] = "network.-1.%s" % part
            rec["topology"]["layers"][1][k]["source"] = "x: checkpoint tensor network.-1.%s, saved state only" % part
        self.has(self.probs(rec), "is not a non-negative integer")
        rec = _good_nn()
        rec["topology"]["weights"] = "bogus"
        self.has(self.probs(rec), "topology.weights: unrecognised key")
        tree = ContractFunction._tree_record(layers=[{"weights": {"status": "not_recorded", "reason": "x"},
                                                     "bias": {"status": "not_recorded", "reason": "x"}}])
        self.has(self.probs(tree), "must be an empty list on a tree family")
        self.assertEqual(self.probs(_second_layer(_good_nn())), [])

    # Finding 6 (MINOR): spread and placement of the counts.
    def test_f6_counts_spread_and_order(self):
        self.has(self.probs(counts=[64] + [0] * 31), "first or last bin empty")
        const = {"count": 64, "mean": 0.1, "std": 0.0, "min": 0.1, "max": 0.1, "l2_norm": 0.8,
                 "bins": [-0.4 + i / 32 for i in range(33)], "counts": [64] + [0] * 31, "bins_note": "  "}
        p = self.probs(**const)
        self.has(p, "bins_note is not non-empty text")
        self.has(p, "does not contain the constant value")
        self.has(self.probs(std=1.9, l2_norm=(64 * 1.9 ** 2) ** 0.5), "std larger than (max - min) / 2")
        self.has(self.probs(min=1e-310, max=0.0, mean=0.0, std=0.0, l2_norm=0.0), "greater than max")


class S167aCacheFixes(O2Base):
    """s167a: attack s165d findings 1 and 8 over HTTP."""

    def test_f1_partial_v13_record_is_excluded_not_filled(self):
        rec = _second_layer(_good_nn())
        del rec["topology"]["layers"][1]["bias"]
        write_cache(self.cache, {("SYN_1", "neural_net"): rec},
                    manifest_tweak=lambda m: m.update(builder_script_sha256="d" * 64))
        self.assertEqual(self.index()["records"], [])
        ex = self.excluded("SYN_1", "neural_net")
        self.assertIn(o2v.CHECK_CONTRACT, ex["failed_checks"])
        self.assertIn("topology.layers[1].bias missing", ex["detail"])

    def test_f1_http_v13_contract_break_excluded(self):
        rec = _good_nn()
        rec["topology"]["layers"][1]["weights"]["l2_norm"] = 40.0
        write_cache(self.cache, {("SYN_1", "neural_net"): rec})
        self.assertIn("l2_norm^2", self.excluded("SYN_1", "neural_net")["detail"])

    def test_f3_http_large_finite_record_served(self):
        rec = ContractFunction._weights_record(ContractFunction(), mean=0.0, std=1e200, min=-1e200, max=1e200,
                                               l2_norm=8e200, bins=[-1e200 + i * (2e200 / 32) for i in range(33)],
                                               counts=[32] + [0] * 30 + [32])
        write_cache(self.cache, {("SYN_1", "neural_net"): rec})
        idx = self.index()
        self.assertEqual(idx["excluded"], [])
        self.assertEqual([r["trusted"] for r in idx["records"]], [True])

    def test_f8_directory_symlink_named_in_excluded(self):
        write_cache(self.cache, {("SYN_1", "neural_net"): _good_nn()})
        outside = os.path.join(self.tmp, "outside")
        os.makedirs(outside)
        with open(os.path.join(outside, "secret.json"), "w") as fh:
            fh.write("{}")
        os.symlink(outside, os.path.join(self.cache, "records", "SYN_1", "EVIL_LINK"))
        idx = self.index()
        self.assertIn("records/SYN_1/EVIL_LINK", [e["path"] for e in idx["excluded"]])
        self.assertNotIn("records/SYN_1/EVIL_LINK/secret.json", [e["path"] for e in idx["excluded"]])
        self.assertEqual(len(idx["records"]), 1)


class S169aServeFixes(O2Base):
    """s169a: tests for s168a findings 1-5 and 7 on serve.py (must fail before fix, pass after)."""

    def _wrec(self, **change):
        rec = ContractFunction._weights_record(ContractFunction(), **change)
        w = rec["topology"]["layers"][1]["weights"]
        if "std" not in change and w.get("counts") == [2] * 32:
            vals = [-1.0 + i * (2.0 / 63.0) for i in range(64)]
            s2 = sum(v * v for v in vals)
            w["std"] = (s2 / 64.0) ** 0.5
            w["l2_norm"] = s2 ** 0.5
        b = rec["topology"]["layers"][1]["bias"]
        bvals = [-1.0, -0.9, -0.84, -0.78, 0.78, 0.84, 0.9, 1.0]
        bs2 = sum(v * v for v in bvals)
        b["std"] = (bs2 / 8.0) ** 0.5
        b["l2_norm"] = bs2 ** 0.5
        return rec

    def test_f1_unverified_status_anywhere_never_trusted(self):
        r1 = self._wrec()
        r1["topology"] = {"status": "unverified", "reason": "bad", "layers": []}
        r2 = self._wrec()
        r2["experiment_id"] = "SYN_2"
        for m in r2["measurements"]:
            m["series_identity"]["fit_id"] = m["series_identity"]["fit_id"].replace("SYN_1", "SYN_2")
        r2["topology"]["layers"][1]["weights"] = {"value": None, "status": "unverified", "reason": "bad"}
        r3 = ContractFunction._tree_record()
        r3["experiment_id"] = "SYN_3"
        for m in r3["measurements"]:
            m["series_identity"]["fit_id"] = m["series_identity"]["fit_id"].replace("SYN_1", "SYN_3")
        r3["configuration"]["effective"] = {"value": None, "status": "unverified", "reason": "bad"}
        write_cache(self.cache, {("SYN_1", "neural_net"): r1, ("SYN_2", "neural_net"): r2, ("SYN_3", "catboost"): r3})
        idx = self.index()
        self.assertEqual(idx["records"], [])
        self.assertEqual(len(idx["excluded"]), 3)
        for exp, fam in (("SYN_1", "neural_net"), ("SYN_2", "neural_net"), ("SYN_3", "catboost")):
            ex = self.excluded(exp, fam)
            self.assertFalse(ex["trusted"])
            self.assertFalse(ex["original_verified"])

    def test_f1_weightless_nn_excluded(self):
        recs = {}
        for i, st in enumerate(("not_applicable", "not_recorded", "invalid", "recorded"), 1):
            exp = "SYN_%d" % i
            r = self._wrec()
            r["experiment_id"] = exp
            for m in r["measurements"]:
                m["series_identity"]["fit_id"] = m["series_identity"]["fit_id"].replace("SYN_1", exp)
            r["topology"] = {"status": st, "reason": "missing", "layers": []} if st != "recorded" else {
                "status": "recorded",
                "layers": [{"name": "input", "width": 89,
                            "weights": {"value": None, "status": "not_applicable", "reason": "input"},
                            "bias": {"value": None, "status": "not_applicable", "reason": "input"}}],
            }
            recs[(exp, "neural_net")] = r
        write_cache(self.cache, recs)
        idx = self.index()
        self.assertEqual(idx["records"], [])
        self.assertEqual(len(idx["excluded"]), 4)

    def test_f1_v13_stripped_record_excluded_not_backfilled(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "ex_tmp", os.path.join(CONSOLE, "ingest", "extract_step5.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        v13_sha = mod.extractor_identity()["script_sha256"]
        v13_tree = ContractFunction._tree_record()
        v13_tree["provenance"]["extractor"] = {"script": mod.SCRIPT_REL, "git_commit": "0" * 40,
                                               "script_sha256": v13_sha}
        del v13_tree["topology"]["weights"]
        v13_nn = self._wrec()
        v13_nn["provenance"]["extractor"] = {"script": mod.SCRIPT_REL, "git_commit": "0" * 40,
                                             "script_sha256": v13_sha}
        del v13_nn["topology"]["layers"][1]["weights"]
        del v13_nn["topology"]["layers"][1]["bias"]
        write_cache(self.cache, {("SYN_1", "catboost"): v13_tree, ("SYN_1", "neural_net"): v13_nn},
                    manifest_tweak=lambda m: m.update(builder_script_sha256=v13_sha))
        idx = self.index()
        self.assertEqual(idx["records"], [])
        for fam in ("catboost", "neural_net"):      # these two records carry no contract_version
            self.assertEqual(self.excluded("SYN_1", fam)["failed_checks"], [o2v.CHECK_VERSION])

    def test_f1_duplicate_manifest_entry_never_trusted(self):
        write_cache(self.cache, {("SYN_1", "catboost"): ContractFunction._tree_record()},
                    manifest_tweak=lambda m: m["records"].append(dict(m["records"][0])))
        idx = self.index()
        self.assertEqual(idx["records"], [])
        ex = self.excluded("SYN_1", "catboost")
        self.assertIn("listed twice", ex["detail"])
        _, rbody = self.get("/api/o2/record/SYN_1/catboost")
        self.assertEqual(rbody["states"], ["excluded"])
        self.assertIs(rbody.get("trusted"), False)

    def test_f1_single_verdict_function(self):
        man = {"schema_version": "o2.v1", "contract_version": "o2.v1.3", "built_at": "2026-12-08T00:00:00Z",
               "builder": "test", "records": [],
               "source_manifest": {"name": o2v.CONTRACT_MANIFEST_NAME, "sha256": o2v.CONTRACT_MANIFEST_SHA256,
                                   "matches_contract": True}}
        rec = self._wrec()
        self.assertEqual(o2v.verdict(rec, "SYN_1", "neural_net", man), [])
        rec["topology"]["layers"][1]["bias"] = {"value": None, "status": "unverified", "reason": "bad"}
        self.assertEqual([c for c, _code, _d in o2v.verdict(rec, "SYN_1", "neural_net", man)], [o2v.CHECK_ORIGINAL])
        for nothing in (None, {}, [], "x"):
            self.assertTrue(o2v.verdict(nothing, "SYN_1", "neural_net", man))

    def test_f2_honest_saved_state_disclaimers_pass(self):
        honest = [
            "best_model.pth: checkpoint tensor network.0.weight; one snapshot, not a history, saved state only",
            "best_model.pth: checkpoint tensor network.0.weight, without gradients, saved state only",
            "best_model.pth: checkpoint tensor network.0.weight; no optimizer state, saved state only",
            "best_model.pth: checkpoint tensor network.0.weight, saved state only; no history recorded",
            "best_model.pth: checkpoint tensor network.0.weight, saved state only; single snapshot",
            "best_model.pth: checkpoint tensor network.0.weight, saved state only; non-evolutionary export",
        ]
        for src in honest:
            self.assertEqual(o2v.record_problems(self._wrec(source=src)), [], src)

    def test_f3_huge_count_no_overflow_and_popoviciu_rounding_passes(self):
        r_huge = self._wrec(count=10**400, counts=[10**400] + [0] * 31, mean=0.0, std=1.0, l2_norm=1.0)
        probs = o2v.record_problems(r_huge)
        self.assertTrue(probs)
        import numpy as np
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "ex_tmp2", os.path.join(CONSOLE, "ingest", "extract_step5.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        eps = np.finfo(np.float64).eps
        arr99 = np.array([1.0, 1.0 + 99 * eps], dtype=np.float64)
        st99 = mod.tensor_stats(arr99, "network.0.weight")
        wb99 = mod.weight_block({"network.0.weight": st99}, "network.0.weight", "best_model.pth")
        self.assertEqual(wb99["status"], "recorded", wb99.get("reason"))

    def test_f4_topology_structural_invariants_refused(self):
        r_cap = self._wrec()
        r_cap["topology"]["layers"][0]["name"] = "Input"
        self.assertTrue(o2v.record_problems(r_cap))
        r_rev = _second_layer(self._wrec())
        r_rev["topology"]["layers"].reverse()
        self.assertTrue(o2v.record_problems(r_rev))
        r_tw = self._wrec()
        r_tw["topology"]["weights"] = {"value": None, "status": "not_applicable", "reason": "fake"}
        self.assertTrue(o2v.record_problems(r_tw))
        r_tree = ContractFunction._tree_record(status="recorded")
        self.assertTrue(o2v.record_problems(r_tree))

    def test_f5_counts_bounds_and_bhatia_davis_refused(self):
        p1 = o2v.record_problems(self._wrec(
            counts=[1] + [0] * 30 + [63], mean=-0.9, std=0.2, l2_norm=8.0 * (0.04 + 0.81) ** 0.5))
        self.assertTrue(p1)
        p2 = o2v.record_problems(self._wrec(
            counts=[32] + [0] * 30 + [32], mean=0.0, std=0.001, l2_norm=0.008))
        self.assertTrue(p2)
        p3 = o2v.record_problems(self._wrec(
            mean=0.9, std=0.95, l2_norm=8.0 * (0.9 ** 2 + 0.95 ** 2) ** 0.5))
        self.assertTrue(p3)

    def test_f7_excluded_reports_original_verified_false_with_contract_fail(self):
        rec = self._wrec()
        rec["provenance"]["original_verified"] = False
        rec["provenance"]["original_artifacts"][0]["trust_anchor"].update(match=False, reason="bad sha")
        del rec["topology"]["layers"][1]["weights"]
        write_cache(self.cache, {("SYN_1", "neural_net"): rec})
        ex_ent = self.excluded("SYN_1", "neural_net")
        self.assertFalse(ex_ent["original_verified"])
        self.assertEqual(ex_ent["original_check"], "evaluated")
        self.assertEqual(ex_ent["failed_checks"], [o2v.CHECK_CONTRACT, o2v.CHECK_ORIGINAL])


class S172aExactSchemaAndServeFixes(O2Base):
    """s172a: exact-match schema contract enforcement & fixes for all s171a serve findings."""

    @staticmethod
    def _nn(**change):
        return ContractFunction._weights_record(ContractFunction(), **change)

    def test_s171a_f1a_non_input_not_applicable_refused_over_http(self):
        na = {"value": None, "status": "not_applicable", "reason": "fake"}
        for idx, k in ((1, "weights"), (1, "bias"), (2, "weights"), (2, "bias")):
            rec = self._nn()
            rec["topology"]["layers"][idx][k] = dict(na)
            probs = o2v.record_problems(rec, "SYN_1", "neural_net")
            self.assertTrue(any("is invalid on a layer with weights" in p for p in probs), (idx, k, probs))
            write_cache(self.cache, {("SYN_1", "neural_net"): rec})
            ci = self.index()
            self.assertEqual(ci["records"], [], (idx, k, ci))
            self.assertEqual(len(ci["excluded"]), 1)
            code, body = self.get("/api/o2/record/SYN_1/neural_net")
            self.assertEqual((code, body["states"], body["trusted"]), (200, ["excluded"], False))

    def test_s171a_f1b_nn_topology_layout_and_shape_enforced(self):
        bad_cases = []
        r = self._nn()
        r["topology"] = {"status": "not_recorded", "reason": "missing", "layers": [
            dict(r["topology"]["layers"][1], weights={"value": None, "status": "not_recorded", "reason": "x"},
                 bias={"value": None, "status": "not_recorded", "reason": "x"})]}
        bad_cases.append(("nn_topo_not_recorded", r))

        r = self._nn(); del r["topology"]["layers"][1]["width"]
        bad_cases.append(("layer_missing_width", r))

        r = self._nn(); r["topology"]["layers"][2]["name"] = "Output"
        bad_cases.append(("uppercase_Output", r))

        r = self._nn(); r["topology"]["layers"][2]["in_width"] = 999
        bad_cases.append(("broken_in_width_chain", r))

        r = self._nn()
        r["topology"]["layers"][2]["in_width"] = 999
        r["topology"]["layers"][2]["weights"] = {"value": None, "status": "not_recorded", "reason": "missing"}
        bad_cases.append(("broken_in_width_chain_unmasked", r))

        r = self._nn(); r["topology"]["layers"][1]["width"] = 0
        bad_cases.append(("zero_width_recorded_topo", r))

        r = self._nn(); r["topology"]["layers"][1]["weights"]["shape"] = {"evil": [1, 2]}
        bad_cases.append(("bogus_weight_shape_dict", r))

        r = self._nn(); r["topology"]["layers"][1]["weights"]["shape"] = [64]
        bad_cases.append(("non_2d_weight_shape", r))

        r = self._nn(); r["topology"]["layers"][1]["bias"]["shape"] = [2, 4]
        bad_cases.append(("non_1d_bias_shape", r))

        r = self._nn(); r["topology"]["layers"][1]["weights"]["shape"] = [999, 999]
        bad_cases.append(("weight_shape_product_mismatch", r))

        # The contract does not list in_width, state_dict_index or shape: absent they are worked out from the
        # tensors, and then they must still fit.
        r = self._nn()
        for k in ("in_width", "state_dict_index"):
            del r["topology"]["layers"][1][k]
        del r["topology"]["layers"][1]["weights"]["shape"]
        self.assertEqual(o2v.record_problems(r, "SYN_1", "neural_net"), [])
        r["topology"]["layers"][0]["width"] = 9
        bad_cases.append(("derived_chain_broken", r))

        for label, bad in bad_cases:
            self.assertTrue(o2v.record_problems(bad, "SYN_1", "neural_net"), label)
            write_cache(self.cache, {("SYN_1", "neural_net"): bad})
            idx = self.index()
            self.assertEqual(idx["records"], [], label)
            self.assertEqual(len(idx["excluded"]), 1, label)

        # Invalid topology carrying 0-width layer is accepted iff configuration.effective is not recorded
        r_inv = self._nn()
        r_inv["topology"]["status"] = "invalid"
        r_inv["topology"]["reason"] = "zero width layer"
        r_inv["topology"]["layers"][1]["width"] = 0
        r_inv["topology"]["layers"][1]["weights"] = {
            "value": None, "status": "invalid", "source": "ck", "reason": "zero elements",
            "tensor_key": "network.0.weight", "shape": [0, 8], "dtype": "float32", "count": 0, "nonfinite_count": 0}
        r_inv["topology"]["layers"][1]["bias"] = {
            "value": None, "status": "invalid", "source": "ck", "reason": "zero elements",
            "tensor_key": "network.0.bias", "shape": [0], "dtype": "float32", "count": 0, "nonfinite_count": 0}
        r_inv["topology"]["layers"][2]["in_width"] = 0
        r_inv["topology"]["layers"][2]["weights"] = {
            "value": None, "status": "invalid", "source": "ck", "reason": "zero elements",
            "tensor_key": "network.4.weight", "shape": [1, 0], "dtype": "float32", "count": 0, "nonfinite_count": 0}
        r_inv["configuration"]["effective"] = {"value": None, "status": "invalid", "reason": "zero width"}
        self.assertEqual(o2v.record_problems(r_inv, "SYN_1", "neural_net"), [])
        r_inv["configuration"]["effective"] = {"value": {"hidden_dims": [0]}, "status": "recorded", "source": "x"}
        self.assertTrue(o2v.record_problems(r_inv, "SYN_1", "neural_net"))

    def test_s171a_f1c_unknown_versions_refused_and_never_backfilled(self):
        tree_stripped = ContractFunction._tree_record()
        del tree_stripped["topology"]["weights"]
        for ver in ("o2.v1.4", "o2.v2", "unknown"):
            write_cache(self.cache, {("SYN_1", "catboost"): tree_stripped},
                        manifest_tweak=lambda m, v=ver: m.update(contract_version=v, builder_script_sha256="a" * 64))
            idx = self.index()
            self.assertEqual(idx["records"], [], ver)
            self.assertEqual(len(idx["excluded"]), 1, ver)
            self.assertIn(ver, self.excluded("SYN_1", "catboost")["detail"])
            # Even an otherwise valid record under an unknown manifest contract_version is refused.
            write_cache(self.cache, {("SYN_1", "catboost"): ContractFunction._tree_record()},
                        manifest_tweak=lambda m, v=ver: m.update(contract_version=v))
            self.assertEqual(self.index()["records"], [], ver)
        bad_ext = ContractFunction._tree_record()
        bad_ext["provenance"]["extractor"]["contract_version"] = "o2.v1.4"
        self.assertTrue(o2v.record_problems(bad_ext, "SYN_1", "catboost"))

    def test_s171a_f1d_filled_by_spoof_refused(self):
        spoof = self._nn()
        spoof["topology"]["layers"][1]["weights"] = {
            "value": None, "status": "not_recorded", "reason": "x", "filled_by": "serve.py"}
        write_cache(self.cache, {("SYN_1", "neural_net"): spoof})
        self.assertIn("filled_by: unrecognised key", self.excluded("SYN_1", "neural_net")["detail"])

    def test_wording_neither_earns_nor_loses_trust(self):
        for txt in ("saved state only (not a history)", "weights per: epoch", "WEIGHTHISTORY", "is it saved state only?"):
            for k in ("source", "scope"):
                self.assertEqual(o2v.record_problems(self._nn(**{k: txt})), [], txt)

    def test_s172a_exact_schema_unrecognised_keys_and_types_refused(self):
        mutations = [
            lambda r: r.update(unexpected_top=1),
            lambda r: r["source_identity"].update(unexpected_sid=1),
            lambda r: r["source_identity"].update(checkpoint_file="wrong.bin"),
            lambda r: r["data_identity"].update(unexpected_did=1),
            lambda r: r["data_identity"].update(training_window={"value": None, "status": "invalid", "reason": "bad",
                                                                 "extra": 1}),
            lambda r: r["time"].update(unexpected_time=1),
            lambda r: r["provenance"].update(unexpected_prov=1),
            lambda r: r["provenance"]["original_artifacts"][0].update(unexpected_art=1),
            lambda r: r["provenance"]["original_artifacts"][0]["trust_anchor"].update(unexpected_ta=1),
            lambda r: r["provenance"]["extractor"].update(unexpected_ext=1),
            lambda r: r["configuration"].update(unexpected_cfg=1),
            lambda r: r["configuration"]["selected"].update(unexpected_sel=1),
            lambda r: r["topology"].update(unexpected_topo=1),
            lambda r: r["topology"]["layers"][0].update(unexpected_l0=1),
            lambda r: r["topology"]["layers"][1].update(unexpected_l1=1),
            lambda r: r["topology"]["layers"][1]["weights"].update(unexpected_wb=1),
            lambda r: r["measurements"][0].update(unexpected_meas=1),
            lambda r: r["measurements"][0]["series_identity"].update(unexpected_msid=1),
            lambda r: r["measurements"][0]["points"][0].update(unexpected_pt=1),
            lambda r: r["missing"][0].update(unexpected_miss=1),
        ]
        for i, mut in enumerate(mutations):
            rec = self._nn()
            mut(rec)
            probs = o2v.record_problems(rec, "SYN_1", "neural_net")
            self.assertTrue(probs, "mutation %d accepted" % i)
            self.assertTrue(any("unrecognised" in p or "wrong" in p or "unexpected" in p or "checkpoint_file" in p
                                or "invalid" in p for p in probs), (i, probs))
        write_cache(self.cache, {("SYN_1", "neural_net"): self._nn()},
                    manifest_tweak=lambda m: m.update(unexpected_man=1))
        self.assertEqual(self.index()["records"], [])
        self.assertIn("unrecognised", self.excluded("SYN_1", "neural_net")["detail"])


if __name__ == "__main__":
    unittest.main()
