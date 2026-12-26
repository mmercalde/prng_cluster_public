"""Observation Console O2, lane T, items T1/T2 (s157c): extractor and copy script.

Every source tree here is SYNTHETIC, built in a temp folder by this file. The NN checkpoint is a
small hand-made state_dict saved with torch.save (no training). The CatBoost loader is replaced by a
fake module for the stage-separation tests (no model is fitted). Real-data checks against the eleven
experiments are in the s157c report, not here.
Run (VM101): ~/venvs/torch/bin/python3 -m pytest tests/test_console_o2_ingest.py -q
"""
import hashlib
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INGEST = os.path.join(ROOT, "observation_console", "ingest")
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, INGEST)
sys.path.insert(0, os.path.join(ROOT, "observation_console"))
import extract_step5 as ex  # noqa: E402
import serve  # noqa: E402
import o2_validate as o2v  # noqa: E402  (one module object, shared by the extractor, the server and this test)
import test_console_o2_serve as ts  # noqa: E402  (record builder and cache writer)

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None
try:
    import torch
    REAL_TORCH = True
except ImportError:
    torch = None
    REAL_TORCH = False


class NpTensor:
    """s167a (attack s165d finding 2): a numpy array with the few tensor methods the extractor and these tests
    call (detach/to/double/reshape/numpy, shape, dtype). The extractor reads tensors by duck typing, so its
    statistics, histogram and contract gate run on this exactly as on a torch tensor."""

    def __init__(self, a):
        self.a = np.asarray(a)

    shape = property(lambda self: self.a.shape)
    dtype = property(lambda self: self.a.dtype)

    def detach(self):
        return self

    def to(self, *_a, **_k):
        return self

    def double(self):
        return NpTensor(self.a.astype(np.float64))

    def reshape(self, *s):
        return NpTensor(self.a.reshape(*s))

    def numpy(self):
        return self.a

    def clone(self):
        return NpTensor(self.a.copy())

    def dim(self):
        return self.a.ndim

    def __getitem__(self, i):
        return self.a[i]

    def __setitem__(self, i, v):
        self.a[i] = v


class _NpGenerator:
    def manual_seed(self, n):
        self.rng = np.random.default_rng(n)
        return self


def _np_torch():
    """The torch calls this file and load_nn_checkpoint make, backed by numpy and pickle (own synthetic bytes
    only). Used when torch is not installed; the one test that needs torch's weights_only refusal is skipped."""
    import contextlib
    return types.SimpleNamespace(
        zeros=lambda *s: NpTensor(np.zeros(s, np.float32)), ones=lambda *s: NpTensor(np.ones(s, np.float32)),
        full=lambda s, v: NpTensor(np.full(s, v, np.float32)),
        tensor=lambda v, dtype=None: NpTensor(np.array(v, dtype=dtype or (np.int64 if isinstance(v, int)
                                                                           else np.float32))),
        float64=np.float64, Generator=_NpGenerator,
        randn=lambda shape, generator: NpTensor(generator.rng.standard_normal(tuple(shape)).astype(np.float32)),
        save=lambda obj, buf: pickle.dump(obj, buf),
        load=lambda f, map_location=None, weights_only=None: pickle.load(f),
        serialization=types.SimpleNamespace(safe_globals=lambda allow: contextlib.nullcontext()))


if torch is None and np is not None:
    torch = _np_torch()

EXP = "POST_1"
FOLDER = "/mnt/scratch/step5_replicates_20261208/POST_1"
PRE_EXP = "PRE_1"
PRE_FOLDER = "/mnt/scratch/step5_replicates_20261208/PRE_1"
STAGE = "diagnostics_outputs/s5-20261208T000000Z-synthetic"
ARCH = "models/reinforcement/compare_models/S88_20261208_000000"
POST_COMMIT = "6b7f2c3efc2b7a670fd1014254170248a39bebad"
PRE_COMMIT = "75b4e8ceb8c996005b9f49673eb19a75d54b96c4"


def nn_checkpoint(widths=(5, 4), n_in=3, hidden_key=None, dropout=0.25, tweak=None):
    sd = {}
    prev, idx = n_in, 0
    for w in widths:
        sd["network.%d.weight" % idx] = torch.zeros(w, prev)
        sd["network.%d.bias" % idx] = torch.zeros(w)
        sd["network.%d.weight" % (idx + 1)] = torch.ones(w)
        sd["network.%d.bias" % (idx + 1)] = torch.zeros(w)
        sd["network.%d.running_mean" % (idx + 1)] = torch.zeros(w)
        sd["network.%d.running_var" % (idx + 1)] = torch.ones(w)
        sd["network.%d.num_batches_tracked" % (idx + 1)] = torch.tensor(3)
        prev, idx = w, idx + 4
    sd["network.%d.weight" % idx] = torch.zeros(1, prev)
    sd["network.%d.bias" % idx] = torch.zeros(1)
    if tweak:
        tweak(sd)
    ck = {"state_dict": sd, "feature_count": n_in, "hidden_layers": list(hidden_key or widths),
          "dropout": dropout, "best_epoch": 7, "normalize_features": True, "use_leaky_relu": True,
          "y_mean": 0.2, "y_std": 0.01, "scaler_mean": np.zeros(n_in, dtype=np.float32),
          "scaler_scale": np.ones(n_in, dtype=np.float32)}
    buf = io.BytesIO()
    torch.save(ck, buf)
    return buf.getvalue()


def diag(family, ck_sha=None):
    rows = [{"round": r, "train_loss": 0.9 + r / 100, "val_loss": 0.95} for r in range(10, 20)]
    if family == "neural_net":
        for r in rows:
            r["learning_rate"] = 0.001
    rows[3]["val_loss"] = float("nan")
    d = {"status": "complete", "model_type": family, "round_data_truncated": True, "round_index_base": 0,
         "round_data_sample": rows,
         "training_summary": {"rounds_captured": 20, "final_train_loss": 0.91, "final_val_loss": 0.95,
                              "best_val_loss": 0.94, "best_val_round": 6, "overfit_gap": 0.04},
         "diagnosis": {"severity": "ok", "issues": [], "suggested_fixes": [], "confidence": 0.9},
         "unused_features": {"rule": "importance == 0", "columns": 3, "pct": 33.3, "by_class": {}},
         "column_classes": {"rows": 10, "computed_from": "training_matrix", "counts": {"local": 3}}}
    if family == "neural_net":
        d["model_specific"] = {"gradient_health": {"vanishing": False, "exploding": False, "dead_neuron_pct": 0.0},
                               "layer_health": {"network.0": {"dead_pct": 0.0, "gradient_norm": 0.1}}}
    elif family == "lightgbm":
        d["model_specific"] = {"early_stopping_triggered": True, "best_iteration": 0}
        d["training_summary"]["best_val_round_number"] = 6
    elif family == "xgboost":
        d["model_specific"] = {"early_stopping_triggered": False, "best_iteration": None}
    else:
        d["model_specific"] = {"early_stopping_triggered": True, "best_iteration": 6}
    if ck_sha:
        d["checkpoint_sha256"] = ck_sha
    return (json.dumps(d).replace("NaN", "NaN") + "\n").encode()


LGB_TEXT = (b"tree\nversion=v4\nnum_class=1\n\nTree=0\nnum_leaves=2\n\nTree=1\nnum_leaves=2\n\n"
            b"end of trees\n\nparameters:\n[boosting: gbdt]\n[objective: regression]\n[num_iterations: 2]\n"
            b"[learning_rate: 0.0102338]\n[max_depth: 11]\n[bagging_fraction: 0.655525]\n[bagging_freq: 0]\n"
            b"[feature_fraction: 0.8]\n[seed: 42]\nend of parameters\n")
XGB_JSON = json.dumps({"version": [3, 0, 4], "learner": {
    "learner_model_param": {"base_score": "2.1E-1", "num_feature": "3"}, "objective": {"name": "reg:squarederror"},
    "gradient_booster": {"name": "gbtree", "model": {"gbtree_model_param": {"num_trees": "4",
                                                                           "num_parallel_tree": "1"}}}}}).encode()
CBM = b"SYNTHETIC-CBM-BYTES"


class FakeCatBoostModel:
    def load_model(self, fname=None, format="cbm", stream=None, blob=None):
        assert blob == CBM
        self.tree_count_ = 195

    def get_all_params(self):
        return {"iterations": 200, "depth": 8, "learning_rate": 0.05, "loss_function": "RMSE", "random_seed": 42}

    def get_best_iteration(self):
        return 194


FAKE_CATBOOST = types.SimpleNamespace(CatBoost=FakeCatBoostModel, __version__="fake")


class Tree:
    """A synthetic experiment tree under a temp source root, plus a sha256 manifest."""

    def __init__(self, root, exp=EXP, folder=FOLDER, commit=POST_COMMIT, pre=False):
        self.root, self.folder, self.files = root, folder, {}
        base = folder + "/repo"
        hp = {"neural_net": {"n_layers": 2, "layer_0": 9, "layer_1": 7, "dropout": 0.25, "learning_rate": 0.001},
              "catboost": {"iterations": 362, "depth": 8, "learning_rate": 0.02},
              "lightgbm": {"n_estimators": 2, "max_depth": 11, "learning_rate": 0.0102338, "subsample": 0.65},
              "xgboost": {"n_estimators": 4, "max_depth": 5}}
        cks = {"neural_net": nn_checkpoint() if torch else b"", "catboost": CBM, "lightgbm": LGB_TEXT,
               "xgboost": XGB_JSON}
        log = ("=== POST 1 start 2026-12-08T17:50:24Z commit=%s split_seed=%s\n"
               % (commit, "<none>" if pre else "1")).encode()
        self.put(folder + "/logs/step5.log", log)
        for fam, ck_name in ex.CHECKPOINT.items():
            ck = cks[fam]
            sha = hashlib.sha256(ck).hexdigest()
            d = diag(fam, sha if fam == "neural_net" else None)
            S = "%s/%s/cmp-%s" % (base, STAGE, fam)
            A = "%s/%s/%s" % (base, ARCH, fam)
            self.put(S + "/" + ck_name, ck)
            self.put(S + "/%s_diagnostics.json" % fam, d)
            self.put(S + "/identity.json", json.dumps({
                "checkpoint_file": ck_name, "checkpoint_sha256": sha, "model_type": fam,
                "report_sha256": hashlib.sha256(d).hexdigest(), "published_at": "2026-12-08T17:58:24Z",
                "run_id": "s5-synthetic", "model_id": "cmp-" + fam}).encode())
            side = {"model_type": fam, "hyperparameters": hp[fam], "feature_schema": {"feature_count": 3},
                    "data_context": {"training_input": {"file_sha256": "5" * 64}, "survivor_source": {"survivor_count": 10}},
                    "training_metrics": {"r2": 0.01, "val_mae": 0.002, "train_mae": 0.002, "test_mae": 0.0},
                    "training_info": {"started_at": "2026-12-08T09:50:42"},
                    "step5_identity": {"checkpoint_sha256": sha}}
            if not pre:
                side["step5_split"] = {"seed": 1, "seed_source": "cli", "n_total": 10, "n_test": 2,
                                       "permutation_sha256": "a" * 64}
                if fam != "xgboost":
                    # s177a: match is true, so the settings handed over are the ones the stub model files hold.
                    chosen = {"neural_net": {"hidden_layers": [5, 4], "dropout": 0.25},
                              "catboost": {"iterations": 200, "depth": 8, "learning_rate": 0.05},
                              "lightgbm": dict(hp["lightgbm"], subsample=0.655525)}[fam]
                    side["final_fit_settings"] = {"chosen": chosen, "built_with": dict(chosen, extra=None),
                                                  "match": True}
            self.put(A + "/best_model.meta.json", json.dumps(side).encode())
            self.put(A + "/" + ck_name, ck)

    def put(self, path, data):
        local = os.path.join(self.root, path.lstrip("/"))
        os.makedirs(os.path.dirname(local), exist_ok=True)
        with open(local, "wb") as fh:
            fh.write(data)
        self.files[path] = data

    def manifest(self, path, skip=()):
        lines = ["%s  %s\n" % (hashlib.sha256(d).hexdigest(), p.lstrip("/"))
                 for p, d in sorted(self.files.items()) if p not in skip]
        data = "".join(lines).encode()
        with open(path, "wb") as fh:
            fh.write(data)
        return hashlib.sha256(data).hexdigest()

    def stage(self, fam, name):
        return "%s/repo/%s/cmp-%s/%s" % (self.folder, STAGE, fam, name)

    def arch(self, fam, name):
        return "%s/repo/%s/%s/%s" % (self.folder, ARCH, fam, name)


@unittest.skipIf(np is None, "needs numpy (torch is optional: NpTensor stands in, s167a)")
class ExtractorCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="s157c_ingest_")
        self.src = os.path.join(self.tmp, "src")
        self.out = os.path.join(self.tmp, "out")
        self.man = os.path.join(self.tmp, "SUMS.txt")
        self._lib = ex._lib
        ex._lib = lambda name: (FAKE_CATBOOST if name == "catboost" else
                                torch if name == "torch" and not REAL_TORCH else self._lib(name))
        # The extractor has no command-line anchor; a synthetic tree is anchored by patching the validator's
        # contract constant, which the extractor and the server both read.
        self._contract_anchor = o2v.CONTRACT_MANIFEST_SHA256

    def tearDown(self):
        ex._lib = self._lib
        o2v.CONTRACT_MANIFEST_SHA256 = self._contract_anchor
        shutil.rmtree(self.tmp)

    def extract(self, sha, only=EXP, extra=()):
        o2v.CONTRACT_MANIFEST_SHA256 = sha
        argv = ["--manifest", self.man, "--source-root", self.src,
                "--out", self.out, "--only", only, "--replace"] + list(extra)
        buf = io.StringIO()
        old = sys.stdout
        sys.stdout = buf
        try:
            rc = ex.main(argv)
        finally:
            sys.stdout = old
        self.log = buf.getvalue()
        return rc

    def rec(self, fam, exp=EXP):
        with open(os.path.join(self.out, "records", exp, fam + ".json")) as fh:
            return json.load(fh)


class Verified(ExtractorCase):
    def test_all_four_verified_and_contract_clean(self):
        t = Tree(self.src)
        rc = self.extract(t.manifest(self.man))
        self.assertEqual(rc, 0, self.log)
        for fam in ex.FAMILIES:
            r = self.rec(fam)
            self.assertEqual(o2v.record_problems(r, EXP, fam), [])
            self.assertTrue(r["provenance"]["original_verified"])
            self.assertTrue(r["provenance"]["identity_consistent"])
            roles = sorted(a["role"] for a in r["provenance"]["original_artifacts"])
            self.assertEqual(roles, ["archived_checkpoint", "chapter14_report", "checkpoint", "run_log",
                                     "sidecar", "stage_identity"])
            for a in r["provenance"]["original_artifacts"]:
                self.assertTrue(a["source_path"].startswith(FOLDER), a["source_path"])  # original path, not copy
                self.assertEqual(a["trust_anchor"]["listed_sha256"], a["sha256"])
            self.assertEqual(r["classification"], "historical")
            self.assertEqual(r["source_identity"]["code_label"], "POST")
            self.assertEqual(r["source_identity"]["split_seed"]["value"], 1)

    def test_cache_manifest_and_sums(self):
        t = Tree(self.src)
        self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)
        with open(os.path.join(self.out, "cache_manifest.json"), "rb") as fh:
            mb = fh.read()
        man = json.loads(mb)
        self.assertEqual(man["schema_version"], "o2.v1")
        self.assertEqual(len(man["records"]), 4)
        for e in man["records"]:
            with open(os.path.join(self.out, e["path"]), "rb") as fh:
                d = fh.read()
            self.assertEqual((hashlib.sha256(d).hexdigest(), len(d)), (e["sha256"], e["bytes"]))
        with open(os.path.join(self.out, "cache_manifest.json.sha256")) as fh:
            self.assertEqual(fh.read().split()[0], hashlib.sha256(mb).hexdigest())
        sums = subprocess.run(["sha256sum", "-c", "--strict", "--quiet", "SHA256SUMS"], cwd=self.out,
                              capture_output=True, text=True)
        self.assertEqual(sums.returncode, 0, sums.stdout + sums.stderr)

    def test_refuses_to_overwrite_without_replace(self):
        t = Tree(self.src)
        sha = t.manifest(self.man)
        self.assertEqual(self.extract(sha), 0)
        argv = ["--manifest", self.man, "--source-root", self.src,
                "--out", self.out, "--only", EXP]
        self.assertEqual(ex.main(argv), 2)


class Unverified(ExtractorCase):
    def test_changed_file_kept_but_marked(self):
        t = Tree(self.src)
        sha = t.manifest(self.man)
        with open(os.path.join(self.src, t.stage("catboost", "catboost_diagnostics.json").lstrip("/")), "ab") as fh:
            fh.write(b" ")
        self.assertEqual(self.extract(sha), 0, self.log)
        r = self.rec("catboost")
        self.assertFalse(r["provenance"]["original_verified"])
        bad = [a for a in r["provenance"]["original_artifacts"] if not a["trust_anchor"]["match"]]
        self.assertEqual([a["role"] for a in bad], ["chapter14_report"])
        self.assertEqual(bad[0]["trust_anchor"]["reason"], "sha256 differs from the manifest")
        self.assertTrue(self.rec("lightgbm")["provenance"]["original_verified"])

    def test_unlisted_file(self):
        t = Tree(self.src)
        sha = t.manifest(self.man, skip=(t.arch("xgboost", "best_model.meta.json"),))
        self.assertEqual(self.extract(sha), 0, self.log)
        r = self.rec("xgboost")
        self.assertFalse(r["provenance"]["original_verified"])
        self.assertIn("not listed", json.dumps(r["provenance"]["original_artifacts"]))

    def test_manifest_hash_differs_from_contract(self):
        t = Tree(self.src)
        t.manifest(self.man)
        self.assertEqual(self.extract("0" * 64), 0, self.log)
        self.assertIn("WARNING: manifest sha256", self.log)
        for fam in ex.FAMILIES:
            self.assertFalse(self.rec(fam)["provenance"]["original_verified"])

    def test_identity_mismatch(self):
        t = Tree(self.src)
        t.put(t.arch("lightgbm", "best_model.txt"), LGB_TEXT + b"\n")
        sha = t.manifest(self.man)
        self.assertEqual(self.extract(sha), 0, self.log)
        r = self.rec("lightgbm")
        self.assertTrue(r["provenance"]["original_verified"])
        self.assertFalse(r["provenance"]["identity_consistent"])
        self.assertEqual([c["check"] for c in r["provenance"]["identity_checks"] if not c["ok"]],
                         ["archived checkpoint == stage checkpoint"])

    def test_served_exclusion_end_to_end(self):
        t = Tree(self.src)
        sha = t.manifest(self.man)
        with open(os.path.join(self.src, t.stage("catboost", "identity.json").lstrip("/")), "ab") as fh:
            fh.write(b"\n")
        self.assertEqual(self.extract(sha), 0, self.log)
        old = serve.O2_CACHE_DIR
        serve.O2_CACHE_DIR = self.out
        try:
            st = serve.o2_load_cache()
        finally:
            serve.O2_CACHE_DIR = old
        self.assertEqual(sorted(f for (_, f) in st["trusted"]), ["lightgbm", "neural_net", "xgboost"])
        self.assertEqual([(e["family"], e["failed_checks"]) for e in st["excluded"]],
                         [("catboost", [o2v.CHECK_ORIGINAL])])


class Stages(ExtractorCase):
    def test_pre_catboost_selected_vs_effective(self):
        t = Tree(self.src, exp=PRE_EXP, folder=PRE_FOLDER, commit=PRE_COMMIT, pre=True)
        self.assertEqual(self.extract(t.manifest(self.man), only=PRE_EXP), 0, self.log)
        r = self.rec("catboost", PRE_EXP)
        c = r["configuration"]
        self.assertEqual(r["source_identity"]["code_label"], "PRE")
        self.assertEqual((c["selected"]["value"]["iterations"], c["selected"]["value"]["depth"]), (362, 8))
        self.assertEqual(c["configured"]["status"], "not_recorded")
        self.assertIsNone(c["configured"]["value"])
        self.assertEqual((c["effective"]["value"]["iterations"], c["effective"]["value"]["depth"]), (200, 8))
        self.assertEqual(c["retained"]["value"]["tree_count"], 195)
        self.assertNotIn("cross_check", c["effective"])  # PRE has no built_with: nothing invented
        self.assertEqual(r["source_identity"]["split_seed"]["status"], "not_recorded")
        self.assertIn("split_seed=<none>", r["source_identity"]["split_seed"]["reason"])
        self.assertIn("chosen_vs_built_record", [m["name"] for m in r["missing"]])

    def test_post_configured_from_final_fit_settings(self):
        t = Tree(self.src)
        self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)
        c = self.rec("catboost")["configuration"]
        self.assertEqual(c["selected"]["value"]["iterations"], 362)   # Optuna's choice, never copied onward
        self.assertEqual(c["configured"]["value"], {"iterations": 200, "depth": 8, "learning_rate": 0.05})
        self.assertIn("final_fit_settings.chosen", c["configured"]["source"])
        self.assertEqual(c["effective"]["value"]["iterations"], 200)  # from the model, not from the sidecar
        self.assertEqual(c["effective"]["cross_check"]["built_with"], {"iterations": 200, "depth": 8,
                                                                       "learning_rate": 0.05})

    def test_nn_topology_from_tensor_shapes(self):
        t = Tree(self.src)
        t.put(t.stage("neural_net", "best_model.pth"), nn_checkpoint(widths=(5, 4), hidden_key=(9, 7)))
        t.put(t.arch("neural_net", "best_model.pth"), t.files[t.stage("neural_net", "best_model.pth")])
        # keep the identity bindings consistent with the new checkpoint
        sha = hashlib.sha256(t.files[t.stage("neural_net", "best_model.pth")]).hexdigest()
        d = diag("neural_net", sha)
        t.put(t.stage("neural_net", "neural_net_diagnostics.json"), d)
        idj = json.loads(t.files[t.stage("neural_net", "identity.json")])
        idj.update(checkpoint_sha256=sha, report_sha256=hashlib.sha256(d).hexdigest())
        t.put(t.stage("neural_net", "identity.json"), json.dumps(idj).encode())
        side = json.loads(t.files[t.arch("neural_net", "best_model.meta.json")])
        side["step5_identity"]["checkpoint_sha256"] = sha
        side["final_fit_settings"]["chosen"]["hidden_layers"] = [9, 7]
        t.put(t.arch("neural_net", "best_model.meta.json"), json.dumps(side).encode())
        self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)
        r = self.rec("neural_net")
        L = r["topology"]["layers"]
        self.assertEqual([(l["name"], l["width"]) for l in L],
                         [("input", 3), ("hidden_1", 5), ("hidden_2", 4), ("output", 1)])
        self.assertEqual([l.get("linear_params_incl_bias") for l in L[1:]], [3 * 5 + 5, 5 * 4 + 4, 4 + 1])
        self.assertEqual(L[1]["activation"]["value"], "leaky_relu(0.01)")
        self.assertEqual(L[1]["normalization"]["value"], "batchnorm1d")
        self.assertEqual(L[1]["dropout"]["value"], 0.25)
        self.assertEqual(L[-1]["activation"]["status"], "not_applicable")
        c = r["configuration"]
        # The checkpoint's own hidden_layers key disagrees with its tensors: the effective settings are not stated.
        self.assertEqual((c["effective"]["status"], c["effective"]["value"]), ("invalid", None))
        self.assertIn("hidden_layers == widths", c["effective"]["reason"])
        self.assertEqual(c["selected"]["value"]["layer_0"], 9)            # selected stays as chosen
        self.assertEqual(c["configured"]["value"]["hidden_layers"], [9, 7])
        self.assertEqual(c["effective"]["checks"][0]["ok"], False)        # checkpoint key disagrees with shapes
        self.assertEqual(c["retained"]["status"], "not_applicable")
        self.assertTrue(r["provenance"]["identity_consistent"])

    @unittest.skipUnless(REAL_TORCH, "torch.load(weights_only=True) refusal needs the real torch")
    def test_nn_checkpoint_with_foreign_global_refused(self):
        t = Tree(self.src)

        class Evil:
            def __reduce__(self):
                return (os.getcwd, ())
        buf = io.BytesIO()
        torch.save({"state_dict": {}, "x": Evil()}, buf)
        bad = buf.getvalue()
        t.put(t.stage("neural_net", "best_model.pth"), bad)
        rc = self.extract(t.manifest(self.man))
        self.assertEqual(rc, 1)
        self.assertIn("FAIL %s/neural_net" % EXP, self.log)
        self.assertFalse(os.path.exists(os.path.join(self.out, "records", EXP, "neural_net.json")))
        self.assertTrue(os.path.exists(os.path.join(self.out, "records", EXP, "catboost.json")))

    def test_tree_stage_sources(self):
        t = Tree(self.src)
        self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)
        lg = self.rec("lightgbm")["configuration"]
        self.assertEqual(lg["effective"]["value"]["bagging_freq"], 0)
        self.assertEqual(lg["effective"]["value"]["num_iterations"], 2)
        self.assertEqual(lg["retained"]["value"], {"trees_in_model_file": 2})
        xg = self.rec("xgboost")["configuration"]
        self.assertEqual(xg["configured"]["status"], "not_recorded")
        self.assertIn("B121", xg["configured"]["reference"])
        self.assertEqual(xg["retained"]["value"], {"num_trees": 4})
        self.assertIn("max_depth", xg["effective"]["absent_from_artifact"]["keys"])


class MissingVsNotApplicableVsInvalid(ExtractorCase):
    def setUp(self):
        super().setUp()
        t = Tree(self.src)
        self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)

    def m(self, fam, name):
        return [m for m in self.rec(fam)["measurements"] if m["name"] == name]

    def test_missing_list(self):
        nn = {m["name"]: m["status"] for m in self.rec("neural_net")["missing"]}
        cb = {m["name"]: m["status"] for m in self.rec("catboost")["missing"]}
        self.assertEqual(nn["gradient_history"], "not_recorded")
        self.assertEqual(cb["gradient_history"], "not_applicable")
        self.assertEqual(nn["per_trial_split_npz"], "not_recorded")
        self.assertEqual(cb["per_trial_split_npz"], "not_applicable")
        self.assertIn("effective_training_config", {m["name"] for m in self.rec("xgboost")["missing"]})
        for fam in ex.FAMILIES:
            for m in self.rec(fam)["missing"]:
                self.assertTrue(m["reason"])

    def test_invalid_values(self):
        self.assertEqual(self.m("lightgbm", "best_iteration")[0]["status"], "invalid")
        self.assertEqual(self.m("lightgbm", "best_iteration")[0]["recorded_value"], 0)
        self.assertEqual(self.m("xgboost", "best_iteration")[0]["status"], "not_recorded")
        self.assertEqual(self.m("catboost", "best_iteration")[0]["value"], 6)
        self.assertEqual(self.m("catboost", "sidecar.test_mae")[0]["status"], "invalid")
        pts = self.m("catboost", "val_loss")[0]["points"]
        self.assertEqual(len(pts), 10)
        bad = [p for p in pts if not p["valid"]]
        self.assertEqual([(p["step"], p["status"]) for p in bad], [(13, "invalid")])
        self.assertIsNone(bad[0]["value"])

    def test_series_identity_and_scope(self):
        for fam in ex.FAMILIES:
            for m in self.rec(fam)["measurements"]:
                sid = m["series_identity"]
                self.assertEqual(sid["phase"], "final_fit")
                self.assertEqual(sid["fit_id"], "%s/%s/final_fit" % (EXP, fam))
                self.assertIn(sid["checkpoint_state"], o2v.CHECKPOINT_STATES)
                self.assertTrue(m["scope"])
        vl = self.m("neural_net", "val_loss")[0]
        self.assertIn("last 10 of 20", vl["scope"])
        self.assertEqual(vl["points"][0]["step_kind"], "epoch")


class AttackS160tExtractor(ExtractorCase):
    """s161t: the s160t attack findings on the extractor (2, 5, 9, 11)."""

    def side(self, t, fam):
        return json.loads(t.files[t.arch(fam, "best_model.meta.json")])

    def test_f2_no_command_line_anchor(self):
        t = Tree(self.src)
        sha = t.manifest(self.man)
        o2v.CONTRACT_MANIFEST_SHA256 = self._contract_anchor
        with self.assertRaises(SystemExit):
            ex.main(["--manifest", self.man, "--expect-manifest-sha256", sha, "--source-root", self.src,
                     "--out", self.out, "--only", EXP, "--replace"])

    def test_f2_own_manifest_is_not_the_contract_manifest(self):
        # Real contract constant; the synthetic manifest (whatever its sha) does not match it.
        t = Tree(self.src)
        t.manifest(self.man)
        self.assertEqual(self.extract(self._contract_anchor), 0, self.log)
        with open(os.path.join(self.out, "cache_manifest.json")) as fh:
            self.assertFalse(json.load(fh)["source_manifest"]["matches_contract"])
        for fam in ex.FAMILIES:
            r = self.rec(fam)
            self.assertFalse(r["provenance"]["original_verified"])
            self.assertTrue(all(not a["trust_anchor"]["match"] for a in r["provenance"]["original_artifacts"]))
        old = serve.O2_CACHE_DIR
        serve.O2_CACHE_DIR = self.out
        try:
            st = serve.o2_load_cache()
        finally:
            serve.O2_CACHE_DIR = old
        self.assertEqual(st["trusted"], {})
        self.assertTrue(all(o2v.CHECK_ORIGINAL in e["failed_checks"] for e in st["excluded"]))

    def test_f5_absent_keys_are_status_blocks(self):
        t = Tree(self.src)
        side = self.side(t, "catboost")
        del side["hyperparameters"], side["feature_schema"], side["data_context"]["survivor_source"]
        t.put(t.arch("catboost", "best_model.meta.json"), json.dumps(side).encode())
        self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)
        r = self.rec("catboost")
        self.assertEqual(r["configuration"]["selected"]["status"], "not_recorded")
        self.assertIn("hyperparameters", r["configuration"]["selected"]["reason"])
        for k in ("n_features", "n_survivors"):
            self.assertEqual(r["data_identity"][k]["status"], "not_recorded", k)
            self.assertIsNone(r["data_identity"][k]["value"])
        self.assertEqual(self.rec("lightgbm")["data_identity"]["n_features"], 3)   # recorded: bare integer
        self.assertEqual(o2v.record_problems(r, EXP, "catboost"), [])

    def test_f5_malformed_count_is_invalid(self):
        t = Tree(self.src)
        side = self.side(t, "xgboost")
        side["feature_schema"]["feature_count"] = "89"
        t.put(t.arch("xgboost", "best_model.meta.json"), json.dumps(side).encode())
        self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)
        self.assertEqual(self.rec("xgboost")["data_identity"]["n_features"]["status"], "invalid")

    def test_f9_broken_layer_chain_is_invalid(self):
        shapes = {"network.0.weight": (5, 3), "network.0.bias": (5,), "network.1.running_mean": (5,),
                  "network.4.weight": (4, 9), "network.5.running_mean": (6,), "network.8.weight": (1, 4)}
        topo, hidden = ex.nn_topology(shapes, {"use_leaky_relu": True, "dropout": 0.1}, "ck", "note")
        self.assertEqual(topo["status"], "invalid")
        self.assertIn("network.4.weight in_width 9 != network.0.weight width 5", topo["reason"])
        self.assertIn("network.5 running statistics width 6", topo["reason"])
        self.assertEqual(hidden, [5, 4])
        good = {"network.0.weight": (5, 3), "network.4.weight": (4, 5), "network.8.weight": (1, 4)}
        self.assertEqual(ex.nn_topology(good, {}, "ck", "note")[0]["status"], "recorded")

    def test_f11_valid_test_mae_recorded(self):
        t = Tree(self.src)
        side = self.side(t, "lightgbm")
        side["training_metrics"]["test_mae"] = 0.0031
        t.put(t.arch("lightgbm", "best_model.meta.json"), json.dumps(side).encode())
        self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)
        m = [m for m in self.rec("lightgbm")["measurements"] if m["name"] == "sidecar.test_mae"]
        self.assertEqual([(x["status"], x["value"]) for x in m], [("recorded", 0.0031)])
        m = [m for m in self.rec("catboost")["measurements"] if m["name"] == "sidecar.test_mae"]
        self.assertEqual([x["status"] for x in m], ["invalid"])                  # 0.0 with val_mae > 0


class WeightHistograms(ExtractorCase):
    """s162t, contract v1.3: per-layer weight/bias statistics from the saved checkpoint state."""

    def put_nn(self, t, ck):
        t.put(t.stage("neural_net", "best_model.pth"), ck)
        t.put(t.arch("neural_net", "best_model.pth"), ck)
        sha = hashlib.sha256(ck).hexdigest()
        d = diag("neural_net", sha)
        t.put(t.stage("neural_net", "neural_net_diagnostics.json"), d)
        idj = json.loads(t.files[t.stage("neural_net", "identity.json")])
        idj.update(checkpoint_sha256=sha, report_sha256=hashlib.sha256(d).hexdigest())
        t.put(t.stage("neural_net", "identity.json"), json.dumps(idj).encode())
        side = json.loads(t.files[t.arch("neural_net", "best_model.meta.json")])
        side["step5_identity"]["checkpoint_sha256"] = sha
        t.put(t.arch("neural_net", "best_model.meta.json"), json.dumps(side).encode())

    @staticmethod
    def fill(sd):
        g = torch.Generator().manual_seed(162)
        for k in list(sd):
            if k.endswith(".weight") and sd[k].dim() == 2 or k in ("network.0.bias", "network.4.bias"):
                sd[k] = torch.randn(sd[k].shape, generator=g)

    def test_recorded_stats_match_independent_numpy(self):
        t = Tree(self.src)
        sd_seen = {}

        def tweak(sd):
            self.fill(sd)
            sd_seen.update({k: v.clone() for k, v in sd.items()})
        self.put_nn(t, nn_checkpoint(tweak=tweak))
        self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)
        r = self.rec("neural_net")
        self.assertEqual(o2v.record_problems(r), [])
        L = r["topology"]["layers"]
        self.assertEqual(L[0]["weights"]["status"], "not_applicable")
        for layer, idx in zip(L[1:], (0, 4, 8)):
            for part in ("weight", "bias"):
                b = layer["weights" if part == "weight" else "bias"]
                key = "network.%d.%s" % (idx, part)
                a = sd_seen[key].double().reshape(-1).numpy()
                self.assertEqual(b["status"], "recorded")
                self.assertEqual(b["tensor_key"], key)
                self.assertIn("checkpoint tensor %s" % key, b["source"])
                self.assertIn("saved state only", b["source"])
                self.assertEqual(b["count"], a.size)
                self.assertEqual(b["shape"], list(sd_seen[key].shape))
                for name, v in (("mean", a.mean()), ("std", a.std()), ("min", a.min()), ("max", a.max()),
                                ("l2_norm", np.linalg.norm(a))):
                    self.assertAlmostEqual(b[name], float(v), places=12, msg="%s %s" % (key, name))
                c, e = np.histogram(a, bins=32, range=(a.min(), a.max()))
                self.assertEqual(b["counts"], c.tolist())
                self.assertEqual(len(b["bins"]), 33)
                self.assertEqual(sum(b["counts"]), a.size)
                self.assertNotIn("history", json.dumps(b).replace("not a history", ""))
        # constant tensor (the one-element zero output bias): exact mean and spread, no note to trust
        self.assertEqual((L[3]["bias"]["mean"], L[3]["bias"]["std"]), (0.0, 0.0))
        self.assertNotIn("bins_note", L[3]["bias"])
        self.assertNotIn("bins_note", L[1]["weights"])
        for fam in ("catboost", "lightgbm", "xgboost"):
            self.assertEqual(self.rec(fam)["topology"]["weights"]["status"], "not_applicable")

    def test_nonfinite_is_invalid_and_missing_bias_not_recorded(self):
        def tweak(sd):
            self.fill(sd)
            sd["network.4.weight"][0, 0] = float("nan")
            del sd["network.8.bias"]
        t = Tree(self.src)
        self.put_nn(t, nn_checkpoint(tweak=tweak))
        self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)
        r = self.rec("neural_net")
        self.assertEqual(o2v.record_problems(r), [])
        L = r["topology"]["layers"]
        w = L[2]["weights"]
        self.assertEqual((w["status"], w["value"], w["nonfinite_count"], w["count"]), ("invalid", None, 1, 20))
        self.assertIn("non-finite", w["reason"])
        self.assertNotIn("bins", w)
        self.assertEqual(L[3]["bias"]["status"], "not_recorded")
        self.assertIn("network.8.bias", L[3]["bias"]["reason"])
        self.assertEqual(L[3]["weights"]["status"], "recorded")

    def test_s164t_a5_degenerate_tensor_is_invalid_block_not_failed_record(self):
        """Attack s163a A-5: a constant 1e30 tensor (numpy.histogram raises) and a float64 tensor spanning
        2 ULP (edges collapse) each become an invalid block; the record is still written and passes."""
        def tweak(sd):
            self.fill(sd)
            sd["network.0.bias"] = torch.full((5,), 1e30)
            sd["network.4.bias"] = torch.tensor([1.0, 1.0 + 2.220446049250313e-16, 1.0, 1.0], dtype=torch.float64)
        t = Tree(self.src)
        self.put_nn(t, nn_checkpoint(tweak=tweak))
        self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)
        r = self.rec("neural_net")
        self.assertEqual(o2v.record_problems(r), [])
        L = r["topology"]["layers"]
        b0, b4 = L[1]["bias"], L[2]["bias"]
        self.assertEqual((b0["status"], b0["value"], b0["count"]), ("invalid", None, 5))
        self.assertIn("could not be computed", b0["reason"])
        self.assertEqual((b4["status"], b4["value"], b4["count"]), ("invalid", None, 4))
        # s167a (attack s165d finding 2): which path refuses the 2-ULP tensor depends on the numpy installed.
        # numpy 1.22 returns collapsed edges (the v1.3 gate refuses them); numpy 2.2.6 raises in np.histogram
        # ("Too many bins for data range"). Ask this numpy which one applies, then demand exactly that path.
        two_ulp = np.array([1.0, 1.0 + 2.220446049250313e-16, 1.0, 1.0])
        try:
            np.histogram(two_ulp, bins=32, range=(two_ulp.min(), two_ulp.max()))
            self.assertIn("fail the contract v1.3 check", b4["reason"])
        except ValueError:
            self.assertIn("could not be computed: ValueError", b4["reason"])
        self.assertNotIn("bins", b0)
        self.assertEqual(L[1]["weights"]["status"], "recorded")
        self.assertEqual(L[3]["weights"]["status"], "recorded")

    def test_shapes_only_call_marks_stats_not_recorded(self):
        topo, _ = ex.nn_topology({"network.0.weight": (5, 3), "network.4.weight": (1, 5)}, {}, "ck", "note")
        self.assertEqual(topo["layers"][1]["weights"]["status"], "not_recorded")


def curves_block(rounds=500, layers=4):
    """The block training_diagnostics.py writes, made up at its full size (tests/test_training_curves.py)."""
    import test_training_curves as tc
    return tc.made_up_curves(rounds, layers=layers).block()


@unittest.skipIf(np is None, "needs numpy")
class TrainingHistory(ExtractorCase):
    """Row B128 c: the full training curves of a report that has them."""
    def build(self, **blocks):
        t = Tree(self.src)
        base = "%s/repo/%s" % (t.folder, STAGE)
        for fam, block in blocks.items():
            S = "%s/cmp-%s" % (base, fam)
            with open(os.path.join(self.src, S.lstrip("/"), fam + "_diagnostics.json"), "rb") as fh:
                d = json.loads(fh.read())
            with open(os.path.join(self.src, S.lstrip("/"), "identity.json"), "rb") as fh:
                ident = json.loads(fh.read())
            d["training_curves"] = block
            data = json.dumps(d, indent=2).encode()
            ident["report_sha256"] = hashlib.sha256(data).hexdigest()
            t.put(S + "/%s_diagnostics.json" % fam, data)
            t.put(S + "/identity.json", json.dumps(ident).encode())
        self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)

    def tree_block(self):
        import training_diagnostics as td
        c = td.TrainingCurves()
        c.tree_rounds({"rounds": range(30), "train": [None] + [0.5] * 29, "val": [0.6] * 30, "rounds_run": 30, "stride": 1})
        return c.block()

    def test_500_epochs_of_four_layers_go_through_whole_and_under_2_mib(self):
        block = curves_block()
        self.build(neural_net=block, xgboost=self.tree_block())
        r = self.rec("neural_net")
        h = r["training_history"]
        self.assertEqual({k: v for k, v in h.items() if k not in ("status", "source")}, block)
        self.assertEqual((h["status"], len(h["val_loss"])), ("recorded", 500))
        path = os.path.join(self.out, "records", EXP, "neural_net.json")
        self.assertLessEqual(os.path.getsize(path), o2v.RECORD_MAX_BYTES)
        self.assertEqual({m["name"] for m in r["missing"]} & set(o2v.HISTORY_MISSING), set())
        tree = self.rec("xgboost")
        self.assertEqual(tree["training_history"]["train_loss"], {"values": [0.5] * 29, "gap_rounds": [0]})
        self.assertNotIn("full_round_history", {m["name"] for m in tree["missing"]})
        self.assertEqual({m["status"] for m in tree["missing"] if m["name"] == "gradient_history"}, {"not_applicable"})
        self.assertNotIn("training_history", self.rec("catboost"))              # a report without the block
        for fam in ("neural_net", "xgboost"):
            with open(os.path.join(self.out, "records", EXP, fam + ".json"), "rb") as fh:
                self.assertEqual(o2v.record_problems(o2v.strict_json(fh.read()), EXP, fam), [])

    def test_gaps_are_named_and_a_block_that_cannot_be_used_is_invalid(self):
        block = curves_block(5, 1)
        block["layers"]["network.0"]["output_grad_l2"][2] = None
        block["weight_histograms"]["counts"]["network.0"]["bias"][4] = None
        block["states"]["restored_best"] = None
        self.build(neural_net=block, xgboost={"schema": block["schema"], "every_round": False, "faults": {}})
        h = self.rec("neural_net")["training_history"]
        self.assertEqual(h["layers"]["network.0"]["output_grad_l2"]["gap_rounds"], [2])
        self.assertEqual(h["weight_histograms"]["counts"]["network.0"]["bias"]["gap_rounds"], [4])
        self.assertEqual(h["states"]["restored_best"]["status"], "not_recorded")
        x = self.rec("xgboost")
        self.assertEqual(x["training_history"]["status"], "invalid")
        self.assertIn("full_round_history", {m["name"] for m in x["missing"]})

    def test_a_history_that_is_too_large_costs_only_itself(self):
        block = curves_block(5, 1)
        self.build(xgboost=self.tree_block())
        whole = os.path.getsize(os.path.join(self.out, "records", EXP, "neural_net.json"))      # without a history
        with mock.patch.object(o2v, "RECORD_MAX_BYTES", whole + 1000):
            self.build(neural_net=block, xgboost=self.tree_block())
        r = self.rec("neural_net")
        self.assertEqual(r["training_history"]["status"], "invalid")
        self.assertIn("over the record limit of %d" % (whole + 1000), r["training_history"]["reason"])
        self.assertEqual(o2v.record_problems(r, EXP, "neural_net"), [])
        self.assertTrue(r["measurements"])
        why = {m["name"]: m["reason"] for m in r["missing"] if m["name"] in o2v.HISTORY_MISSING}
        self.assertEqual(set(why), set(o2v.HISTORY_MISSING))
        for reason in why.values():                 # not "only the last 10 rows were written" or "no activation capture"
            self.assertIn("not taken: with it the record has", reason)
        self.assertEqual(self.rec("xgboost")["training_history"]["status"], "recorded")

    def test_a_history_without_the_parameters_gradients_says_so_and_is_recorded(self):
        block = curves_block(1000)
        self.build(neural_net=block)
        with open(os.path.join(self.out, "records", EXP, "neural_net.json"), "rb") as fh:
            r = o2v.strict_json(fh.read())
        h = r["training_history"]
        self.assertEqual((h["status"], h["layer_stride"], len(h["layers"]["network.0"]["output_grad_l2"])), ("recorded", 1, 1000))
        self.assertEqual(h["layer_figures_left_out"], block["layer_figures_left_out"])
        self.assertEqual(o2v.record_problems(r, EXP, "neural_net"), [])
        for why, change in {
                "missing without a word": lambda b: b.pop("layer_figures_left_out"),
                "other figures named": lambda b: b["layer_figures_left_out"].update(figures=["output_grad_l2"]),
                "no reason": lambda b: b["layer_figures_left_out"].update(reason=""),
                "not an object": lambda b: b.update(layer_figures_left_out="x"),
                "held all the same": lambda b: b["layers"]["network.0"].update(weight_grad_l2=[0.1] * 1000),
                "output gradients missing": lambda b: b["layers"]["network.0"].pop("output_grad_l2")}.items():
            with self.subTest(why):
                bad = json.loads(json.dumps(h))
                change(bad)
                self.assertTrue(o2v.history_problems(bad, "neural_net"))

    def test_a_text_where_the_histograms_belong_is_an_invalid_history(self):
        block = curves_block(5, 1)
        block["weight_histograms"] = "abc"
        h = ex.training_history("neural_net", {"training_curves": block}, "r.json")
        self.assertEqual(h["status"], "invalid")
        self.assertIn("ValueError", h["reason"])

    def test_the_validator_refuses_what_the_recorder_cannot_have_written(self):
        block = curves_block(5, 2)
        good = ex.training_history("neural_net", {"training_curves": block}, "r.json")
        self.assertEqual(good["status"], "recorded")

        def layer(h):
            return h["layers"]["network.0"]
        for why, change in {
                "an unknown figure": lambda h: layer(h).update(hit_probability=[0.1] * 5),
                "a missing figure": lambda h: layer(h).pop("weight_l2"),
                "a negative norm": lambda h: layer(h)["output_grad_l2"].__setitem__(1, -1.0),
                "a share above 1": lambda h: layer(h)["train_output_zero_fraction"].__setitem__(1, 1.5),
                "a short series": lambda h: layer(h)["bias_std"].pop(),
                "a null": lambda h: layer(h)["bias_std"].__setitem__(0, None),
                "a short loss": lambda h: h["val_loss"].pop(),
                "a histogram that does not add up": lambda h: h["weight_histograms"]["counts"]["network.0"]["weight"]
                .__setitem__(0, " ".join(["1"] * 32)),
                "31 bins": lambda h: h["weight_histograms"]["counts"]["network.0"]["weight"].__setitem__(
                    0, " ".join(["1"] * 31)),
                "every_round": lambda h: h.update(rounds_run=9),
                "a state that is off by one": lambda h: h["states"]["terminal"].update(epoch_number=4),
                "batch sizes": lambda h: h["batches"][0].update(count=9),
                "an unknown key": lambda h: h.update(seeds=[1, 2]),
                "another schema": lambda h: h.update(schema="x")}.items():
            with self.subTest(why):
                bad = json.loads(json.dumps(good))
                change(bad)
                self.assertTrue(o2v.history_problems(bad, "neural_net"))
        self.assertTrue(o2v.history_problems(good, "xgboost"))


class SizeLimit(ExtractorCase):
    def test_record_over_limit_not_written(self):
        t = Tree(self.src)
        old = o2v.RECORD_MAX_BYTES
        o2v.RECORD_MAX_BYTES = 1000
        try:
            rc = self.extract(t.manifest(self.man))
        finally:
            o2v.RECORD_MAX_BYTES = old
        self.assertEqual(rc, 1)
        self.assertIn("over the record limit", self.log)
        with open(os.path.join(self.out, "cache_manifest.json")) as fh:
            self.assertEqual(json.load(fh)["records"], [])


class NullRuleHelpers(unittest.TestCase):
    def test_strip_nulls_lists_dropped(self):
        dropped = []
        self.assertEqual(ex.strip_nulls({"a": None, "b": [1, None], "c": {"d": None, "e": 2}}, "v", dropped),
                         {"b": [1], "c": {"e": 2}})
        self.assertEqual(dropped, ["v.a", "v.b[1]", "v.c.d"])

    def test_status_block_rejects_bare_null(self):
        with self.assertRaises(ex.ExtractError):
            ex.status(None, "recorded", source="x")
        with self.assertRaises(ex.ExtractError):
            ex.status(None, "not_recorded")
        self.assertEqual(ex.na("r"), {"value": None, "status": "not_applicable", "reason": "r"})

    def test_module_level_imports_stdlib_only(self):
        import ast
        with open(ex.__file__, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        for node in tree.body:
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.assertIn(a.name.split(".")[0], sys.stdlib_module_names)
            if isinstance(node, ast.ImportFrom):
                self.assertIn(node.module.split(".")[0], sys.stdlib_module_names)


class CopyScript(unittest.TestCase):
    SCRIPT = os.path.join(INGEST, "copy_to_ser8.sh")

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="s157c_copy_")
        self.src = os.path.join(self.tmp, "build")
        self.dest = os.path.join(self.tmp, "ser8home", "tfm_observation_cache")
        os.makedirs(os.path.join(self.tmp, "ser8home"))
        self.build()
        with open(os.path.join(self.src, "not_part_of_cache.log"), "w") as fh:
            fh.write("x")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def build(self, root=None, **kw):
        """A source as the extractor writes it: two valid records and hashes that agree. kw: see write_cache."""
        root = root or self.src
        ts.write_cache(root, {("SYN_1", fam): ts.make_record("SYN_1", fam) for fam in ("catboost", "neural_net")},
                       receipt=False, **kw)
        with open(os.path.join(root, "SHA256SUMS"), "w") as out:
            for rel in ("cache_manifest.json", "records/SYN_1/catboost.json", "records/SYN_1/neural_net.json"):
                with open(os.path.join(root, rel), "rb") as fh:
                    out.write("%s  %s\n" % (hashlib.sha256(fh.read()).hexdigest(), rel))

    @staticmethod
    def older(man):
        """What ~/tfm_observation_build held on 2026-12-10: hashes agree, the contract version is missing."""
        del man["contract_version"]

    def run_copy(self, *extra):
        return subprocess.run(["bash", self.SCRIPT, "--src", self.src, "--local-dest", self.dest] + list(extra),
                              capture_output=True, text=True, timeout=120)

    def test_copy_verify_swap_receipt(self):
        p = self.run_copy()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("verified 2 records", p.stdout)
        self.assertTrue(os.path.isfile(os.path.join(self.dest, "records/SYN_1/catboost.json")))
        self.assertFalse(os.path.exists(os.path.join(self.dest, "not_part_of_cache.log")))
        with open(os.path.join(self.dest, "copy_receipt.json")) as fh:
            rc = json.load(fh)
        self.assertRegex(rc["copied_at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        p2 = self.run_copy()
        self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
        self.assertTrue(os.path.isdir(self.dest + ".prev"))
        self.assertFalse(os.path.exists(self.dest + ".incoming"))

    def test_tampered_source_refused_before_copy(self):
        with open(os.path.join(self.src, "records/SYN_1/catboost.json"), "ab") as fh:
            fh.write(b" ")
        p = self.run_copy()
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse(os.path.exists(self.dest + ".incoming"))
        self.assertFalse(os.path.exists(self.dest))

    def test_unlisted_record_refused(self):
        with open(os.path.join(self.src, "records/SYN_1/xgboost.json"), "w") as fh:
            fh.write("{}")
        p = self.run_copy()
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("listed", p.stderr)

    def test_dry_run_writes_nothing(self):
        p = self.run_copy("--dry-run")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertFalse(os.path.exists(self.dest))
        self.assertFalse(os.path.exists(self.dest + ".incoming"))

    def test_f10_stale_incoming_not_carried_into_cache(self):
        # s161t (attack finding 10): leftovers in <dest>.incoming never reach the live cache.
        inc = self.dest + ".incoming"
        os.makedirs(os.path.join(inc, "extra"))
        for rel in ("junk.txt", "extra/evil.py", "records/SYN_9/x.json"):
            os.makedirs(os.path.dirname(os.path.join(inc, rel)), exist_ok=True)
            with open(os.path.join(inc, rel), "w") as fh:
                fh.write("x")
        p = self.run_copy()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        found = sorted(os.path.relpath(os.path.join(d, f), self.dest)
                       for d, _, fs in os.walk(self.dest) for f in fs)
        self.assertEqual(found, ["SHA256SUMS", "cache_manifest.json", "cache_manifest.json.sha256",
                                 "copy_receipt.json", "records/SYN_1/catboost.json",
                                 "records/SYN_1/neural_net.json"])

    def test_f10_destination_extra_file_fails_verify(self):
        """s266a: the check itself, not the script's text. live/ is the receiver's and is not part of the cache."""
        swap = os.path.join(INGEST, "cache_swap.sh")
        self.assertEqual(self.run_copy().returncode, 0)

        def verify():
            return subprocess.run(["bash", swap, "verify", self.dest], capture_output=True, text=True, timeout=60)
        for rel, good in (("live/proxmox/n/2026-12-11.jsonl", True), ("extra.txt", False), ("sub/live/x", False),
                          ("records/SYN_1/notes.txt", False), ("records/SYN_1/deep/x.json", False)):
            with self.subTest(rel):
                path = os.path.join(self.dest, rel)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w") as fh:
                    fh.write("x")
                p = verify()
                self.assertEqual(p.returncode == 0, good, p.stdout + p.stderr)
                os.remove(path)
        os.symlink("/etc", os.path.join(self.dest, "records", "link"))
        self.assertIn("symlink", verify().stderr)

    def test_s258a_source_without_a_valid_record_is_refused_and_the_old_cache_stays(self):
        self.assertEqual(self.run_copy().returncode, 0)                      # a good cache is in place
        with open(os.path.join(self.dest, "copy_receipt.json"), "rb") as fh:
            before = fh.read()
        shutil.rmtree(self.src)
        self.build(manifest_tweak=self.older)
        for extra in ((), ("--dry-run",)):
            with self.subTest(extra=extra):
                p = self.run_copy(*extra)
                self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
                self.assertIn("would show 0 records and leave out 2", p.stdout)
                self.assertIn("the console would show no record from " + self.src, p.stderr)
                self.assertIn("extract_step5.py --manifest logs/o2_inputs/STEP5_EXPERIMENTS_SHA256SUMS.txt --out "
                              + self.src + " --replace", p.stderr)
                self.assertFalse(os.path.exists(self.dest + ".incoming"))
                self.assertFalse(os.path.exists(self.dest + ".prev"))
                with open(os.path.join(self.dest, "copy_receipt.json"), "rb") as fh:
                    self.assertEqual(fh.read(), before)

    def test_s258a_a_source_with_some_valid_records_is_copied_and_counted(self):
        good = ts.make_record("SYN_1", "catboost")
        with mock.patch.object(ts, "make_record", lambda e, f: good if f == "catboost" else {"family": f}):
            self.build()
        p = self.run_copy()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("would show 1 records and leave out 1", p.stdout)
        self.assertIn("left out, 1: ", p.stderr)                              # with the console's own reason

    def test_s258a_default_source_is_where_the_extractor_writes_and_is_checked(self):
        with open(os.path.join(INGEST, "o2_ingest_config.json")) as fh:
            rel = json.load(fh)["out_dir"]
        self.assertTrue(rel.startswith("~/"), rel)
        home = os.path.join(self.tmp, "home")
        default = os.path.join(home, rel[2:])

        def copy_default():
            return subprocess.run(["bash", self.SCRIPT, "--local-dest", self.dest], capture_output=True, text=True,
                                  timeout=120, env=dict(os.environ, HOME=home))
        p = copy_default()                                                     # no build at all
        self.assertEqual(p.returncode, 1)
        self.assertIn("SHA256SUMS missing", p.stderr)
        self.assertIn("--out %s --replace" % default, p.stderr)
        self.build(default, manifest_tweak=self.older)
        p = copy_default()
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertFalse(os.path.exists(self.dest))
        self.build(default)
        p = copy_default()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("would show 2 records and leave out 0", p.stdout)

    def test_bad_destination_name_refused(self):
        p = subprocess.run(["bash", self.SCRIPT, "--src", self.src, "--dest", "../x"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 2)
        self.assertIn("refused destination", p.stderr)


@unittest.skipIf(np is None, "needs numpy")
class S167aTensorUnits(unittest.TestCase):
    """s167a (attack s165d findings 2, 3, 7): extractor units on numpy-backed tensors; no torch needed."""

    def test_f2_gate_refusal_becomes_invalid_block(self):
        key = "network.0.weight"
        s = ex.tensor_stats(NpTensor(np.linspace(-1.0, 1.0, 64)), key)
        b = ex.weight_block({key: s}, key, "ck")
        self.assertEqual(b["status"], "recorded")
        self.assertEqual(o2v.weight_block_problems(b, key, key), [])
        bad = dict(s, l2_norm=s["l2_norm"] * 3)
        b = ex.weight_block({key: bad}, key, "ck")
        self.assertEqual((b["status"], b["value"]), ("invalid", None))
        self.assertIn("fail the contract v1.3 check", b["reason"])
        self.assertIn("l2_norm^2", b["reason"])

    def test_f2_uncomputable_tensor_is_an_error_block_not_an_exception(self):
        key = "network.0.bias"
        s = ex.safe_tensor_stats(NpTensor(np.full((5,), 1e30, np.float32)), key)
        self.assertIn("error", s)
        self.assertEqual((s["count"], s["shape"]), (5, [5]))
        b = ex.weight_block({key: s}, key, "ck")
        self.assertEqual(b["status"], "invalid")
        self.assertIn("could not be computed", b["reason"])

    def test_f3_power_of_two_scaling_keeps_ordinary_values_bit_identical(self):
        a = np.random.default_rng(167).standard_normal(1000) * 0.37
        s = ex.tensor_stats(NpTensor(a), "network.0.weight")
        self.assertEqual((s["mean"], s["std"], s["l2_norm"]),
                         (float(a.mean()), float(a.std()), float(np.sqrt(np.dot(a, a)))))

    def test_f3_finite_1e200_tensor_is_recorded_not_invalid(self):
        key = "network.0.weight"
        s = ex.tensor_stats(NpTensor(np.array([[1e200, 2e200]])), key)
        self.assertAlmostEqual(s["std"] / 0.5e200, 1.0, places=12)
        self.assertAlmostEqual(s["l2_norm"] / (5 ** 0.5 * 1e200), 1.0, places=12)
        b = ex.weight_block({key: s}, key, "ck")
        self.assertEqual(b["status"], "recorded", b.get("reason"))

    def test_f7_zero_dim_running_mean_makes_topology_invalid(self):
        shapes = {"network.0.weight": (5, 3), "network.1.running_mean": (), "network.4.weight": (1, 5)}
        topo, _ = ex.nn_topology(shapes, {}, "ck", "note")
        self.assertEqual(topo["status"], "invalid")
        self.assertIn("network.1.running_mean has shape [], not one dimension", topo["reason"])

    def test_f7_non_tensor_entries_and_numpy_weights(self):
        sd = {"network.0.weight": np.ones((5, 3), np.float32), "network.0.bias": NpTensor(np.zeros(5, np.float32)),
              "network.4.weight": NpTensor(np.ones((1, 5), np.float32)), "epoch": 10}
        buf = io.BytesIO()
        pickle.dump({"state_dict": sd, "hidden_layers": 2}, buf)
        old = ex._lib
        ex._lib = lambda name: _np_torch() if name == "torch" else old(name)
        try:
            shapes, meta, stats = ex.load_nn_checkpoint(buf.getvalue())
        finally:
            ex._lib = old
        self.assertNotIn("epoch", shapes)
        self.assertEqual(shapes["network.0.weight"], (5, 3))
        self.assertEqual(stats["network.0.weight"]["count"], 15)          # a numpy array is a tensor too
        topo, _ = ex.nn_topology(shapes, meta, "ck", "note", stats=stats)
        self.assertEqual(topo["layers"][1]["weights"]["status"], "recorded")


class S167aExtractorEndToEnd(ExtractorCase):
    """s167a (finding 7): malformed inputs fail one stage, never the whole record."""

    def test_f7_scalar_hidden_layers_is_a_failed_check(self):
        t = Tree(self.src)
        WeightHistograms.put_nn(self, t, self._ck_with(hidden_layers=2))
        self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)
        eff = self.rec("neural_net")["configuration"]["effective"]
        self.assertIs(eff["checks"][0]["ok"], False)

    def _ck_with(self, **meta):
        buf = io.BytesIO(nn_checkpoint())
        ck = torch.load(buf, map_location="cpu", weights_only=False) if REAL_TORCH else pickle.load(buf)
        ck.update(meta)
        out = io.BytesIO()
        torch.save(ck, out)
        return out.getvalue()

    def test_f7_empty_xgboost_json_is_invalid(self):
        t = Tree(self.src)
        t.put(t.stage("xgboost", "best_model.json"), b"{}")
        t.put(t.arch("xgboost", "best_model.json"), b"{}")
        idj = json.loads(t.files[t.stage("xgboost", "identity.json")])
        idj.update(checkpoint_sha256=hashlib.sha256(b"{}").hexdigest())
        t.put(t.stage("xgboost", "identity.json"), json.dumps(idj).encode())
        side = json.loads(t.files[t.arch("xgboost", "best_model.meta.json")])
        side["step5_identity"]["checkpoint_sha256"] = hashlib.sha256(b"{}").hexdigest()
        t.put(t.arch("xgboost", "best_model.meta.json"), json.dumps(side).encode())
        self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)
        c = self.rec("xgboost")["configuration"]
        self.assertEqual((c["effective"]["status"], c["retained"]["status"]), ("invalid", "invalid"))
        self.assertIn("no learner section", c["effective"]["reason"])


@unittest.skipIf(np is None, "needs numpy")
class S169aIngestFixes(ExtractorCase):
    """s169a: tests for s168a findings 3, 4, 6 and A-7 on extract_step5.py (fail before fix, pass after)."""

    def _put_ckpt(self, t, fam, ck_bytes):
        t.put(t.stage(fam, ex.CHECKPOINT[fam]), ck_bytes)
        t.put(t.arch(fam, ex.CHECKPOINT[fam]), ck_bytes)
        sha = hashlib.sha256(ck_bytes).hexdigest()
        d = diag(fam, sha if fam == "neural_net" else None)
        t.put(t.stage(fam, "%s_diagnostics.json" % fam), d)
        idj = json.loads(t.files[t.stage(fam, "identity.json")])
        idj.update(checkpoint_sha256=sha, report_sha256=hashlib.sha256(d).hexdigest())
        t.put(t.stage(fam, "identity.json"), json.dumps(idj).encode())
        side = json.loads(t.files[t.arch(fam, "best_model.meta.json")])
        side["step5_identity"]["checkpoint_sha256"] = sha
        t.put(t.arch(fam, "best_model.meta.json"), json.dumps(side).encode())

    def test_f3_ldexp_peak_above_2_1023_no_overflow(self):
        for arr in (np.array([[9e307, 9.1e307]], dtype=np.float64),
                    np.array([[1.0, 9e307]], dtype=np.float64)):
            st = ex.safe_tensor_stats(NpTensor(arr), "network.0.weight")
            self.assertNotIn("error", st, st)
            wb = ex.weight_block({"network.0.weight": st}, "network.0.weight", "best_model.pth")
            self.assertEqual(wb["status"], "recorded", wb.get("reason"))
            self.assertEqual(o2v.weight_block_problems(wb, "network.0.weight", "network.0.weight"), [])

    def test_f4_wrong_bias_shape_marks_topology_invalid(self):
        topo, _ = ex.nn_topology(
            {"network.0.weight": (5, 3), "network.0.bias": (99,),
             "network.4.weight": (1, 5), "network.4.bias": (1,)},
            {}, "ck", "note")
        self.assertEqual(topo["status"], "invalid")
        self.assertIn("bias", topo["reason"])

    def test_f4_nonfinite_dropout_writes_invalid_dropout_not_dropped(self):
        t = Tree(self.src)
        buf = io.BytesIO(nn_checkpoint())
        ck = torch.load(buf, map_location="cpu", weights_only=False) if REAL_TORCH else pickle.load(buf)
        ck["dropout"] = float("nan")
        out = io.BytesIO()
        torch.save(ck, out)
        self._put_ckpt(t, "neural_net", out.getvalue())
        self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)
        r = self.rec("neural_net")
        self.assertEqual(o2v.record_problems(r, EXP, "neural_net"), [])
        self.assertEqual(r["topology"]["layers"][1]["dropout"]["status"], "invalid")
        self.assertIsNone(r["topology"]["layers"][1]["dropout"]["value"])

    def test_f4_non_str_state_dict_key_no_crash(self):
        buf = io.BytesIO()
        pickle.dump({"state_dict": {"network.0.weight": NpTensor(np.ones((1, 3))), 123: NpTensor(np.ones((1,)))}}, buf)
        old = ex._lib
        ex._lib = lambda name: _np_torch() if name == "torch" else old(name)
        try:
            shapes, _, _ = ex.load_nn_checkpoint(buf.getvalue())
        finally:
            ex._lib = old
        self.assertIn("network.0.weight", shapes)

    def test_f6_xgboost_malformed_json_and_empty_learner_invalid(self):
        for payload in (b'{"learner": {"foo": 1}}',
                        b'{"learner": {"gradient_booster": []}}',
                        b'{"learner": {"learner_model_param": null}}',
                        b'{'):
            t = Tree(self.src)
            self._put_ckpt(t, "xgboost", payload)
            self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)
            c = self.rec("xgboost")["configuration"]
            self.assertEqual((c["effective"]["status"], c["retained"]["status"]), ("invalid", "invalid"), payload)
            self.assertEqual(o2v.record_problems(self.rec("xgboost"), EXP, "xgboost"), [])

    def test_f6_sidecar_empty_step5_split_not_dropped(self):
        t = Tree(self.src)
        side = json.loads(t.files[t.arch("xgboost", "best_model.meta.json")])
        side["step5_split"] = {}
        t.put(t.arch("xgboost", "best_model.meta.json"), json.dumps(side).encode())
        self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)
        r = self.rec("xgboost")
        self.assertEqual(r["source_identity"]["split_seed"]["status"], "not_recorded")
        self.assertEqual(o2v.record_problems(r, EXP, "xgboost"), [])

    def test_f6_diag_nonfinite_best_iteration_invalid(self):
        t = Tree(self.src)
        d = json.loads(t.files[t.stage("xgboost", "xgboost_diagnostics.json")])
        d["model_specific"] = {"best_iteration": float("nan")}
        db = json.dumps(d).encode()
        t.put(t.stage("xgboost", "xgboost_diagnostics.json"), db)
        idj = json.loads(t.files[t.stage("xgboost", "identity.json")])
        idj["report_sha256"] = hashlib.sha256(db).hexdigest()
        t.put(t.stage("xgboost", "identity.json"), json.dumps(idj).encode())
        self.assertEqual(self.extract(t.manifest(self.man)), 0, self.log)
        r = self.rec("xgboost")
        bi = [m for m in r["measurements"] if m["name"] == "best_iteration"]
        self.assertEqual([(m["status"], m["value"]) for m in bi], [("invalid", None)])
        self.assertEqual(o2v.record_problems(r, EXP, "xgboost"), [])

    def test_a7_out_default_from_config_not_hardcoded(self):
        src = open(ex.__file__, encoding="utf-8").read()
        self.assertNotIn('"/tmp/tfm_observation_build"', src)
        cfg_path = os.path.join(self.tmp, "cfg.json")
        custom_out = os.path.join(self.tmp, "configured_out")
        with open(cfg_path, "w") as fh:
            json.dump({"out_dir": custom_out}, fh)
        self.assertEqual(ex.resolve_out_dir(None, cfg_path), custom_out)
        with self.assertRaises(ex.ExtractError):
            ex.resolve_out_dir(None, os.path.join(self.tmp, "missing_cfg.json"))
        # End-to-end CLI invocation omitting --out, resolved via --config.
        t = Tree(self.src)
        sha = t.manifest(self.man)
        o2v.CONTRACT_MANIFEST_SHA256 = sha
        buf = io.StringIO()
        old_out = sys.stdout
        sys.stdout = buf
        try:
            rc = ex.main(["--manifest", self.man, "--source-root", self.src,
                          "--config", cfg_path, "--only", EXP, "--family", "lightgbm", "--replace"])
        finally:
            sys.stdout = old_out
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertTrue(os.path.isfile(os.path.join(custom_out, "records", EXP, "lightgbm.json")))
        man = json.loads(open(os.path.join(custom_out, "cache_manifest.json")).read())
        self.assertEqual(man["contract_version"], o2v.CONTRACT_VERSION)


class S172aIngestFixes(ExtractorCase):
    """s172a: regressions for every s171a ingest MAJOR/MINOR finding (fail before fix, pass after)."""

    _put_ckpt = S169aIngestFixes._put_ckpt

    def test_s171a_i1_zero_width_nn_recorded_as_invalid_topology_not_dropped(self):
        t = Tree(self.src)
        self._put_ckpt(t, "neural_net", nn_checkpoint(widths=(0,)))
        self.assertEqual(self.extract(t.manifest(self.man), extra=("--family", "neural_net")), 0, self.log)
        r = self.rec("neural_net")
        self.assertEqual(o2v.record_problems(r, EXP, "neural_net"), [])
        self.assertEqual(r["topology"]["status"], "invalid")
        self.assertEqual(r["topology"]["layers"][1]["width"], 0)
        self.assertEqual(r["topology"]["layers"][1]["weights"]["status"], "invalid")
        self.assertEqual(r["topology"]["layers"][2]["bias"]["status"], "recorded")
        self.assertEqual(r["configuration"]["effective"]["status"], "invalid")

    def test_s171a_i2_subnormals_and_extreme_1e308_recorded(self):
        import numpy as np
        for arr in (
            np.array([-1e-320, 1e-320], dtype=np.float64),
            np.full((10,), 1e-320, dtype=np.float64),
            np.array([-1e308, 1e308], dtype=np.float64),
        ):
            st = ex.safe_tensor_stats(NpTensor(arr), "network.0.weight")
            wb = ex.weight_block({"network.0.weight": st}, "network.0.weight", "best_model.pth")
            self.assertEqual(wb["status"], "recorded", wb.get("reason"))
            self.assertEqual(o2v.weight_block_problems(wb, "w", "network.0.weight"), [])

    def test_s171a_i3a_i3b_null_windows_and_non_dict_subobjects_not_dropped(self):
        for label, side_tweak, diag_tweak in (
            ("null_windows", lambda s: s["data_context"].update(training_window=None, holdout_window="bad"), None),
            ("list_data_ctx", lambda s: s.update(data_context=["bad"], training_metrics=["bad"],
                                                 training_info=["bad"], optuna=["bad"]), None),
            ("list_diag", None, lambda d: d.update(training_summary=["bad"], model_specific=["bad"],
                                                   unused_features=["bad"], diagnosis=["bad"], round=None)),
        ):
            t = Tree(self.src)
            side = json.loads(t.files[t.arch("xgboost", "best_model.meta.json")])
            if side_tweak:
                side_tweak(side)
                t.put(t.arch("xgboost", "best_model.meta.json"), json.dumps(side).encode())
            if diag_tweak:
                d = json.loads(t.files[t.stage("xgboost", "xgboost_diagnostics.json")])
                diag_tweak(d)
                db = json.dumps(d).encode()
                t.put(t.stage("xgboost", "xgboost_diagnostics.json"), db)
                idj = json.loads(t.files[t.stage("xgboost", "identity.json")])
                idj["report_sha256"] = hashlib.sha256(db).hexdigest()
                t.put(t.stage("xgboost", "identity.json"), json.dumps(idj).encode())
            self.assertEqual(self.extract(t.manifest(self.man), extra=("--family", "xgboost")), 0, (label, self.log))
            r = self.rec("xgboost")
            self.assertEqual(o2v.record_problems(r, EXP, "xgboost"), [], label)
            if label == "null_windows":
                self.assertEqual(r["data_identity"]["training_window"]["status"], "invalid")
                self.assertEqual(r["data_identity"]["holdout_window"]["status"], "invalid")

    def test_s171a_i3c_non_2d_linear_weight_refused_bn_allowed(self):
        topo_bad, _ = ex.nn_topology(
            {"network.0.weight": (5, 3), "network.2.weight": (5,), "network.4.weight": (1, 5)},
            {}, "ck", "note")
        self.assertEqual(topo_bad["status"], "invalid")
        self.assertIn("network.2.weight", topo_bad["reason"])
        topo_bn, _ = ex.nn_topology(
            {"network.0.weight": (5, 3), "network.1.weight": (5,),
             "network.1.running_mean": (5,), "network.1.running_var": (5,),
             "network.4.weight": (1, 5)},
            {}, "ck", "note")
        self.assertEqual(topo_bn["status"], "recorded")

    def test_s171a_i3d_lgb_unknown_params_only_is_invalid(self):
        t = Tree(self.src)
        self._put_ckpt(t, "lightgbm", b"tree\n\nparameters:\n[foo: 1]\n[bar: 2]\n\nend of parameters\n")
        self.assertEqual(self.extract(t.manifest(self.man), extra=("--family", "lightgbm")), 0, self.log)
        r = self.rec("lightgbm")
        self.assertEqual(r["configuration"]["effective"]["status"], "invalid")
        self.assertIsNone(r["configuration"]["effective"]["value"])
        self.assertEqual(o2v.record_problems(r, EXP, "lightgbm"), [])

    def test_s171a_i3e_resolve_out_dir_whitespace_refused(self):
        for bad in ("", "   ", "\t\n"):
            with self.assertRaises(ex.ExtractError):
                ex.resolve_out_dir(bad)


class S174aIngestFixes(ExtractorCase):
    """s174a: s173a findings 5-7. A damaged original gives a record that says so, not a dropped record."""

    def _nn(self, tweak=None, **kw):
        t = Tree(self.src)
        WeightHistograms.put_nn(self, t, nn_checkpoint(tweak=tweak, **kw))
        self.assertEqual(self.extract(t.manifest(self.man), extra=("--family", "neural_net")), 0, self.log)
        r = self.rec("neural_net")
        self.assertEqual(o2v.record_problems(r, EXP, "neural_net"), [])
        return r

    def test_wrong_bias_shapes_keep_the_record(self):
        for shape in ((5, 1), (5, 1, 1), (2,), (0,)):
            with self.subTest(shape=shape):
                r = self._nn(lambda sd, s=shape: sd.update({"network.0.bias": torch.zeros(*s)}))
                self.assertEqual(r["topology"]["status"], "invalid")
                bias = r["topology"]["layers"][1]["bias"]
                self.assertEqual((bias["status"], bias["shape"]), ("invalid", list(shape)))

    def test_batchnorm_gaps_make_the_topology_invalid(self):
        def drop(*names):
            return lambda sd: [sd.pop("network.1." + n) for n in names]
        cases = {"variance width": lambda sd: sd.update({"network.1.running_var": torch.ones(9)}),
                 "variance only": drop("running_mean"), "mean only": drop("running_var"),
                 "bias without weight": drop("weight"),
                 "stats after no Linear": lambda sd: sd.update({"network.2.running_mean": torch.ones(5),
                                                                "network.2.running_var": torch.ones(5)})}
        for name, tweak in cases.items():
            with self.subTest(name):
                r = self._nn(tweak)
                self.assertEqual(r["topology"]["status"], "invalid")
                self.assertIn("network.", r["topology"]["reason"])
                self.assertEqual(r["configuration"]["effective"]["status"], "invalid")

    def test_dropout_out_of_range_and_constant_statistics(self):
        r = self._nn(lambda sd: sd.update({"network.0.weight": torch.full((5, 3), 0.1)}), dropout=1.5)
        layer = r["topology"]["layers"][1]
        self.assertEqual(layer["dropout"]["status"], "invalid")
        w = layer["weights"]
        self.assertEqual((w["status"], w["mean"], w["std"]), ("recorded", w["min"], 0.0))

    def test_sidecar_feature_count_against_the_checkpoint(self):
        r = self._nn(n_in=4)                            # the sidecar says 3
        self.assertEqual(r["data_identity"]["n_features"]["status"], "invalid")
        self.assertIn("input layer has 4", r["data_identity"]["n_features"]["reason"])

    def _tree_family(self, fam, change):
        t = Tree(self.src)
        change(t)
        self.assertEqual(self.extract(t.manifest(self.man), extra=("--family", fam)), 0, self.log)
        r = self.rec(fam)
        self.assertEqual(o2v.record_problems(r, EXP, fam), [])
        return r

    def _edit_json(self, t, path, fn):
        d = json.loads(t.files[path])
        fn(d)
        t.put(path, json.dumps(d).encode())

    def test_blank_text_and_empty_settings_keep_the_record(self):
        r = self._tree_family("xgboost", lambda t: (
            self._edit_json(t, t.stage("xgboost", "identity.json"), lambda d: d.update(run_id=" ", model_id="\t",
                                                                                       published_at="yesterday")),
            self._edit_json(t, t.stage("xgboost", "xgboost_diagnostics.json"), lambda d: d["model_specific"].update(
                feature_importance={"importance_kind": " ", "top_10": []}))))
        self.assertEqual((r["source_identity"]["step5_run_id"], r["source_identity"]["model_id"]), ("unknown", "unknown"))
        self.assertEqual(r["time"]["artifact_completed_at"]["status"], "invalid")
        table, = [m for m in r["measurements"] if m["name"] == "feature_importance_top_10"]
        self.assertEqual((table["status"], table["unit"]), ("not_recorded", "importance"))
        old = FakeCatBoostModel.get_all_params
        FakeCatBoostModel.get_all_params = lambda self: {"iterations": None, "depth": None}
        try:
            r = self._tree_family("catboost", lambda t: None)
        finally:
            FakeCatBoostModel.get_all_params = old
        self.assertEqual(r["configuration"]["effective"]["status"], "invalid")

    def test_series_that_cannot_be_drawn_are_invalid(self):
        def rows(fn):
            return lambda t: self._edit_json(t, t.stage("catboost", "catboost_diagnostics.json"),
                                             lambda d: fn(d["round_data_sample"]))
        cases = {"repeated": lambda rs: rs[1].update(round=10), "backwards": lambda rs: rs.reverse(),
                 "negative": lambda rs: rs[0].update(round=-1), "no number": lambda rs: [x.update(val_loss=None) for x in rs]}
        for name, fn in cases.items():
            with self.subTest(name):
                r = self._tree_family("catboost", rows(fn))
                m, = [m for m in r["measurements"] if m["name"] == "val_loss"]
                self.assertEqual((m["status"], m["points"]), ("invalid", []))

    def test_crlf_lightgbm_text(self):
        a, b = ex.lgb_text(LGB_TEXT), ex.lgb_text(LGB_TEXT.replace(b"\n", b"\r\n"))
        self.assertEqual(a, b)
        self.assertTrue(a[0])
        self.assertEqual(a[1], 2)


if __name__ == "__main__":
    unittest.main()
