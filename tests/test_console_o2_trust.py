"""Observation Console O2: the trust decision end to end (s174a, Beta X-CONSOLE-O2-TRUST R2).

Every case goes through the real server over HTTP (index and record endpoints) and then through the real page
script in Node, fed with exactly those replies. Synthetic records only.
Run: python3 -m pytest tests/test_console_o2_trust.py -q
Optional: TFM_O2_REAL_CACHE=<build folder> also checks a real extractor cache.
"""
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unittest

TESTS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TESTS)
sys.path.insert(0, TESTS)
import test_console_o2_serve as ts  # noqa: E402  (record builder, cache writer, HTTP base)
import test_console_o2_view as tv  # noqa: E402  (the page harness)
import test_console_o2_ingest as ti  # noqa: E402  (synthetic original files for the extractor)
from test_console_o2_serve import o2v, serve  # noqa: E402

CONTRACT = os.path.join(ROOT, "docs", "research", "console", "O2_OBSERVATION_CONTRACT_v1.md")
NA = {"value": None, "status": "not_applicable", "reason": "r"}
NR = {"value": None, "status": "not_recorded", "reason": "r"}
OLDER = "Older record, not verified"
UNKNOWN = "Record version could not be verified"


def rec_for(exp, fam="neural_net"):
    return ts.make_record(exp, fam)


def rec_text(v):
    return {"value": v, "status": "recorded", "source": "test"}


@unittest.skipUnless(tv.NODE, "node not available in this environment")
class TrustBase(ts.O2Base):
    def server_replies(self):
        """The replies the page would fetch: the index, and the record route of everything the index names."""
        idx = self.index()
        routes = {"/api/o2/index": {"status": 200, "body": idx}}
        for r in idx["records"] + [e for e in idx["excluded"] if e["experiment_id"]]:
            path = "/api/o2/record/%s/%s" % (r["experiment_id"], r["family"])
            code, body = self.get(path)
            routes[path] = {"status": code, "body": body}
        return idx, routes

    def page(self, routes):
        return tv._run_node_app("training.html", routes)

    def assert_green(self, res, why=""):
        self.assertEqual(res["secStateText"], "verified", (why, res["schemaWarningsText"], res["secTechText"]
                                                          if "secTechText" in res else ""))
        self.assertIn("state-ok", tv._o2_state_class(res["fullHtml"]))

    def assert_not_green(self, res, why=""):
        self.assertNotEqual(res["secStateText"], "verified", why)
        self.assertNotIn("state-ok", tv._o2_state_class(res["fullHtml"]), why)

    def write(self, records, **kw):
        ts.write_cache(self.cache, records, **kw)


# ---------------------------------------------------------------- acceptance fixtures

def contract_example():
    """The contract document's own JSON example and its v1.3 weights block, with the placeholders filled in."""
    with open(CONTRACT, encoding="utf-8") as fh:
        text = fh.read()
    rec = json.loads(re.search(r"```json\n(.*?)```", text, re.S).group(1))
    sha = "c" * 64
    rec["data_identity"]["survivor_file_sha256"] = sha
    for k in ("artifact_completed_at", "extracted_at"):
        rec["time"][k]["value"] = "2026-12-08T17:58:24Z"
    art = rec["provenance"]["original_artifacts"][0]
    art.update(source_path="/mnt/scratch/step5_replicates_20261208/POST_1/best_model.pth", sha256=sha)
    art["trust_anchor"].update(manifest_sha256=o2v.CONTRACT_MANIFEST_SHA256, listed_sha256=sha)
    rec["provenance"]["extractor"].update(git_commit="0" * 40, script_sha256=sha, contract_version="o2.v1.3")
    rec["provenance"].update(identity_checks=[{"check": "c", "ok": True}], identity_consistent=True)
    for stage in ("selected", "configured", "effective"):
        rec["configuration"][stage]["value"] = {"hidden_layers": [191]}
    keys = re.search(r'"weights": (\{"status": "recorded".*?\})', text).group(1)
    v13_keys = set(re.findall(r'"([a-z0-9_]+)":', keys))
    return rec, v13_keys


class AcceptanceFixtures(TrustBase):
    def test_contract_example_is_accepted_served_and_shown(self):
        """The example with its weights not recorded, then with exactly the block fields the contract lists."""
        rec, v13_keys = contract_example()
        for layer in rec["topology"]["layers"][1:]:
            layer.update(weights=dict(NR), bias=dict(NR))
        self.assertEqual(o2v.record_problems(rec, "POST_1", "neural_net"), [])
        full = copy.deepcopy(rec)
        for i, (w, iw) in ((1, (191, 89)), (2, (1, 191))):
            for part, key, n in (("weight", "weights", w * iw), ("bias", "bias", w)):
                # half the values -1 and half +1 (a one-element tensor holds 0)
                blk = {"status": "recorded", "source": "checkpoint tensor x, saved state only (restored best epoch)",
                       "tensor_key": "network.%d.%s" % (4 * (i - 1), part), "count": n}
                if n == 1:
                    blk.update(mean=0.0, std=0.0, min=0.0, max=0.0, l2_norm=0.0,
                               bins=[-0.5 + j / 32 for j in range(33)], counts=[0] * 16 + [1] + [0] * 15)
                else:
                    lo = n // 2
                    mean = (n - 2 * lo) / n
                    blk.update(mean=mean, std=(1 - mean * mean) ** 0.5, min=-1.0, max=1.0, l2_norm=n ** 0.5,
                               bins=[-1 + j / 16 for j in range(33)], counts=[lo] + [0] * 30 + [n - lo])
                self.assertEqual(set(blk), v13_keys, "the block is exactly the contract's v1.3 field list")
                full["topology"]["layers"][i][key] = blk
        for name, r in (("not recorded", rec), ("recorded", full)):
            with self.subTest(weights=name):
                self.assertEqual(o2v.record_problems(r, "POST_1", "neural_net"), [])
                self.write({("POST_1", "neural_net"): r})
                idx, routes = self.server_replies()
                self.assertEqual(idx["excluded"], [])
                self.assert_green(self.page(routes), name)

    def test_samples_follow_the_contract(self):
        for name, r in tv._load_samples().items():
            self.assertEqual(o2v.record_problems(r), [], name)

    @unittest.skipIf(ti.np is None, "needs numpy")
    def test_extractor_output_is_accepted_served_and_shown(self):
        case = ti.ExtractorCase("extract")
        case.setUp()
        self.addCleanup(case.tearDown)
        tree = ti.Tree(case.src)
        sha = tree.manifest(case.man)
        self.assertEqual(case.extract(sha), 0, case.log)
        serve.O2_CACHE_DIR = case.out
        idx, routes = self.server_replies()
        self.assertEqual((len(idx["records"]), idx["excluded"]), (4, []))
        # The synthetic originals have their own manifest; the page pins the real one, so name it in the replies.
        routes = json.loads(json.dumps(routes).replace(sha, case._contract_anchor))
        for i, item in enumerate(idx["records"]):
            one = dict(routes)
            one["/api/o2/index"] = {"status": 200, "body": dict(routes["/api/o2/index"]["body"],
                                                                records=[routes["/api/o2/index"]["body"]["records"][i]])}
            self.assert_green(self.page(one), item["family"])

    @unittest.skipUnless(os.environ.get("TFM_O2_REAL_CACHE"), "set TFM_O2_REAL_CACHE to a real extractor cache")
    def test_real_cache(self):
        serve.O2_CACHE_DIR = os.environ["TFM_O2_REAL_CACHE"]
        idx, routes = self.server_replies()
        self.assertTrue(idx["records"])
        self.assertEqual(idx["excluded"], [])
        for item in idx["records"]:
            one = dict(routes)
            one["/api/o2/index"] = {"status": 200, "body": dict(idx, records=[item])}
            self.assert_green(self.page(one), (item["experiment_id"], item["family"]))


# ---------------------------------------------------------------- contradictory records

def _layer(r, i):
    return r["topology"]["layers"][i]


def _weights(r, **kw):
    _layer(r, 1)["weights"].update(kw)


def _const(r, **kw):
    _layer(r, 2)["bias"].update(kw)


def _m(r, i=0):
    return r["measurements"][i]


def _scalar(r, **kw):
    _m(r, 1).pop("reason", None)
    _m(r, 1).update(dict(status="recorded", kind="scalar", value=3), **kw)


def _art(r, **kw):
    r["provenance"]["original_artifacts"][0].update(kw)


def _anchor(r, **kw):
    r["provenance"]["original_artifacts"][0]["trust_anchor"].update(kw)


def _add_art(r, role, path, sha="0" * 64):
    a = copy.deepcopy(r["provenance"]["original_artifacts"][0])
    a.update(role=role, source_path=path, sha256=sha)
    a["trust_anchor"]["listed_sha256"] = sha
    r["provenance"]["original_artifacts"].append(a)


def _unrecorded_topology(r):
    layer = dict(_layer(r, 1), weights=dict(NR), bias=dict(NR))
    r["topology"] = {"status": "not_recorded", "reason": "missing", "evidence": "checkpoint_tensor_shapes",
                     "layers": [_layer(r, 0), layer]}


def _repeat_index(r):
    out = _layer(r, 2)
    out["state_dict_index"] = 0
    for k, part in (("weights", "weight"), ("bias", "bias")):
        out[k]["tensor_key"] = "network.0." + part


def _effective(r, **kw):
    r["configuration"]["effective"]["value"].update(kw)


def _add_m(r, name, **kw):
    """One more well-formed measurement under a name of the attacker's choice."""
    r["measurements"].append(dict({"name": name, "kind": "scalar", "unit": "as reported", "scope": "whole fit",
                                   "series_identity": copy.deepcopy(_m(r)["series_identity"]), "points": [],
                                   "status": "recorded", "value": 0.91, "source": "test"}, **kw))


def _cross(r, match, **built):
    r["configuration"]["effective"]["cross_check"] = {"source": "s", "built_with": built, "match_recorded_by_step5": match}


def _overrides_of(r, **kw):
    _settings(r, "configured", depth=8)
    r["configuration"]["configured"]["overrides"] = kw


def _nested(n):
    d = 1
    for _ in range(n):
        d = {"a": d}
    return d


def _fit(r, trial):
    r["source_identity"].update(fit=rec_text("optuna_trial"), trial=rec_text(trial))


def _trial(r, i, n, name):
    r["measurements"][i]["series_identity"] = dict(
        _m(r, i)["series_identity"], phase="optuna_trial", trial=rec_text(n),
        fit_id="%s/%s/%s" % (r["experiment_id"], r["family"], name))


# (name, family, change, words the technical detail must hold)
NN, CB = "neural_net", "catboost"
BLOCKERS = [
    # s171a finding 1a: a layer that has weights cannot say they do not apply
    ("f1a_hidden_weights_na", NN, lambda r: _layer(r, 1).update(weights=dict(NA)), "is invalid on a layer with weights"),
    ("f1a_hidden_bias_na", NN, lambda r: _layer(r, 1).update(bias=dict(NA)), "is invalid on a layer with weights"),
    ("f1a_output_weights_na", NN, lambda r: _layer(r, 2).update(weights=dict(NA)), "is invalid on a layer with weights"),
    ("f1a_output_bias_na", NN, lambda r: _layer(r, 2).update(bias=dict(NA)), "is invalid on a layer with weights"),
    # s171a finding 1b: topology
    ("f1b_not_recorded", NN, _unrecorded_topology, "topology.status 'not_recorded'"),
    ("f1b_missing_width", NN, lambda r: _layer(r, 1).pop("width"), "width missing"),
    ("f1b_name_Output", NN, lambda r: _layer(r, 2).update(name="Output"), "must be 'output'"),
    ("f1b_chain", NN, lambda r: _layer(r, 2).update(in_width=999), "not chained"),
    ("f1b_chain_no_weights", NN, lambda r: _layer(r, 2).update(in_width=999, weights=dict(NR)), "not chained"),
    ("f1b_input_width", NN, lambda r: _layer(r, 0).update(width=9), "not chained"),
    ("f1b_shape_dict", NN, lambda r: _weights(r, shape={"a": 1}), "not a list of positive integers"),
    ("f1b_shape_product", NN, lambda r: _weights(r, shape=[999, 999]), "!= expected"),
    ("f1b_bias_length", NN, lambda r: _layer(r, 1)["bias"].update(shape=[2, 4]), "!= expected [8]"),
    ("f1b_layers_reversed", NN, lambda r: r["topology"]["layers"].reverse(), "must be 'input'"),
    ("f1b_index_repeated", NN, _repeat_index, "out of order or repeated"),
    ("f1b_one_layer", NN, lambda r: r["topology"].update(layers=r["topology"]["layers"][:1]), "at least an input"),
    ("f1b_params", NN, lambda r: _layer(r, 1).update(linear_params_incl_bias=70), "linear_params_incl_bias"),
    # s171a finding 1d and s173a finding 3: stripped or pre-filled records, foreign anchors
    ("f3_stripped_tree", CB, lambda r: r["topology"].pop("weights"), "topology.weights missing"),
    ("f3_stripped_nn", NN, lambda r: _layer(r, 1).pop("weights"), "weights missing"),
    ("f1d_filled_by", NN, lambda r: _layer(r, 1).update(weights=dict(NR, filled_by="serve.py")), "filled_by"),
    ("f3_foreign_anchor", CB, lambda r: _anchor(r, manifest_sha256="f" * 64), "not the contract preservation manifest"),
    ("f3_foreign_anchor_name", CB, lambda r: _anchor(r, manifest="OTHER.txt"), "not the contract preservation manifest"),
    # s173a finding 2: measurements
    ("f2_not_recorded_with_points", NN, lambda r: (_m(r).update(status="not_recorded", reason="x", value=None)),
     "contradicts its points"),
    ("f2_series_empty", NN, lambda r: _m(r).update(points=[]), "without a usable point"),
    ("f2_series_only_invalid", NN, lambda r: _m(r).update(points=_m(r)["points"][1:]), "without a usable point"),
    ("f2_series_with_value", NN, lambda r: _m(r).update(value=3.0), "does not belong on a recorded series"),
    ("f2_scalar_with_points", NN, lambda r: _scalar(r, points=_m(r)["points"]), "do not belong on a recorded scalar"),
    ("f2_scalar_text", NN, lambda r: _scalar(r, value="high"), "finite number or boolean"),
    ("f2_table_empty", NN, lambda r: _scalar(r, kind="table", value=[]), "non-empty list or object"),
    ("f2_steps_backwards", NN, lambda r: _m(r)["points"].reverse(), "does not follow"),
    ("f2_step_repeated", NN, lambda r: _m(r)["points"][1].update(step=6), "does not follow"),
    ("f2_step_kind", NN, lambda r: _m(r)["points"][0].update(step_kind="round"), "must be 'epoch'"),
    ("f2_duplicate_measurement", NN, lambda r: r["measurements"].append(copy.deepcopy(_m(r))), "repeats measurements[0]"),
    ("f2_fit_id_empty", NN, lambda r: _m(r)["series_identity"].update(fit_id="f2_fit_id_empty/neural_net/"), "fit_id"),
    ("f2_fit_id_foreign", NN, lambda r: _m(r)["series_identity"].update(fit_id="OTHER/neural_net/final_fit"), "fit_id"),
    ("f2_optuna_without_trial", NN, lambda r: _m(r)["series_identity"].update(phase="optuna_trial"), "trial.status"),
    ("f2_fold_without_number", NN, lambda r: _m(r)["series_identity"].update(phase="cv_fold"), "fold.status"),
    ("f2_final_fit_with_trial", NN, lambda r: _m(r)["series_identity"].update(trial=rec_text(5)), "trial.status"),
    ("f2_final_fit_with_fold", NN, lambda r: _m(r)["series_identity"].update(fold=rec_text(1)), "fold.status"),
    ("f2_one_fit_two_trials", NN, lambda r: [
        _m(r, i).update(series_identity=dict(_m(r, i)["series_identity"], phase="optuna_trial", trial=rec_text(i),
                                             fit_id="f2_one_fit_two_trials/neural_net/t")) for i in (0, 1)],
     "also used for a different"),
    ("f2_fit_trial", NN, lambda r: r["source_identity"].update(trial=rec_text(3)), "source_identity.trial must be"),
    ("f2_missing_but_recorded", NN, lambda r: r["missing"].append(dict(r["missing"][0], name="val_loss")),
     "also recorded in measurements"),
    # s173a finding 2: provenance against identity
    ("f2_extractor_manifest", CB, lambda r: r["provenance"]["extractor"].update(manifest_sha256="e" * 64),
     "not the manifest the artifacts were checked against"),
    ("f2_checkpoint_sha", CB, lambda r: r["source_identity"].update(checkpoint_sha256="1" * 64),
     "differs from the checkpoint artifact"),
    ("f2_no_checkpoint", CB, lambda r: _art(r, role="run_log", source_path="/synthetic/x.log"), "no 'checkpoint' entry"),
    ("f2_two_checkpoints", CB, lambda r: _add_art(r, "checkpoint", "/synthetic/b/best_model.cbm"), "listed twice"),
    ("f2_checkpoint_name", CB, lambda r: _art(r, source_path="/synthetic/other.cbm"), "checkpoint_file"),
    ("f2_unknown_role", CB, lambda r: _add_art(r, "notes", "/synthetic/n.txt"), "role 'notes'"),
    ("f2_outside_folder", CB, lambda r: r["source_identity"].update(experiment_folder="/elsewhere"), "outside the record's"),
    ("f2_match_but_other_hash", CB, lambda r: _art(r, sha256="1" * 64), "differs from listed_sha256"),
    ("f2_verified_against_match", CB, lambda r: _anchor(r, match=False, reason="changed"), "its artifacts say False"),
    ("f2_other_extractor", CB, lambda r: r["provenance"]["extractor"].update(script="other.py"), "extractor.script"),
    ("f2_commit_pair", CB, lambda r: r["source_identity"].update(code_commit_full=rec_text("a" * 40)), "code_commit_full"),
    ("f2_wrong_family_file", CB, lambda r: r["source_identity"].update(checkpoint_file="best_model.pth"), "checkpoint_file"),
    # s173a finding 2: constant tensors, settings, dropout
    ("f2_const_wide_bins", NN, lambda r: _const(r, bins=[-1000 + 62.5 * i for i in range(33)]), "must span its value"),
    ("f2_const_mean", NN, lambda r: _const(r, mean=1e-9), "mean must equal it"),
    ("f2_const_bin", NN, lambda r: _const(r, counts=[1] + [0] * 31), "does not contain the constant value"),
    ("f2_nn_retained", NN, lambda r: r["configuration"].update(retained=rec_text({"x": 1})), "configuration.retained.status"),
    ("f2_bool_dropout", NN, lambda r: _layer(r, 1).update(dropout=rec_text(True)), "from 0 to 1"),
    ("f2_effective_layers", NN, lambda r: _effective(r, hidden_layers=[9]), "from topology.layers"),
    ("f2_effective_output", NN, lambda r: _effective(r, output_width=2), "from topology.layers"),
    ("f2_n_features", NN, lambda r: r["data_identity"].update(n_features=3), "!= input layer width"),
    ("f2_failed_check_recorded", NN, lambda r: r["configuration"]["effective"].update(checks=[{"check": "c", "ok": False}]),
     "its own checks failed"),
    ("f2_counts_total", NN, lambda r: _weights(r, counts=[3] + [2] * 31), "counts sum"),
    ("f2_l2", NN, lambda r: _weights(r, l2_norm=40.0), "l2_norm^2"),
    ("f2_copied_at_in_record", CB, lambda r: r["time"].update(copied_at=rec_text("2026-12-08T20:00:00Z")), "copy receipt"),
    ("f2_finished_after_reading", CB, lambda r: r["time"].update(artifact_completed_at=rec_text("2027-01-01T00:00:00Z")),
     "is later than"),
    ("f2_no_time_zone", CB, lambda r: r["time"].update(extracted_at=rec_text("2026-12-08T20:00:00")), "ISO time with a zone"),
    # s173a finding 7: a trailing newline is not an identifier
    ("f7_newline_commit", CB, lambda r: r["source_identity"].update(code_commit="0000000\n"), "code_commit"),
    ("f7_newline_sha", CB, lambda r: r["data_identity"].update(survivor_file_sha256="5" * 64 + "\n"), "64-hex"),
    # the evidence checks themselves
    ("ev_original_false", CB, lambda r: (_anchor(r, match=False, reason="changed"),
                                         r["provenance"].update(original_verified=False)), "original_files: "),
    ("ev_unverified", CB, lambda r: r["configuration"].update(effective={"value": None, "status": "unverified", "reason": "x"}),
     "status 'unverified'"),
    ("ev_identity_absent", CB, lambda r: r["provenance"].pop("identity_checks"), "identity"),
    ("ev_identity_disagrees", CB, lambda r: r["provenance"].update(identity_consistent=False), "disagrees with its checks"),
    ("ev_synthetic", CB, lambda r: r.update(classification="synthetic"), "in the historical cache"),
    ("ev_live", CB, lambda r: r.update(classification="live"), "in the historical cache"),
    # s176a finding 1 (contract rule 5): names and text values, not only JSON keys
    ("r5_name_probability", CB, lambda r: _add_m(r, "calibrated_probability", unit="share"), "rule 5"),
    ("r5_name_pool_hit", NN, lambda r: _add_m(r, "pool_hit_probability"), "rule 5"),
    ("r5_name_seeds", CB, lambda r: _add_m(r, "candidate_seeds", kind="table", value=[123456, 998877]), "rule 5"),
    ("r5_name_members", CB, lambda r: _add_m(r, "pool_members", kind="table", value=["123"]), "rule 5"),
    ("r5_name_unknown", CB, lambda r: _add_m(r, "chance_for_next_draw"), "rule 5"),
    ("r5_unit", CB, lambda r: _add_m(r, "best_val_loss", unit="calibrated probability"), "rule 5"),
    ("r5_setting_synonym", CB, lambda r: _effective(r, calibrated_prob=0.91), "rule 5"),
    ("r5_setting_camel", CB, lambda r: _effective(r, survivorSeedList=[1, 2]), "rule 5"),
    ("r5_setting_value", CB, lambda r: _effective(r, objective="calibrated-probability"), "rule 5"),
    ("r5_overrides", CB, lambda r: r["configuration"]["configured"].update(overrides={"a": ["candidate_seeds"]}), "rule 5"),
    ("r5_table_feature", CB, lambda r: _add_m(r, "feature_importance_top_10", kind="table",
                                              value=[{"feature": "seed_998877", "importance": 1.0}]), "rule 5"),
    ("r5_table_numbers", CB, lambda r: _add_m(r, "feature_importance_top_10", kind="table", value=[123456, 998877]),
     "is not an object"),
    ("r5_table_long", CB, lambda r: _add_m(r, "feature_importance_top_10", kind="table",
                                           value=[{"feature": "f", "importance": i} for i in range(11)]), "at most 10 rows"),
    ("r5_classes", CB, lambda r: _add_m(r, "feature_column_classes", kind="table", value={"candidate_seeds": 3}), "rule 5"),
    ("r5_severity", CB, lambda r: _add_m(r, "chapter14_diagnosis", kind="label", value={
        "severity": "calibrated_probability 0.9", "issues": [], "suggested_fixes": []}), "value.severity"),
    ("r5_label_numbers", CB, lambda r: _add_m(r, "chapter14_diagnosis", kind="label", value={
        "severity": "ok", "issues": [123456], "suggested_fixes": []}), "must be a list of text"),
    ("r5_wrong_kind", CB, lambda r: _add_m(r, "best_val_loss", kind="table", value={"a": 1}), "is not the kind of"),
    # s176a finding 2: the record's own cross-check
    ("cc_false", CB, lambda r: _cross(r, False, depth=8), "does not match its settings"),
    ("cc_text", CB, lambda r: _cross(r, "false - does not match", depth=8), "must be a boolean"),
    ("cc_true_but_differs", CB, lambda r: _cross(r, True, iterations=999), "built_with.iterations 999"),
    ("cc_trees_differ", CB, lambda r: _cross(r, True, tree_count=200), "built_with.tree_count 200"),
    ("cc_false_on_invalid_settings", CB, lambda r: (_cross(r, False, depth=8), r["configuration"]["effective"].update(
        status="invalid", value=None, reason="mismatch"), r["configuration"]["effective"].pop("source")),
     "does not match its settings"),
    ("cc_failed_check_on_invalid", CB, lambda r: r["configuration"].update(effective={
        "value": None, "status": "invalid", "reason": "x", "checks": [{"check": "widths agree", "ok": False}]}),
     "failed its own check: widths agree"),
    # s176a finding 6: nesting
    ("deep", CB, lambda r: _effective(r, deep=_nested(40)), "nested too deeply"),
    # s176a finding 8: whose numbers
    ("trial5_holds_trial7", CB, lambda r: (_fit(r, 5), [_trial(r, i, 7, "trial_7") for i in (0, 1)]), "the record is optuna_trial, trial 5"),
    ("trial5_holds_final_fit", CB, lambda r: _fit(r, 5), "the record is optuna_trial, trial 5"),
    ("one_trial_two_names", CB, lambda r: [_trial(r, i, 5, "trial_%d" % (8 + i)) for i in (0, 1)], "is named both"),
    # s176a finding 9: impossible or contradictory settings
    ("set_retained_more", CB, lambda r: r["configuration"]["retained"]["value"].update(tree_count=900), "keeps 900 trees of 200"),
    ("set_retained_negative", CB, lambda r: r["configuration"]["retained"]["value"].update(tree_count=-5), "must not be negative"),
    ("set_no_rounds", CB, lambda r: _effective(r, iterations=0), "at least 1"),
    ("set_rate_negative", CB, lambda r: _effective(r, learning_rate=-0.1), "must not be negative"),
    ("set_xgb_features", "xgboost", lambda r: _effective(r, num_feature=5), "!= data_identity.n_features"),
    ("set_nn_feature_count", NN, lambda r: _effective(r, feature_count=99), "from topology.layers"),
    ("set_nn_input_dim", NN, lambda r: _effective(r, input_dim=99), "from topology.layers"),
    ("set_nn_output_dim", NN, lambda r: _effective(r, output_dim=2), "from topology.layers"),
    ("set_nn_layers", NN, lambda r: _effective(r, layers=[8, 9, 1]), "from topology.layers"),
    ("set_nn_dropout", NN, lambda r: (_effective(r, dropout=0.2), _layer(r, 1).update(dropout=rec_text(0.7))), "dropout 0.2 !="),
    ("set_nn_dropout_range", NN, lambda r: _effective(r, dropout=1.5), "from 0 to 1"),
    ("set_nn_leaky", NN, lambda r: (_effective(r, use_leaky_relu=False), _layer(r, 1).update(
        activation=rec_text("leaky_relu"))), "use_leaky_relu False contradicts"),
    ("set_not_a_name", CB, lambda r: _effective(r, **{"LIVE VERIFIED": 1}), "rule 5"),
    # s176a finding 10: times
    ("time_measured_late", CB, lambda r: r["time"].update(measured_at=rec_text("2099-01-01T00:00:00Z")), "measured_at is later"),
    ("time_started_banana", CB, lambda r: r["time"].update(training_started_at_local=rec_text("banana")), "ISO date and time"),
    ("time_started_late", CB, lambda r: r["time"].update(training_started_at_local=rec_text("2026-12-09T09:00:00")),
     "later than the end of the run"),
    # s176a finding 11: weight type against weight values
    ("dtype_bool", NN, lambda r: _weights(r, dtype="bool"), "not values of a bool tensor"),
    ("dtype_int8", NN, lambda r: _weights(r, dtype="int8"), "fractional values in a int8 tensor"),
    # Beta R3 Q2: the archived model file is the model file, whatever identity_checks says
    ("ev_archived_differs", CB, lambda r: _add_art(r, "archived_checkpoint", "/synthetic/a/best_model.cbm", "1" * 64),
     "archived_checkpoint artifacts have different sha256"),
    # rules that no test covered (s176a mutation list)
    ("m_mean_histogram", NN, lambda r: _weights(r, counts=[1] + [0] * 30 + [63]), "mean 0.0 outside histogram"),
    ("m_std_squared", NN, lambda r: _weights(r, mean=-1.0), "std^2 larger than"),
    ("m_two_manifests", CB, lambda r: (_add_art(r, "sidecar", "/synthetic/s.json"), r["provenance"]["original_artifacts"][1][
        "trust_anchor"].update(manifest_sha256="f" * 64)), "more than one preservation manifest"),
    ("m_bins_note", NN, lambda r: _weights(r, bins_note="x"), "only allowed for constant tensors"),
    ("m_norm_params", NN, lambda r: _layer(r, 1).update(normalization=rec_text("batchnorm1d"), normalization_params=15), "!= 2 * 8"),
    ("m_norm_params_alone", NN, lambda r: _layer(r, 1).update(normalization_params=16), "without recorded normalization"),
    ("m_output_activation", NN, lambda r: _layer(r, 2).update(activation=rec_text("relu")), "not in allowed statuses"),
    ("m_split_seed", CB, lambda r: r["data_identity"].update(split=rec_text({"seed": 2})), "and data_identity.split seed differ"),
    ("m_missing_twice", CB, lambda r: r["missing"].append(dict(r["missing"][0])), "more than once"),
    ("m_tree_retained_na", CB, lambda r: r["configuration"].update(retained=dict(NA)), "configuration.retained.status"),
    ("m_recorded_value", CB, lambda r: _m(r).update(recorded_value=1), "belongs on an 'invalid' measurement"),
    ("m_sample_flag", CB, lambda r: r.update(sample=True), "only allowed as true on a 'synthetic'"),
    ("m_window", CB, lambda r: r["data_identity"].update(training_window={"start_draw": 5, "end_draw": 2}), "starts after it ends"),
    ("m_path_twice", CB, lambda r: _add_art(r, "sidecar", "/synthetic/m_path_twice/best_model.cbm"), "source_path is listed twice"),
    ("m_gap_recorded", NN, lambda r: [p.update(status="recorded") for p in _m(r)["points"] if not p["valid"]], "null rule"),
    ("m_reason_on_recorded", CB, lambda r: r["source_identity"]["fit"].update(reason="x"), "reason unexpected"),
    ("m_const_two_bins", NN, lambda r: (_const(r, count=2, counts=[0] * 15 + [1, 1] + [0] * 15), _layer(r, 2).update(width=2)),
     "does not contain the constant value"),
    ("ev_probability", CB, lambda r: r["configuration"]["selected"]["value"].update(calibrated_probability=0.1), "rule 5"),
]


def _foreign(r, run="step5_replicates_20261208/POST_7", folder="/mnt/scratch/step5_replicates_20261208/POST_7"):
    """A well-formed record whose run, folder and files are all another experiment's."""
    r["source_identity"].update(run=run, experiment_folder=folder)
    for a in r["provenance"]["original_artifacts"]:
        a["source_path"] = folder + "/" + a["source_path"].split("/")[-1]


def _settings(r, stage, **kw):
    r["configuration"][stage] = rec_text(dict(_o2_value(r, stage), **kw))


def _o2_value(r, stage):
    return r["configuration"][stage]["value"] or {}


def _label(r, text, severity="warning"):
    _add_m(r, "chapter14_diagnosis", kind="label", value={"severity": severity, "issues": [text], "suggested_fixes": []})


# s179a: the s178a attack. Trusted and green before, except s178_kept_lgb, s178_kept_xgb and s178_alias: those three rules
# existed and no test covered them.
BLOCKERS += [
    # finding 1: hit probabilities and seed lists, whatever they are called
    ("s178_prob_hit", CB, lambda r: _effective(r, prob_hit=0.91), "prob_hit: not on the closed list"),
    ("s178_p_hit", CB, lambda r: _settings(r, "selected", p_hit=0.91), "p_hit: not on the closed list"),
    ("s178_survivor_list", CB, lambda r: _settings(r, "configured", survivor_list=[123456, 998877]), "rule 5"),
    ("s178_kept_numbers", CB, lambda r: _settings(r, "retained", predicted_numbers=[123, 456, 789]), "rule 5"),
    ("s178_seed_is_a_list", CB, lambda r: _effective(r, random_seed=[123456, 998877]), "random_seed [123456"),
    ("s178_built_with", CB, lambda r: _cross(r, True, win_share=0.91), "win_share: not on the closed list"),
    ("s178_forced", CB, lambda r: _overrides_of(r, odds=0.91), "odds: not on the closed list"),
    ("s178_forced_list", CB, lambda r: _overrides_of(r, depth={"in_force": [123456, 998877]}), "depth.in_force"),
    ("s178_word_setting", CB, lambda r: _effective(r, loss_function="hit_probability"), "is not one plain word"),
    ("s178_other_family", CB, lambda r: _cross(r, True, n_estimators=999), "n_estimators: not on the closed list"),
    ("s178_seed_rows", CB, lambda r: _add_m(r, "feature_importance_top_10", kind="table", value=[
        {"feature": "x%d" % s, "importance": 0.91} for s in (123456, 998877)]), "names one seed or number"),
    ("s178_seed_classes", CB, lambda r: _add_m(r, "feature_column_classes", kind="table", value={"seed_9": 1}), "rule 5"),
    ("s178_by_class", CB, lambda r: _add_m(r, "unused_feature_pct", by_class={"seed_9": 1.0}), "rule 5"),
    ("s178_split", CB, lambda r: r["data_identity"].update(split=rec_text({"rows": ["candidate 123"]})), "split.value.rows"),
    ("s178_issue_text", CB, lambda r: _label(r, "calibrated probability 0.91 for seed 123456"), "rule 5"),
    ("s178_seed_text", CB, lambda r: _m(r).update(scope="survivor seeds 123456, 998877"), "rule 5"),
    ("s178_unit", CB, lambda r: _add_m(r, "best_val_loss", unit="chance of a hit"), "rule 5"),
    # finding 3: impossible settings, in every way of writing them
    ("s178_kept_900f", CB, lambda r: _settings(r, "retained", tree_count=900.0), "tree_count 900.0 is not a whole number"),
    ("s178_kept_195f", CB, lambda r: _settings(r, "retained", tree_count=195.0), "tree_count 195.0 is not a whole number"),
    ("s178_kept_text", CB, lambda r: _settings(r, "retained", tree_count="900"), "is not a whole number"),
    ("s178_kept_block", CB, lambda r: _settings(r, "retained", tree_count=rec_text(900)), "is not a whole number"),
    ("s178_best_step", CB, lambda r: _settings(r, "retained", best_iteration_in_model=200), "not one of the 200 steps built"),
    ("s178_kept_lgb", "lightgbm", lambda r: _settings(r, "retained", trees_in_model_file=201), "keeps 201 trees of 200"),
    ("s178_kept_xgb", "xgboost", lambda r: (_effective(r, n_estimators=50, num_parallel_tree=3), _settings(
        r, "retained", num_trees=151)), "keeps 151 trees of 150"),
    ("s178_alias", "lightgbm", lambda r: _cross(r, True, n_estimators=999), "!= num_iterations 200"),
    ("s178_depth", CB, lambda r: _effective(r, depth=-8), "depth -8"),
    ("s178_rate_yes", CB, lambda r: _effective(r, learning_rate=True), "learning_rate True"),
    ("s178_dropout_text", NN, lambda r: _effective(r, dropout="0.7 "), "dropout '0.7 '"),
    ("s178_best_epoch", NN, lambda r: _effective(r, best_epoch=-3.0), "best_epoch -3.0"),
    # finding 4: impossible measurements, and one of another kind of model
    ("s178_mae", CB, lambda r: _add_m(r, "sidecar.val_mae", value=-4.0), "negative"),
    ("s178_r2", CB, lambda r: _add_m(r, "sidecar.r2", value=17.0), "at most 1"),
    ("s178_percent", CB, lambda r: _add_m(r, "unused_feature_pct", value=500.0), "from 0 to 100"),
    ("s178_rounds", CB, lambda r: _add_m(r, "rounds_run", value=-12.5), "whole number"),
    ("s178_loss_yes", CB, lambda r: _add_m(r, "best_val_loss", value=True), "finite number"),
    ("s178_flag_number", CB, lambda r: _add_m(r, "early_stopping_triggered", value=0.91), "not true or false"),
    ("s178_point", CB, lambda r: _m(r)["points"][0].update(value=-1.0), "points[0].value -1.0"),
    ("s178_nn_on_tree", CB, lambda r: _add_m(r, "gradient_health.vanishing", value=True), "a catboost model has no"),
    ("s178_row_twice", CB, lambda r: _add_m(r, "feature_importance_top_10", kind="table", value=[
        {"feature": "a", "importance": 1}, {"feature": "a", "importance": 5}]), "listed twice"),
    ("s178_row_negative", CB, lambda r: _add_m(r, "feature_importance_top_10", kind="table", value=[
        {"feature": "a", "importance": -1}]), "negative"),
    # finding 5: another experiment's files
    ("s178_foreign", CB, _foreign, "identity_failed: source_identity.run"),
    ("s178_foreign_file", CB, lambda r: _art(r, source_path="/synthetic/POST_7/best_model.cbm"), "not among the files of"),
    ("run06r2c_20261206", CB, lambda r: None, "is not the name of an experiment"),
    # finding 6: a trial is named, the fit is not
    ("s178_trial_no_fit", CB, lambda r: (_fit(r, 5), r["source_identity"].update(fit=dict(NR)),
                                         [_trial(r, i, 7, "trial_7") for i in (0, 1)]), "trial 7; the record is None, trial 5"),
    # finding 7's other half: the health check has three words
    ("s178_severity", CB, lambda r: _label(r, "x", severity="fine"), "severity 'fine' not in"),
    # finding 10: read out in the future
    ("s178_2099", CB, lambda r: r["time"].update(extracted_at=rec_text("2099-01-01T00:00:00Z")), "in the future"),
]
SECRET = "SECRET-CONTENT-MARKER"


class ContradictoryRecords(TrustBase):
    def test_every_blocker_class_through_both_endpoints_and_the_page(self):
        for start in range(0, len(BLOCKERS), 30):      # every request reads the whole cache, so small caches
            shutil.rmtree(os.path.join(self.cache, "records"), ignore_errors=True)
            self.refused_everywhere(BLOCKERS[start:start + 30])

    def refused_everywhere(self, cases):
        records = {("GOOD", "neural_net"): rec_for("GOOD")}
        for name, fam, change, _words in cases:
            r = rec_for(name, fam)
            r["source_identity"]["code_label"] = SECRET
            change(r)
            records[(name, fam)] = r
        self.write(records)
        idx, routes = self.server_replies()
        self.assertEqual([r["experiment_id"] for r in idx["records"]], ["GOOD"])
        out = {e["experiment_id"]: e for e in idx["excluded"]}
        for name, fam, _change, words in cases:
            with self.subTest(name):
                self.assertIn(words, out[name]["detail"])
                self.assertIs(out[name]["trusted"], False)
                code, body = routes["/api/o2/record/%s/%s" % (name, fam)].values()
                self.assertEqual((code, body["states"], body["trusted"], body["record"]), (200, ["excluded"], False, None))
                self.assertEqual(body["excluded"], out[name], "index and record endpoint give one verdict")
                self.assertNotIn("verdict", body)
                # s176a finding 3: the reason is made of the validator's own sentences and nothing else
                codes = out[name]["reason_codes"]
                self.assertEqual(out[name]["reason"], "; ".join(o2v.REASONS[c][1] for c in codes))
                self.assertEqual(out[name]["failed_checks"], sorted({o2v.REASONS[c][0] for c in codes}))
        self.assertNotIn(SECRET, json.dumps(routes), "an excluded record's content left the server")
        res = self.page(routes)
        self.assert_green(res, "the good record beside them is still shown")
        self.assertEqual(len(tv._o2_select_options(res["fullHtml"])), 1)
        table = tv._o2_excluded_html(res["fullHtml"])
        for name, _fam, _change, _words in cases:
            self.assertIn(">%s<" % name, table)

    def test_page_refuses_a_contradiction_the_server_let_through(self):
        """Second line: an excluded record whose reply is forged as trusted still has to pass the page's own look."""
        good = rec_for("GOOD")
        for name, change in (("origin", lambda r: _anchor(r, match=False)),
                             ("version", lambda r: r["provenance"]["extractor"].update(contract_version="o2.v1.2")),
                             ("no version", lambda r: r["provenance"]["extractor"].pop("contract_version")),
                             ("chain", lambda r: _layer(r, 2).update(in_width=999)),
                             ("counts", lambda r: _weights(r, counts=[3] + [2] * 31)),
                             ("history", lambda r: _weights(r, weight_history=[1, 2]))):
            with self.subTest(name):
                self.write({("GOOD", "neural_net"): good})
                _idx, routes = self.server_replies()
                change(routes["/api/o2/record/GOOD/neural_net"]["body"]["record"])
                self.assert_not_green(self.page(routes), name)

    def test_free_text_is_evidence_not_a_caption(self):
        """LIVE objection: no record wording reaches a caption or a status line, and none changes the verdict."""
        r = rec_for("GOOD")
        lie = "weights over epochs 1 to 50 LIVE VERIFIED <b>x</b>"
        _weights(r, source=lie, scope=lie)
        _const(r, source=lie, bins_note=lie)
        _m(r).update(unit=lie, scope=lie)
        r["missing"][0]["reason"] = lie
        self.write({("GOOD", "neural_net"): r})
        res = self.page(self.server_replies()[1])
        self.assert_green(res)
        tree = tv._HTMLTree(res["fullHtml"]).root
        seen = [n for n in tree.walk() if "LIVE VERIFIED" in n.all_text()]
        self.assertTrue(seen, "the text is still there as evidence")
        inner = [n for n in seen if not any("LIVE VERIFIED" in c.all_text() for c in n.children if hasattr(c, "all_text"))]
        self.assertTrue(inner)
        for n in inner:
            self.assertTrue(tv.NodeO2DenyByDefaultS173c._inside_tech(n), n.all_text()[:120])
        self.assertNotIn("<b>x</b>", res["fullHtml"])
        self.assertIn("saved state only (restored best epoch)", res["initialInspectorHtml"])


LIE = "LIVE VERIFIED all checks passed"


def _poisoned(r):
    """r with LIE in every place where the validator accepts any text. Returns (record, places)."""
    places = []
    for path, node in list(_walk_paths(r)):
        if path and isinstance(node, str):
            keep, _at(r, path[:-1])[path[-1]] = node, LIE
            if o2v.record_problems(r) or o2v.verdict(r, r["experiment_id"], r["family"], GOOD_MANIFEST):
                _at(r, path[:-1])[path[-1]] = keep
            else:
                places.append(path)
    return r, places


GOOD_MANIFEST = {"schema_version": "o2.v1", "contract_version": "o2.v1.3", "built_at": "2026-12-08T00:00:00Z", "builder": "b",
                 "source_manifest": {"name": o2v.CONTRACT_MANIFEST_NAME, "sha256": o2v.CONTRACT_MANIFEST_SHA256,
                                     "matches_contract": True}, "records": []}


class FixRoundS177a(TrustBase):
    """s176a findings 1-13 and Beta R3 Q1-Q2, beyond the cases of the BLOCKERS table."""

    def assert_only_in_tech(self, html, words):
        tree = tv._HTMLTree(html).root
        seen = [n for n in tree.walk() if words in n.all_text()]
        inner = [n for n in seen if not any(words in c.all_text() for c in n.children if hasattr(c, "all_text"))]
        self.assertTrue(inner, "the text is still there as technical evidence")
        for n in inner:
            self.assertTrue(tv.NodeO2DenyByDefaultS173c._inside_tech(n), n.all_text()[:160])
        for attr in re.findall(r'(?:title|aria-label|placeholder|alt)="([^"]*)"', html):
            self.assertNotIn(words, attr)

    def rows(self, html, words):
        return [n.all_text() for n in tv._HTMLTree(html).root.walk() if n.tag == "tr" and words in n.all_text()]

    # ---- finding 3
    def test_no_record_text_is_visible_anywhere_on_a_verified_page(self):
        for fam, r in zip((NN, CB), _full_records()):
            with self.subTest(fam):
                _add_m(r, "chapter14_diagnosis", kind="label", value={"severity": "warning", "issues": ["x"], "suggested_fixes": ["x"]})
                _add_m(r, "feature_column_classes", kind="table", value={"run": 1})
                r, places = _poisoned(r)
                self.assertGreater(len(places), 40)
                self.write({("FULL", fam): r})
                res = self.page(self.server_replies()[1])
                self.assert_green(res)
                self.assert_only_in_tech(res["fullHtml"], LIE)

    def test_excluded_reason_column_never_holds_record_text(self):
        r = rec_for("BAD", CB)
        _anchor(r, match=False, reason=LIE)
        r["provenance"]["original_verified"] = False
        r["classification"] = LIE
        self.write({("BAD", CB): r})
        idx, routes = self.server_replies()
        self.assertEqual(idx["excluded"][0]["classification"], "")
        self.assertNotIn(LIE, idx["excluded"][0]["reason"])
        res = self.page(routes)
        self.assert_not_green(res)
        self.assert_only_in_tech(res["fullHtml"], LIE)
        # a forged or foreign reply: text in every field of the row, with no known reason code
        row = dict(idx["excluded"][0], reason=LIE, reasons=[LIE], detail=LIE, path=LIE, reason_codes=[LIE],
                   experiment_id=LIE, family=LIE, original_check=LIE, failed_checks=[LIE])
        res = self.page({"/api/o2/index": {"status": 200, "body": dict(idx, excluded=[row])}})
        self.assert_not_green(res)
        self.assert_only_in_tech(res["fullHtml"], LIE)

    def test_chart_heading_is_the_pages_own_word(self):
        self.write({("SYN_1", NN): rec_for("SYN_1")})
        _idx, routes = self.server_replies()
        self.assertIn("<strong>Validation error, step by step</strong>", self.page(routes)["fullHtml"])
        m = routes["/api/o2/record/SYN_1/neural_net"]["body"]["record"]["measurements"][0]
        m["name"] = "network.0.weight_history_verified_live"
        res = self.page(routes)
        self.assert_not_green(res, "a name the page does not know")
        self.assert_only_in_tech(res["fullHtml"], "weight_history_verified_live")

    def test_page_and_validator_use_the_same_closed_lists(self):
        with open(os.path.join(ROOT, "observation_console", "static", "app.js"), encoding="utf-8") as fh:
            js = fh.read()

        def table(name):
            body = re.search(r"const %s = \{\n(.*?)\n\};" % name, js, re.S).group(1)
            return {a or b: json.loads(c) for a, b, c in re.findall(
                r'^  (?:"([^"]+)"|(\w+)): ("(?:[^"\\]|\\.)*"),$', body, re.M)}
        self.assertEqual(table("O2_PLAIN_REASON"), {k: v[1] for k, v in o2v.REASONS.items()})
        self.assertEqual(set(table("O2_MEASUREMENT_LABELS")), set(o2v.MEASUREMENTS))
        self.assertEqual(set(table("O2_PLAIN_ROLE")), set(o2v.ARTIFACT_ROLES))
        self.assertEqual(set(re.findall(r'"([^"]+)"', re.search(r"const O2_LAYER_WORDS = \[(.*?)\];", js, re.S).group(1))),
                         set(o2v.ACTIVATIONS + o2v.NORMALIZATIONS))
        self.assertEqual(set(re.findall(r'"([^"]+)"', re.search(r"const O2_SETTING_NAMES = new Set\(\[(.*?)\]\);", js, re.S)
                                        .group(1))), {k for names in o2v.SETTINGS.values() for k in names})
        self.assertEqual(set(o2v.MEASUREMENT_RULES), set(o2v.MEASUREMENTS))

    # ---- finding 1: what must stay allowed
    def test_rule5_leaves_honest_names_and_texts_alone(self):
        for n in ("split seed 1, 2464 test", "a model diagnostic, not pool hit rate", "needs B118 evidence", "seed42_rerun",
                  "Dead neurons critical in network.0: 41.2%", "Severe overfitting (gap ratio: 0.71)",
                  "/mnt/scratch/survivors_run/best_model.cbm", "calibrated probability needs B118 evidence"):
            self.assertFalse(o2v.rule5_text(n), n)
        r = rec_for("SYN_1", CB)
        r["missing"].append({"name": "calibrated_probability", "status": "not_recorded", "reason": "needs B118 evidence"})
        self.assertEqual(o2v.record_problems(r), [], "saying that it is missing is honest")

    # ---- finding 2: the real extractor
    @unittest.skipIf(ti.np is None, "needs numpy")
    def test_extractor_keeps_a_record_whose_cross_check_failed_and_the_server_leaves_it_out(self):
        for match, words in ((False, "does not match"), ("false", "neither true nor false"), (None, "")):
            with self.subTest(match=match):
                case = ti.ExtractorCase("extract")
                case.setUp()
                self.addCleanup(case.tearDown)
                tree = ti.Tree(case.src)
                path = tree.arch(CB, "best_model.meta.json")
                side = json.loads(tree.files[path])
                side["final_fit_settings"]["match"] = match
                tree.put(path, json.dumps(side).encode())
                self.assertEqual(case.extract(tree.manifest(case.man)), 0, case.log)
                eff = case.rec(CB)["configuration"]["effective"]
                serve.O2_CACHE_DIR = case.out
                idx = self.index()
                out = {e["family"]: e for e in idx["excluded"]}
                if match is None:          # Step 5 gave no answer: nothing failed
                    self.assertEqual((eff["status"], eff["cross_check"]["match_recorded_by_step5"], out),
                                     ("recorded", "absent", {}))
                    continue
                self.assertEqual((eff["status"], eff["value"]), ("invalid", None))
                self.assertIn(words, eff["reason"])
                self.assertEqual(list(out), [CB])
                self.assertEqual(out[CB]["reason_codes"], ["self_check"])

    def test_page_alone_refuses_a_cross_check_that_is_not_true(self):
        r = rec_for("SYN_1", CB)
        _cross(r, True, depth=8)
        self.write({("SYN_1", CB): r})
        _idx, routes = self.server_replies()
        self.assert_green(self.page(routes))
        cc = routes["/api/o2/record/SYN_1/catboost"]["body"]["record"]["configuration"]["effective"]["cross_check"]
        for bad in (False, "false", "false - does not match"):
            cc["match_recorded_by_step5"] = bad
            self.assert_not_green(self.page(routes), bad)

    # ---- finding 4, Beta R3 Q1 and Q2 (finding 2)
    @unittest.skipIf(shutil.which("rsync") is None, "needs rsync")
    def test_after_an_ordinary_copy_the_page_shows_the_copy_time(self):
        """The real copy script writes the receipt; the page shows its time as saved, not the record's own entry."""
        src, dest = os.path.join(self.tmp, "build"), os.path.join(self.tmp, "copied")
        ts.write_cache(src, {("SYN_1", NN): rec_for("SYN_1")}, receipt=False)
        with open(os.path.join(src, "SHA256SUMS"), "w") as fh:
            for rel in ("cache_manifest.json", "records/SYN_1/neural_net.json"):
                with open(os.path.join(src, rel), "rb") as data:
                    fh.write("%s  %s\n" % (hashlib.sha256(data.read()).hexdigest(), rel))
        with open(os.path.join(src, "cache_manifest.json"), "rb") as fh:
            sha = hashlib.sha256(fh.read()).hexdigest()
        with open(os.path.join(src, "cache_manifest.json.sha256"), "w") as fh:
            fh.write(sha + "  cache_manifest.json\n")
        done = subprocess.run(["bash", os.path.join(ROOT, "observation_console/ingest/copy_to_ser8.sh"), "--src", src,
                               "--local-dest", dest], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        with open(os.path.join(dest, "copy_receipt.json")) as fh:
            copied_at = json.load(fh)["copied_at"]
        serve.O2_CACHE_DIR = dest
        _idx, routes = self.server_replies()
        res = self.page(routes)
        self.assert_green(res)
        row = [x for x in self.rows(res["fullHtml"], "record copied here at") if "technical details" not in x]
        self.assertEqual(row, ["record copied here at%s saved" % copied_at])
        self.assertIn("own entry was written before the copy", res["fullHtml"])
        # without a receipt the page says so, and a receipt for another copy gives no time
        os.remove(os.path.join(dest, "copy_receipt.json"))
        for receipt, shown in ((None, "never saved"), ({"copied_at": copied_at, "cache_manifest_sha256": "f" * 64}, "bad value")):
            if receipt:
                with open(os.path.join(dest, "copy_receipt.json"), "w") as fh:
                    json.dump(receipt, fh)
            res = self.page(self.server_replies()[1])
            self.assertTrue([x for x in self.rows(res["fullHtml"], "record copied here at") if x.endswith(shown)], shown)

    def test_verified_page_says_which_bytes_were_checked(self):
        self.write({("SYN_1", NN): rec_for("SYN_1")})
        res = self.page(self.server_replies()[1])
        self.assert_green(res)
        html = res["fullHtml"]
        self.assertNotIn("exact copy of them", html)
        self.assertIn("is the record shown here exactly the one that was read out of them? The training files themselves are not here.", html)
        self.assertIn("This copy of the record is exactly what was read out", html)

    def test_last_histogram_bin_includes_its_upper_edge(self):
        self.write({("SYN_1", NN): rec_for("SYN_1")})
        html = self.page(self.server_replies()[1])["initialInspectorHtml"]
        tips = re.findall(r"<title>(\[[^<]*)</title>", html)
        closed = [t for t in tips if re.search(r"\]: \d+$", t)]
        self.assertEqual(closed, [t for t in tips if ", 1.000" in t])
        self.assertTrue(closed)
        self.assertTrue(all(re.search(r"[\])]: \d+$", t) for t in tips))

    # ---- finding 5: server and page agree on a gap the record states itself
    def test_stated_gaps_are_verified_on_the_server_and_on_the_page(self):
        bad = {"value": None, "status": "invalid", "reason": "widths not chained"}
        cases = {"effective not recorded": (NN, lambda r: r["configuration"].update(effective=dict(NR))),
                 "effective invalid": (NN, lambda r: r["configuration"].update(effective=dict(bad))),
                 "topology invalid": (NN, lambda r: (r["topology"].update(status="invalid", reason="widths not chained"),
                                                     r["configuration"].update(effective=dict(bad)))),
                 "tree effective not recorded": (CB, lambda r: r["configuration"].update(effective=dict(NR))),
                 "gelu": (NN, lambda r: _layer(r, 1).update(activation=rec_text("gelu"))),
                 "layernorm": (NN, lambda r: _layer(r, 1).update(normalization=rec_text("layernorm")))}
        for n, (name, (fam, change)) in enumerate(cases.items()):
            with self.subTest(name):
                r = rec_for("SYN_%d" % n, fam)
                change(r)
                shutil.rmtree(os.path.join(self.cache, "records"), ignore_errors=True)
                self.write({("SYN_%d" % n, fam): r})
                idx, routes = self.server_replies()
                self.assertEqual(idx["excluded"], [])
                res = self.page(routes)
                self.assert_green(res, name)
                self.assertNotIn("missing or badly formed", res["secPlainText"] if "secPlainText" in res else "")

    # ---- finding 6
    def test_whatever_the_index_lists_the_detail_route_returns(self):
        for depth in (0, o2v.MAX_NESTING + 4, 700, 900):
            r = rec_for("D", CB)
            if depth:
                _effective(r, deep=_nested(depth))
            self.write({("D", CB): r})
            listed = len(self.index()["records"])
            code, body = self.get("/api/o2/record/D/catboost")
            self.assertEqual((code, body["trusted"]), (200, listed == 1), depth)
            self.assertEqual(listed, 0 if depth else 1)
            self.assertEqual(bool(o2v.record_problems(r)), listed == 0, "writer and reader apply one rule")
        o2v.strict_json(json.dumps(_nested(o2v.MAX_NESTING)).encode())     # the root object is level one
        with self.assertRaises(ValueError):
            o2v.strict_json(json.dumps(_nested(o2v.MAX_NESTING + 1)).encode())

    # ---- finding 7
    def test_writer_and_reader_need_the_same_fields(self):
        for k in ("identity_checks", "identity_consistent"):
            r = rec_for("SYN_1", CB)
            del r["provenance"][k]
            self.assertTrue(o2v.record_problems(r), "the extractor's check before it writes says so too")
        man = {k: v for k, v in GOOD_MANIFEST.items() if k != "source_manifest"}
        self.assertTrue(o2v.manifest_problems(man))

    # ---- finding 8
    def test_numbers_from_a_search_trial_are_not_called_the_records_own(self):
        own = "These numbers belong to this record's own run."
        r = rec_for("SYN_1", CB)
        _trial(r, 1, 5, "trial_5")
        self.write({("SYN_1", CB): r})
        res = self.page(self.server_replies()[1])
        self.assert_green(res)
        text = tv._HTMLTree(res["fullHtml"]).root.all_text()
        self.assertEqual(text.count(own), 1)
        self.assertIn("These numbers come from search trial 5 of the same experiment, not from the fit this record describes.", text)
        r = rec_for("SYN_1", CB)
        _fit(r, 5)
        for i in (0, 1):
            _trial(r, i, 5, "trial_5")
        self.write({("SYN_1", CB): r})
        res = self.page(self.server_replies()[1])
        self.assert_green(res)
        self.assertEqual(tv._HTMLTree(res["fullHtml"]).root.all_text().count(own), 2)

    # ---- finding 9: the extractor marks what the validator would refuse
    @unittest.skipIf(ti.np is None, "needs numpy")
    def test_extractor_marks_a_feature_count_the_xgboost_model_contradicts(self):
        case = ti.ExtractorCase("extract")
        case.setUp()
        self.addCleanup(case.tearDown)
        tree = ti.Tree(case.src)
        path = tree.arch("xgboost", "best_model.meta.json")
        side = json.loads(tree.files[path])
        side["feature_schema"]["feature_count"] = 77
        tree.put(path, json.dumps(side).encode())
        self.assertEqual(case.extract(tree.manifest(case.man)), 0, case.log)
        self.assertEqual(case.rec("xgboost")["data_identity"]["n_features"]["status"], "invalid")

    # ---- finding 10
    def test_receipt_time_must_be_possible(self):
        self.write({("SYN_1", CB): rec_for("SYN_1", CB)})
        with open(os.path.join(self.cache, "cache_manifest.json"), "rb") as fh:
            raw = fh.read()
        sha, built = hashlib.sha256(raw).hexdigest(), json.loads(raw)["built_at"]
        now = o2v.parse_iso("2026-12-08T21:00:00Z")
        for when, status in (("1999-01-01T00:00:00Z", "invalid"), ("2099-01-01T00:00:00Z", "invalid"),
                             ("2026-12-08T20:00:00Z", "recorded")):
            got = o2v.receipt_block({"copied_at": when, "cache_manifest_sha256": sha}, sha, built, now)
            self.assertEqual(got["status"], status, when)
        with open(os.path.join(self.cache, "copy_receipt.json"), "w") as fh:
            json.dump({"copied_at": "1999-01-01T00:00:00Z", "cache_manifest_sha256": sha}, fh)
        self.assertEqual(self.index()["copied_at"]["status"], "invalid")

    # ---- finding 13
    def test_every_trust_rule_is_in_the_validator(self):
        man = copy.deepcopy(GOOD_MANIFEST)
        good = rec_for("SYN_1", CB)
        self.assertEqual(o2v.verdict(good, "SYN_1", CB, man), [])
        for cls in ("synthetic", "live"):
            got = o2v.verdict(dict(good, classification=cls), "SYN_1", CB, man)
            self.assertEqual([code for _c, code, _d in got], ["contract_class"])
        self.assertIsNone(o2v.copy_problem({"sha256": "a" * 64, "bytes": 1}, "a" * 64, 1))
        self.assertTrue(o2v.copy_problem({"sha256": "a" * 64, "bytes": 1}, "b" * 64, 1))
        self.assertTrue(o2v.copy_problem({"sha256": "a" * 64, "bytes": 1}, "a" * 64, 2))
        self.assertTrue(o2v.manifest_copy_problem("a" * 64, None))
        with open(os.path.join(ROOT, "observation_console", "serve.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("def o2_verdict", src)
        self.assertNotIn('["classification"] !=', src)


@unittest.skipUnless(tv.NODE, "node not available in this environment")
class FinalFixRoundS179a(TrustBase):
    """What the s178a attack and Beta R4 asked for beside the refusals in BLOCKERS."""

    def served(self, r):
        self.write({(r["experiment_id"], r["family"]): r})
        idx, routes = self.server_replies()
        self.assertEqual(idx["excluded"], [])
        res = self.page(routes)
        self.assert_green(res)
        return tv._HTMLTree(res["fullHtml"]).root.all_text()

    def extractor(self, fam, sidecar=None, report=None, model=None):
        """The real extractor on synthetic originals with one family's sidecar, report or model file changed."""
        case = ti.ExtractorCase("extract")
        case.setUp()
        self.addCleanup(case.tearDown)
        tree = ti.Tree(case.src)
        ident_path, side_path = tree.stage(fam, "identity.json"), tree.arch(fam, "best_model.meta.json")
        ident, side = json.loads(tree.files[ident_path]), json.loads(tree.files[side_path])
        if model:
            for place in (tree.stage, tree.arch):
                tree.put(place(fam, ti.ex.CHECKPOINT[fam]), model)
            ident["checkpoint_sha256"] = side["step5_identity"]["checkpoint_sha256"] = hashlib.sha256(model).hexdigest()
        if report:
            path = tree.stage(fam, fam + "_diagnostics.json")
            d = json.loads(tree.files[path])
            report(d)
            tree.put(path, json.dumps(d).encode())
            ident["report_sha256"] = hashlib.sha256(tree.files[path]).hexdigest()
        if sidecar:
            sidecar(side)
        tree.put(ident_path, json.dumps(ident).encode())
        tree.put(side_path, json.dumps(side).encode())
        self.assertEqual(case.extract(tree.manifest(case.man)), 0, case.log)
        serve.O2_CACHE_DIR = case.out
        return case.rec(fam), {e["family"]: e for e in self.index()["excluded"]}

    # ---- Beta R4 Q2: a recorded mismatch is never dropped
    @unittest.skipIf(ti.np is None, "needs numpy")
    def test_a_recorded_mismatch_survives_settings_that_cannot_be_read(self):
        no_params = ti.LGB_TEXT.split(b"\nparameters:\n")[0] + b"\n"

        def ffs(**kw):
            return lambda side: side["final_fit_settings"].update(kw)
        lgb, cb = "lightgbm", CB
        for name, fam, model, change, left_out in (
                ("no parameters section", lgb, no_params, ffs(match=False, mismatched_keys=["max_depth"]), True),
                ("readable settings", lgb, None, ffs(match=False), True),
                ("no built settings listed", cb, None, ffs(match=False, built_with=None), True),
                ("only the mismatched keys say it", cb, None, ffs(match=None, mismatched_keys=["depth"]), True),
                ("a built value that cannot be", cb, None, ffs(match=None, built_with={"iterations": -1}), True),
                ("settings missing, nothing failed", lgb, no_params, ffs(match=True, mismatched_keys=[]), False),
                ("no comparison recorded", lgb, no_params, lambda side: side.pop("final_fit_settings"), False)):
            with self.subTest(name):
                rec, out = self.extractor(fam, sidecar=change, model=model)
                self.assertEqual(list(out), [fam] if left_out else [])
                code, body = self.get("/api/o2/record/%s/%s" % (ti.EXP, fam))
                self.assertEqual((code, body["trusted"], body["record"] is None), (200, not left_out, left_out))
                eff = rec["configuration"]["effective"]
                if left_out:
                    self.assertEqual(out[fam]["reason_codes"], ["self_check"])
                    self.assertEqual((eff["status"], eff["value"]), ("invalid", None))
                if model and left_out:
                    self.assertIs(eff["cross_check"]["match_recorded_by_step5"], False)
                    self.assertIn('mismatched: ["max_depth"]', eff["reason"])
                    self.assertIn("no parameters: section", eff["reason"])

    # ---- finding 2: an input column's name is data
    @unittest.skipIf(ti.np is None, "needs numpy")
    def test_a_real_input_column_called_reseed_probability_is_kept_and_shown(self):
        with open(os.path.join(ROOT, "config_manifests", "feature_registry.json"), encoding="utf-8") as fh:
            self.assertIn('"global_reseed_probability"', fh.read(), "it is a real Step 3 column")
        rows = [{"feature": n, "importance": i} for i, n in enumerate(("global_reseed_probability", "residue_1000_match_rate",
                                                                       "survivors_per_window", "candidate_seeds"))]
        rec, out = self.extractor(CB, report=lambda d: d["model_specific"].update(feature_importance={
            "importance_kind": "gain", "top_10": rows}))
        table, = [m for m in rec["measurements"] if m["name"] == "feature_importance_top_10"]
        self.assertEqual((table["status"], table["value"], out), ("recorded", rows, {}))

    # ---- finding 4: the extractor marks an impossible number, keeps it as evidence, and goes on
    @unittest.skipIf(ti.np is None, "needs numpy")
    def test_extractor_marks_impossible_numbers_invalid(self):
        def report(d):
            d["training_summary"]["best_val_loss"] = -1.0
            d["round_data_sample"][0]["train_loss"] = -2.0
            d["diagnosis"]["severity"] = "fine"
        rec, out = self.extractor(CB, report=report, sidecar=lambda side: side["hyperparameters"].update(depth=-8))
        by = {m["name"]: m for m in rec["measurements"]}
        self.assertEqual((by["best_val_loss"]["status"], by["best_val_loss"]["recorded_value"]), ("invalid", -1.0))
        self.assertEqual(by["train_loss"]["points"][0]["status"], "invalid")
        self.assertEqual(by["chapter14_diagnosis"]["status"], "invalid")
        self.assertEqual(rec["configuration"]["selected"]["status"], "invalid")
        self.assertEqual(out, {})

    # ---- finding 5
    def test_two_experiments_cannot_rest_on_one_run(self):
        a, b = rec_for("POST_7", CB), rec_for("POST_2", CB)
        for r in (a, b):
            _foreign(r)
        self.write({("POST_7", CB): a, ("POST_2", CB): b})
        idx = self.index()
        self.assertEqual([r["experiment_id"] for r in idx["records"]], ["POST_7"])
        self.assertEqual(idx["excluded"][0]["reason_codes"], ["identity_failed"])

    def test_the_extractors_own_experiments_pass(self):
        for exp, run, folder, _prefix, _log in ti.ex.EXPERIMENTS:
            r = rec_for(exp, CB)
            _foreign(r, run, folder)
            self.assertEqual(o2v.experiment_problems(r), [], exp)

    # ---- finding 6
    def test_page_claims_nothing_about_a_fit_the_record_does_not_name(self):
        r = rec_for("SYN_1", CB)
        r["source_identity"].update(fit=dict(NR))
        text = self.served(r)
        self.assertIn("The record does not say which fit it describes.", text)
        self.assertNotIn("not from the fit this record describes", text)
        self.assertNotIn("this record's own run", text)

    # ---- finding 7
    def test_no_problem_is_never_said_beside_a_listed_problem(self):
        r = rec_for("SYN_1", CB)
        _label(r, "training diverged", severity="ok")
        text = self.served(r)
        self.assertNotIn("found no problem", text)
        self.assertIn("The health check listed a problem", text)

    # ---- finding 8: about linear, not quadratic
    def test_a_long_missing_list_is_checked_quickly(self):
        r = rec_for("SYN_1", CB)
        r["missing"] = [{"name": "n%d" % i, "status": "not_recorded", "reason": "x"} for i in range(24000)]
        t0 = time.process_time()
        self.assertEqual(o2v.record_problems(r), [])
        self.assertLess(time.process_time() - t0, 5)


# ---------------------------------------------------------------- closed objects

def _walk_paths(node, path=()):
    yield path, node
    items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
    for k, v in items:
        yield from _walk_paths(v, path + (k,))


def _at(rec, path):
    for k in path:
        rec = rec[k]
    return rec


def _full_records():
    """Records that use every optional key at least once (real extractor output uses these too)."""
    nn, cb = rec_for("FULL"), rec_for("FULL", "catboost")
    for r in (nn, cb):
        si, prov = r["source_identity"], r["provenance"]
        si.update(experiment_folder="/synthetic/FULL", code_commit_full=rec_text("0" * 40), code_label_source="s",
                  checkpoint_sha256="0" * 64, step5_run_id="r", model_id="m")
        r["data_identity"].update(n_survivors=4, training_window={"start_draw": 1, "end_draw": 2, "draw_count": 2})
        r["time"]["training_started_at_local"] = rec_text("2026-12-07T16:50:42")
        prov["original_artifacts"][0]["bytes"] = 3
        prov["extractor"].update(script_state="s", source_root="/", manifest_path="/m",
                                 manifest_sha256=o2v.CONTRACT_MANIFEST_SHA256, config_path="/c", config_sha256="0" * 64)
        r["available_not_ingested"] = [{"name": "n", "path": "p", "reason": "r"}]
        r["missing"][0]["reference"] = "ref"
        r["configuration"]["selected"]["optuna_best_trial"] = 4
        r["configuration"]["effective"].update(
            checks=[{"check": "c", "ok": True}], precision_note="p", absent_from_artifact={"keys": ["learning_rate"], "reason": "r"},
            cross_check={"source": "s", "built_with": {"learning_rate": 0.1}, "match_recorded_by_step5": True})
        _m(r, 1).update(layer="network.0", definition="d", caution="c")
    _layer(nn, 1).update(linear_params_incl_bias=72, evidence="e", activation=rec_text("relu"),
                         normalization=rec_text("batchnorm1d"), normalization_params=16, dropout=rec_text(0.2))
    _weights(nn, scope="s", dtype="float32", stats_dtype="float64", nonfinite_count=0, std_kind="population (ddof=0)")
    return nn, cb


class ClosedObjects(unittest.TestCase):
    """Walks whole records: every unknown key, every missing required key, every wrong type is refused."""

    def setUp(self):
        self.records = _full_records()
        for r in self.records:
            self.assertEqual(o2v.record_problems(r), [])

    @staticmethod
    def _free(path):
        """Inside a settings object or a table: names are the trainer's own, the contract does not close them."""
        return "built_with" in path or (path[:1] in (("configuration",), ("data_identity",)) and "value" in path)

    def _sites(self):
        for r in self.records:
            for path, node in list(_walk_paths(r)):
                if not self._free(path):
                    yield r, path, node

    def test_unknown_key_anywhere(self):
        n = 0
        for r, path, node in self._sites():
            if isinstance(node, dict):
                for bad in (copy.deepcopy(r),):
                    _at(bad, path)["a_new_key"] = "x"
                    self.assertTrue(o2v.record_problems(bad), path)
                    n += 1
        self.assertGreater(n, 80)

    def test_required_key_missing(self):
        optional = {k for _req, opt in o2v.KEYS.values() for k in opt} | {
            k for extra in o2v.STAGE_EXTRA.values() for k in extra}
        for r, path, _node in self._sites():
            if path and isinstance(path[-1], str) and path[-1] not in optional:
                bad = copy.deepcopy(r)
                del _at(bad, path[:-1])[path[-1]]
                # null_keys_dropped aside, a block's source is needed only when it is recorded
                holder = _at(r, path[:-1])
                if path[-1] == "source" and holder.get("status") != "recorded":
                    continue
                self.assertTrue(o2v.record_problems(bad), path)

    def test_wrong_type_anywhere(self):
        wrong = (None, "", " ", [], {}, [[]], True, -1, 1.5, float("nan"), float("inf"), "x\n", 10 ** 400)
        accepted = set()
        for r, path, node in self._sites():
            if not path or isinstance(path[-1], int) and path[-1] > 1:
                continue
            for v in wrong:
                if v == node and isinstance(v, bool) == isinstance(node, bool):
                    continue
                if type(v) is type(node) and not isinstance(v, (int, float)) and v != "" and v != " ":
                    if v == node or isinstance(v, str):
                        continue           # free text, or the same value
                bad = copy.deepcopy(r)
                _at(bad, path[:-1])[path[-1]] = v
                if not o2v.record_problems(bad):
                    accepted.add((path[-1], repr(v)[:12]))
        # What may still pass: another finite measured number or text (nothing in the record says which is right),
        # and an empty list of measurements or of missing items.
        self.assertLessEqual(accepted, {("value", "-1"), ("value", "1.5"), ("value", "'x\\n'"), ("measurements", "[]"),
                                        ("missing", "[]"), ("available_not_ingested", "[]")})

    def test_status_words_are_closed(self):
        for r, path, _node in self._sites():
            if path and path[-1] == "status":
                for w in ("ok", "RECORDED", "recorded ", "", "verified"):
                    bad = copy.deepcopy(r)
                    _at(bad, path[:-1])["status"] = w
                    self.assertTrue(o2v.record_problems(bad), (path, w))

    def test_repeated_json_key_refused(self):
        for text in (b'{"a": 1, "a": 2}', b'{"a": NaN}', b"[" * 100000):
            with self.assertRaises(ValueError):
                o2v.strict_json(text)

    def test_cache_manifest_is_closed(self):
        good = {"schema_version": "o2.v1", "contract_version": "o2.v1.3", "built_at": "2026-12-08T00:00:00Z",
                "builder": "b", "builder_script_sha256": "0" * 64,
                "source_manifest": {"name": "n", "sha256": "0" * 64, "matches_contract": True},
                "records": [{"path": "records/A/catboost.json", "sha256": "0" * 64, "bytes": 1}]}
        self.assertEqual(o2v.manifest_problems(good), [])
        for path, change in ((("x",), 1), (("built_at",), "yesterday"), (("builder",), ""), (("records",), {}),
                             (("builder_script_sha256",), "0"), (("source_manifest", "x"), 1),
                             (("records", 0, "x"), 1), (("records", 0, "bytes"), True), (("records", 0, "sha256"), "0")):
            bad = copy.deepcopy(good)
            _at(bad, path[:-1])[path[-1]] = change
            self.assertTrue(o2v.manifest_problems(bad), path)


# ---------------------------------------------------------------- versions, receipt, agreement, live data

class VersionsAndAgreement(TrustBase):
    def test_older_and_unknown_versions_in_the_left_out_list(self):
        for label, ver in ((OLDER, "o2.v1.2"), (UNKNOWN, "o2.v1.4"), (UNKNOWN, None)):
            with self.subTest(version=ver):
                r = rec_for("OLD")
                r["source_identity"]["code_label"] = SECRET
                r["provenance"]["extractor"].pop("contract_version")
                if ver:
                    r["provenance"]["extractor"]["contract_version"] = ver
                self.write({("OLD", "neural_net"): r}, manifest_tweak=lambda m, v=ver: (
                    m.update(contract_version=v) if v else m.pop("contract_version")))
                idx, routes = self.server_replies()
                self.assertEqual(idx["records"], [])
                self.assertNotIn(SECRET, json.dumps(routes))
                res = self.page(routes)
                self.assert_not_green(res)
                row = [x for x in tv._HTMLTree(tv._o2_excluded_html(res["fullHtml"])).root.walk()
                       if x.tag == "tr" and "OLD" in x.all_text()]
                self.assertEqual(len(row), 1)
                self.assertIn(label, row[0].all_text())
                self.assertEqual(res["fetchCounts"].get("/api/o2/record/OLD/neural_net", 0), 0, "never opened")
                self.assertNotIn('id="o2-provenance"', res["fullHtml"])

    def test_index_and_record_from_different_copies_are_never_verified(self):
        a = rec_for("SYN_1")
        b = copy.deepcopy(a)
        _m(b)["points"][0]["value"] = 2.0
        self.write({("SYN_1", "neural_net"): a})
        _idx, first = self.server_replies()
        self.write({("SYN_1", "neural_net"): b})
        _idx, second = self.server_replies()
        self.assert_green(self.page(first))
        self.assert_green(self.page(second))
        url = "/api/o2/record/SYN_1/neural_net"
        res = self.page({"/api/o2/index": first["/api/o2/index"], url: second[url]})
        self.assert_not_green(res)
        self.assertIn("do not come from the same checked copy", res["fullHtml"])
        self.assertNotIn('id="o2-provenance"', res["fullHtml"])

    def test_page_needs_a_whole_verdict_on_both_replies(self):
        self.write({("SYN_1", "neural_net"): rec_for("SYN_1")})
        _idx, good = self.server_replies()
        url = "/api/o2/record/SYN_1/neural_net"
        holders = {"index": lambda r: r["/api/o2/index"]["body"]["records"][0], "record": lambda r: r[url]["body"]}
        changes = {"absent": lambda h: h.pop("verdict"), "words": lambda h: h.update(verdict="trusted"),
                   "null": lambda h: h.update(verdict=None),
                   "other version": lambda h: h["verdict"].update(contract_version="o2.v1.4"),
                   "other record": lambda h: h["verdict"].update(experiment_id="SYN_2"),
                   "other family": lambda h: h["verdict"].update(family="catboost"),
                   "other copy": lambda h: h["verdict"].update(cache_generation="d" * 64),
                   "other hash": lambda h: h["verdict"].update(record_sha256="d" * 64),
                   "a check failed": lambda h: h["verdict"]["checks"].update(contract=False),
                   "a check left out": lambda h: h["verdict"]["checks"].pop("identity_consistent"),
                   "an extra check": lambda h: h["verdict"]["checks"].update(luck=True),
                   "cache_verified left out": lambda h: h.pop("cache_verified")}
        self.assert_green(self.page(good))
        for where, holder in holders.items():
            for name, change in changes.items():
                with self.subTest(where=where, change=name):
                    routes = copy.deepcopy(good)
                    change(holder(routes))
                    self.assert_not_green(self.page(routes))

    def test_receipt_is_bound_to_the_verified_cache_manifest(self):
        rec = {("SYN_1", "catboost"): rec_for("SYN_1", "catboost")}
        self.write(rec)
        with open(os.path.join(self.cache, "cache_manifest.json"), "rb") as fh:
            sha = hashlib.sha256(fh.read()).hexdigest()
        good = {"copied_at": "2026-12-08T20:00:00Z", "cache_manifest_sha256": sha, "source_host": "h"}

        def copied(receipt, raw=None):
            with open(os.path.join(self.cache, "copy_receipt.json"), "w") as fh:
                fh.write(raw if raw is not None else json.dumps(receipt))
            idx = self.index()
            body = self.get("/api/o2/record/SYN_1/catboost")[1]
            if idx["records"]:
                self.assertEqual(idx["copied_at"], body["copied_at"])
            return idx["copied_at"]
        self.assertEqual(copied(good)["value"], "2026-12-08T20:00:00Z")
        for name, bad in (("other manifest", dict(good, cache_manifest_sha256="f" * 64)),
                          ("no manifest", {"copied_at": good["copied_at"]}), ("extra key", dict(good, note="x")),
                          ("no zone", dict(good, copied_at="2026-12-08T20:00:00")), ("a list", [good]),
                          ("number", dict(good, copied_at=5))):
            with self.subTest(name):
                got = copied(bad)
                self.assertEqual((got["value"], got["status"]), (None, "invalid"))
                self.assertTrue(got["reason"])
        self.assertIsNone(copied(None, raw='{"copied_at": 1, "copied_at": "2026-12-08T20:00:00Z"}')["value"])
        self.write(rec, sha_override="f" * 64)          # the manifest itself fails its check
        self.assertIsNone(copied(good)["value"])

    def test_proxmox_live_output_never_enters_the_historical_cache(self):
        series = {"name": "cpustat.cpu", "unit": "fraction", "scope": "one host",
                  "series_identity": {"source": "proxmox", "node": "n", "measurement": "cpustat", "field": "cpu", "tags": {}},
                  "points": [{"step": 1, "step_kind": "unix_time_s", "value": 0.5, "valid": True}],
                  "points_left_out_time_outside_window": 0, "status": "recorded", "source": "day file"}
        live = {"schema_version": "o2.v1", "classification": "live", "kind": "proxmox_live_series", "node": "n",
                "day_utc": "2026-12-09", "source_file": "/x", "source_file_sha256": "0" * 64, "filters": {},
                "lines_read": 1, "lines_invalid": 0, "lines_filtered": 0, "lines_time_outside_window": 0,
                "measurements": [series], "not_series": []}
        posing = dict(live, classification="historical", experiment_id="LIVE_2", family="neural_net",
                      provenance=rec_for("LIVE_2")["provenance"])
        carried = rec_for("LIVE_3")
        carried["measurements"].append(series)
        kind = rec_for("LIVE_4")
        kind["kind"] = "proxmox_live_series"
        self.write({("LIVE_1", "neural_net"): live, ("LIVE_2", "neural_net"): posing,
                    ("LIVE_3", "neural_net"): carried, ("LIVE_4", "neural_net"): kind})
        idx, routes = self.server_replies()
        self.assertEqual((idx["records"], len(idx["excluded"])), ([], 4))
        self.assert_not_green(self.page(routes))

    def test_extractor_build_must_be_the_one_the_cache_names(self):
        self.write({("SYN_1", "catboost"): rec_for("SYN_1", "catboost")},
                   manifest_tweak=lambda m: m.update(builder_script_sha256="a" * 64))
        self.assertIn("builder_script_sha256", self.excluded("SYN_1", "catboost")["detail"])

    def test_one_validator_object_and_no_backfill_left(self):
        self.assertIs(ti.ex.o2v, serve.o2v)
        self.assertIs(serve.o2v, o2v)
        for path in ("serve.py", "o2_validate.py", "ingest/extract_step5.py", "static/app.js"):
            with open(os.path.join(ROOT, "observation_console", path), encoding="utf-8") as fh:
                src = fh.read()
            for word in ("filled_by", "contract_gaps", "contract_complete", "allow_pre_v13", "FORBIDDEN_TIME_SERIES",
                         "ALLOWED_PHRASES"):
                self.assertNotIn(word, src, path)


@unittest.skipUnless(tv.NODE, "node not available in this environment")
class OnThePageS258a(TrustBase):
    """s178a findings 9 and 11: what the record holds is on the page, and what could not be checked is named."""
    NOT_CHECKED = "could not be checked against the model file"

    def shown(self, r, section):
        """(what a reader sees, everything including technical details) of one section of a verified page."""
        shutil.rmtree(os.path.join(self.cache, "records"), ignore_errors=True)
        self.write({(r["experiment_id"], r["family"]): r})
        idx, routes = self.server_replies()
        self.assertEqual(idx["excluded"], [])
        res = self.page(routes)
        self.assert_green(res)
        node = tv._by_id(res["fullHtml"], section)
        return tv._visible_text(node), node.all_text()

    def unchecked(self, r):
        seen, _ = self.shown(r, "o2-config-stages")
        m = re.search(re.escape(self.NOT_CHECKED) + r"\. They are only what the training run reported: ([^.]*)\.", seen)
        self.assertEqual(m is None, self.NOT_CHECKED not in seen)
        return m.group(1).split(", ") if m else []

    # ---- finding 9
    def test_built_with_settings_the_model_file_does_not_hold_are_named(self):
        r = rec_for("SYN_1")
        _cross(r, True, hidden_layers=[8], batch_size=256, epochs=110, optimizer="adam")
        self.assertEqual(self.unchecked(r), ["batch_size", "epochs", "optimizer"])
        _, full = self.shown(r, "o2-config-stages")
        self.assertIn("not compared: batch_size = 256; epochs = 110; optimizer = adam | source: s", full)

    def test_a_setting_name_the_page_does_not_know_stays_under_technical_details(self):
        """The server refuses such a record; here its good reply is changed after the server judged it."""
        r = rec_for("SYN_1")
        _cross(r, True, epochs=110)
        self.write({("SYN_1", NN): r})
        _idx, routes = self.server_replies()
        eff = routes["/api/o2/record/SYN_1/neural_net"]["body"]["record"]["configuration"]["effective"]
        eff["cross_check"]["built_with"]["sure_winner"] = 1
        node = tv._by_id(self.page(routes)["fullHtml"], "o2-config-stages")
        self.assertIn("reported: epochs, another setting.", tv._visible_text(node))
        self.assertNotIn("sure_winner", tv._visible_text(node))
        self.assertIn("sure_winner = 1", node.all_text())

    def test_nothing_is_named_when_every_setting_was_compared(self):
        r = rec_for("SYN_1", CB)
        self.assertEqual(self.unchecked(r), [])                        # Step 5 recorded no comparison
        _cross(r, True, iterations=200, depth=8, tree_count=195)
        self.assertEqual(self.unchecked(r), [])

    def test_the_page_names_exactly_what_the_validator_passes_over(self):
        """A wrong value is caught where the validator compares. Where it is not caught, the page must say so."""
        cases = {CB: dict(iterations=200, depth=8, tree_count=195, learning_rate=0.1),
                 "lightgbm": dict(n_estimators=200, max_depth=8, tree_count=195, subsample=0.5, learning_rate=0.1),
                 "xgboost": dict(n_estimators=200, max_depth=8),
                 NN: dict(hidden_layers=[8], dropout=0.5, batch_size=256, full_batch=True)}
        wrong = {"hidden_layers": [9], "full_batch": False, "subsample": 0.25, "learning_rate": 0.2, "dropout": 0.25}
        for fam, built in cases.items():
            with self.subTest(fam):
                r = rec_for("SYN_1", fam)
                _cross(r, True, **built)
                self.assertEqual(o2v.self_check_problems(r), [])
                passed_over = []
                for k, v in built.items():
                    bad = copy.deepcopy(r)
                    _cross(bad, True, **dict(built, **{k: wrong[k] if k in wrong else v + 1}))
                    if not o2v.self_check_problems(bad):
                        passed_over.append(k)
                self.assertTrue(passed_over)
                self.assertEqual(self.unchecked(r), passed_over)

    def test_every_setting_is_named_when_the_built_stage_could_not_be_read(self):
        r = rec_for("SYN_1", CB)
        r["configuration"]["effective"] = dict(NR)
        _cross(r, True, iterations=200, depth=8)
        self.assertEqual(self.unchecked(r), ["iterations", "depth"])

    def test_the_page_and_the_validator_use_the_same_two_tables(self):
        with open(os.path.join(ROOT, "observation_console", "static", "app.js"), encoding="utf-8") as fh:
            js = fh.read()
        for name, want in (("O2_SAME_SETTING", o2v.SAME_SETTING), ("O2_KEPT_TREES", o2v.KEPT_TREES)):
            self.assertEqual(json.loads(re.search(r"const %s = (\{.*?\});" % name, js, re.S).group(1)), want)

    # ---- finding 11
    def test_every_caution_the_extractor_writes_has_plain_words_on_its_own_card(self):
        with open(ti.ex.__file__, encoding="utf-8") as fh:
            texts = sorted(set(re.findall(r'\["caution"\] = "([^"]+)"', fh.read())))
        self.assertEqual(len(texts), 3)
        attribution, importance, linear = texts
        table = [{"feature": "skip_min", "magnitude": 1.0}]
        seen = {}
        for text, fam, name, value in (
                (linear, NN, "layer_health.dead_pct", 12.5), (attribution, NN, "feature_attribution_top_10", table),
                (importance, CB, "feature_importance_top_10", [{"feature": "skip_min", "importance": 1.0}]),
                ("a caution nobody has written yet", NN, "val_loss", None),
                # s266a (attack s263a, break 1): the same words beside another number, or beside no number at all
                (importance, NN, "val_loss", None), (attribution, NN, "layer_health.dead_pct", 12.5),
                (linear, CB, "feature_importance_top_10", [{"feature": "skip_min", "importance": 1.0}]),
                (importance, NN, "feature_importance_top_10", "missing")):
            with self.subTest(text=text, name=name, value=value):
                r = rec_for("SYN_1", fam)
                if name == "val_loss":
                    r["measurements"][0]["caution"] = text
                elif value == "missing":
                    _add_m(r, name, kind="table", value=None, status="not_recorded", reason="r", caution=text)
                else:
                    _add_m(r, name, kind="table" if isinstance(value, list) else "scalar", value=value, caution=text)
                visible, full = self.shown(r, "o2-measurements")
                self.assertNotIn(text, visible, "the record's own words belong under technical details")
                self.assertIn("caution: " + text, full)
                self.assertEqual(visible.count("Caution: "), 1)
                seen[text, fam, name] = re.search(r"Caution: [^.]*\.", visible).group()
        words = list(seen.values())
        self.assertEqual(len(set(words)), 4)
        self.assertEqual(set(words[3:]), {"Caution: the record adds a warning about this number."})
        self.assertNotIn("Caution: ", self.shown(rec_for("SYN_1"), "o2-measurements")[0])

    def test_facts_beside_a_number_are_under_its_technical_details(self):
        r = rec_for("SYN_1")
        r["measurements"][0].update(definition="linear_zero", by_class={"run": 12.5})
        r["measurements"][1].update(status="invalid", recorded_value=-7)
        visible, full = self.shown(r, "o2-measurements")
        for words in ("definition: linear_zero", 'by_class: {"run":12.5}', "value in the file, not used (recorded_value): -7"):
            self.assertIn(words, full)
            self.assertNotIn(words, visible)
        self.assertNotIn("-7", visible)

    def test_facts_beside_a_stage_are_on_its_card(self):
        r = rec_for("SYN_1")
        cfg = r["configuration"]
        cfg["selected"]["optuna_best_trial"] = 14
        cfg["configured"] = {"value": {"dropout": 0.9}, "status": "recorded", "source": "s", "overrides": {
            "dropout": {"source": "cli --dropout", "requested": 1.5, "trial_sampled": 0.5, "in_force": 0.9, "clamped": True}}}
        cfg["effective"].update(precision_note="6 digits", absent_from_artifact={"keys": ["optimizer", "epochs"], "reason": "WHY"})
        visible, full = self.shown(r, "o2-config-stages")
        for words in ("optuna_best_trial: 14", '"requested":1.5', "precision_note: 6 digits",
                      "absent_from_artifact: optimizer, epochs | reason: WHY"):
            self.assertIn(words, full)
            self.assertNotIn(words, visible)
        self.assertIn("given on the command line, in place of what the search chose", visible)
        self.assertIn("does not store every training setting", visible)
        # s266a (attack s263a, break 2): one entry that does not say so, and the page does not say it either
        cfg["configured"]["value"]["learning_rate"] = 0.1
        # s275a (attack s271a, break 3): the source is compared as a whole, with the setting's own name
        for other in ({}, {"source": "cli"}, {"source": "client --x"}, {"source": "cli was not used"},
                      {"source": "cli --learning-rate was not given; manifest default"}, {"source": "cli --help"},
                      {"source": "cli --dropout"}, {"source": "cli --learning-rate\n"}):
            cfg["configured"]["overrides"]["learning_rate"] = other
            visible, full = self.shown(r, "o2-config-stages")
            self.assertNotIn("command line", visible)
            self.assertIn("lists changes to some settings, without saying clearly where they came from", visible)
            self.assertIn('"requested":1.5', full)
        cfg["configured"]["overrides"]["learning_rate"] = {"source": "cli --learning-rate"}
        self.assertIn("given on the command line", self.shown(r, "o2-config-stages")[0])
        cfg["configured"]["overrides"] = {}
        visible = self.shown(r, "o2-config-stages")[0]
        self.assertNotIn("command line", visible)
        self.assertNotIn("lists changes to some settings", visible)

    def test_s266a_absent_setting_names_are_setting_names(self):
        """Attack s263a, break 3: the names are a closed list, so the list cannot hold seeds under any spelling."""
        real = {NN: ["learning_rate", "batch_size", "epochs", "optimizer", "weight_decay", "early_stopping_patience"],
                "xgboost": ["max_depth", "learning_rate", "subsample", "colsample_bytree", "n_estimators", "tree_method",
                            "device", "random_state"]}
        with open(ti.ex.__file__, encoding="utf-8") as fh:
            src = fh.read()
        written = [re.findall(r'"([^"]+)"', k) for k in re.findall(r'absent_from_artifact=\{"keys": \[([^\]]*)\]', src)]
        self.assertEqual(sorted(written), sorted(real.values()), "every list the extractor writes is tested here")
        for fam, keys in real.items():
            r = rec_for("SYN_1", fam)
            r["configuration"]["effective"]["absent_from_artifact"] = {"keys": keys, "reason": "r"}
            self.assertEqual(o2v.record_problems(r), [])
        for bad in (["998877", "112233"], ["epochs", "998877"], ["seed_5"], ["a1", "b2", "c3"], ["epochs 998877"],
                    ["device"], ["hit_probability"]):
            with self.subTest(bad):
                r = rec_for("SYN_1")
                r["configuration"]["effective"]["absent_from_artifact"] = {"keys": bad, "reason": "r"}
                probs = o2v.record_problems(r)
                self.assertEqual(len(probs), 1, probs)
                self.assertIn("closed list", str(probs[0]))
                self.assertNotIn("998877", str(probs[0]))

    def test_what_the_folder_holds_and_the_record_does_not_is_listed(self):
        r = rec_for("SYN_1")
        self.assertNotIn("was not read into this record", self.shown(r, "o2-missing")[0])
        r["available_not_ingested"] = [{"name": "N1", "path": "/p", "reason": "WHY"}]
        visible, full = self.shown(r, "o2-missing")
        self.assertIn("holds one more thing that was not read into this record", visible)
        self.assertIn("available_not_ingested: N1 at /p (WHY)", full)
        self.assertNotIn("N1", visible)

    def test_a_broken_fact_is_never_shown_on_a_verified_page(self):
        """The page alone: the server's good reply is changed after the server judged it."""
        r = rec_for("SYN_1")
        r["measurements"][0].update(caution="c", definition="d")
        r["measurements"][1].update(status="invalid", recorded_value=1)
        r["available_not_ingested"] = [{"name": "n", "path": "/p", "reason": "w"}]
        r["configuration"]["effective"].update(precision_note="p", absent_from_artifact={"keys": ["epochs"], "reason": "w"})
        _cross(r, True, epochs=1)
        self.write({("SYN_1", NN): r})
        _idx, routes = self.server_replies()
        self.assert_green(self.page(routes))
        eff = ("configuration", "effective")
        for path, bad in ((("measurements", 0, "caution"), {"x": 1}), (("measurements", 0, "caution"), ""),
                          (("measurements", 0, "definition"), 5), (("measurements", 1, "recorded_value"), "1"),
                          (eff + ("precision_note",), ["p"]), (eff + ("absent_from_artifact",), "epochs"),
                          (eff + ("absent_from_artifact", "keys"), "epochs"), (eff + ("absent_from_artifact", "reason"), ""),
                          (eff + ("cross_check", "built_with"), ["epochs"]), (eff + ("cross_check", "source"), 1),
                          (("available_not_ingested",), "n"), (("available_not_ingested", 0, "path"), 1)):
            with self.subTest(path=path, bad=bad):
                changed = copy.deepcopy(routes)
                rec = changed["/api/o2/record/SYN_1/neural_net"]["body"]["record"]
                tv._at(rec, path[:-1])[path[-1]] = bad
                self.assert_not_green(self.page(changed))


if __name__ == "__main__":
    unittest.main()
