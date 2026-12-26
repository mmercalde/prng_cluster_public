"""Observation Console O2: the one validator for observation records (contract o2.v1.3).

Shared by the extractor (ingest/extract_step5.py, before it writes) and the server (serve.py, before any
trust decision). Contract: docs/research/console/O2_OBSERVATION_CONTRACT_v1.md. Design review:
docs/exchange/from_beta/X-CONSOLE-O2-TRUST_R2_BETA_REVIEW.md.

Each question has one function; a list of problems is the answer (empty list = passes):
  version_problem(...)          is this a record of this contract version, an older one, or unknown
  manifest_problems(...)        cache_manifest.json: closed keys and types
  source_manifest_problem(...)  does the cache name the pinned preservation manifest
  record_problems(...)          one record: closed keys, types and status words, then meaning: identity, layer
                                chain, histogram arithmetic, agreement between the evidence entries
  original_problems(...)        contract trust chain 1, as recorded by the extractor
  identity_problems(...)        the extractor's own identity checks and their summary
  self_check_problems(...)      what the record itself says failed, or says matched although it differs
  receipt_block(...)            copied_at, only from a receipt that names the verified cache manifest
  copy_problem(...), verdict(...)  the trust decision: every check above, as (check, reason code, detail)

Every failure carries a code of REASONS. The sentence a reader sees comes from that table alone; the detail may quote
the record and is technical evidence only.
Contract rule 5 (no untested hit probability, no seed or candidate list) is defined once, under "contract rule 5" below:
what a number may be is fixed by closed, typed lists, not by the words in its name.
Free text (source, reason, scope, notes) can never earn trust; the page shows it as technical evidence only. It loses
trust only when it states a hit probability or lists seeds (rule5_text).

Standard library only. Nothing here opens a file or writes one.
"""
import collections
import datetime
import json
import math
import re
from fractions import Fraction

SCHEMA = "o2.v1"                                  # format identifier (schema_version)
CONTRACT_VERSION = "o2.v1.3"                      # the one contract version this code accepts
OLDER_CONTRACT_VERSIONS = ("o2.v1.1", "o2.v1.2")  # recognised, never trusted
OLDER_LABEL = "Older record, not verified"
UNKNOWN_VERSION_LABEL = "Record version could not be verified"

# Contract trust chain 1: the preservation manifest (row B125).
CONTRACT_MANIFEST_NAME = "STEP5_EXPERIMENTS_SHA256SUMS.txt"
CONTRACT_MANIFEST_SHA256 = "29f2c7e26268789159e531b4ef05bf3ee59531ca15ee901c30b025cd865b27f7"
EXTRACTOR_SCRIPT = "observation_console/ingest/extract_step5.py"

DETAILS_SHOWN = 10                                # an excluded record lists this many details per reason
RECORD_MAX_BYTES = 2 * 1024 * 1024                # contract rule 7
CACHE_MAX_BYTES = 100 * 1024 * 1024               # contract rule 7

# The checks a verdict reports. A record is trusted only when every one of them passes.
CHECK_VERSION = "record_version"
CHECK_OLDER = "older_version"                     # CHECK_VERSION's failure name for a recognised older version
CHECK_CACHE = "cache_verified"                    # contract trust chain 2
CHECK_CONTRACT = "contract"
CHECK_ORIGINAL = "original_verified"              # contract trust chain 1
CHECK_IDENTITY = "identity_consistent"

# reason code -> (failed check, the one plain sentence shown for it). The page holds the same sentences by code
# (static/app.js O2_PLAIN_REASON); a test keeps the two equal.
REASONS = {
    "older_version": (CHECK_OLDER, OLDER_LABEL),
    "record_version": (CHECK_VERSION, UNKNOWN_VERSION_LABEL),
    "cache_manifest": (CHECK_CACHE, "The list of fingerprints for this copy failed its own check, so nothing in the "
                                    "copy can be relied on"),
    "cache_path": (CHECK_CACHE, "The list of files names something that is not a record"),
    "cache_listed_twice": (CHECK_CACHE, "The record is on the list of files more than once"),
    "cache_not_listed": (CHECK_CACHE, "The file is here but is not on the list of files"),
    "cache_unreadable": (CHECK_CACHE, "The record's file is missing here or could not be read"),
    "cache_changed": (CHECK_CACHE, "The record's file here does not match its recorded fingerprint"),
    "contract_manifest": (CHECK_CONTRACT, "The list of files does not follow the agreed layout"),
    "contract_json": (CHECK_CONTRACT, "The record's file is damaged or cannot be read in only one way"),
    "contract_layout": (CHECK_CONTRACT, "The record does not follow the agreed layout, or parts of it contradict "
                                        "each other"),
    "contract_rule5": (CHECK_CONTRACT, "The record holds a name or a statement that is not on this console's list of allowed "
                                       "settings and measurements (that list keeps untested probabilities and seed lists "
                                       "out)"),
    "contract_class": (CHECK_CONTRACT, "The record is not marked as a finished run"),
    "contract_builder": (CHECK_CONTRACT, "The record was read out by a different program version than the list of "
                                         "files says"),
    "self_check": (CHECK_CONTRACT, "One of the record's own checks failed, so what was built may not be what the run says it "
                                   "built"),
    "uncheckable": (CHECK_CONTRACT, "The record could not be checked"),
    "original_manifest": (CHECK_ORIGINAL, "The copy does not name the agreed list of original fingerprints"),
    "original_files": (CHECK_ORIGINAL, "An original training file could not be matched to its recorded fingerprint"),
    "original_unverified": (CHECK_ORIGINAL, "Part of the record is marked as not checked against its source"),
    "identity_missing": (CHECK_IDENTITY, "The record does not say whether its own files belong together"),
    "identity_failed": (CHECK_IDENTITY, "The record's files do not all belong to the same run"),
}

STATUSES = ("recorded", "not_recorded", "not_applicable", "invalid", "unverified")
NOT_RECORDED_STATUSES = STATUSES[1:]
CLASSIFICATIONS = ("synthetic", "historical", "live")
CHECKPOINTS = {"neural_net": "best_model.pth", "catboost": "best_model.cbm",
               "lightgbm": "best_model.txt", "xgboost": "best_model.json"}
FAMILIES = tuple(CHECKPOINTS)
LAYERED_FAMILIES = ("neural_net",)                # contract v1.3: weights per layer; the others are trees
PHASES = ("final_fit", "optuna_trial", "cv_fold")
CHECKPOINT_STATES = ("terminal_epoch", "restored_best", "intermediate")
SEVERITIES = ("ok", "warning", "critical")       # training_diagnostics.py: the three words of its health check
COLUMN_CLASSES = ("constant", "run", "trial", "local", "unclassified")   # training_diagnostics.py COLUMN_CLASSES + its fallback
# An experiment's files lie in a folder that carries its name. The two whose folder has another name are listed here.
EXPERIMENT_FOLDERS = {"run06r2c": "run06r2c_20261206", "seed42_rerun": "step5_rerun_20261208"}
ARTIFACT_ROLES = ("checkpoint", "chapter14_report", "stage_identity", "sidecar", "archived_checkpoint", "run_log")
STAGES = ("selected", "configured", "effective", "retained")
ACTIVATIONS = ("relu", "leaky_relu", "leaky_relu(0.01)", "elu", "selu", "gelu", "silu", "mish", "softplus", "tanh",
               "sigmoid", "identity")
NORMALIZATIONS = ("batchnorm1d", "layernorm", "groupnorm")     # each has a scale and a shift per unit
MEASUREMENT_KINDS = ("series", "scalar", "table", "label")
DTYPES = ("float16", "bfloat16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8", "bool")
INTEGER_DTYPES = dict({"int%d" % n: (-2 ** (n - 1), 2 ** (n - 1) - 1) for n in (8, 16, 32, 64)},
                      uint8=(0, 255), bool=(0, 1))
WEIGHT_BINS = 32                                  # contract v1.3: 32 equal bins
CONSTANT_HALF_WIDTH = 0.5                         # constant tensor: bins span value +- 0.5 (numpy.histogram)
WEIGHT_PARTS = (("weights", "weight"), ("bias", "bias"))   # layer key -> state_dict suffix

# The measurements a record may hold: name -> kind. Closed, so a new claim cannot arrive under a new name. A new
# diagnostic is added here and in static/app.js O2_MEASUREMENT_LABELS, with its fixed heading.
MEASUREMENTS = {
    "train_loss": "series", "val_loss": "series", "learning_rate": "series",
    "final_train_loss": "scalar", "final_val_loss": "scalar", "best_val_loss": "scalar", "best_val_round": "scalar",
    "best_val_round_number": "scalar", "best_iteration": "scalar", "rounds_captured": "scalar",
    "rounds_run": "scalar", "used_rounds": "scalar", "used_round_number": "scalar", "overfit_gap": "scalar",
    "early_stopping_triggered": "scalar", "unused_feature_pct": "scalar",
    "gradient_health.vanishing": "scalar", "gradient_health.exploding": "scalar",
    "gradient_health.dead_neuron_pct": "scalar", "gradient_health.gradient_spread_ratio": "scalar",
    "layer_health.gradient_norm": "scalar", "layer_health.dead_pct": "scalar",
    "sidecar.r2": "scalar", "sidecar.val_mae": "scalar", "sidecar.train_mae": "scalar", "sidecar.test_mae": "scalar",
    "feature_attribution_top_10": "table", "feature_importance_top_10": "table", "feature_column_classes": "table",
    "chapter14_diagnosis": "label",
}
TOP_10_NUMBER = {"feature_attribution_top_10": "magnitude", "feature_importance_top_10": "importance"}
TOP_10_ROWS = 10
MAX_NESTING = 32                                  # objects and lists inside each other; real records use under 10

KEPT_TREES = {"catboost": "tree_count", "lightgbm": "trees_in_model_file", "xgboost": "num_trees"}
BUILT_ROUNDS = {"catboost": "iterations", "lightgbm": "num_iterations", "xgboost": "n_estimators"}
INPUT_WIDTH_SETTINGS = ("input_features", "input_dim", "feature_count", "num_feature")
# The trainer's argument name -> the name the model file uses for the same setting.
SAME_SETTING = {"lightgbm": {"n_estimators": "num_iterations", "subsample": "bagging_fraction",
                             "subsample_freq": "bagging_freq", "colsample_bytree": "feature_fraction"}}
SETTING_TOLERANCE = 1e-5                          # the LightGBM model text prints 6 significant digits
CLOCK_ALLOWANCE = datetime.timedelta(minutes=5)   # two machines' clocks (build on VM101, receipt on SER8)
ZONE_ALLOWANCE = datetime.timedelta(hours=14)     # a local time without a zone, against UTC

NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
HEX64_RE = re.compile(r"[0-9a-f]{64}")
HEX40_RE = re.compile(r"[0-9a-f]{40}")
COMMIT_RE = re.compile(r"[0-9a-f]{7,40}|unknown")
SETTING_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.:-]{0,63}")
TENSOR_KEY_RE = re.compile(r"network\.(\d+)\.(weight|bias)")

# Closed objects: (required keys, optional keys). Any other key is refused.
STATUS_KEYS = (("value", "status"), ("source", "reason", "reference", "null_keys_dropped"))
KEYS = {
    "record": (("schema_version", "classification", "experiment_id", "family", "source_identity", "data_identity",
                "time", "provenance", "configuration", "topology", "measurements", "missing"),
               ("available_not_ingested", "sample", "training_history")),
    "source_identity": (("run", "code_commit", "code_label", "checkpoint_file", "fit", "trial", "split_seed"),
                        ("experiment_folder", "code_commit_full", "code_label_source", "checkpoint_sha256",
                         "step5_run_id", "model_id")),
    "data_identity": (("survivor_file_sha256", "n_features", "split"),
                      ("n_survivors", "training_window", "holdout_window")),
    "window": ((), ("start_draw", "end_draw", "draw_count")),
    "time": (("measured_at", "artifact_completed_at", "extracted_at", "copied_at"), ("training_started_at_local",)),
    "provenance": (("original_artifacts", "original_verified", "extractor", "identity_checks",
                    "identity_consistent"), ()),
    "artifact": (("role", "source_path", "sha256", "trust_anchor"), ("bytes",)),
    "trust_anchor": (("manifest", "manifest_sha256", "listed_sha256", "match"), ("reason",)),
    "extractor": (("script", "git_commit", "script_sha256", "contract_version"),
                  ("script_state", "source_root", "manifest_path", "manifest_sha256", "config_path",
                   "config_sha256")),
    "check": (("check", "ok"), ()),
    "split": ((), ("seed", "seed_source", "generator", "n_total", "n_test", "permutation_sha256")),
    "override": ((), ("source", "requested", "trial_sampled", "in_force", "clamped")),
    "configuration": (STAGES, ()),
    "absent_from_artifact": (("keys", "reason"), ()),
    "cross_check": (("source", "built_with", "match_recorded_by_step5"), ()),
    "tree_topology": (("status", "reason", "layers", "weights"), ("evidence",)),
    "nn_topology": (("status", "evidence", "layers"), ("source", "reason")),
    "input_layer": (("name", "width"), ("weights", "bias", "evidence")),
    "weighted_layer": (("name", "width", "weights", "bias"),
                       ("in_width", "state_dict_index", "linear_params_incl_bias", "evidence", "activation",
                        "normalization", "normalization_params", "dropout")),
    "weight_block": (("status", "tensor_key", "source", "count", "mean", "std", "min", "max", "l2_norm", "bins",
                      "counts"),
                     ("shape", "scope", "dtype", "stats_dtype", "nonfinite_count", "std_kind", "bins_note")),
    "measurement": (("name", "unit", "scope", "series_identity", "points", "status"),
                    ("kind", "value", "source", "reason", "layer", "definition", "caution", "by_class",
                     "recorded_value")),
    "series_identity": (("phase", "trial", "fold", "fit_id", "checkpoint_state"), ()),
    "point": (("step", "step_kind", "value", "valid"), ("status",)),
    "invalid_point": (("step", "step_kind", "value", "valid", "status", "reason"), ()),
    "label": (("severity", "issues", "suggested_fixes"), ()),
    "missing": (("name", "status", "reason"), ("reference",)),
    "available_not_ingested": (("name", "path", "reason"), ()),
    # training_history: the report's full training curves (row B128 c); only a run with that switch on has one.
    "history": (("status", "source", "schema", "rounds_run", "rounds_recorded", "rounds_limit", "round_stride",
                 "every_round", "round", "train_loss", "val_loss", "faults"), ()),
    "history_layered": (("status", "source", "schema", "rounds_run", "rounds_recorded", "rounds_limit",
                         "round_stride", "every_round", "round", "train_loss", "val_loss", "faults", "learning_rate",
                         "loss", "batches", "states", "layer_figures", "layer_figure_digits", "layer_stride",
                         "layer_rounds", "layers", "weight_histograms", "gaps"), ("layer_figures_left_out",)),
    "history_left_out": (("figures", "reason"), ()),
    "history_gaps": (("values", "gap_rounds"), ()),
    "history_loss": (("function", "reduction"), ()),
    "history_batches": (("from_round", "count", "sizes"), ()),
    "history_states": (("terminal", "restored_best"), ()),
    "history_state": (("round", "epoch_number"), ()),
    "history_histograms": (("bins", "stride", "rounds", "edges", "elements", "counts"), ()),
    "history_fault": (("count", "first_error"), ()),
    "history_gap": (("count", "first_round"), ()),
    # contract_version is required too; its absence is reported by version_problem, with its own label.
    "cache_manifest": (("schema_version", "built_at", "builder", "records", "source_manifest"),
                       ("contract_version", "builder_script_sha256")),
    "source_manifest": (("name", "sha256", "matches_contract"), ()),
    "manifest_entry": (("path", "sha256", "bytes"), ()),
    "copy_receipt": (("copied_at", "cache_manifest_sha256"), ("source_host",)),
}
NO_ANSWER = "absent"                              # cross_check: Step 5 recorded neither a match nor a mismatch
STAGE_EXTRA = {"selected": ("optuna_best_trial",), "configured": ("overrides",),
               "effective": ("absent_from_artifact", "cross_check", "checks", "precision_note"), "retained": ()}
INVALID_TENSOR_EXTRA = ("tensor_key", "shape", "dtype", "count", "nonfinite_count")


# --------------------------------------------------------------------------- small checks

class Problem(str):
    """A problem text that carries a reason code other than contract_layout."""
    code = "contract_layout"


def _coded(code, text):
    p = Problem(text)
    p.code = code
    return p


def failure(code, detail):
    """One failed check: (check, reason code, technical detail)."""
    return REASONS[code][0], code, str(detail)


def too_deep(node):
    """True when objects and lists sit inside each other more than MAX_NESTING levels. Never recurses."""
    stack = [(node, 1)]
    while stack:
        n, depth = stack.pop()
        if isinstance(n, (dict, list)):
            if depth > MAX_NESTING:
                return True
            stack.extend((v, depth + 1) for v in (n.values() if isinstance(n, dict) else n))
    return False


def strict_json(data):
    """Parse UTF-8 JSON bytes. ValueError for anything ambiguous: a repeated key, NaN, Infinity, bad nesting."""
    def constant(c):
        raise ValueError("non-finite constant %s" % c)

    def pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                raise ValueError("key %r appears twice in one object" % k)
            out[k] = v
        return out
    try:
        out = json.loads(data.decode("utf-8"), parse_constant=constant, object_pairs_hook=pairs)
    except RecursionError:
        raise ValueError("nested too deeply")
    if too_deep(out):
        raise ValueError("nested too deeply (more than %d levels)" % MAX_NESTING)
    return out


def _is(regex, v):
    return isinstance(v, str) and regex.fullmatch(v) is not None   # fullmatch: no trailing newline slips by


def _text(v):
    return isinstance(v, str) and bool(v.strip())


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def finite(v):
    """v as a finite float, or None. A bool is not a number; an int too large for a float is not finite."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def parse_iso(v):
    """An ISO-8601 time with a zone, as a datetime; None for anything else."""
    if not isinstance(v, str):
        return None
    try:
        t = datetime.datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo is not None else None


def local_time(v):
    """training_started_at_local: an ISO date and time, normally without a zone. Returned without its zone."""
    if not (isinstance(v, str) and len(v) > 10):
        return None
    try:
        return datetime.datetime.fromisoformat(v.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def _rule(test, words):
    """A value check: [] when test(v), else one problem."""
    return lambda v, where: [] if test(v) else ["%s %s" % (where, words)]


_c_text = _rule(_text, "is not non-empty text")
_c_hex64 = _rule(lambda v: _is(HEX64_RE, v), "is not a 64-hex sha256")
_c_hex40 = _rule(lambda v: _is(HEX40_RE, v), "is not a 40-hex git commit")
_c_count = _rule(lambda v: is_int(v) and v >= 0, "is not a non-negative integer")
# Step 5 split-seed domain (meta_prediction_optimizer_anti_overfit.py: an int in [0, 2**32)).
# Text is never a seed: a sidecar holding text here could carry a seed list (Beta R5 Q2).
_c_seed = _rule(lambda v: is_int(v) and 0 <= v < 2 ** 32, "must be an integer in [0, 2**32) (the Step 5 split-seed domain)")
_c_local = _rule(lambda v: local_time(v) is not None, "is not an ISO date and time")
_c_iso = _rule(lambda v: parse_iso(v) is not None, "is not an ISO time with a zone")
_c_phase = _rule(lambda v: v in PHASES, "is not one of %s" % (PHASES,))
_c_state = _rule(lambda v: v in CHECKPOINT_STATES, "is not one of %s" % (CHECKPOINT_STATES,))
_c_activation = _rule(lambda v: v in ACTIVATIONS, "is not one of %s" % (ACTIVATIONS,))
_c_normalization = _rule(lambda v: v in NORMALIZATIONS, "is not one of %s" % (NORMALIZATIONS,))
_c_dropout = _rule(lambda v: finite(v) is not None and 0 <= v <= 1, "is not a number from 0 to 1")


# --------------------------------------------------------------------------- contract rule 5, defined here and only here
#
# Rule 5 (O2-H): no hit probability without B118 evidence, no seed, candidate or pool list.
# It is applied by what a value IS. Everywhere a record can hold a number of its own choosing there is a closed list
# that says what each number means and what it can be:
#   SETTINGS         the trainer's settings, per model family (all four stages, overrides, built_with)
#   MEASUREMENTS     the measurements, with MEASUREMENT_RULES for type, range and family
#   top-10 tables    at most ten input columns with one non-negative number each; COLUMN_CLASSES for the counts
#   KEYS             every other object, the data split included
# No hit probability and no seed list is on these lists, so none can be held, whatever it is called. An input column is
# the opposite case: its name is data, so a column called global_reseed_probability is fine. Only a "name" that stands
# for one seed, candidate or number (seed_998877) is refused: a table of those would be a seed list.
# Free text holds no number the console uses. It is refused only when it states a hit probability or lists seeds.
# A new setting or diagnostic is added to its list, and to the page's list in static/app.js, in the same change.
RULE5_TEXT = "not on the closed list of settings and measurements (contract rule 5)"
_CHANCE = r"(?:probabilit(?:y|ies)|prob|chances?|likelihood|odds)"
_HIT = r"(?:calibrated|hits?|hitting|winn?(?:ing)?|pool|next[\W_]+draw)"
HIT_CHANCE_RE = re.compile(r"(?<![a-z])(?:%s[\W_]+(?:\w+[\W_]+)?%s|%s[\W_]+(?:(?:of|for|to)[\W_]+)?(?:(?:a|the)[\W_]+)?%s|"
                           r"hit[\W_]+rate)(?![a-z])" % (_HIT, _CHANCE, _CHANCE, _HIT), re.I)
SHARE_RE = re.compile(r"(?<![\w.])\d*\.\d+|\d\s*(?:%|pct|percent)", re.I)     # 0.91, .91, 91%, 91pct; not B118 or s154a
_ITEM, _MORE = r"(?:seed|candidate|survivor|pool|number)", r"(?:\s*(?:[,;]|and)\s*\d+)"
SEED_LIST_RE = re.compile(r"(?<![a-z])(?:%ss(?:[\W_]+[a-z]+){0,2}[\W_]+\d+%s+|%s[\W_]+\d+%s{2,})"      # "seed=1, 2464 test" is no list
                          % (_ITEM, _MORE, _ITEM, _MORE), re.I)
ONE_ITEM_RE = re.compile(_ITEM + r"s?[_.:-]?\d+|.*\d{5,}.*", re.I)


def rule5_text(text):
    """True when free text states a hit probability with a figure, or lists seeds or candidates."""
    return isinstance(text, str) and bool(
        HIT_CHANCE_RE.search(text) and SHARE_RE.search(text) or SEED_LIST_RE.search(text))


def rule5_meaning(text):
    """True when text that says what a number is (a unit, a word setting) says it is a hit probability."""
    return isinstance(text, str) and (HIT_CHANCE_RE.search(text) is not None or rule5_text(text))


WORD_RE = re.compile(r"[A-Za-z][A-Za-z_]*[0-9]?(?::[A-Za-z_]+)?")          # rmse, GPU, regression_l2, reg:squarederror
# A count is a JSON integer: 900.0 is refused where 900 is asked for, in range or not (contract v1.3 clarifications).
_yes_no = _rule(lambda v: isinstance(v, bool), "is not true or false")
_positive = _rule(lambda v: is_int(v) and v >= 1, "is not a whole number of at least 1")
_count = _rule(lambda v: is_int(v) and v >= 0, "is not a whole number of at least 0 (must not be negative)")
_depth = _rule(lambda v: is_int(v) and v >= -1, "is not a whole number (-1 means no limit)")
_number = _rule(lambda v: finite(v) is not None, "is not a finite number")
_not_negative = _rule(lambda v: finite(v) is not None and v >= 0, "is not a finite number, or it is negative (must not be negative)")
_share = _rule(lambda v: finite(v) is not None and 0 <= v <= 1, "is not a number from 0 to 1")
_percent = _rule(lambda v: finite(v) is not None and 0 <= v <= 100, "is not a number from 0 to 100")
_at_most_1 = _rule(lambda v: finite(v) is not None and v <= 1, "is not a finite number of at most 1")
_word = _rule(lambda v: _is(WORD_RE, v) and not rule5_meaning(v), "is not one plain word")
_version = _rule(lambda v: isinstance(v, str) and re.fullmatch(r"\d+(\.\d+){1,3}", v) is not None, "is not a version number")
_widths = _rule(lambda v: isinstance(v, list) and bool(v) and all(is_int(x) and x >= 1 for x in v),
                "is not a list of layer widths")

_TREE_SEARCH = {"n_estimators": _positive, "max_depth": _depth, "learning_rate": _not_negative, "subsample": _share,
                "colsample_bytree": _share}
SETTINGS = {
    "neural_net": {
        "hidden_layers": _widths, "layers": _widths, "n_layers": _positive, "layer_0": _positive, "layer_1": _positive,
        "layer_2": _positive, "layer_3": _positive, "input_features": _positive, "input_dim": _positive,
        "feature_count": _positive, "output_width": _positive, "output_dim": _positive, "activation": _c_activation,
        "use_leaky_relu": _yes_no, "normalize_features": _yes_no, "dropout": _share, "learning_rate": _not_negative,
        "weight_decay": _not_negative, "optimizer": _word, "batch_size": _positive, "full_batch": _yes_no,
        "epochs": _positive, "best_epoch": _count, "patience": _count, "early_stopping_patience": _count},
    "catboost": {
        "iterations": _positive, "depth": _positive, "learning_rate": _not_negative, "l2_leaf_reg": _not_negative,
        "loss_function": _word, "random_seed": _count, "task_type": _word, "use_best_model": _yes_no,
        "bootstrap_type": _word, "border_count": _positive, "grow_policy": _word, "tree_count": _count,
        "best_iteration_in_model": _count},
    "lightgbm": dict(
        _TREE_SEARCH, num_iterations=_positive, num_leaves=_positive, bagging_fraction=_share, bagging_freq=_count,
        feature_fraction=_share, subsample_freq=_count, min_data_in_leaf=_count, lambda_l1=_not_negative,
        lambda_l2=_not_negative, objective=_word, seed=_count, device_type=_word, early_stopping_round=_count,
        boosting=_word, tree_count=_count, trees_in_model_file=_count),
    "xgboost": dict(
        _TREE_SEARCH, booster=_word, objective=_word, num_feature=_positive, base_score=_number,
        num_parallel_tree=_positive, num_trees=_count, xgboost_version=_version),
}
# absent_from_artifact.keys: names of settings the model file does not hold. The family's settings, and the three
# XGBoost trainer settings the extractor names there. Anything else could be a seed list (contract rule 5).
ABSENT_ONLY = {"xgboost": ("tree_method", "device", "random_state")}

# name -> (what its number can be, the families that have it; None = all). Losses here are mean squared errors.
_NN, _TREES = LAYERED_FAMILIES, tuple(f for f in FAMILIES if f not in LAYERED_FAMILIES)
MEASUREMENT_RULES = {
    "train_loss": (_not_negative, None), "val_loss": (_not_negative, None), "learning_rate": (_not_negative, _NN),
    "final_train_loss": (_not_negative, None), "final_val_loss": (_not_negative, None),
    "best_val_loss": (_not_negative, None), "best_val_round": (_count, None), "best_val_round_number": (_count, None),
    "best_iteration": (_count, None), "rounds_captured": (_count, None), "rounds_run": (_count, None),
    "used_rounds": (_count, None), "used_round_number": (_count, None), "overfit_gap": (_number, None),
    "early_stopping_triggered": (_yes_no, None), "unused_feature_pct": (_percent, None),
    "gradient_health.vanishing": (_yes_no, _NN), "gradient_health.exploding": (_yes_no, _NN),
    "gradient_health.dead_neuron_pct": (_percent, _NN), "gradient_health.gradient_spread_ratio": (_not_negative, _NN),
    "layer_health.gradient_norm": (_not_negative, _NN), "layer_health.dead_pct": (_percent, _NN),
    "sidecar.r2": (_at_most_1, None), "sidecar.val_mae": (_not_negative, None), "sidecar.train_mae": (_not_negative, None),
    "sidecar.test_mae": (_not_negative, None),
    "feature_attribution_top_10": (None, _NN), "feature_importance_top_10": (None, _TREES),
    "feature_column_classes": (None, None), "chapter14_diagnosis": (None, None),
}


# training_history: the figures of one layer (training_diagnostics.py NN_LAYER_FIGURES). Closed like MEASUREMENTS.
HISTORY_SCHEMA = "tfm.training_curves.v2"
HISTORY_FIGURES = dict(
    {"%s_grad_%s" % (what, k): _not_negative for what in ("output", "weight", "bias")
     for k in ("l2", "mean_abs", "batch_max_abs")},
    train_output_mean=_number, train_output_std=_not_negative, train_output_zero_fraction=_share, dead_unit_pct=_percent,
    **{"%s_%s" % (part, k): rule for part in ("weight", "bias")
       for k, rule in (("mean", _number), ("std", _not_negative), ("min", _number), ("max", _number), ("l2", _not_negative))})
# missing[] names that a recorded training_history answers, per kind of model.
HISTORY_MISSING = ("full_round_history", "gradient_history", "activation_history", "weight_snapshots")
HISTORY_LEFT_OUT = tuple(k for k in HISTORY_FIGURES if k.startswith(("weight_grad_", "bias_grad_")))   # for want of room
HISTORY_OPTIONAL = ("dead_unit_pct",) + tuple(k for k in HISTORY_FIGURES if k.startswith("bias_"))


def settings_problems(v, family, where):
    """A settings object against the family's closed list. An unknown name carries the code contract_rule5."""
    if not (isinstance(v, dict) and v):
        return ["%s must be a non-empty object" % where]
    probs, known = [], SETTINGS[family]
    for k, x in v.items():
        if k in known:
            probs.extend(known[k](x, "%s.%s %r" % (where, k, x)))
        else:
            probs.append(_coded("contract_rule5", "%s.%s: %s" % (where, k, RULE5_TEXT)))
    return probs


def _overrides(v, family, where):
    """Settings a command line forced: setting name -> what was asked for, what the search had, what was in force."""
    if not isinstance(v, dict):
        return [where + " must be an object"]
    probs, known = [], SETTINGS[family]
    for k, o in v.items():
        w = "%s.%s" % (where, k)
        if k not in known:
            probs.append(_coded("contract_rule5", "%s: %s" % (w, RULE5_TEXT)))
            continue
        bad = _closed(o, "override", w)
        probs.extend(bad)
        if bad:
            continue
        for f, rule in (("source", _c_text), ("requested", _number), ("trial_sampled", known[k]), ("in_force", known[k]),
                        ("clamped", _yes_no)):
            if f in o:
                probs.extend(rule(o[f], "%s.%s" % (w, f)))
    return probs


def number_problems(name, value, where="value"):
    """One number of a series or a one-number measurement: can it be what its name says."""
    rule = MEASUREMENT_RULES.get(name, (None,))[0] if isinstance(name, str) else None
    return rule(value, "%s %r" % (where, value)) if rule else []

def _closed(obj, form, where, extra=()):
    """Problems with the key set of a closed object."""
    required, optional = KEYS[form] if isinstance(form, str) else form
    if not isinstance(obj, dict):
        return ["%s is not an object" % where]
    return (["%s.%s missing" % (where, k) for k in required if k not in obj]
            + ["%s.%s: unrecognised key" % (where, k) for k in obj
               if k not in required and k not in optional and k not in extra])


def _block(node, where, statuses=STATUSES, value=None, extra=(), settings=False):
    """A contract status block: {"value", "status", source or reason}."""
    if not (isinstance(node, dict) and "status" in node and "value" in node):
        return ["%s is not a status block (needs value and status)" % where]
    probs = _closed(node, STATUS_KEYS, where, extra)
    st = node["status"]
    if st not in statuses:
        return probs + ["%s.status %r not in allowed statuses %s" % (where, st, tuple(statuses))]
    if st == "recorded":
        if node["value"] is None:
            probs.append("%s.value is null in a recorded status block" % where)
        elif value is not None:
            probs.extend(value(node["value"], where + ".value"))
        if not _text(node.get("source")):
            probs.append("%s recorded without a source" % where)
        if "reason" in node:
            probs.append("%s.reason unexpected when status is 'recorded'" % where)
    else:
        # The contract's example writes an absent settings object as {}.
        if node["value"] is not None and not (settings and node["value"] == {}):
            probs.append("%s.value must be null when status is %r" % (where, st))
        if not _text(node.get("reason")):
            probs.append("%s: status %r without a reason" % (where, st))
        if "source" in node and not _text(node["source"]):
            probs.append("%s.source is not non-empty text" % where)
    if "reference" in node and not _text(node["reference"]):
        probs.append("%s.reference is not non-empty text" % where)
    nkd = node.get("null_keys_dropped", [])
    if not (isinstance(nkd, list) and all(_text(x) for x in nkd)):
        probs.append("%s.null_keys_dropped must be a list of text" % where)
    return probs


def _bare_or_block(v, where, check):
    """A field that is a bare value when known and a status block when not (contract example)."""
    return _block(v, where, value=check) if isinstance(v, dict) and "status" in v else check(v, where)


def _recorded(node):
    """The value of a recorded status block, else None."""
    return node.get("value") if isinstance(node, dict) and node.get("status") == "recorded" else None


def _status(node):
    return node.get("status") if isinstance(node, dict) else None


def _c_window(v, where):
    if not (isinstance(v, dict) and v):
        return ["%s must be a non-empty window object" % where]
    probs = _closed(v, "window", where) + ["%s.%s must be a non-negative integer" % (where, k) for k, x in v.items()
                                           if not (is_int(x) and x >= 0)]
    if not probs and v.get("start_draw", 0) > v.get("end_draw", v.get("start_draw", 0)):
        probs.append("%s starts after it ends" % where)
    return probs


def _c_split(v, where):
    if _text(v):
        return []
    if not (isinstance(v, dict) and v):
        return ["%s must be non-empty text or object" % where]
    probs = _closed(v, "split", where)
    for k, rule in (("seed", _c_seed), ("seed_source", _word), ("generator", _c_text), ("n_total", _c_count),
                    ("n_test", _c_count), ("permutation_sha256", _c_hex64)):
        if k in v:
            probs.extend(rule(v[k], "%s.%s" % (where, k)))
    return probs


def _checks(items, where):
    if not (isinstance(items, list) and items):
        return ["%s must be a non-empty list" % where]
    probs = []
    for i, c in enumerate(items):
        w = "%s[%d]" % (where, i)
        probs.extend(_closed(c, "check", w))
        if isinstance(c, dict):
            if "check" in c:
                probs.extend(_c_text(c["check"], w + ".check"))
            if "ok" in c and not isinstance(c["ok"], bool):
                probs.append(w + ".ok must be boolean")
    return probs


def _walk(node, where, probs):
    """Rules that hold everywhere: status vocabulary, the null rule, rule 5 in free text, finite numbers."""
    if isinstance(node, dict):
        block = "status" in node
        st = node.get("status")
        if block and st not in STATUSES:
            probs.append("%s: status %r not in the vocabulary" % (where, st))
        elif block and st != "recorded" and not _text(node.get("reason")):
            probs.append("%s: status %r without a reason" % (where, st))
        for k, v in node.items():
            if v is None:
                if not (k == "value" and block and st != "recorded"):
                    probs.append("%s.%s: null outside a non-recorded status block (null rule)" % (where, k))
            else:
                _walk(v, where + "." + k, probs)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            if v is None:
                probs.append("%s[%d]: null list item (null rule)" % (where, i))
            else:
                _walk(v, "%s[%d]" % (where, i), probs)
    elif rule5_text(node):
        probs.append(_coded("contract_rule5", "%s states a hit probability or lists seeds (contract rule 5)" % where))
    elif isinstance(node, (int, float)) and not isinstance(node, bool) and finite(node) is None:
        probs.append("%s: non-finite number" % where)


# --------------------------------------------------------------------------- weight histograms

def weight_block_problems(b, where, tensor_key=None, shape=None):
    """A recorded weights/bias block (contract v1.3): one tensor of the saved model, 32 equal bins.

    tensor_key and shape, when given, are what this layer's tensor must be. The statistics are checked
    against each other in exact arithmetic with a rounding allowance, so size never causes an overflow."""
    probs = _closed(b, "weight_block", where)
    if not isinstance(b, dict):
        return probs
    if b.get("status") != "recorded":
        probs.append("%s.status %r is not 'recorded'" % (where, b.get("status")))
    for k in ("source", "scope", "bins_note"):      # technical evidence: any text, never read for meaning
        if k in b and not _text(b[k]):
            probs.append("%s.%s is not non-empty text" % (where, k))
    tk = b.get("tensor_key")
    if not _is(TENSOR_KEY_RE, tk):
        probs.append("%s.tensor_key %r is not network.<index>.weight or .bias" % (where, tk))
    elif tensor_key is not None and tk != tensor_key:
        probs.append("%s.tensor_key %r is not this layer's tensor %r" % (where, tk, tensor_key))
    if "dtype" in b and b["dtype"] not in DTYPES:
        probs.append("%s.dtype %r not in allowed tensor dtypes" % (where, b["dtype"]))
    if "stats_dtype" in b and b["stats_dtype"] != "float64":
        probs.append("%s.stats_dtype %r is not 'float64'" % (where, b["stats_dtype"]))
    if "std_kind" in b and b["std_kind"] != "population (ddof=0)":
        probs.append("%s.std_kind %r is not 'population (ddof=0)'" % (where, b["std_kind"]))
    if "nonfinite_count" in b and not (is_int(b["nonfinite_count"]) and b["nonfinite_count"] == 0):
        probs.append("%s.nonfinite_count must be 0 on a recorded weight block" % where)

    n = b.get("count")
    if not (is_int(n) and n > 0):
        probs.append("%s.count is not a positive integer" % where)
        n = None
    if "shape" in b:
        shp = b["shape"]
        if not (isinstance(shp, list) and shp and all(is_int(d) and d > 0 for d in shp)):
            probs.append("%s.shape %r is not a list of positive integers" % (where, shp))
        else:
            if shape is not None and shp != shape:
                probs.append("%s.shape %r != expected %r" % (where, shp, shape))
            if n is not None and math.prod(shp) != n:
                probs.append("%s.shape %r product %d != count %d" % (where, shp, math.prod(shp), n))
    if shape is not None and n is not None and n != math.prod(shape):
        probs.append("%s.count %d != %s for this layer" % (where, n, " x ".join(str(d) for d in shape)))

    s = {}
    for k in ("mean", "std", "min", "max", "l2_norm"):
        f = finite(b.get(k))
        if f is None:
            probs.append("%s.%s is not a finite number" % (where, k))
        else:
            s[k] = Fraction(f)
    bins, counts = b.get("bins"), b.get("counts")
    edges = [finite(e) for e in bins] if isinstance(bins, list) and len(bins) == WEIGHT_BINS + 1 else [None]
    edges_ok = None not in edges and all(x < y for x, y in zip(edges, edges[1:]))
    if not edges_ok:
        probs.append("%s.bins is not %d increasing edges" % (where, WEIGHT_BINS + 1))
    counts_ok = (isinstance(counts, list) and len(counts) == WEIGHT_BINS
                 and all(is_int(c) and c >= 0 for c in counts))
    if not counts_ok:
        probs.append("%s.counts is not %d non-negative integers" % (where, WEIGHT_BINS))
    elif n is not None and sum(counts) != n:
        probs.append("%s: counts sum %d != count %d" % (where, sum(counts), n))
    if len(s) < 5 or n is None or not edges_ok or not counts_ok:
        return probs
    lo, hi, mean, std, l2 = s["min"], s["max"], s["mean"], s["std"], s["l2_norm"]
    if std < 0 or l2 < 0:
        return probs + ["%s: negative std or l2_norm" % where]
    if lo > hi:
        return probs + ["%s: min %r is greater than max %r" % (where, b["min"], b["max"])]
    limits = INTEGER_DTYPES.get(b["dtype"]) if isinstance(b.get("dtype"), str) else None
    if limits and not (lo.denominator == 1 and hi.denominator == 1 and limits[0] <= lo and hi <= limits[1]):
        probs.append("%s: min %r and max %r are not values of a %s tensor" % (where, b["min"], b["max"], b["dtype"]))
    e = [Fraction(x) for x in edges]
    span = e[-1] - e[0]
    # Rounding allowance: the statistics are float64, so they carry errors of a few units in the last place.
    tiny = 64 * Fraction(math.ulp(0.0))
    eps = Fraction(math.ulp(1.0))
    slack = Fraction(1, 10**9) * span + 64 * eps * max(abs(e[0]), abs(e[-1])) + tiny

    if any(abs((y - x) - span / WEIGHT_BINS) > Fraction(1, 10**6) * span / WEIGHT_BINS + slack
           for x, y in zip(e, e[1:])):
        probs.append("%s.bins are not %d equal-width bins (contract v1.3)" % (where, WEIGHT_BINS))
    if limits and lo != hi and any(c and math.ceil(x - slack) > y + slack for c, x, y in zip(counts, e, e[1:])):
        probs.append("%s: the histogram has fractional values in a %s tensor" % (where, b["dtype"]))
    if lo == hi:
        half = Fraction(CONSTANT_HALF_WIDTH)
        edge_slack = 4 * eps * max(abs(e[0]), abs(e[-1])) + tiny
        if abs(e[0] - (lo - half)) > edge_slack or abs(e[-1] - (lo + half)) > edge_slack:
            probs.append("%s.bins of a constant tensor must span its value +- %s" % (where, CONSTANT_HALF_WIDTH))
        if mean != lo or std != 0:
            probs.append("%s: every value is %r, so mean must equal it and std must be 0" % (where, b["min"]))
        if any(c and not (e[i] <= lo <= e[i + 1]) for i, c in enumerate(counts)) or sum(c > 0 for c in counts) != 1:
            probs.append("%s.counts place values in a bin that does not contain the constant value %r" % (where, b["min"]))
    else:
        if abs(e[0] - lo) > slack or abs(e[-1] - hi) > slack:
            probs.append("%s.bins do not span [min, max] (first edge %r, last edge %r)" % (where, bins[0], bins[-1]))
        elif counts[0] < 1 or counts[-1] < 1:
            probs.append("%s.counts leave the first or last bin empty, but those bins hold min and max" % where)
        if "bins_note" in b:
            probs.append("%s.bins_note is only allowed for constant tensors (min == max)" % where)
    if not lo - slack <= mean <= hi + slack:
        probs.append("%s: mean outside [min, max]" % where)
    if std > (hi - lo) / 2 + slack:
        probs.append("%s: std larger than (max - min) / 2" % where)
    std_lo, std_hi = max(std - slack, 0), std + slack
    if std_lo ** 2 > (max(hi - mean, 0) + slack) * (max(mean - lo, 0) + slack):
        probs.append("%s: std^2 larger than (max - mean)*(mean - min)" % where)
    r = Fraction(1, 2 * 10**6) * max(std, abs(mean)) + tiny
    r2 = Fraction(1, 2 * 10**6) * l2 + tiny * n
    if not (n * (max(std - r, 0) ** 2 + max(abs(mean) - r, 0) ** 2) <= (l2 + r2) ** 2
            and max(l2 - r2, 0) ** 2 <= n * ((std + r) ** 2 + (abs(mean) + r) ** 2)):
        probs.append("%s: l2_norm^2 != count*(std^2+mean^2)" % where)
    if sum(counts) == n:
        # Where the histogram puts the values bounds their mean and their spread.
        if not (sum(c * x for c, x in zip(counts, e)) - n * slack <= n * mean
                <= sum(c * y for c, y in zip(counts, e[1:])) + n * slack):
            probs.append("%s: mean %r outside histogram counts bound" % (where, b["mean"]))
        near = far = 0
        for c, x, y in zip(counts, e, e[1:]):
            if c:
                dx, dy = abs(x - mean), abs(y - mean)
                near += c * (0 if x <= mean <= y else max(min(dx, dy) - slack, 0)) ** 2
                far += c * (max(dx, dy) + slack) ** 2
        if n * std_hi ** 2 < near or n * std_lo ** 2 > far:
            probs.append("%s: std %r outside histogram counts bound" % (where, b["std"]))
    return probs


# --------------------------------------------------------------------------- topology

def _tree_topology(topo):
    probs = _closed(topo, "tree_topology", "topology")
    if topo.get("status") != "not_applicable":
        probs.append("topology.status %r on a tree family (must be 'not_applicable')" % topo.get("status"))
    if topo.get("evidence", "none") != "none":
        probs.append("topology.evidence %r on a tree family must be 'none'" % topo["evidence"])
    if "weights" in topo:
        probs.extend(_block(topo["weights"], "topology.weights", statuses=("not_applicable",)))
    if topo.get("layers") != []:
        probs.append("topology.layers must be an empty list on a tree family")
    return probs


def _layer_tensors(layer, w, width, in_width, idx, probs):
    """Check one layer's weights and bias blocks. Returns (in_width, idx), filled in from the tensors when the
    layer does not state them (the contract's own example states neither)."""
    for key, part in WEIGHT_PARTS:
        if key not in layer:
            continue                                # already reported as missing
        at = "%s.%s" % (w, key)
        b = layer[key]
        st = _status(b)
        if st == "not_applicable":
            probs.append("%s.status 'not_applicable' is invalid on a layer with weights" % at)
            continue
        if st != "recorded":
            probs.extend(_block(b, at, statuses=("not_recorded", "invalid", "unverified"),
                                extra=INVALID_TENSOR_EXTRA if st == "invalid" else ()))
            if st != "invalid":
                continue
        m = TENSOR_KEY_RE.fullmatch(b["tensor_key"]) if isinstance(b.get("tensor_key"), str) else None
        if m and idx is None:
            idx = int(m.group(1))
        expect = "network.%d.%s" % (idx, part) if idx is not None else None
        if m and m.group(2) != part:
            probs.append("%s.tensor_key %r is not a %s tensor" % (at, b["tensor_key"], part))
        if st == "invalid":
            if "tensor_key" in b and expect is not None and b["tensor_key"] != expect:
                probs.append("%s.tensor_key %r is not this layer's tensor %r" % (at, b["tensor_key"], expect))
            if "shape" in b and not (isinstance(b["shape"], list) and all(is_int(d) and d >= 0 for d in b["shape"])):
                probs.append("%s.shape must be a list of non-negative integers" % at)
            elif "shape" in b and is_int(b.get("count")) and math.prod(b["shape"]) != b["count"]:
                probs.append("%s.shape %r product != count %d" % (at, b["shape"], b["count"]))
            if "dtype" in b and not _text(b["dtype"]):
                probs.append("%s.dtype is not text" % at)
            for c in ("count", "nonfinite_count"):
                if c in b:
                    probs.extend(_c_count(b[c], "%s.%s" % (at, c)))
            continue
        if not width:
            probs.append("%s cannot be 'recorded' on a layer without a positive width" % at)
            continue
        if key == "weights" and in_width is None and is_int(b.get("count")) and b["count"] > 0:
            if b["count"] % width:
                probs.append("%s.count %d is not a multiple of the layer width %d" % (at, b["count"], width))
                continue
            in_width = b["count"] // width
        if key == "weights" and not in_width:
            probs.append("%s cannot be 'recorded' on a layer without a positive input width" % at)
            continue
        probs.extend(weight_block_problems(b, at, tensor_key=expect,
                                           shape=[width, in_width] if key == "weights" else [width]))
    return in_width, idx


def _nn_topology(topo):
    """Layers in order: input, hidden_1, ..., output; each layer's input width is the width before it."""
    probs = _closed(topo, "nn_topology", "topology")
    st = topo.get("status")
    if st not in ("recorded", "invalid"):
        probs.append("topology.status %r on a neural net (must be 'recorded' or 'invalid')" % st)
    if st == "recorded" and "reason" in topo:
        probs.append("topology.reason unexpected when status is 'recorded'")
    if "evidence" in topo and topo["evidence"] != "checkpoint_tensor_shapes":
        probs.append("topology.evidence %r must be 'checkpoint_tensor_shapes'" % topo["evidence"])
    if "source" in topo:
        probs.extend(_c_text(topo["source"], "topology.source"))
    layers = topo.get("layers")
    if not isinstance(layers, list) or len(layers) < 2:
        return probs + ["topology.layers must list at least an input and an output layer"]
    chained = st == "recorded"
    prev_width = prev_idx = None
    last = len(layers) - 1
    for i, layer in enumerate(layers):
        w = "topology.layers[%d]" % i
        probs.extend(_closed(layer, "weighted_layer" if i else "input_layer", w))
        if not isinstance(layer, dict):
            prev_width = None
            continue
        name = "input" if i == 0 else "output" if i == last else "hidden_%d" % i
        if layer.get("name") != name:
            probs.append("%s.name %r must be %r" % (w, layer.get("name"), name))
        if "evidence" in layer:
            probs.extend(_c_text(layer["evidence"], w + ".evidence"))
        width = layer.get("width")
        if not (is_int(width) and width >= (1 if chained else 0)):
            probs.append("%s.width %r is not a %s integer" % (w, width, "positive" if chained else "non-negative"))
            width = None
        if i == 0:
            for key, _part in WEIGHT_PARTS:
                if key in layer:
                    probs.extend(_block(layer[key], "%s.%s" % (w, key), statuses=("not_applicable",)))
            prev_width = width
            continue
        in_width, idx = layer.get("in_width"), layer.get("state_dict_index")
        if "in_width" in layer and not (is_int(in_width) and in_width >= (1 if chained else 0)):
            probs.append("%s.in_width %r is not a %s integer" % (w, in_width, "positive" if chained else "non-negative"))
            in_width = None
        if "state_dict_index" in layer and not (is_int(idx) and idx >= 0):
            probs.append("%s.state_dict_index %r is not a non-negative integer" % (w, idx))
            idx = None
        in_width, idx = _layer_tensors(layer, w, width, in_width, idx, probs)
        if in_width is None:
            in_width = prev_width       # not stated: the chain says what it is, and the counts below must fit it
        elif chained and prev_width is not None and in_width != prev_width:
            probs.append("%s input width %d != previous layer width %d (widths not chained)" % (w, in_width, prev_width))
        if idx is not None:
            if prev_idx is not None and idx <= prev_idx:
                probs.append("%s.state_dict_index %d does not follow %d (layers out of order or repeated)"
                             % (w, idx, prev_idx))
            prev_idx = idx
        if "linear_params_incl_bias" in layer:
            lp = layer["linear_params_incl_bias"]
            probs.extend(_c_count(lp, w + ".linear_params_incl_bias"))
            if chained and width and in_width:
                # Without a recorded bias the tensor may be absent (no bias terms) or present but not described.
                good = [width * in_width + width] + ([width * in_width] if _status(layer.get("bias")) == "not_recorded"
                                                     else [])
                if lp not in good:
                    probs.append("%s.linear_params_incl_bias %r != %d * %d + %d" % (w, lp, width, in_width, width))
        for key, check in (("activation", _c_activation), ("normalization", _c_normalization),
                           ("dropout", _c_dropout)):
            if key in layer:
                probs.extend(_block(layer[key], "%s.%s" % (w, key), value=check,
                                    statuses=("not_applicable",) if i == last else STATUSES))
        if "normalization_params" in layer:
            np = layer["normalization_params"]
            probs.extend(_c_count(np, w + ".normalization_params"))
            if _recorded(layer.get("normalization")) is None:
                probs.append("%s.normalization_params present without recorded normalization" % w)
            elif width is not None and chained and np != 2 * width:
                probs.append("%s.normalization_params %r != 2 * %d" % (w, np, width))
        prev_width = width
    return probs


# --------------------------------------------------------------------------- measurements

def _series_identity(sid, rec, w):
    probs = _closed(sid, "series_identity", w)
    if probs:
        return probs
    phase = sid["phase"]
    if phase not in PHASES:
        return _c_phase(phase, w + ".phase")
    # A phase fixes which of trial and fold exist (contract rule 4). An Optuna trial or a fold without its
    # number could not be told apart from another one, so the number is required there.
    trial_ok, fold_ok = {"final_fit": (("not_applicable",), ("not_applicable",)),
                         "optuna_trial": (("recorded",), ("not_applicable",)),
                         "cv_fold": (("recorded", "not_applicable"), ("recorded",))}[phase]
    probs.extend(_block(sid["trial"], w + ".trial", statuses=trial_ok, value=_c_count))
    probs.extend(_block(sid["fold"], w + ".fold", statuses=fold_ok, value=_c_count))
    probs.extend(_bare_or_block(sid["checkpoint_state"], w + ".checkpoint_state", _c_state))
    own = "%s/%s/" % (rec["experiment_id"], rec["family"])
    fit = sid["fit_id"]
    if not (isinstance(fit, str) and fit.startswith(own) and _is(NAME_RE, fit[len(own):])):
        probs.append("%s.fit_id %r is not %s<fit>" % (w, fit, own))
    elif (fit == own + "final_fit") != (phase == "final_fit"):
        probs.append("%s.fit_id %r does not fit phase %r" % (w, fit, phase))
    return probs


def _points(m, kind_step, w):
    """Sampled points: one step kind, steps in increasing order, each point either a number or a stated gap."""
    pts = m["points"]
    if not isinstance(pts, list):
        return ["%s.points is not a list" % w]
    probs = []
    prev = None
    for j, p in enumerate(pts):
        pw = "%s.points[%d]" % (w, j)
        valid = p.get("valid") if isinstance(p, dict) else None
        bad = _closed(p, "invalid_point" if valid is False else "point", pw)
        if bad:
            probs.extend(bad)
            continue
        if not isinstance(valid, bool):
            probs.append("%s.valid must be boolean" % pw)
        if not (is_int(p["step"]) and p["step"] >= 0):
            probs.append("%s.step must be a non-negative integer" % pw)
        else:
            if prev is not None and p["step"] <= prev:
                probs.append("%s.step %d does not follow %d" % (pw, p["step"], prev))
            prev = p["step"]
        if p["step_kind"] != kind_step:
            probs.append("%s.step_kind %r must be %r for this family" % (pw, p["step_kind"], kind_step))
        if valid is True:
            if finite(p["value"]) is None:
                probs.append("%s.value must be a finite number when valid is true" % pw)
            else:
                probs.extend(number_problems(m["name"], p["value"], pw + ".value"))
            if p.get("status", "recorded") != "recorded":
                probs.append("%s.status must be 'recorded' when valid is true" % pw)
        elif valid is False:
            if p["value"] is not None:
                probs.append("%s.value must be null when valid is false" % pw)
            if p["status"] not in NOT_RECORDED_STATUSES:
                probs.append("%s.status %r invalid for a point without a value" % (pw, p["status"]))
    return probs


def table_problems(name, value, where="value"):
    """The contents of a table measurement: counts per column class, or at most ten rows of one input column and one
    number. A column's name is data and may say anything, except be one seed, candidate or number (ONE_ITEM_RE)."""
    if name == "feature_column_classes":
        return ([] if isinstance(value, dict) and all(is_int(v) and v >= 0 for v in value.values())
                else ["%s must be an object of counts" % where]) + _classes(value, where)
    number = TOP_10_NUMBER.get(name) if isinstance(name, str) else None
    if number is None:
        return []                                   # the name itself is refused
    if not (isinstance(value, list) and len(value) <= TOP_10_ROWS):
        return ["%s must be a list of at most %d rows" % (where, TOP_10_ROWS)]
    probs, seen = [], set()
    for i, row in enumerate(value):
        w = "%s[%d]" % (where, i)
        bad = _closed(row, (("feature", number), ("column_class",)), w)
        if not bad:
            feature = row["feature"]
            if not _is(SETTING_NAME_RE, feature):
                bad.append("%s.feature is not a plain name" % w)
            elif ONE_ITEM_RE.fullmatch(feature):
                bad.append(_coded("contract_rule5", "%s.feature %r names one seed or number, not an input column "
                                                    "(contract rule 5)" % (w, feature)))
            elif feature in seen:
                bad.append("%s.feature %r is listed twice" % (w, feature))
            else:
                seen.add(feature)
            if "column_class" in row and row["column_class"] not in COLUMN_CLASSES:
                bad.append("%s.column_class %r not in %s" % (w, row["column_class"], COLUMN_CLASSES))
            bad.extend(_not_negative(row[number], "%s.%s" % (w, number)))
        probs.extend(bad)
    return probs


def _classes(node, where):
    """Counts or shares per column class: the classes are a closed list."""
    return [_coded("contract_rule5", "%s.%s: not a column class %s (contract rule 5)" % (where, k, COLUMN_CLASSES))
            for k in (node if isinstance(node, dict) else ()) if k not in COLUMN_CLASSES]


def _measurement(m, rec, w):
    probs = _closed(m, "measurement", w)
    if probs:
        return probs
    name = m["name"]
    if not (isinstance(name, str) and name in MEASUREMENTS):
        probs.append(_coded("contract_rule5", "%s.name %r: %s" % (w, name, RULE5_TEXT)))
    elif m["status"] == "recorded" and rec["family"] not in (MEASUREMENT_RULES[name][1] or FAMILIES):
        probs.append("%s: a %s model has no %s" % (w, rec["family"], name))
    if rule5_meaning(m["unit"]):
        probs.append(_coded("contract_rule5", "%s.unit %r says the number is a hit probability (contract rule 5)"
                            % (w, m["unit"])))
    for k in ("unit", "scope", "source", "reason", "layer", "definition", "caution"):
        if k in m:
            probs.extend(_c_text(m[k], "%s.%s" % (w, k)))
    st, value = m["status"], m.get("value")
    points = m["points"] if isinstance(m["points"], list) else []
    kind = m.get("kind", MEASUREMENTS.get(name, "series") if isinstance(name, str) else "series")   # optional: the name says it
    if kind not in MEASUREMENT_KINDS:
        probs.append("%s.kind %r not in %s" % (w, kind, MEASUREMENT_KINDS))
    elif isinstance(name, str) and MEASUREMENTS.get(name, kind) != kind:
        probs.append("%s.kind %r is not the kind of %s (%s)" % (w, kind, name, MEASUREMENTS[name]))
    probs.extend(_points(m, "epoch" if rec["family"] in LAYERED_FAMILIES else "round", w))
    has_number = any(isinstance(p, dict) and p.get("valid") is True for p in points)
    if st not in STATUSES:
        probs.append("%s.status %r not in the vocabulary" % (w, st))
    elif st == "recorded":
        if "source" not in m:
            probs.append("%s recorded without a source" % w)
        if "reason" in m:
            probs.append("%s.reason unexpected when status is 'recorded'" % w)
        if kind == "series":
            if not has_number:
                probs.append("%s is a recorded series without a usable point" % w)
            if "value" in m:
                probs.append("%s.value does not belong on a recorded series" % w)
        else:
            if points:
                probs.append("%s.points do not belong on a recorded %s" % (w, kind))
            if kind == "scalar" and not (isinstance(value, bool) or finite(value) is not None):
                probs.append("%s.value must be a finite number or boolean" % w)
            elif kind == "scalar":
                probs.extend(number_problems(name, value, w + ".value"))
            elif kind == "table" and not (isinstance(value, (list, dict)) and value):
                probs.append("%s.value must be a non-empty list or object for kind 'table'" % w)
            elif kind == "table":
                probs.extend(table_problems(name, value, w + ".value"))
            elif kind == "label":
                probs.extend(_closed(value, "label", w + ".value"))
                if isinstance(value, dict):
                    if value.get("severity") not in SEVERITIES:
                        probs.append("%s.value.severity %r not in %s" % (w, value.get("severity"), SEVERITIES))
                    probs.extend("%s.value.%s must be a list of text" % (w, k) for k in ("issues", "suggested_fixes")
                                 if not isinstance(value.get(k), list) or not all(_text(x) for x in value[k]))
        if "recorded_value" in m:
            probs.append("%s.recorded_value belongs on an 'invalid' measurement only" % w)
    else:
        if "reason" not in m:
            probs.append("%s: status %r without a reason" % (w, st))
        if value is not None:
            probs.append("%s.value must be null when status is %r" % (w, st))
        if points and (st != "invalid" or has_number):
            probs.append("%s: status %r contradicts its points" % (w, st))
        if "recorded_value" in m and (st != "invalid" or finite(m["recorded_value"]) is None):
            probs.append("%s.recorded_value must be a finite number on an 'invalid' measurement" % w)
    if "by_class" in m:
        if not (isinstance(m["by_class"], dict) and not any(_percent(v, "") for v in m["by_class"].values())):
            probs.append("%s.by_class is not an object of percentages" % w)
        probs.extend(_classes(m["by_class"], w + ".by_class"))
    probs.extend(_series_identity(m["series_identity"], rec, w + ".series_identity"))
    return probs


def _measurements(ms, rec):
    if not isinstance(ms, list):
        return ["measurements is not a list"]
    probs = []
    fits, names_of, seen = {}, {}, {}
    for i, m in enumerate(ms):
        w = "measurements[%d]" % i
        bad = _measurement(m, rec, w)
        probs.extend(bad)
        if bad:
            continue
        sid = m["series_identity"]
        which = (sid["phase"], _recorded(sid["trial"]), _recorded(sid["fold"]))
        if fits.setdefault(sid["fit_id"], which) != which:
            probs.append("%s: fit_id %r is also used for a different phase, trial or fold" % (w, sid["fit_id"]))
        if names_of.setdefault(which, sid["fit_id"]) != sid["fit_id"]:
            probs.append("%s: one phase, trial and fold is named both %r and %r" % (w, names_of[which], sid["fit_id"]))
        state = sid["checkpoint_state"]
        key = (m["name"], m.get("layer"), sid["fit_id"], state if isinstance(state, str) else _recorded(state))
        if key in seen:
            probs.append("%s repeats %s (same name, layer, fit and checkpoint state)" % (w, seen[key]))
        seen.setdefault(key, w)
    return probs


# --------------------------------------------------------------------------- record sections

def _source_identity(si, family):
    w = "source_identity"
    probs = _closed(si, w, w)
    for k in ("run", "experiment_folder", "code_label", "code_label_source", "step5_run_id", "model_id"):
        if k in si:
            probs.extend(_c_text(si[k], "%s.%s" % (w, k)))
    if "code_commit" in si and not _is(COMMIT_RE, si["code_commit"]):
        probs.append("source_identity.code_commit %r is not a commit id or 'unknown'" % (si["code_commit"],))
    if si.get("checkpoint_file") != CHECKPOINTS[family]:
        probs.append("source_identity.checkpoint_file %r != %r for family %r"
                     % (si.get("checkpoint_file"), CHECKPOINTS[family], family))
    if "checkpoint_sha256" in si:
        probs.extend(_c_hex64(si["checkpoint_sha256"], w + ".checkpoint_sha256"))
    for k, check in (("code_commit_full", _c_hex40), ("fit", _c_phase), ("trial", _c_count), ("split_seed", _c_seed)):
        if k in si:
            probs.extend(_block(si[k], "%s.%s" % (w, k), value=check))
    full = _recorded(si.get("code_commit_full"))
    if full is not None and not str(full).startswith(str(si.get("code_commit"))):
        probs.append("source_identity.code_commit does not match code_commit_full")
    fit = _recorded(si.get("fit"))
    trial_is = {"final_fit": "not_applicable", "optuna_trial": "recorded"}.get(fit) if _text(fit) else None
    if trial_is and _status(si.get("trial")) != trial_is:
        probs.append("source_identity.trial must be %r when the fit is %r" % (trial_is, si["fit"]["value"]))
    return probs


def _data_identity(di):
    w = "data_identity"
    probs = _closed(di, w, w)
    for k, check in (("survivor_file_sha256", _c_hex64), ("n_features", _c_count), ("n_survivors", _c_count),
                     ("training_window", _c_window), ("holdout_window", _c_window), ("split", _c_split)):
        if k in di:
            if k == "split" and isinstance(di[k], dict) and "status" not in di[k]:
                probs.append("data_identity.split must be text or a status block")
            probs.extend(_bare_or_block(di[k], "%s.%s" % (w, k), check))
    return probs


def _time(tm):
    probs = _closed(tm, "time", "time")
    for k in tm:
        check = _c_local if k == "training_started_at_local" else _c_iso
        probs.extend(_block(tm[k], "time.%s" % k, value=check))
    if _status(tm.get("copied_at")) == "recorded":
        probs.append("time.copied_at cannot be recorded inside a record: the copy time comes from the copy receipt")
    done, read, measured = (parse_iso(_recorded(tm.get(k))) for k in ("artifact_completed_at", "extracted_at",
                                                                       "measured_at"))
    if done and read and done > read:
        probs.append("time.artifact_completed_at is later than time.extracted_at")
    if measured and read and measured > read:
        probs.append("time.measured_at is later than time.extracted_at")
    began, end = local_time(_recorded(tm.get("training_started_at_local"))), done or read
    if began and end and began - ZONE_ALLOWANCE > end.astimezone(datetime.timezone.utc).replace(tzinfo=None):
        probs.append("time.training_started_at_local is later than the end of the run")
    return probs


def _provenance(rec):
    """The evidence entries, and whether they agree with each other and with the record's identity."""
    prov, si = rec["provenance"], rec["source_identity"]
    probs = _closed(prov, "provenance", "provenance")
    arts = prov.get("original_artifacts")
    if not (isinstance(arts, list) and arts):
        probs.append("provenance.original_artifacts must be a non-empty list")
        arts = []
    by_role, paths, anchors, matches = {}, set(), set(), []
    folder = si.get("experiment_folder")
    for i, a in enumerate(arts):
        w = "provenance.original_artifacts[%d]" % i
        bad = _closed(a, "artifact", w)
        if not bad:
            bad = _closed(a["trust_anchor"], "trust_anchor", w + ".trust_anchor")
        if bad:
            probs.extend(bad)
            matches.append(False)
            continue
        role, path, sha, ta = a["role"], a["source_path"], a["sha256"], a["trust_anchor"]
        if role not in ARTIFACT_ROLES:
            probs.append("%s.role %r not in %s" % (w, role, ARTIFACT_ROLES))
        elif role in by_role:
            probs.append("%s.role %r is listed twice" % (w, role))
        else:
            by_role[role] = a
        probs.extend(_c_text(path, w + ".source_path"))
        if isinstance(path, str):
            if path in paths:
                probs.append("%s.source_path is listed twice" % w)
            paths.add(path)
            if _text(folder) and not path.startswith(folder.rstrip("/") + "/"):
                probs.append("%s.source_path is outside the record's experiment_folder" % w)
        probs.extend(_c_hex64(sha, w + ".sha256"))
        if "bytes" in a:
            probs.extend(_c_count(a["bytes"], w + ".bytes"))
        tw = w + ".trust_anchor"
        probs.extend(_c_hex64(ta["manifest_sha256"], tw + ".manifest_sha256"))
        probs.extend(_c_text(ta["manifest"], tw + ".manifest"))
        listed = ta["listed_sha256"]
        if listed != "not listed" and not _is(HEX64_RE, listed):
            probs.append("%s.listed_sha256 %r invalid" % (tw, listed))
        if "reason" in ta:
            probs.extend(_c_text(ta["reason"], tw + ".reason"))
        if isinstance(ta["manifest_sha256"], str):
            anchors.add(ta["manifest_sha256"])
        if not isinstance(ta["match"], bool):
            probs.append("%s.match must be boolean" % tw)
        elif ta["match"]:
            if listed != sha:
                probs.append("%s: match true but sha256 %s differs from listed_sha256 %r" % (w, sha, listed))
            if ta["manifest"] != CONTRACT_MANIFEST_NAME or ta["manifest_sha256"] != CONTRACT_MANIFEST_SHA256:
                probs.append("%s: match true but the anchor is not the contract preservation manifest" % w)
        elif "reason" not in ta:
            probs.append("%s.match is false without a reason" % tw)
        matches.append(ta["match"] is True)
    if not isinstance(prov.get("original_verified"), bool):
        probs.append("provenance.original_verified must be boolean")
    elif arts and prov["original_verified"] != all(matches):
        probs.append("provenance.original_verified is %r but its artifacts say %r" % (prov["original_verified"], all(matches)))
    if len(anchors) > 1:
        probs.append("provenance.original_artifacts name more than one preservation manifest")

    ck = by_role.get("checkpoint")
    if arts and ck is None:
        probs.append("provenance.original_artifacts has no 'checkpoint' entry")
    for role in ("checkpoint", "archived_checkpoint"):
        a = by_role.get(role)
        if a and isinstance(a["source_path"], str) and a["source_path"].split("/")[-1] != si.get("checkpoint_file"):
            probs.append("the %s artifact is %r, not source_identity.checkpoint_file %r"
                         % (role, a["source_path"], si.get("checkpoint_file")))
    if ck and si.get("checkpoint_sha256", ck["sha256"]) != ck["sha256"]:
        probs.append("source_identity.checkpoint_sha256 differs from the checkpoint artifact's sha256")

    ext = prov.get("extractor")
    if "extractor" in prov:
        w = "provenance.extractor"
        probs.extend(_closed(ext, "extractor", w))
    if isinstance(ext, dict):
        if ext.get("script") != EXTRACTOR_SCRIPT:
            probs.append("%s.script %r is not %s" % (w, ext.get("script"), EXTRACTOR_SCRIPT))
        if not _is(COMMIT_RE, ext.get("git_commit")):
            probs.append("%s.git_commit %r is not a commit id or 'unknown'" % (w, ext.get("git_commit")))
        if ext.get("contract_version") != CONTRACT_VERSION:
            probs.append("%s.contract_version %r is not %s" % (w, ext.get("contract_version"), CONTRACT_VERSION))
        for k in ("script_state", "source_root", "manifest_path", "config_path"):
            if k in ext:
                probs.extend(_c_text(ext[k], "%s.%s" % (w, k)))
        for k in ("script_sha256", "manifest_sha256", "config_sha256"):
            if k in ext:
                probs.extend(_c_hex64(ext[k], "%s.%s" % (w, k)))
        if "manifest_sha256" in ext and anchors and sorted(anchors) != [ext["manifest_sha256"]]:
            probs.append("%s.manifest_sha256 is not the manifest the artifacts were checked against" % w)
    if "identity_checks" in prov:
        probs.extend(_checks(prov["identity_checks"], "provenance.identity_checks"))
    if "identity_consistent" in prov and not isinstance(prov["identity_consistent"], bool):
        probs.append("provenance.identity_consistent must be boolean")
    return probs


def _configuration(cfg, family):
    probs = _closed(cfg, "configuration", "configuration")
    for s in STAGES:
        if s not in cfg:
            continue
        w = "configuration." + s
        statuses = STATUSES
        if s == "retained":   # only tree ensembles are trimmed after the fit
            statuses = ("not_applicable",) if family in LAYERED_FAMILIES else tuple(
                x for x in STATUSES if x != "not_applicable")
        b = cfg[s]
        probs.extend(_block(b, w, statuses=statuses, value=lambda v, at: settings_problems(v, family, at),
                            extra=STAGE_EXTRA[s], settings=True))
        if not isinstance(b, dict):
            continue
        if "optuna_best_trial" in b:
            probs.extend(_c_count(b["optuna_best_trial"], w + ".optuna_best_trial"))
        if "overrides" in b:
            probs.extend(_overrides(b["overrides"], family, w + ".overrides"))
        if "precision_note" in b:
            probs.extend(_c_text(b["precision_note"], w + ".precision_note"))
        if "absent_from_artifact" in b:
            afa = b["absent_from_artifact"]
            probs.extend(_closed(afa, "absent_from_artifact", w + ".absent_from_artifact"))
            if isinstance(afa, dict):
                keys = afa.get("keys")
                if not (isinstance(keys, list) and keys and all(_text(x) for x in keys)):
                    probs.append(w + ".absent_from_artifact.keys must be a list of text")
                elif not all(x in SETTINGS[family] or x in ABSENT_ONLY.get(family, ()) for x in keys):
                    probs.append(_coded("contract_rule5", "%s.absent_from_artifact.keys: %s" % (w, RULE5_TEXT)))
                probs.extend(_c_text(afa.get("reason"), w + ".absent_from_artifact.reason"))
        if "cross_check" in b:
            cc = b["cross_check"]
            probs.extend(_closed(cc, "cross_check", w + ".cross_check"))
            if isinstance(cc, dict):
                probs.extend(_c_text(cc.get("source"), w + ".cross_check.source"))
                if cc.get("built_with") != {}:      # empty: Step 5 recorded its verdict without the built settings
                    probs.extend(settings_problems(cc.get("built_with"), family, w + ".cross_check.built_with"))
                if not (isinstance(cc.get("match_recorded_by_step5"), bool) or cc.get("match_recorded_by_step5") == NO_ANSWER):
                    probs.append(w + ".cross_check.match_recorded_by_step5 must be a boolean, or %r when Step 5 "
                                     "recorded no answer" % NO_ANSWER)
        if "checks" in b:
            bad = _checks(b["checks"], w + ".checks")
            probs.extend(bad)
            if not bad and b.get("status") == "recorded" and not all(c["ok"] for c in b["checks"]):
                probs.append(w + " is 'recorded' but one of its own checks failed (status must be 'invalid')")
    return probs


def _history_series(v, rounds, where, rule):
    """One value for each round. With gaps: {"values", "gap_rounds"}, so that no null and no invented value is held."""
    gaps = []
    if isinstance(v, dict):
        probs = _closed(v, "history_gaps", where)
        if probs:
            return probs
        v, gaps = v["values"], v["gap_rounds"]
        if not (isinstance(gaps, list) and gaps and all(is_int(g) for g in gaps) and gaps == sorted(set(gaps))
                and set(gaps) <= set(rounds)):
            return ["%s.gap_rounds is not an increasing list of this history's rounds" % where]
    if not isinstance(v, list) or len(v) + len(gaps) != len(rounds):
        return ["%s does not hold one value or one gap for each of the %d rounds" % (where, len(rounds))]
    return [p for i, x in enumerate(v) for p in rule(x, "%s[%d]" % (where, i))][:5]


def history_problems(h, family, where="training_history"):
    """The full training curves of one final fit (row B128 c)."""
    if not isinstance(h, dict):
        return ["%s is not an object" % where]
    if h.get("status") != "recorded":
        return _block(h, where, statuses=NOT_RECORDED_STATUSES)
    layered = family in LAYERED_FAMILIES
    probs = _closed(h, "history_layered" if layered else "history", where)
    if probs:
        return probs
    if h["schema"] != HISTORY_SCHEMA:
        probs.append("%s.schema %r is not %s" % (where, h["schema"], HISTORY_SCHEMA))
    probs.extend(_c_text(h["source"], where + ".source"))
    for k in ("rounds_run", "rounds_recorded", "rounds_limit", "round_stride"):
        probs.extend(_positive(h[k], "%s.%s" % (where, k)))

    def rounds_of(v, w):
        ok = isinstance(v, list) and v and all(is_int(r) and r >= 0 for r in v) and all(a < b for a, b in zip(v, v[1:]))
        if not ok:
            probs.append("%s is not an increasing list of rounds" % w)
        return v if ok else []
    rounds = rounds_of(h["round"], where + ".round")
    if len(rounds) != h["rounds_recorded"]:
        probs.append("%s.rounds_recorded is not the number of rounds held" % where)
    if h["every_round"] is not (h["rounds_recorded"] == h["rounds_run"]):
        probs.append("%s.every_round contradicts rounds_recorded and rounds_run" % where)
    for k in ("train_loss", "val_loss") + (("learning_rate",) if layered else ()):
        probs.extend(_history_series(h[k], rounds, "%s.%s" % (where, k), _not_negative))
    for k, form in (("faults", "history_fault"), ("gaps", "history_gap")):
        for name, entry in (h.get(k, {}).items() if isinstance(h.get(k, {}), dict) else [(k, None)]):
            probs.extend(_closed(entry, form, "%s.%s.%s" % (where, k, name)))
    if probs or not layered:
        return probs
    probs.extend(_closed(h["loss"], "history_loss", where + ".loss"))
    batches = h["batches"] if isinstance(h["batches"], list) and h["batches"] else [None]
    for i, b in enumerate(batches):
        w = "%s.batches[%d]" % (where, i)
        bad = _closed(b, "history_batches", w)
        if not bad and not (b["from_round"] in rounds and is_int(b["count"]) and isinstance(b["sizes"], list) and all(
                isinstance(s, list) and len(s) == 2 and all(is_int(x) and x > 0 for x in s) for s in b["sizes"])
                and sum(s[1] for s in b["sizes"]) == b["count"]):
            bad = ["%s: its sizes do not add up to its count" % w]
        probs.extend(bad)
    states = h["states"]
    probs.extend(_closed(states, "history_states", where + ".states"))
    for k in ("terminal", "restored_best") if not probs else ():
        w = "%s.states.%s" % (where, k)
        if k == "restored_best" and isinstance(states[k], dict) and "status" in states[k]:
            probs.extend(_block(states[k], w, statuses=("not_recorded",)))
            continue
        bad = _closed(states[k], "history_state", w)      # rounds count from 0, epoch numbers from 1
        if not bad and not (is_int(states[k]["round"]) and 0 <= states[k]["round"] < h["rounds_run"]
                            and states[k]["epoch_number"] == states[k]["round"] + 1):
            bad = ["%s is not one of the rounds run" % w]
        probs.extend(bad)
    if not (isinstance(h["layer_figures"], dict) and set(h["layer_figures"]) == set(HISTORY_FIGURES)
            and all(_text(x) for x in h["layer_figures"].values())):
        probs.append("%s.layer_figures does not define this history's figures" % where)
    for k in ("layer_figure_digits", "layer_stride"):
        probs.extend(_positive(h[k], "%s.%s" % (where, k)))
    gone = h.get("layer_figures_left_out")
    if gone is not None:                    # all gradients of the parameters or none; the record says why
        probs.extend(_closed(gone, "history_left_out", where + ".layer_figures_left_out"))
        if not probs and not (gone["figures"] == list(HISTORY_LEFT_OUT) and _text(gone["reason"])):
            probs.append("%s.layer_figures_left_out does not name the parameters' gradients and a reason" % where)
    at = rounds_of(h["layer_rounds"], where + ".layer_rounds")
    hist, w = h["weight_histograms"], where + ".weight_histograms"
    probs.extend(_closed(hist, "history_histograms", w))
    if probs:
        return probs
    hist_at = rounds_of(hist["rounds"], w + ".rounds")
    if not (set(at) <= set(rounds) and set(hist_at) <= set(rounds)):
        probs.append("%s: layer figures or histograms of a round that is not held" % where)
    if not (hist["bins"] == WEIGHT_BINS and is_int(hist["stride"]) and hist["stride"] >= 1 and _text(hist["edges"])):
        probs.append("%s: not %d equal bins with a stated stride" % (w, WEIGHT_BINS))
    layers, elements, counts = h["layers"], hist["elements"], hist["counts"]
    if not (all(isinstance(x, dict) for x in (layers, elements, counts)) and layers
            and set(layers) == set(elements) == set(counts)):
        return probs + ["%s: figures, elements and histograms do not name the same layers" % where]
    for name in layers:
        lw = "%s.layers.%s" % (where, name)
        if not _is(SETTING_NAME_RE, name) or not isinstance(layers[name], dict):
            probs.append("%s is not a layer" % lw)
            continue
        probs.extend("%s.%s missing" % (lw, k) for k in HISTORY_FIGURES
                     if k not in layers[name] and k not in HISTORY_OPTIONAL and not (gone and k in HISTORY_LEFT_OUT))
        probs.extend("%s.%s is held and also named as left out" % (lw, k) for k in HISTORY_LEFT_OUT
                     if gone and k in layers[name])
        for k, v in layers[name].items():
            if k in HISTORY_FIGURES:
                probs.extend(_history_series(v, at, "%s.%s" % (lw, k), HISTORY_FIGURES[k]))
            else:
                probs.append(_coded("contract_rule5", "%s.%s: %s" % (lw, k, RULE5_TEXT)))
        parts = {"weight", "bias"} if any(k.startswith("bias_") for k in layers[name]) else {"weight"}
        hw = "%s.%s" % (w, name)
        if not (isinstance(elements[name], dict) and isinstance(counts[name], dict)
                and set(elements[name]) == set(counts[name]) == parts):
            probs.append("%s does not hold the histograms of %s" % (hw, sorted(parts)))
            continue
        for part in parts:
            def bins(v, w2, n=elements[name][part]):
                ok = isinstance(v, str) and re.fullmatch(r"\d{1,12}( \d{1,12}){%d}" % (WEIGHT_BINS - 1), v, re.A)
                return [] if ok and sum(map(int, v.split())) == n else [
                    "%s is not %d counts that add up to the %s values" % (w2, WEIGHT_BINS, n)]
            probs.extend(_history_series(counts[name][part], hist_at, "%s.%s" % (hw, part), bins))
    return probs


def _own_fit(rec):
    """A record of one search trial or fold holds that trial's numbers only. A record of the final fit may list
    numbers of other phases beside its own; each carries its own label (contract rule 4). A record that names a trial
    but not its fit is a record of that trial. One that names neither claims nothing, and the page says so."""
    fit, trial = (_recorded(rec["source_identity"][k]) for k in ("fit", "trial"))
    probs = []
    if fit not in ("optuna_trial", "cv_fold") and not (fit is None and trial is not None):
        return probs
    for i, m in enumerate(rec["measurements"]):
        sid = m["series_identity"]
        if sid["phase"] == "final_fit" or (fit == "cv_fold" and sid["phase"] != fit) or (
                trial is not None and _recorded(sid["trial"]) != trial):
            probs.append("measurements[%d] is from %s, trial %r; the record is %s, trial %r"
                         % (i, sid["phase"], _recorded(sid["trial"]), fit, trial))
    return probs


def _cross_section(rec):
    """Agreement between sections that each passed on their own."""
    probs = []
    topo, cfg, di = rec["topology"], rec["configuration"], rec["data_identity"]
    eff = _recorded(cfg["effective"])
    n_features = di["n_features"]
    for k in INPUT_WIDTH_SETTINGS:
        if eff is not None and is_int(n_features) and is_int(eff.get(k)) and eff[k] != n_features:
            probs.append("configuration.effective.value.%s %d != data_identity.n_features %d" % (k, eff[k], n_features))
    kept = (_recorded(cfg["retained"]) or {}).get(KEPT_TREES.get(rec["family"]))
    rounds = (eff or {}).get(BUILT_ROUNDS.get(rec["family"]))
    per_round = (eff or {}).get("num_parallel_tree", 1)
    if kept is not None and rounds is not None and kept > rounds * per_round:
        probs.append("configuration.retained keeps %d trees of %d built" % (kept, rounds * per_round))
    best = (_recorded(cfg["retained"]) or {}).get("best_iteration_in_model")
    if best is not None and rounds is not None and best >= rounds:
        probs.append("configuration.retained.best_iteration_in_model %d is not one of the %d steps built" % (best, rounds))
    probs.extend(_own_fit(rec))
    if rec["family"] in LAYERED_FAMILIES:
        if topo["status"] != "recorded":
            if eff is not None:
                probs.append("configuration.effective cannot be 'recorded' when topology.status is 'invalid'")
        else:
            widths = [layer["width"] for layer in topo["layers"]]
            if is_int(di["n_features"]) and di["n_features"] != widths[0]:
                probs.append("data_identity.n_features %d != input layer width %d" % (di["n_features"], widths[0]))
            for k, want in (("input_features", widths[0]), ("input_dim", widths[0]), ("feature_count", widths[0]),
                            ("output_width", widths[-1]), ("output_dim", widths[-1]),
                            ("hidden_layers", widths[1:-1]), ("layers", widths)):
                if eff is not None and k in eff and eff[k] != want:
                    probs.append("configuration.effective.value.%s %r != %r from topology.layers" % (k, eff[k], want))
            for i, layer in enumerate(topo["layers"][1:-1], 1):
                rate, act = _recorded(layer.get("dropout")), _recorded(layer.get("activation"))
                said, leaky = finite((eff or {}).get("dropout")), (eff or {}).get("use_leaky_relu")
                if rate is not None and said is not None and abs(rate - said) > SETTING_TOLERANCE:
                    probs.append("configuration.effective.value.dropout %r != topology.layers[%d].dropout %r" % (said, i, rate))
                if act is not None and isinstance(leaky, bool) and leaky != act.startswith("leaky_relu"):
                    probs.append("configuration.effective.value.use_leaky_relu %r contradicts topology.layers[%d].activation "
                                 "%r" % (leaky, i, act))
    split, seed = _recorded(di["split"]), _recorded(rec["source_identity"]["split_seed"])
    if isinstance(split, dict) and seed is not None and split.get("seed", seed) != seed:
        probs.append("source_identity.split_seed and data_identity.split seed differ")
    saved = {m["name"] for m in rec["measurements"] if m["status"] == "recorded"}
    names = [m["name"] for m in rec["missing"]]
    unrecorded = {m["name"] for m in rec["missing"] if m["status"] == "not_recorded"}
    for n, times in sorted(collections.Counter(names).items()):
        if times > 1:
            probs.append("missing lists %r more than once" % n)
        if n in unrecorded and n in HISTORY_MISSING and _status(rec.get("training_history")) == "recorded":
            probs.append("%r is listed as missing and also recorded in training_history" % n)
        if n in saved:
            probs.append("%r is listed as missing and also recorded in measurements" % n)
    return probs


def record_problems(rec, experiment_id=None, family=None):
    """Everything in a record that breaks contract o2.v1.3. experiment_id and family: its place in the cache."""
    if not isinstance(rec, dict):
        return ["record is not a JSON object"]
    if too_deep(rec):
        return ["record is nested more than %d levels deep" % MAX_NESTING]
    required, optional = KEYS["record"]
    probs = ["missing key %r" % k for k in required if k not in rec]
    probs.extend("record.%s: unrecognised top-level key" % k for k in rec if k not in required and k not in optional)
    _walk(rec, "record", probs)
    probs.extend("%s is not an object" % k for k in ("source_identity", "data_identity", "time", "provenance",
                                                      "configuration", "topology")
                 if k in rec and not isinstance(rec[k], dict))
    for k, want in (("experiment_id", experiment_id), ("family", family)):
        if k in rec and not _is(NAME_RE, rec[k]):
            probs.append("%s %r is not a plain name" % (k, rec[k]))
        elif k in rec and want is not None and rec[k] != want:
            probs.append("%s %r does not match its cache path (%r)" % (k, rec[k], want))
    if "family" in rec and rec["family"] not in FAMILIES:
        probs.append("family %r not in %s" % (rec["family"], FAMILIES))
    if probs:
        return probs                                # the sections below need these to hold
    if rec["schema_version"] != SCHEMA:
        probs.append("schema_version %r is not %s" % (rec["schema_version"], SCHEMA))
    if rec["classification"] not in CLASSIFICATIONS:
        probs.append("classification %r not in %s" % (rec["classification"], CLASSIFICATIONS))
    if ("sample" in rec) and not (rec["sample"] is True and rec["classification"] == "synthetic"):
        probs.append("record.sample is only allowed as true on a 'synthetic' record")
    for k in ("available_not_ingested", "missing"):
        items = rec.get(k, [])
        if not isinstance(items, list):
            probs.append("%s is not a list" % k)
            continue
        for i, item in enumerate(items):
            w = "%s[%d]" % (k, i)
            probs.extend(_closed(item, k, w))
            if not isinstance(item, dict):
                continue
            probs.extend(p for f in item if f != "status" for p in _c_text(item[f], "%s.%s" % (w, f)))
            if k == "missing" and item.get("status") not in NOT_RECORDED_STATUSES:
                probs.append("%s.status %r invalid in missing[]" % (w, item.get("status")))
    probs.extend(_source_identity(rec["source_identity"], rec["family"]))
    probs.extend(_data_identity(rec["data_identity"]))
    probs.extend(_time(rec["time"]))
    probs.extend(_provenance(rec))
    probs.extend(_configuration(rec["configuration"], rec["family"]))
    probs.extend((_nn_topology if rec["family"] in LAYERED_FAMILIES else _tree_topology)(rec["topology"]))
    probs.extend(_measurements(rec["measurements"], rec))
    if "training_history" in rec:
        probs.extend(history_problems(rec["training_history"], rec["family"]))
    return probs or _cross_section(rec)


# --------------------------------------------------------------------------- evidence beside the contract form

def version_problem(manifest_version, rec):
    """None when both the cache manifest and the record pin CONTRACT_VERSION. Otherwise
    (failed check, plain label, detail). manifest_version: the manifest's contract_version, None if absent."""
    prov = rec.get("provenance") if isinstance(rec, dict) else None
    ext = prov.get("extractor") if isinstance(prov, dict) else None
    own = ext.get("contract_version") if isinstance(ext, dict) else None
    detail = "cache manifest says %s, record says %s; this console reads %s" % (
        "no contract_version" if manifest_version is None else repr(manifest_version),
        "no contract_version" if own is None else repr(own), CONTRACT_VERSION)
    schema = rec.get("schema_version") if isinstance(rec, dict) else None
    if schema == SCHEMA and manifest_version == own:
        if own == CONTRACT_VERSION:
            return None
        if own in OLDER_CONTRACT_VERSIONS:
            return CHECK_OLDER, OLDER_LABEL, detail
    if schema != SCHEMA:
        detail += "; schema_version %r is not %s" % (schema, SCHEMA)
    return CHECK_VERSION, UNKNOWN_VERSION_LABEL, detail


def manifest_problems(man):
    """Closed keys and types of cache_manifest.json. Its contract_version is judged by version_problem."""
    w = "cache_manifest.json"
    probs = _closed(man, "cache_manifest", w)
    if not isinstance(man, dict):
        return probs
    if man.get("schema_version") != SCHEMA:
        probs.append("%s.schema_version %r is not %s" % (w, man.get("schema_version"), SCHEMA))
    if "built_at" in man:
        probs.extend(_c_iso(man["built_at"], w + ".built_at"))
    if "builder" in man:
        probs.extend(_c_text(man["builder"], w + ".builder"))
    if "builder_script_sha256" in man:
        probs.extend(_c_hex64(man["builder_script_sha256"], w + ".builder_script_sha256"))
    if "source_manifest" in man:
        probs.extend(_closed(man["source_manifest"], "source_manifest", w + ".source_manifest"))
    if not isinstance(man.get("records"), list):
        return probs + [w + ".records is not a list"]
    for i, ent in enumerate(man["records"]):
        ew = "%s.records[%d]" % (w, i)
        bad = _closed(ent, "manifest_entry", ew)
        if not bad:
            bad = (_c_text(ent["path"], ew + ".path") + _c_hex64(ent["sha256"], ew + ".sha256")
                   + _c_count(ent["bytes"], ew + ".bytes"))
        probs.extend(bad)
    return probs


def source_manifest_problem(man):
    """Contract trust chain 1 at cache level: the cache must name the pinned preservation manifest."""
    sm = man.get("source_manifest") if isinstance(man, dict) else None
    if not isinstance(sm, dict):
        return "cache_manifest.json has no source_manifest"
    if (sm.get("sha256") != CONTRACT_MANIFEST_SHA256 or sm.get("name") != CONTRACT_MANIFEST_NAME
            or sm.get("matches_contract") is not True):
        return ("cache_manifest.json source_manifest %r sha256 %r (matches_contract %r) is not the contract "
                "preservation manifest %s" % (sm.get("name"), sm.get("sha256"), sm.get("matches_contract"),
                                              CONTRACT_MANIFEST_SHA256))
    return None


def builder_problem(man, rec):
    """The cache manifest and the record must name the same extractor build."""
    sha = man.get("builder_script_sha256")
    own = (_as_dict(_as_dict(rec).get("provenance"))).get("extractor")
    if sha is not None and isinstance(own, dict) and own.get("script_sha256") != sha:
        return "the record's extractor script_sha256 differs from cache_manifest.json builder_script_sha256"
    return None


def _as_dict(v):
    return v if isinstance(v, dict) else {}


def _unverified_paths(node, where="record"):
    if isinstance(node, dict):
        out = [where] if node.get("status") == "unverified" else []
        for k, v in node.items():
            out.extend(_unverified_paths(v, "%s.%s" % (where, k)))
        return out
    if isinstance(node, list):
        return [p for i, v in enumerate(node) for p in _unverified_paths(v, "%s[%d]" % (where, i))]
    return []


def original_problems(rec):
    """Contract trust chain 1 on a record that may be malformed: never raises, never passes by omission."""
    prov = _as_dict(_as_dict(rec).get("provenance"))
    out = []
    unv = _unverified_paths(rec)
    if unv:
        out.append(_coded("original_unverified", "status 'unverified' at %s (never shown in trusted views)"
                          % ", ".join(unv[:5])))
    arts = prov.get("original_artifacts")
    if not (isinstance(arts, list) and arts):
        out.append("no original artifacts are listed")
        arts = []
    for a in arts:
        a = _as_dict(a)
        ta = _as_dict(a.get("trust_anchor"))
        path = a.get("source_path", "?")
        if ta.get("manifest_sha256") != CONTRACT_MANIFEST_SHA256:
            out.append("%s: anchor names manifest %r, not the contract preservation manifest"
                       % (path, ta.get("manifest_sha256")))
        elif ta.get("match") is not True or not _is(HEX64_RE, a.get("sha256")) or a["sha256"] != ta.get("listed_sha256"):
            out.append("%s: %s" % (path, ta.get("reason", "sha256 does not match the preservation manifest")))
    if prov.get("original_verified") is not True and not out:
        out.append("original_verified is %r" % (prov.get("original_verified"),))
    return out


def identity_problems(rec):
    """The extractor's identity checks: all present, all passed, and the summary says the same. The one that can be
    derived from the record is derived again: the archived model file is the model file the record describes."""
    prov = _as_dict(_as_dict(rec).get("provenance"))
    summary, items = prov.get("identity_consistent"), prov.get("identity_checks")
    if not isinstance(summary, bool) or _checks(items, "identity_checks"):
        return [_coded("identity_missing", "identity_consistent (boolean) and identity_checks (non-empty, each with "
                                           "check and ok) are required")]
    arts = prov.get("original_artifacts")
    shas = {a.get("sha256") for a in map(_as_dict, arts if isinstance(arts, list) else [])
            if a.get("role") in ("checkpoint", "archived_checkpoint") and isinstance(a.get("sha256"), str)}
    if len(shas) > 1:
        return ["identity mismatch: the checkpoint and archived_checkpoint artifacts have different sha256"]
    foreign = experiment_problems(rec)
    if foreign:
        return foreign
    failed = [c["check"] for c in items if not c["ok"]]
    if summary != (not failed):
        return ["identity_consistent %r disagrees with its checks (%d failed)" % (summary, len(failed))]
    return ["identity mismatch: " + ", ".join(failed)[:500]] if failed else []


def experiment_problems(rec):
    """The run label, the folder and every file must be this experiment's own: they carry its name (or the folder name
    EXPERIMENT_FOLDERS gives it). One folder name belongs to one experiment, so two records cannot share one run."""
    exp, si = rec.get("experiment_id"), _as_dict(rec.get("source_identity"))
    own = EXPERIMENT_FOLDERS.get(exp, exp) if isinstance(exp, str) else None
    if own is None or (exp not in EXPERIMENT_FOLDERS and exp in EXPERIMENT_FOLDERS.values()):
        return ["experiment_id %r is not the name of an experiment" % (exp,)]
    out = ["source_identity.%s %r belongs to another experiment than %r" % (k, si[k], exp)
           for k in ("run", "experiment_folder") if k in si and str(si[k]).rstrip("/").split("/")[-1] != own]
    arts = _as_dict(rec.get("provenance")).get("original_artifacts")
    out.extend("%r is not among the files of experiment %r" % (a.get("source_path"), exp)
               for a in map(_as_dict, arts if isinstance(arts, list) else [])
               if own not in str(a.get("source_path")).split("/")[:-1])
    return out


def self_check_problems(rec):
    """What a well-formed record says went wrong with itself. The extractor writes such a record, with the part marked
    'invalid', so nothing is lost; it is never trusted (owner rule 2026-12-08)."""
    eff = rec["configuration"]["effective"]
    out = ["configuration.effective: failed its own check: %s" % c["check"] for c in eff.get("checks", []) if not c["ok"]]
    cc = eff.get("cross_check")
    if cc is None:
        return out
    if cc["match_recorded_by_step5"] is False:
        out.append("configuration.effective.cross_check: Step 5 recorded that what it built does not match its settings")
    built = _recorded(eff) or {}
    kept = _recorded(rec["configuration"]["retained"]) or {}
    family = rec["family"]
    for k, want in cc["built_with"].items():
        name = SAME_SETTING.get(family, {}).get(k, k)
        have = kept.get(KEPT_TREES.get(family)) if k == "tree_count" else built.get(name)
        if have is not None and not _same(want, have):
            out.append("configuration.effective.cross_check.built_with.%s %r != %s %r read from the model file"
                       % (k, want, name, have))
    return out


def _same(a, b):
    """Equal settings, with the rounding a model file's text form adds to a number."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    x, y = finite(a), finite(b)
    return a == b if x is None or y is None else abs(x - y) <= SETTING_TOLERANCE * max(abs(x), abs(y))


def receipt_block(receipt, manifest_sha256, built_at=None, now=None):
    """copied_at as a status block. receipt: the parsed copy_receipt.json. manifest_sha256: the digest of the
    cache manifest that passed its own check, None if it did not. built_at: that manifest's build time; now: the
    reader's clock. A copy cannot be older than what it copied, nor newer than now."""
    def left_out(reason):
        return {"value": None, "status": "invalid", "reason": "copy time left out: " + reason}
    bad = _closed(receipt, "copy_receipt", "copy_receipt.json")
    if bad:
        return left_out("; ".join(bad))
    if manifest_sha256 is None:
        return left_out("the cache manifest did not pass its own check")
    if receipt["cache_manifest_sha256"] != manifest_sha256:
        return left_out("the receipt is for cache manifest %r, not for this one (%s)"
                        % (receipt["cache_manifest_sha256"], manifest_sha256))
    t, built = parse_iso(receipt["copied_at"]), parse_iso(built_at)
    if t is None:
        return left_out("copied_at %r is not an ISO time with a zone" % (receipt["copied_at"],))
    if built is not None and t < built - CLOCK_ALLOWANCE:
        return left_out("copied_at %s is before the cache was built (%s)" % (receipt["copied_at"], built_at))
    if now is not None and t > now + CLOCK_ALLOWANCE:
        return left_out("copied_at %s is in the future" % receipt["copied_at"])
    return {"value": receipt["copied_at"], "status": "recorded",
            "source": "copy_receipt.json, bound to cache manifest sha256 " + manifest_sha256}


# --------------------------------------------------------------------------- the trust decision

def manifest_copy_problem(manifest_sha256, listed):
    """Contract trust chain 2, first half: cache_manifest.json against cache_manifest.json.sha256 (None if absent)."""
    if listed is None:
        return "cache_manifest.json.sha256 absent"
    if listed != manifest_sha256:
        return "cache_manifest.json sha256 %s differs from cache_manifest.json.sha256 (%s)" % (manifest_sha256, listed)
    return None


def copy_problem(entry, sha256, size):
    """Contract trust chain 2, second half: the record file's bytes against its cache manifest entry."""
    if sha256 == entry.get("sha256") and size == entry.get("bytes"):
        return None
    return "record sha256 %s / %d bytes differ from cache_manifest.json (%s / %s)" % (
        sha256, size, entry.get("sha256"), entry.get("bytes"))


def verdict(rec, experiment_id, family, man, cache_failures=(), now=None):
    """The one trust decision on a record that could be read. man: the parsed cache manifest; cache_failures: the copy
    check found, as failure(...) entries. now: the reader's clock, when given no record may be from later than that.
    Returns [failure(...), ...]; an empty list means trusted."""
    out = list(cache_failures)
    version = version_problem(man.get("contract_version"), rec)
    if version:
        check, _label, detail = version
        out.insert(0, failure("older_version" if check == CHECK_OLDER else "record_version", detail))
    out.extend(_grouped(manifest_problems(man), "contract_manifest"))
    if not version:                      # the rules of this version say nothing about a record of another one
        probs = record_problems(rec, experiment_id, family)
        read = None if probs else parse_iso(_recorded(rec["time"]["extracted_at"]))
        if now is not None and read is not None and read > now + CLOCK_ALLOWANCE:
            probs = ["time.extracted_at is in the future"]
        out.extend(_grouped(probs, "contract_layout"))
        if not probs:
            if rec["classification"] != "historical":
                out.append(failure("contract_class", "classification %r in the historical cache" % rec["classification"]))
            builder = builder_problem(man, rec)
            if builder:
                out.append(failure("contract_builder", builder))
            out.extend(_grouped(self_check_problems(rec), "self_check"))
    source = source_manifest_problem(man)
    if source:
        out.append(failure("original_manifest", source))
    out.extend(_grouped(original_problems(rec), "original_files"))
    out.extend(_grouped(identity_problems(rec), "identity_failed"))
    return out


def _grouped(probs, code):
    """One failure per reason code, with the first few details of each."""
    by_code = {}
    for p in probs:
        by_code.setdefault(p.code if isinstance(p, Problem) else code, []).append(str(p))
    return [failure(c, "; ".join(ps[:DETAILS_SHOWN]) + ("; and %d more" % (len(ps) - DETAILS_SHOWN)
                                                        if len(ps) > DETAILS_SHOWN else ""))
            for c, ps in by_code.items()]
