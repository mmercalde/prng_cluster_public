"""walk_forward_gate.py -- item 7 gate core (Lane 1, unit U2): declare, run, grade, aggregate,
verdict, slices, release rule, intake, service.

Contract: docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md §2.4 (this module), §2.1 (state
I/O, imported from agents/walk_forward_gate_io.py, unit U3), §2.2 (wf result file, unit U1),
§2.3 (reservation, horizon and Step 2 provenance, unit U4), §4.1 (settings). Design: plan v3
§B.3, §B.7, §B.7a, §B.8, §B.9, §B.12, §Q1.B, §Q1.D.

It judges a challenger against the incumbent on draws of the active slice that nothing
upstream saw, by k/1000 hit rates (CLAUDE.md "The yardstick"). It makes NO claim about TFM.

Hard rules kept here: CPU children only (wf driver, grader); every child argv is audited
(G31: no --run-pipeline, ssh, scp, fleet launcher); no child runs while the journal lock is
held (Q6); validation happens before any journal line (§B.9); the grader runs in counted
mode on a gate-written block with no "mode" key (R22, e2e_grader.py:105); the gate reads
only per_draw.jsonl rows, never `above_chance` or a headline (G10 d).

A module another unit owns that is absent refuses with MODULE_MISSING; nothing passes silently.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agents import walk_forward_gate_stats as gstats

REPO = Path(__file__).resolve().parents[1]
CONFIG_SCHEMA = "tfm.gate.config.v1"
DECL_SCHEMA = "tfm.gate.declaration.v1"
RESULT_SCHEMA = "tfm.gate_result.v1"
CHALLENGER_SCHEMA = "tfm.gate.challenger.v1"
EXPOSURE_SCHEMA = "tfm.gate.exposure.v1"
INSPECTED_SCHEMA = "tfm.gate.inspected.v1"
GRADE_INDEX_SCHEMA = "tfm.gate.grade_index.v1"
CAL_RUN_SCHEMA = "tfm.gate.calibration_run.v1"          # [s99f F-7] calibration/runs.jsonl
C13_REQUEST_SCHEMA = "tfm.c13.audit_only_request.v1"      # chapter_13_triggers.py:68
VERDICTS = ("PASS", "FAIL", "INSUFFICIENT", "ERROR")
REQUEST_CLASSES = ("ADMITTED", "PRE_INTAKE", "FOREIGN_WORKSPACE", "REPLAY", "STOPPED",
                   "DUPLICATE", "RATE_LIMITED", "NOT_ENTITLED", "REGIME_ROUTE_OFF")
HEX64 = re.compile(r"^[0-9a-f]{64}$")

# --------------------------------------------------------------------- unit U3 import ----
try:
    from agents import walk_forward_gate_io as gio          # U3, milestone M0 (§2.1)
    GateError = gio.GateError
    _IO_ERR = None
except ImportError as _e:                                   # absent until the merge
    gio = None
    _IO_ERR = _e

    class GateError(Exception):                             # type: ignore[no-redef]
        code = "GATE_ERROR"

        def __init__(self, code_or_detail="", detail=None):
            if detail is None:
                detail, code = code_or_detail, type(self).code
            else:
                code = code_or_detail
            self.code = code
            self.detail = detail
            super().__init__(f"{code}: {detail}")


def _err(cls_name, code):
    return type(cls_name, (GateError,), {"code": code})


ModuleMissing = _err("ModuleMissing", "MODULE_MISSING")
ConfigUnknownKey = _err("ConfigUnknownKey", "CONFIG_UNKNOWN_KEY")
ConfigBadValue = _err("ConfigBadValue", "CONFIG_BAD_VALUE")
TryRefused = _err("TryRefused", "TRY_REFUSED")
SliceSpent = _err("SliceSpent", "SLICE_SPENT")
SliceClosed = _err("SliceClosed", "SLICE_CLOSED")
SliceSealed = _err("SliceSealed", "SLICE_SEALED")
AllowlistRefused = _err("AllowlistRefused", "ALLOWLIST_REFUSED")
WfResultIncomplete = _err("WfResultIncomplete", "WF_RESULT_INCOMPLETE")
AggregateRefused = _err("AggregateRefused", "AGGREGATE_REFUSED")
CalibrationMissing = _err("CalibrationMissing", "CALIBRATION_MISSING")
FleetRouteOff = _err("FleetRouteOff", "FLEET_ROUTE_OFF")
CadenceUnset = _err("CadenceUnset", "CADENCE_UNSET")
ChildRefused = _err("ChildRefused", "CHILD_ARGV_REFUSED")
StopPresentU2 = _err("StopPresentU2", "STOP_PRESENT")
# [s99f] attack s97x B-1a/B-1b, R-7/F-6: the wf result must match the gate's own arms file
ArmsMismatch = _err("ArmsMismatch", "ARMS_MISMATCH")
# [s99f] R-4/R-5: a gate state root is an absolute path from config state_root
StateRootUnset = _err("StateRootUnset", "STATE_ROOT_UNSET")


def _refuse(reason, detail):
    e = TryRefused(f"{reason}: {detail}")
    e.reason = reason
    return e


def _io():
    if gio is None:
        raise ModuleMissing(f"agents.walk_forward_gate_io is absent (unit U3, M0): {_IO_ERR}")
    return gio


def _unit(modname, unit):
    try:
        return importlib.import_module(modname)
    except ImportError as e:
        raise ModuleMissing(f"{modname} is absent (unit {unit}): {e}")


def _stop_error(detail):
    cls = getattr(gio, "StopPresent", None) if gio is not None else None
    return (cls or StopPresentU2)(detail)


# ------------------------------------------------------------------------- helpers -------
def canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_utc(s):
    if not isinstance(s, str) or not s:
        return None
    try:
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _log(paths, msg):
    """Service log: PUBLISHED information only (Q1 text rule)."""
    line = f"{utc_now()} {msg}"
    print(line, file=sys.stderr, flush=True)
    try:
        p = Path(paths.root) / "service.log"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="ascii") as f:
            f.write(line + "\n")
    except OSError:
        pass


# ------------------------------------------------------------------------- config --------
CONFIG_KEYS = {
    "schema", "description", "state_root", "stop_file", "apply", "allowlist",
    "incumbent_defaults", "slices", "reservation", "try_budget", "alpha", "reuse_policy",
    "node_alpha", "spending", "primary_k", "view_k", "sessions", "n_min", "draw_space",
    "pass_test", "supermartingale_lambda", "block_signflip_max_blocks",
    # [s106a owner ruling 1] the exact sign-flip cross-check's two settings (aggregate)
    "signflip_crosscheck_max_blocks", "signflip_crosscheck_tolerance",
    # [s109e A3-1, owner F5] keys a named config may change (committed []: none); see
    # utils/gate_reservation.require_committed_config
    "named_config_free_keys",
    "calibration_replicates", "calibration_rule", "calibration_scenarios", "calibration_seed",
    "calibration_real_arm_pools", "promotion_requires_calibration", "verdict_release",
    "slice_close_on", "intake_requires_try1_declared", "c13_requests",
    "c13_request_min_interval_days", "intake_counted_labels", "horizon_source",
    "reservation_dataset_match", "entitlement_due_rule", "retrain_cadence_draws",
    # [s296a F1, owner 2026-12-11 19:37] how far a cut block may stray from the cadence (required)
    "retrain_block_tolerance_draws",
    "step2_expect_npz", "step2_search_space_mismatch", "device", "fleet_route", "consumer",
    "inspected_seed", "wf", "grader", "lock_timeout_s", "forbidden_child_tokens",
    # [s99f] keys added by the s99f fix lanes (absent = the fail-closed default in
    # OPTIONAL_DEFAULTS; the committed config names each one):
    "journal_verdict_shape", "child_env_strip_prefixes",
    # [s99f] U4's own setting (validated by utils/gate_reservation.py, not here)
    "reservation_foreign_dataset",
}
# [s99f] journal_verdict_shape (lead D-RELEASE, U2 READY D2/D7, owner P1): "brief" (default,
# brief §2.1): TRY_ENDED.verdict is PASS|FAIL|INSUFFICIENT|ERROR, `published` is the released
# value, CLI exit 3 on ERROR, and only a PASS or a FAIL decides a retrain entitlement.
# "continue_only_masked" (U2's build): under verdict_release continue_only the journal verdict is
# the published value, exit 3 only when ERROR is published, and every non-PASS turns the
# entitlement off.
# child_env_strip_prefixes (attack R-7/F-6): an environment variable whose name starts with one
# of these never reaches a gate child (wf, grader). E2E_* are the drivers' self-test switches and
# path overrides (E2E_WF_MUTANT, E2E_WF_GATE_HOOKS, E2E_WF_STUB_RESERVATION,
# E2E_WF_STUB_HORIZON, E2E_SHIM_MUTANT, E2E_RANKER_MUTANT, E2E_STEP3_SELFTEST_MUTANT,
# E2E_STUB_MODULE, E2E_GRADER_PATH); PYTHON* would redirect the child's imports
# (PYTHONPATH, PYTHONSTARTUP, PYTHONHOME); the gate's own hook context variable
# (HOOK_CONTEXT_ENV) is stripped and then set by the gate itself. Absent key = that list.
HOOK_CONTEXT_ENV = "WF_GATE_HOOK_CONTEXT"
# [s109e A3-1] keys a named config may never be freed to change (equal to
# utils/gate_reservation.NAMED_CONFIG_NEVER_FREE)
NAMED_CONFIG_NEVER_FREE = ("named_config_free_keys", "schema", "slices", "reservation",
                           "state_root", "stop_file", "reservation_dataset_match",
                           "reservation_foreign_dataset", "horizon_source")
OPTIONAL_KEYS = ("journal_verdict_shape", "child_env_strip_prefixes",
                 "reservation_foreign_dataset")
OPTIONAL_DEFAULTS = {"journal_verdict_shape": "brief",
                     "child_env_strip_prefixes": ["E2E_", "PYTHONPATH", "PYTHONSTARTUP",
                                                  "PYTHONHOME", "PYTHONINSPECT",
                                                  HOOK_CONTEXT_ENV]}

ENUMS = {
    "apply": ("off", "on"), "reuse_policy": ("one_pass_closes_slice",), "spending": ("budget",),
    "sessions": ("pooled",), "pass_test": gstats.PASS_TESTS,
    "calibration_rule": gstats.CALIBRATION_RULES, "verdict_release": ("continue_only", "full"),
    "slice_close_on": ("verdict",), "c13_requests": ("off", "on"),
    "horizon_source": ("search_record", "search_bounds", "trial_table"),
    "reservation_dataset_match": ("sha_or_key_prefix", "sha_only"),
    "entitlement_due_rule": ("counter", "all_triggers"), "step2_expect_npz": ("required",),
    "step2_search_space_mismatch": ("refuse", "report"), "device": ("cpu", "cuda"),
    "fleet_route": ("off",),
    "journal_verdict_shape": ("brief", "continue_only_masked"),
}
CONSUMER_KEYS = {"workspace_id", "workspace", "lineage_id", "step3_manifest", "step5_manifest",
                 "loop_identity", "survivor_npz", "survivor_generation_dir"}
WF_KEYS = {"driver", "python", "base_args", "arms_file_flag", "declaration_flag", "out_root",
           "result_file", "child_timeout_s",
           # [s306a, owner 2026-12-12 01:11] case R's own block length (case_cfg); required
           "retrain_block_length"}
GRADER_KEYS = {"path", "control_reps", "workers", "abstention"}
SLICE_STATES = ("active", "sealed")


def _bad(key, why):
    return ConfigBadValue(f"{key}: {why}")


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def load_gate_config(path) -> dict:
    """Read and validate configs/walk_forward_gate.json (schema tfm.gate.config.v1).
    Every key is read here; an unknown key or value refuses (brief §4)."""
    path = Path(path)
    if not path.is_file():
        raise ConfigBadValue(f"config {path} not found")
    raw = path.read_bytes()
    try:
        cfg = json.loads(raw)
    except ValueError as e:
        raise ConfigBadValue(f"config {path} is not JSON: {e}")
    if not isinstance(cfg, dict) or cfg.get("schema") != CONFIG_SCHEMA:
        raise ConfigBadValue(f"config schema must be {CONFIG_SCHEMA}")
    unknown = sorted(set(cfg) - CONFIG_KEYS)
    if unknown:
        raise ConfigUnknownKey(f"unknown config key(s) {unknown}")
    missing = sorted(CONFIG_KEYS - {"description", "state_root", "stop_file"} - set(OPTIONAL_KEYS)
                     - set(cfg))
    if missing:
        raise ConfigBadValue(f"missing config key(s) {missing}")
    cfg = dict(cfg)
    for k, v in OPTIONAL_DEFAULTS.items():
        cfg.setdefault(k, json.loads(json.dumps(v)))
    for k, allowed in ENUMS.items():
        if cfg[k] not in allowed:
            raise _bad(k, f"{cfg[k]!r} not in {list(allowed)}")
    for k in ("state_root", "stop_file"):
        v = cfg.get(k)
        if v is not None and not isinstance(v, str):
            raise _bad(k, "must be null or a path string")
    sf = cfg.get("stop_file")
    if isinstance(sf, str):
        rp = os.path.realpath(sf)
        if rp == "/tmp" or rp.startswith("/tmp/") or os.path.abspath(sf).startswith("/tmp/"):
            raise _bad("stop_file", "a stop file under /tmp is refused (plan v2 B.11)")
    if not isinstance(cfg["allowlist"], list) or not all(isinstance(x, str) for x in cfg["allowlist"]):
        raise _bad("allowlist", "list of strings")
    inc = cfg["incumbent_defaults"]
    if not isinstance(inc, dict) or set(inc) - set(cfg["allowlist"]):
        raise _bad("incumbent_defaults", "object whose keys are allowlisted")
    sl = cfg["slices"]
    if not isinstance(sl, dict) or not sl:
        raise _bad("slices", "non-empty object")
    active = [n for n, s in sl.items() if isinstance(s, dict) and s.get("state") == "active"]
    for n, s in sl.items():
        # [s99f] "dates" is U4's optional [first, last] date span (reservation_foreign_dataset)
        if (not isinstance(s, dict) or set(s) - {"start", "end", "state", "dates"} or
                not _is_int(s.get("start")) or not _is_int(s.get("end")) or
                not 0 <= s["start"] < s["end"] or s.get("state") not in SLICE_STATES):
            raise _bad("slices", f"slice {n!r} needs integer start < end and state in {SLICE_STATES}")
    if len(active) > 1:
        raise _bad("slices", "at most one active slice")
    spans = sorted((s["start"], s["end"]) for s in sl.values())
    for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
        if b0 < a1:
            raise _bad("slices", "slices overlap")
    rs = cfg["reservation"]
    # [s99f] the loader types the core fields only; any other key under "reservation" is U4's
    # (utils/gate_reservation.load_reservation validates it at every use, e.g. gate_try_purposes)
    if (not isinstance(rs, dict) or not {"dataset_sha256", "record_count",
                                         "date_session_map_sha256"} <= set(rs)
            or not HEX64.match(str(rs.get("dataset_sha256", "")))
            or not HEX64.match(str(rs.get("date_session_map_sha256", "")))
            or not _is_int(rs.get("record_count"))):
        raise _bad("reservation", "dataset_sha256, date_session_map_sha256 (hex) and "
                                  "record_count (int) required")
    for k in ("try_budget", "primary_k", "n_min", "draw_space", "calibration_replicates",
              "calibration_seed", "c13_request_min_interval_days", "block_signflip_max_blocks",
              "signflip_crosscheck_max_blocks"):
        if not _is_int(cfg[k]) or cfg[k] < (0 if k == "calibration_seed" else 1):
            raise _bad(k, "positive integer")
    # [s106a owner ruling 1] largest |p_gate - p_exact| a try may carry; a number in [0, 1)
    tol = cfg["signflip_crosscheck_tolerance"]
    if not _num(tol) or not math.isfinite(tol) or not 0 <= tol < 1:
        raise _bad("signflip_crosscheck_tolerance", "a finite number in [0, 1)")
    # [s109e A3-1] list of unique key names of this config, never one of NAMED_CONFIG_NEVER_FREE
    # (the same list as utils/gate_reservation.NAMED_CONFIG_NEVER_FREE; a test keeps them equal)
    fk = cfg["named_config_free_keys"]
    if (not isinstance(fk, list) or not all(isinstance(k, str) for k in fk) or len(set(fk)) != len(fk)
            or set(fk) - CONFIG_KEYS or set(fk) & set(NAMED_CONFIG_NEVER_FREE)):
        raise _bad("named_config_free_keys", f"list of unique config key names, none of "
                                             f"{list(NAMED_CONFIG_NEVER_FREE)}")
    if not _num(cfg["alpha"]) or not 0 < cfg["alpha"] < 1:
        raise _bad("alpha", "in (0, 1)")
    want = cfg["alpha"] / cfg["try_budget"]
    if not _num(cfg["node_alpha"]) or abs(cfg["node_alpha"] - want) > 1e-15:
        raise _bad("node_alpha", f"derived: alpha / try_budget = {want} under "
                                 f"reuse_policy one_pass_closes_slice")
    if not isinstance(cfg["view_k"], list) or not all(_is_int(x) for x in cfg["view_k"]):
        raise _bad("view_k", "list of integers")
    try:
        gstats.lambda_sequence(cfg["supermartingale_lambda"], 1)
    except gstats.StatsError as e:
        raise _bad("supermartingale_lambda", e.detail)
    cs = cfg["calibration_scenarios"]
    if (not isinstance(cs, dict) or set(cs) != {"required", "report_only"} or
            not set(cs["required"]) | set(cs["report_only"]) <= set(gstats.ALL_SCENARIOS)):
        raise _bad("calibration_scenarios", f"{{required, report_only}} from {gstats.ALL_SCENARIOS}")
    # [s99f4 X2-3] a calibration must run at least the plain null N0 (the first required scenario
    # of brief Q2 :319); an empty or N0-less list would certify with no null measured.
    if not isinstance(cs["required"], list) or "N0" not in cs["required"]:
        raise _bad("calibration_scenarios", "required must be a list that includes N0 (brief Q2)")
    # [s104a owner F1, OWNER_RULING_item7_19q_20261205.txt] all 8 of the brief's required
    # scenarios (gstats.REQUIRED_SCENARIOS, brief Q2 :319) must be required; the config may
    # require more of the known scenarios, never fewer.
    short = [x for x in gstats.REQUIRED_SCENARIOS if x not in cs["required"]]
    if short:
        raise _bad("calibration_scenarios", f"required lacks {short}: every scenario of "
                                            f"{gstats.REQUIRED_SCENARIOS} is required (owner F1)")
    if cfg["calibration_real_arm_pools"] is not None and not isinstance(cfg["calibration_real_arm_pools"], str):
        raise _bad("calibration_real_arm_pools", "null or path")
    for k in ("promotion_requires_calibration", "intake_requires_try1_declared"):
        if not isinstance(cfg[k], bool):
            raise _bad(k, "true or false")
    if not isinstance(cfg["intake_counted_labels"], list):
        raise _bad("intake_counted_labels", "list of label strings")
    rc = cfg["retrain_cadence_draws"]
    if rc is not None and (not _is_int(rc) or rc < 1):
        raise _bad("retrain_cadence_draws", "null (unset, refuses) or a positive integer")
    # [s296a F1] required, no code default (absent -> missing key above); an integer >= 0
    tol = cfg["retrain_block_tolerance_draws"]
    if not _is_int(tol) or tol < 0:
        raise _bad("retrain_block_tolerance_draws", "an integer >= 0 (draws a cut block may differ from "
                                                    "retrain_cadence_draws)")
    con = cfg["consumer"]
    if not isinstance(con, dict) or set(con) != CONSUMER_KEYS:
        raise _bad("consumer", f"object with exactly {sorted(CONSUMER_KEYS)}")
    seed = cfg["inspected_seed"]
    if (not isinstance(seed, dict) or set(seed) != {"source", "spans"} or
            not all(isinstance(s, list) and len(s) == 2 and all(_is_int(x) for x in s) and s[0] < s[1]
                    for s in seed["spans"])):
        raise _bad("inspected_seed", "{source, spans: [[s, e], ...]}")
    wf = cfg["wf"]
    if not isinstance(wf, dict) or set(wf) != WF_KEYS or not isinstance(wf["base_args"], list):
        raise _bad("wf", f"object with exactly {sorted(WF_KEYS)}; base_args a list")
    # [s306a, owner 2026-12-12 01:11 "Case S stays at block length 600; case R uses 300."] case R's
    # block length is its own committed setting, a positive integer, never taken from base_args
    if not _is_int(wf["retrain_block_length"]) or wf["retrain_block_length"] < 1:
        raise _bad("wf.retrain_block_length", "a positive integer (the block length of a case R try; "
                                              "case S reads wf.base_args)")
    gr = cfg["grader"]
    if not isinstance(gr, dict) or set(gr) != GRADER_KEYS:
        raise _bad("grader", f"object with exactly {sorted(GRADER_KEYS)}")
    ab = gr["abstention"]
    if not isinstance(ab, dict) or not isinstance(ab.get("allow_abstention"), bool):
        raise _bad("grader.abstention", "tfm.e2e.abstention.v1 body")
    if not _num(cfg["lock_timeout_s"]) or cfg["lock_timeout_s"] <= 0:
        raise _bad("lock_timeout_s", "positive number")
    if not isinstance(cfg["forbidden_child_tokens"], list) or not cfg["forbidden_child_tokens"]:
        raise _bad("forbidden_child_tokens", "non-empty list")
    sp = cfg["child_env_strip_prefixes"]
    if not isinstance(sp, list) or not sp or not all(isinstance(x, str) and x for x in sp):
        raise _bad("child_env_strip_prefixes", "non-empty list of non-empty prefixes")
    # [s99f] attack L-5: stored order within a date is evening then midday, so an index cut can
    # put a same-date draw that is later in real time in training. The gate pins --block-cut date
    # on its wf child (_wf_argv) and refuses any other value here.
    cuts = [x for i, x in enumerate(wf["base_args"]) if isinstance(x, str) and
            x.startswith("--block-cut")]
    if cuts and _wf_arg(cfg, "--block-cut") != "date":
        raise _bad("wf.base_args", f"--block-cut {_wf_arg(cfg, '--block-cut')!r}: the gate admits "
                                   f"only --block-cut date (an index cut can split a date; attack "
                                   f"s97x L-5)")
    out = dict(cfg)
    out["_config_path"] = str(path.resolve())
    out["_config_sha256"] = sha256_bytes(raw)
    return out


def _require_config_in_use(cfg, *, where, checked_sha256=None):
    """[s109n A4-1b/c, owner F5] The config a try (or a calibration) USES is the dict `cfg`, but
    F5 is checked on the FILE cfg["_config_path"] (require_committed_config). Both must be the
    same config: the file's bytes now must be the bytes the dict was loaded from
    (cfg["_config_sha256"]), and the dict must equal that file as load_gate_config loads it now,
    every key compared as canonical JSON (so 0.5 vs 0.05, 1 vs 1.0, true vs 1 differ). Refused
    CONFIG_NOT_AS_LOADED (keys named, never their values) when not:
      - A4-1b: a process (e.g. `--serve --config named.json`) loaded a lax named file whose
        bytes were later made equal to the committed ones;
      - A4-1c: a dict with the committed _config_path / _config_sha256 but other values.
    `checked_sha256` is the sha256 of the bytes require_committed_config compared (one read), so
    the bytes that passed F5 are the bytes the dict was loaded from. Returns the freshly loaded
    dict; _require_dict_is_file then compares the dict with it (declare_try, run_try; not
    run_calibration, see there)."""
    p, sha = cfg.get("_config_path"), cfg.get("_config_sha256")
    if not isinstance(p, str) or not isinstance(sha, str):
        raise _refuse("CONFIG_NOT_AS_LOADED", f"{where}: the config carries no _config_path / "
                                              f"_config_sha256 (it was not made by "
                                              f"load_gate_config)")
    if checked_sha256 is not None and checked_sha256 != sha:
        raise _refuse("CONFIG_NOT_AS_LOADED",
                      f"{where}: {p} now has sha256 {str(checked_sha256)[:12]}, but the config "
                      f"in use was loaded from sha256 {sha[:12]}; reload the config (owner F5: "
                      f"the committed file is checked, so the loaded one must be it)")
    try:
        fresh = load_gate_config(p)
    except GateError as e:
        raise _refuse("CONFIG_NOT_AS_LOADED", f"{where}: {p} no longer loads: {e}")
    if fresh["_config_sha256"] != sha:
        raise _refuse("CONFIG_NOT_AS_LOADED",
                      f"{where}: {p} now has sha256 {fresh['_config_sha256'][:12]}, but the config "
                      f"in use was loaded from sha256 {sha[:12]}; reload the config")
    return fresh


def _require_dict_is_file(cfg, fresh, *, where, skip=()):
    """[s109n A4-1c] The config dict in use equals the file as loaded (fresh), every key.
    [s109p] `skip`: keys whose dict value is never read (governed_config)."""
    diff = sorted(k for k in (set(cfg) | set(fresh)) - set(skip)
                  if k not in cfg or k not in fresh or canon(cfg[k]) != canon(fresh[k]))
    if diff:
        raise _refuse("CONFIG_NOT_AS_LOADED",
                      f"{where}: the config in use differs from {fresh['_config_path']} as "
                      f"loaded in {diff} (values not shown); a try runs only under the "
                      f"committed config as loaded (owner F5)")


# [s109p root fix, A4-1b/c, A5-1, A5-2a, A5-2b] Three findings in a row came back through the
# caller's in-memory config dict. The rule now: inside the gate, every governed value is read
# from the committed file AS LOADED (governed_config's return value), never from the dict a
# caller passes. Each public entry point that writes gate state or returns a governing answer
# rebinds `cfg = governed_config(...)` first; the private helpers it calls get only that dict.
# The ONLY keys a caller may still name through the dict (owner R7): the calibration seed, in
# run_calibration and calibration_for. It is fixed for good by the geometry's first run (R7), and
# the gate's own lookups (run_try, check_promotion_calibration) never take it from a caller.
DICT_FREE_KEYS = ("calibration_seed",)


def governed_config(cfg, *, where, keep=(), basis=None):
    """[s109p] The config dict the gate USES at `where`: the file cfg["_config_path"] as
    load_gate_config loads it now. Refused CONFIG_NOT_AS_LOADED unless that file still has the
    bytes the dict was loaded from and the dict equals it in every key, except
      - `keep` (a subset of DICT_FREE_KEYS): read from the dict, type-checked;
      - the keys of `basis` (calibration lookups only: the try's DECLARED pass_test and
        calibration basis, gstats.CAL_BASIS_KEYS): read from `basis`, never from the dict.
    F5 ALWAYS runs first: the file must be the committed config
    (utils/gate_reservation.require_committed_config; one read, its sha256 compared).
    [s109t A6-1/A6-2 root] There is no way to skip it: s109p's `committed=False` (used by
    seed_inspected, sync_closed_slices, reconcile_open_tries, read_sealed, set_intake_state,
    intake_poll, serve, test_once) reloaded whatever file the caller's dict named, so a named
    config decided a sealed read's span (A6-1) and a crashed try's published verdict (A6-2).
    Every entry point that writes gate state, publishes a verdict or reads sealed results now
    runs F5 here before anything else it does with the config (a STOP or a held lock is still
    refused with its own code only under the committed config).
    [s109r A4-2d] The caller's gate paths are compared with the config's state_root where a
    calibration seed matters (run_calibration, calibration_for: require_config_state_folder)."""
    if not isinstance(cfg, dict):
        raise _refuse("CONFIG_NOT_AS_LOADED", f"{where}: the config is not a dict")
    bad_keep = sorted(set(keep) - set(DICT_FREE_KEYS))
    if bad_keep:
        raise _refuse("CONFIG_NOT_AS_LOADED", f"{where}: {bad_keep} may not come from the dict")
    if not isinstance(cfg.get("_config_path"), str):
        _require_config_in_use(cfg, where=where)                           # refuses: no path
    try:
        f5 = _unit("utils.gate_reservation", "U4").require_committed_config(
            Path(cfg["_config_path"]))
    except Exception as e:                                               # noqa: BLE001
        raise _refuse(getattr(e, "code", "RESERVATION_INVALID"), str(e))
    checked = f5.get("config_sha256") if isinstance(f5, dict) else None
    fresh = _require_config_in_use(cfg, where=where, checked_sha256=checked)
    bkeys = ()
    if basis is not None:
        bkeys = tuple(gstats.CAL_BASIS_KEYS) + ("pass_test",)
        if not isinstance(basis, dict) or set(basis) != set(bkeys):
            raise _refuse("CONFIG_NOT_AS_LOADED", f"{where}: a calibration basis is exactly "
                                                  f"{sorted(bkeys)}")
    _require_dict_is_file(cfg, fresh, where=where, skip=tuple(keep) + bkeys)
    out = dict(fresh)
    for k in keep:
        if k in cfg:
            if k == "calibration_seed" and (not _is_int(cfg[k]) or cfg[k] < 0):
                raise _refuse("CONFIG_NOT_AS_LOADED", f"{where}: calibration_seed must be an "
                                                      f"integer >= 0")
            out[k] = cfg[k]
    if basis is not None:
        out.update({k: basis[k] for k in bkeys})
    return out


# ----------------------------------------------------------------------- journal view ----
def _journal(paths):
    return _io().journal_read(paths)


def _try_dir(paths, slice_name, i) -> Path:
    return Path(paths.tries) / slice_name / str(i)


def _rec_span(r, cfg):
    """[s99f] attack B-2b/c: the draws a journal line is about. New lines carry `span`; a line
    written before that is mapped through its slice name in the current config."""
    sp = r.get("span")
    if isinstance(sp, list) and len(sp) == 2:
        return [int(sp[0]), int(sp[1])]
    s = cfg["slices"].get(r.get("slice"))
    return [s["start"], s["end"]] if isinstance(s, dict) else None


def _slice_view(cfg, recs, name):
    """Budget, try count and closure are keyed by the slice's SPAN, not its name (attack s97x
    B-2b/c: renaming a slice must not reset them), and the budget and alpha are those recorded
    on the span's first TRY_DECLARED (B-2a: a later config edit cannot raise them)."""
    s = cfg["slices"][name]
    span = [s["start"], s["end"]]
    decl_span = {}
    declared, overlap = [], []
    for r in recs:
        if r.get("type") != "TRY_DECLARED":
            continue
        rs = _rec_span(r, cfg)
        decl_span[(r.get("slice"), r.get("try_index"))] = rs
        if rs == span:
            declared.append(r)
        elif rs is not None and rs[0] < span[1] and span[0] < rs[1]:
            overlap.append(r)
    ended = {}
    closed_by = None
    for r in recs:
        t = r.get("type")
        if t == "TRY_ENDED":
            rs = r.get("span") or decl_span.get((r.get("slice"), r.get("try_index")))
            if rs != span:
                continue
            ended[r.get("try_index")] = r
            if r.get("slice_state") == "CLOSED":
                closed_by = closed_by or f"try {r.get('try_index')} PASS"
        elif t == "SLICE_EXPOSURE_READ" and _rec_span(r, cfg) == span:
            closed_by = closed_by or "owner read of sealed detail"
    used = len(declared)
    first = declared[0] if declared else None
    budget = cfg["try_budget"]
    if first is not None and _is_int(first.get("try_budget")):
        budget = first["try_budget"]                        # fixed at the first declaration
    if s["state"] == "sealed":
        state = "SEALED"
    elif closed_by:
        state = "CLOSED"
    elif used >= budget:
        state = "SPENT"
    else:
        state = "OPEN"
    return {"slice": name, "span": span, "config_state": s["state"],
            "state": state, "closed_by": closed_by, "tries_used": used,
            "try_budget": budget, "declared": declared, "ended": ended,
            "first_declared": first, "overlapping_other_span": overlap}


def _published(cfg, verdict):
    if verdict == "PASS":
        return "PASS"
    return "CONTINUE" if cfg["verdict_release"] == "continue_only" else verdict


def status(paths, cfg) -> dict:
    """PUBLISHED view only: per slice tries used, state, published verdicts and timing (Q1)."""
    io = _io()
    recs = io.journal_read(paths)
    out = {"schema": "tfm.gate.status.v1", "time_utc": utc_now(),
           "config_sha256": cfg.get("_config_sha256"), "verdict_release": cfg["verdict_release"],
           "apply": cfg["apply"], "stop": bool(io.stop_present(paths)), "slices": {}}
    for name in cfg["slices"]:
        v = _slice_view(cfg, recs, name)
        tries = []
        for d in v["declared"]:
            e = v["ended"].get(d.get("try_index"))
            tries.append({"try_index": d.get("try_index"), "declared_utc": d.get("time_utc"),
                          "ended_utc": e.get("time_utc") if e else None,
                          "published": (e.get("published") if e else "RUNNING_OR_CRASHED")})
        out["slices"][name] = {"state": v["state"], "tries_used": v["tries_used"],
                               "try_budget": v["try_budget"], "tries": tries}
    st = [r for r in recs if r.get("type") == "INTAKE_STATE"]
    out["intake"] = {k: st[-1].get(k) for k in ("state", "intake_epoch")} if st else {"state": "SETUP"}
    try:
        act = json.loads(Path(paths.active).read_bytes()) if Path(paths.active).is_file() else None
    except ValueError:
        act = {"unreadable": True}
    out["active"] = ({k: act.get(k) for k in ("generation", "decision_id")} if isinstance(act, dict)
                     else None)
    return out


# ----------------------------------------------------------------------- incumbent -------
def incumbent_settings(paths, cfg) -> dict:
    """Effective settings now in use: active.json (U3 writes; the one generation reference,
    brief §4.2) else the manifest defaults recorded as `incumbent_defaults`."""
    p = Path(paths.active)
    # [s99f3 P-3b, U2 side] read active.json only through U3's checked reader (bound to the last
    # commit line), so a hand-edited, unbound or missing file is refused before a try is spent.
    reader = getattr(_io(), "read_active", None)
    if reader is None:
        if p.exists():
            raise _refuse("INCUMBENT_UNREADABLE", f"{p}: io has no checked read_active")
        act = None
    else:
        try:
            act = reader(paths)
        except GateError as e:
            raise _refuse("INCUMBENT_UNREADABLE", f"{p}: {e}")
    if act is not None:
        s = act.get("settings")
        if not isinstance(s, dict):
            raise _refuse("INCUMBENT_UNREADABLE", f"{p}: no settings object")
        return {"settings": dict(s), "source": "active.json",
                "active_sha256": sha256_file(p), "generation": act.get("generation")}
    return {"settings": dict(cfg["incumbent_defaults"]), "source": "incumbent_defaults",
            "active_sha256": None, "generation": 0}


# --------------------------------------------------------------------- declaration -------
def _check_slice_open(cfg, recs, name):
    if name not in cfg["slices"]:
        raise _refuse("UNKNOWN_SLICE", f"slice {name!r} not in config")
    v = _slice_view(cfg, recs, name)
    if v["state"] == "SEALED":
        raise SliceSealed(f"slice {name} is sealed; opening it is an owner config edit (B.2b)")
    if v["state"] == "CLOSED":
        raise SliceClosed(f"slice {name} is closed ({v['closed_by']}); slice_close_on="
                          f"{cfg['slice_close_on']}")
    if v["state"] == "SPENT":
        raise SliceSpent(f"slice {name} has used {v['tries_used']} of {v['try_budget']} tries")
    if v["overlapping_other_span"]:
        o = v["overlapping_other_span"][0]
        raise _refuse("SPAN_CHANGED", f"slice {name} {v['span']} overlaps the span "
                                      f"{_rec_span(o, cfg)} of an earlier try ({o.get('slice')} try "
                                      f"{o.get('try_index')}); a slice's span is fixed once tried")
    unknown = [r for r in recs if r.get("type") == "TRY_DECLARED" and _rec_span(r, cfg) is None]
    if unknown:
        # [s99f] B-2b/c, fail closed: a try line whose span cannot be known (no `span`, and its
        # slice name is no longer in the config) could be the same draws under an old name
        raise _refuse("SPAN_UNKNOWN", f"journal TRY_DECLARED of slice {unknown[0].get('slice')!r} "
                                      f"try {unknown[0].get('try_index')} names no span and that "
                                      f"slice is not in the config; restore its config entry")
    f = v["first_declared"]
    if f is not None and f.get("slice") != name:
        # [s99f] B-2b/c: a span keeps the name of its first try; a renamed slice is refused
        raise _refuse("SLICE_RENAMED", f"slice {name} {v['span']} was first tried as slice "
                                       f"{f.get('slice')!r}; a slice's name is fixed once tried")
    if f is not None:
        # [s99f] B-2a: the alpha spent on a span is fixed by its first declaration
        for key in ("try_budget", "alpha", "node_alpha"):
            if key in f and f[key] != cfg[key]:
                raise _refuse("BUDGET_CHANGED", f"{key} {cfg[key]!r} differs from {f[key]!r} "
                                                f"recorded at slice {name}'s first try; the "
                                                f"budget of a slice is fixed once tried")
    return v


def _validate_changes(paths, cfg, challenger, slice_span):
    """§B.9 items 1-3. Returns (effective changes with blob refs, step2 record or None)."""
    ch = challenger.get("changes")
    if not isinstance(ch, dict) or not ch:
        raise _refuse("NO_CHANGES", "challenger.changes must be a non-empty object")
    outside = sorted(set(ch) - set(cfg["allowlist"]))
    if outside:
        raise AllowlistRefused(f"key(s) {outside} not in allowlist {cfg['allowlist']}")
    eff = {}
    step2 = None
    if "step2_apply" in ch:
        if ch["step2_apply"] not in ("off", "on"):
            raise _refuse("BAD_TYPE", f"step2_apply {ch['step2_apply']!r} not in off|on")
        eff["step2_apply"] = ch["step2_apply"]
    if "step2_config" in ch:
        sc = ch["step2_config"]
        if sc is None:
            eff["step2_config"] = None
        else:
            if (not isinstance(sc, dict) or set(sc) != {"config", "provenance"}
                    or not all(isinstance(sc[x], str) for x in sc)):
                raise _refuse("BAD_TYPE", "step2_config must be null or "
                                          "{config: path, provenance: path}")
            npz = cfg["consumer"]["survivor_npz"]
            if not npz:
                raise _refuse("EXPECT_NPZ_UNSET", "consumer.survivor_npz (the live loop's survivor "
                                                  "generation) is required (step2_expect_npz)")
            prov = _unit("utils.step2_provenance", "U4")
            res = _unit("utils.gate_reservation", "U4")
            reservation = res.load_reservation(Path(cfg["_config_path"]))
            try:
                rec = prov.validate_step2_proposal(Path(sc["config"]), expect_npz=Path(npz),
                                                   provenance_path=Path(sc["provenance"]),
                                                   slice_start=slice_span[0], reservation=reservation)
            except Exception as e:                                       # noqa: BLE001
                code = getattr(e, "code", type(e).__name__)
                raise _refuse(f"STEP2_{code}", str(e))
            for key in ("config_sha256", "pin_digest", "provenance_sha256", "npz_sha256",
                        "horizon_exclusive"):
                if key not in rec:
                    raise _refuse("STEP2_RECORD_INCOMPLETE", f"validate_step2_proposal gave no {key}")
            st2 = _unit("utils.step2_config", "existing")
            io = _io()
            cfg_bytes = Path(sc["config"]).read_bytes()
            if sha256_bytes(cfg_bytes) != rec["config_sha256"]:
                raise _refuse("STEP2_CONFIG_CHANGED", "config bytes changed during validation")
            blobs = {"config": io.put_blob(paths, cfg_bytes),
                     "pin": io.put_blob(paths, Path(st2.pin_path_for(sc["config"])).read_bytes()),
                     "provenance": io.put_blob(paths, Path(sc["provenance"]).read_bytes())}
            if blobs["provenance"] != rec["provenance_sha256"]:
                raise _refuse("STEP2_PROVENANCE_CHANGED", "provenance bytes changed during validation")
            # [s99f] U3's settings shape (walk_forward_gate_apply.validate_settings): config AND
            # pin blob, so the applied Step 3/5 get the pin beside the config (materialize_settings)
            eff["step2_config"] = {"config_sha256": blobs["config"], "pin_sha256": blobs["pin"]}
            step2 = {"validation": rec, "blobs": blobs}
    return eff, step2


def declare_try(paths, cfg, challenger: dict, *, request_id=None) -> dict:
    """§B.9 items 1-5 and §B.7 step 1. Every check runs BEFORE any journal line; on refusal no
    try is charged. Then declaration.json is written and fsynced, then TRY_DECLARED."""
    require_state_root(cfg)                                 # [s99f] D-STATE: writers refuse null
    io = _io()
    if io.stop_present(paths):
        raise _stop_error("STOP present: no try starts (q6)")
    # [s104a owner F5] the gate's own config must carry the committed reservation (the same rule
    # its wf child's hooks apply, gate_reservation.require_committed_reservation, s101x X1-3);
    # refused here, before any journal line, so no try is declared and spent as ERROR.
    # [s109e A3-1] and every other key too: require_committed_config compares the whole file
    # with the committed one (except the committed named_config_free_keys, committed []), so a
    # named config with another alpha, pass test, apply or calibration rule declares nothing.
    # [s109n A4-1b/c] the dict this try uses is the file that passed F5, as loaded
    # [s109p root fix] and from here on every value is read from that file as loaded
    cfg = governed_config(cfg, where="declare_try")
    _check_wf_base_args(cfg)          # [s296a F2] doubled / abbreviated settings: nothing declared
    if not isinstance(challenger, dict) or challenger.get("schema") != CHALLENGER_SCHEMA:
        raise _refuse("BAD_CHALLENGER", f"challenger schema must be {CHALLENGER_SCHEMA}")
    unknown = sorted(set(challenger) - {"schema", "case", "slice", "changes", "note",
                                        "request_id"})
    if unknown:
        raise _refuse("BAD_CHALLENGER", f"unknown challenger key(s) {unknown}")
    case = challenger.get("case", "S")
    if case not in ("S", "R", "G"):
        raise _refuse("BAD_CASE", f"case {case!r} not in S|R|G")
    if case == "G":
        raise FleetRouteOff("case G (regime) needs Lane 2's fleet route; fleet_route is off")
    if case == "R" and cfg["retrain_cadence_draws"] is None:
        raise CadenceUnset("retrain_cadence_draws is null; the retrain-policy try refuses until "
                           "the owner sets the measured number (d2, P6)")
    recs = io.journal_read(paths)
    active = [n for n, s in cfg["slices"].items() if s["state"] == "active"]
    name = challenger.get("slice") or (active[0] if active else None)
    if name is None:
        raise _refuse("NO_ACTIVE_SLICE", "no active slice in config")
    sv = _check_slice_open(cfg, recs, name)
    span = sv["span"]
    # reservation and dataset binding (U4, §2.3)
    res = _unit("utils.gate_reservation", "U4")
    ds_path = _wf_arg(cfg, "--dataset")
    ds_sha = _wf_arg(cfg, "--dataset-sha256")
    if not ds_path or not ds_sha:
        raise _refuse("WF_ARGS_INCOMPLETE", "wf.base_args must name --dataset and --dataset-sha256")
    if ds_sha != cfg["reservation"]["dataset_sha256"] and cfg["reservation_dataset_match"] == "sha_only":
        raise _refuse("DATASET_MISMATCH", "wf dataset sha differs from the reservation (sha_only)")
    try:
        binding = res.check_dataset(Path(ds_path), purpose="gate_try",
                                    config_path=Path(cfg["_config_path"]))
    except Exception as e:                                               # noqa: BLE001
        raise _refuse(getattr(e, "code", "RESERVATION"), str(e))
    if binding.get("offset_valid") is not True:
        # [s101x X1-1] a try grades positions of the slice: only the reserved dataset (or a
        # verified copy/append/prefix) has them. A foreign dataset admitted by
        # reservation_foreign_dataset (offset_valid False) holds none of the slice's draws.
        raise _refuse("DATASET_MISMATCH", f"{ds_path} binds as {binding.get('match')!r} "
                                          f"(offset_valid {binding.get('offset_valid')}): not the "
                                          f"reserved dataset, so no gate try reads it")
    if sha256_file(ds_path) != ds_sha:
        raise _refuse("DATASET_MISMATCH", f"{ds_path} sha256 differs from --dataset-sha256")
    # search-input horizon of the survivors the try uses (U4, §B.2c)
    hz = _unit("utils.search_horizon", "U4")
    gen_dir = cfg["consumer"]["survivor_generation_dir"]
    if not gen_dir:
        raise _refuse("HORIZON_UNKNOWN", "consumer.survivor_generation_dir is unset")
    try:
        h = hz.horizon_exclusive(Path(gen_dir), source=cfg["horizon_source"],
                                 dataset_path=Path(ds_path))
        hz.check_against_slice(h, span[0], span[1])
    except Exception as e:                                               # noqa: BLE001
        raise _refuse(getattr(e, "code", "HORIZON"), str(e))
    # §B.9 items 1-3: allowlist, types, Step 2 proposal + provenance; blobs (item 6)
    inc = incumbent_settings(paths, cfg)
    if case == "R":
        if challenger.get("changes"):
            raise _refuse("BAD_CHALLENGER", "case R changes no setting key (v2 B.9)")
        eff, step2 = {}, None
    else:
        eff, step2 = _validate_changes(paths, cfg, challenger, span)
    # item 4: not a no-op
    merged = dict(inc["settings"])
    merged.update(eff)
    if case == "S" and merged == inc["settings"]:
        raise _refuse("NO_OP", "the effective change equals the incumbent")
    # item 5: consumer named
    con = cfg["consumer"]
    unnamed = [k for k in ("workspace_id", "workspace", "step3_manifest", "step5_manifest",
                           "loop_identity") if not con.get(k)]
    if unnamed:
        raise _refuse("CONSUMER_UNNAMED", f"consumer fields unset: {unnamed}")
    # [s99f] the try's origin geometry is declared before the try (U3 apply_pass reads
    # declaration.geometry for the calibration record; attack L-5, ST-1, ST-2)
    keys = dataset_keys(ds_path)
    # [s306a, owner 2026-12-12 01:11] case S cuts by wf.base_args (600), case R by wf.retrain_block_length (300)
    ccfg = case_cfg(cfg, case)
    geometry = planned_geometry(ccfg, span, keys)
    _refuse_impossible_pass(cfg, geometry)
    # [s284a/s296a F1] before any line; [s301a B1] the warm-up block, cut by the driver's rule on the keys
    retrain = _retrain_declared_for(cfg, geometry, planned_warmup(geometry, keys)) if case == "R" else None
    # G31 / §B.12: the wf child is audited now, so a forbidden argv is refused before any line
    _audit_argv(cfg, _wf_argv(ccfg, Path("/nonexistent/arms.json"), Path("/nonexistent/out"),
                              Path("/nonexistent/declaration.json"), span=span, case=case))
    try_index = sv["tries_used"] + 1
    # [s101x X1-2] a per-try secret, handed only to the gate's own wf child (run_try, in
    # HOOK_CONTEXT_ENV); TRY_DECLARED records its sha256 only. Never written to a file or log.
    import secrets
    child_token = secrets.token_hex(32)
    decl = {
        "schema": DECL_SCHEMA, "slice": name, "span": span, "try_index": try_index,
        "case": case, "request_id": request_id or challenger.get("request_id"),
        "challenger": {"changes": challenger.get("changes"), "note": challenger.get("note"),
                       "settings": merged},
        # [s99f] U2/U3 reconcile: U3's apply_pass reads incumbent.settings_sha256,
        # challenger.settings, allowlist, consumer.survivor_npz_sha256 and geometry
        # (agents/walk_forward_gate_apply.py DECL). Additive; nothing earlier changes.
        "incumbent": dict(inc, settings_sha256=io.sha256_obj(inc["settings"])),
        "challenger_settings": merged, "effective_changes": eff, "step2": step2,
        "allowlist": list(cfg["allowlist"]),
        "geometry": geometry,           # origin cuts, checked against ARMS_RESULT (run_try)
        "retrain": retrain,             # [s284a] case R: cadence = tested block length; else None
        "config_sha256": cfg["_config_sha256"], "reuse_policy": cfg["reuse_policy"],
        "node_alpha": cfg["node_alpha"], "reuse_node_id": f"{name}/try{try_index}/all_prior_continue",
        "pass_test": cfg["pass_test"], "supermartingale_lambda": cfg["supermartingale_lambda"],
        "primary_k": cfg["primary_k"], "view_k": cfg["view_k"], "sessions": cfg["sessions"],
        "n_min": cfg["n_min"], "draw_space": cfg["draw_space"], "device": cfg["device"],
        "abstention": cfg["grader"]["abstention"],
        "dataset": {"path": str(ds_path), "sha256": ds_sha, "binding": binding,
                    "sessions": sorted({k[1] for k in keys})},
        "horizon": h, "graded_from_index": max(int(h["horizon_exclusive"]), span[0]),
        "consumer": dict(con, survivor_npz_sha256=_sha_or_none(con["survivor_npz"])
                         if con.get("survivor_npz") else None),
        "driver": {"path": str(_abs(cfg["wf"]["driver"])), "sha256": _sha_or_none(cfg["wf"]["driver"])},
        "grader": {"path": str(_abs(cfg["grader"]["path"])), "sha256": _sha_or_none(cfg["grader"]["path"])},
        "gate_code_sha256": {"walk_forward_gate.py": sha256_file(__file__),
                             "walk_forward_gate_stats.py": sha256_file(gstats.__file__)},
        "declared_utc": utc_now(),
    }
    td = _try_dir(paths, name, try_index)
    with io.journal_lock(paths, timeout_s=cfg["lock_timeout_s"]):
        recs = io.journal_read(paths)                                   # read-decide-append
        sv2 = _check_slice_open(cfg, recs, name)
        if sv2["tries_used"] + 1 != try_index:
            raise _refuse("RACE", "another try was declared meanwhile")
        if io.stop_present(paths):
            raise _stop_error("STOP present at declaration")
        if td.exists():                                                # orphan from a crash
            orphan = Path(paths.tries) / name / "orphans" / f"{try_index}_{int(time.time())}"
            orphan.parent.mkdir(parents=True, exist_ok=True)
            os.replace(td, orphan)
        td.mkdir(parents=True)
        os.chmod(td, 0o700)                                            # sealed scope (Q1)
        dsha = io.atomic_write_json(td / "declaration.json", decl)
        os.chmod(td / "declaration.json", 0o444)                      # G09: no later edit
        rec = io.journal_append(paths, {"type": "TRY_DECLARED", "slice": name,
                                        "try_index": try_index, "decision_id": None,
                                        "declaration_sha256": dsha,
                                        "reuse_node_id": decl["reuse_node_id"],
                                        "node_alpha": cfg["node_alpha"],
                                        "request_id": decl["request_id"],
                                        # [s99f] B-2: the span and budget this try spends
                                        "span": span, "try_budget": sv2["try_budget"],
                                        "alpha": cfg["alpha"],
                                        "child_token_sha256": sha256_bytes(child_token.encode("ascii"))})
    decl["_declaration_sha256"] = dsha
    decl["_journal_seq"] = rec.get("seq")
    decl["_child_token"] = child_token                  # [s101x X1-2] in memory only (run_try)
    return decl


def dataset_keys(ds_path):
    """(date, session) of every dataset row, in stored order (keys only; no draw value)."""
    rows = json.loads(Path(ds_path).read_bytes())
    if isinstance(rows, dict) and isinstance(rows.get("draws"), list):
        rows = rows["draws"]
    if not isinstance(rows, list):
        raise _refuse("DATASET_UNREADABLE", f"{ds_path} is not a record list")
    return [(str(r.get("date")), str(r.get("session"))) for r in rows]


RETRAIN_ARMS_FLAG = "--retrain-arms"        # [s284a U1b] e2e_walk_forward.py; off by default there


def planned_warmup(geometry, keys) -> dict:
    """[s301a B1] The warm-up block a case R try cuts before its first origin, by the driver's own
    rule (scripts/diagnostics/e2e_walk_forward.py retrain_warmup): start = b_first - rows(first
    block), moved forward to the next date change (the gate's tries cut by date); it ends at the
    first origin. Its length is the age of the older model the incumbent votes with on the first
    block, so it is a lag the try tests. Refused before any line (GEOMETRY_REFUSED) when the driver
    could not cut it."""
    cuts = geometry.get("cuts") if isinstance(geometry, dict) else None
    if not isinstance(cuts, list) or len(cuts) < 2:
        raise _refuse("GEOMETRY_REFUSED", "case R: the planned geometry has no cuts; the warm-up block is unknown")
    b0, rows0 = int(cuts[0]), int(cuts[1]) - int(cuts[0])
    wb = b0 - rows0
    while 0 < wb < b0 and keys[wb][0] == keys[wb - 1][0]:
        wb += 1
    if not 0 < wb < b0:
        raise _refuse("GEOMETRY_REFUSED", f"case R: no warm-up block before the first origin (start {wb}, "
                                          f"origin {b0}); the driver would refuse the try")
    return {"start_index": wb, "end_index": b0, "rows": b0 - wb}


RETRAIN_BLOCK_LENGTH_KEY = "retrain_block_length"     # [s306a] wf.<this>


def case_cfg(cfg, case):
    """[s306a, owner 2026-12-12 01:11 verbatim: "Gate: raise signflip_crosscheck_max_blocks to 17.
    Case S stays at block length 600; case R uses 300."] The config as one case's try reads its wf
    geometry. Case S (and G) reads wf.base_args as committed (--block-length 600), unchanged from
    main c832b4f. Case R reads the same base_args with every --blocks / --block-length setting
    taken out and `--block-length <wf.retrain_block_length>` put in its place, so its geometry, its
    cadence check (_retrain_declared) and its wf child's argv (_wf_argv) all come from the one
    committed setting wf.retrain_block_length (300). The value is read from the config as loaded
    (load_gate_config requires it); a dict without it refuses CADENCE_MISMATCH (never a fallback to
    case S's block length). The setting's ambiguity checks (doubled / abbreviated, s296a F2) run on
    base_args first. Returns a new dict; `cfg` is not changed."""
    if case != "R":
        return cfg
    wf = cfg["wf"]
    L = wf.get(RETRAIN_BLOCK_LENGTH_KEY)
    if not _is_int(L) or L < 1:
        raise _refuse("CADENCE_MISMATCH", f"case R: wf.{RETRAIN_BLOCK_LENGTH_KEY} {L!r} is not a positive "
                                          f"integer; a case R try reads its block length only from that "
                                          f"committed setting (owner 2026-12-12 01:11). What to do next: set "
                                          f"it in configs/walk_forward_gate.json")
    _wf_arg(cfg, "--blocks", code="CADENCE_MISMATCH")                       # doubled / abbreviated
    _wf_arg(cfg, "--block-length", code="CADENCE_MISMATCH")
    out, i, ba = [], 0, list(wf["base_args"])
    while i < len(ba):
        n = _opt_name(ba[i]) if isinstance(ba[i], str) else None
        if n in ("--blocks", "--block-length"):
            i += 1 if "=" in ba[i] else 2
            continue
        out.append(ba[i])
        i += 1
    return dict(cfg, wf=dict(wf, base_args=out + ["--block-length", str(int(L))]))


def _retrain_declared_for(cfg, geometry, warmup) -> dict:
    """[s306a] _retrain_declared on case R's view of the config (case_cfg), plus the record of where
    the block length came from (declaration retrain.block_length_setting, carried to the pass
    record by _retrain_record)."""
    r = _retrain_declared(case_cfg(cfg, "R"), geometry, warmup)
    r["block_length_setting"] = {"key": f"wf.{RETRAIN_BLOCK_LENGTH_KEY}",
                                 "value": int(cfg["wf"][RETRAIN_BLOCK_LENGTH_KEY]),
                                 "ruling": "owner 2026-12-12 01:11: case R uses 300; case S stays at 600"}
    return r


def _retrain_record(decl, origins, res) -> dict:
    """[s284a, s296a F1, s301a B1, s306a] The gate result's retrain_arms record: every case R check
    run_try makes after the wf child (the older-model arm ran, lag 1, each model's origin; the cut
    block lengths and the warm-up block are the declared ones), and for case R the block length and
    the setting it came from (declaration retrain). run_try and the crash re-check
    (_reverify_sealed_pass) both build it here, so a restart counts a case R PASS only after the
    same checks."""
    ra = _check_retrain_effective(decl, res)
    ra.update(_retrain_tested(decl, origins, res))
    if decl["case"] == "R":
        rd = decl.get("retrain") or {}
        ra["block_length"] = rd.get("block_length")
        ra["block_length_setting"] = rd.get("block_length_setting")
    return ra


def _retrain_declared(cfg, geometry=None, warmup=None) -> dict:
    """[s284a] Case R (PLAN_s193c §6 item 2; owner d2 2026-12-01: a pass entitles only the cadence
    that was tested). The retrain cadence must equal the block length the try tests: the wf
    geometry is given by --block-length (not --blocks) and that value equals
    retrain_cadence_draws. Refused before any journal line (nothing charged). Returns the
    declaration's `retrain` record: requested and effective older-model arm, cadence, block
    length, lag.
    [s296a F1, owner 2026-12-11 19:37 "(a)"] The flag is not the blocks: the cut makes
    round(n / L) blocks of about n / B draws, moved to date changes. `geometry` is the try's
    planned_geometry (the cuts the driver must report, validate_arms_result); every block length
    it cuts must lie within retrain_block_tolerance_draws of the cadence, else
    BLOCK_LENGTH_STRAYS. The lengths are recorded here (block_lengths_tested) and carried to the
    gate result and the ENTITLEMENT line. Without the geometry the lengths are unknown:
    CADENCE_UNCHECKED (fail closed, never assumed).
    [s301a B1] `warmup` is the try's planned_warmup: the warm-up block is held to the same
    tolerance (its length is the first lag tested) and recorded (warmup_block); without it the
    first lag is unknown: CADENCE_UNCHECKED."""
    cad = cfg["retrain_cadence_draws"]
    nb = _wf_arg(cfg, "--blocks", code="CADENCE_MISMATCH")                 # [s296a F2] doubled/abbreviated
    bl = _wf_arg(cfg, "--block-length", code="CADENCE_MISMATCH")
    if nb not in (None, "0"):
        raise _refuse("CADENCE_MISMATCH", f"case R: wf.base_args set the geometry by --blocks {nb}; a "
                                          f"retrain try names --block-length equal to retrain_cadence_draws "
                                          f"({cad}) so the cadence tested is the cadence entitled")
    try:
        blen = int(bl)
    except (TypeError, ValueError):
        raise _refuse("CADENCE_MISMATCH", f"case R: wf.base_args --block-length {bl!r} is not an integer")
    if blen != cad:
        raise _refuse("CADENCE_MISMATCH", f"case R: retrain_cadence_draws {cad} != wf --block-length {blen}; "
                                          f"a pass would entitle a cadence the try did not test (ruling d2)")
    if not isinstance(geometry, dict) or not geometry.get("block_lengths"):
        raise _refuse("CADENCE_UNCHECKED", "case R: the block lengths the try cuts were not given, so the "
                                           "cadence tested is unknown. What to do next: declare the try "
                                           "through declare_try, which passes the planned geometry")
    lengths = [int(x) for x in geometry["block_lengths"]]
    if not (isinstance(warmup, dict) and all(_is_int(warmup.get(k)) for k in ("start_index", "end_index", "rows"))
            and warmup["rows"] == warmup["end_index"] - warmup["start_index"] > 0):
        raise _refuse("CADENCE_UNCHECKED", "case R: the warm-up block the try cuts before its first origin was not "
                                           "given, so the first lag tested is unknown. What to do next: declare "
                                           "the try through declare_try, which passes the planned warm-up")
    wrows = int(warmup["rows"])
    tol = cfg["retrain_block_tolerance_draws"]
    stray = max(abs(x - cad) for x in lengths + [wrows])
    if stray > tol:
        raise _refuse("BLOCK_LENGTH_STRAYS",
                      f"case R: cadence {cad} cuts blocks of {sorted(set(lengths))} draws and a warm-up block of "
                      f"{wrows} draws on this slice; the "
                      f"farthest is {stray} draws from the cadence, more than retrain_block_tolerance_draws "
                      f"{tol} (owner 2026-12-11 19:37). A pass would entitle a cadence the try did not test. "
                      f"What to do next: choose a retrain_cadence_draws (and the same --block-length) whose "
                      f"cut blocks lie within {tol} draws of it on this slice, or ask the owner to change "
                      f"the tolerance")
    return {"cadence_draws": cad, "block_length": blen, "older_model_arm": {
        "requested": "fresh_vs_stale", "driver_flag": [RETRAIN_ARMS_FLAG, "fresh_vs_stale"], "lag_origins": 1},
        "block_lengths_tested": lengths, "tolerance_draws": tol, "max_stray_draws": stray,
        "warmup_block": {k: int(warmup[k]) for k in ("start_index", "end_index", "rows")},     # [s301a B1]
        "rule": "incumbent = the fresh model of the previous origin (warm-up for the first); "
                "challenger = trained at the origin (owner q8 2026-12-01)"}


WARMUP_ORIGIN = "warmup"        # [s296a F3] e2e_walk_forward.WARMUP: the ungraded origin before the first


def _check_retrain_effective(decl, res) -> dict:
    """[s284a] After the wf child: the older-model arm ran as the case requires. Case R: the
    driver's ARMS_RESULT says retrain_arms effective fresh_vs_stale, lag 1. Case S: it says off,
    or nothing (a driver from before U1b). Anything else refuses (ARMS_MISMATCH).
    [s296a] F5: a retrain_arms that is not a record (or a result that is not one) refuses.
    F4: lag must be the integer 1 (True is refused). F3: the mode is not taken on the driver's
    word: per origin, the gate reads which origin's model each arm voted with (model_origin, the
    driver's record): the challenger its own origin, the incumbent the previous origin (the
    warm-up for the first). Case S: every arm that names a model_origin names its own origin."""
    if not isinstance(res, dict):
        raise ArmsMismatch(f"ARMS_RESULT is a {type(res).__name__}, not a record")
    rt = res.get("retrain_arms")
    if rt is not None and not isinstance(rt, dict):
        raise ArmsMismatch(f"case {decl['case']}: ARMS_RESULT retrain_arms is a {type(rt).__name__} "
                           f"({rt!r}), not a record")
    eff = rt.get("effective") if rt else None
    lag = rt.get("lag_origins") if rt else None
    origins = res.get("origins")
    if origins is None and decl["case"] != "R":
        origins = []                      # case S: validate_arms_result has checked the origins
    if not isinstance(origins, list) or not all(isinstance(o, dict) and isinstance(o.get("arms"), list)
                                                and all(isinstance(a, dict) for a in o["arms"])
                                                for o in origins):
        raise ArmsMismatch(f"case {decl['case']}: ARMS_RESULT origins are not a list of records with arms")
    seen = []
    if decl["case"] == "R":
        if eff != "fresh_vs_stale" or not _is_int(lag) or lag != 1:
            raise ArmsMismatch(f"case R: ARMS_RESULT retrain_arms {rt!r}; the older-model arm did not run "
                               f"(effective fresh_vs_stale and lag the integer 1 required)")
        if not origins:
            raise ArmsMismatch("case R: ARMS_RESULT names no origin")
        labels = [o.get("origin") for o in origins]
        # [s301a B6] each origin label names one model: an integer, never the warm-up's, never repeated
        if not all(_is_int(x) for x in labels) or len(set(labels)) != len(labels):
            raise ArmsMismatch(f"case R: ARMS_RESULT origin labels {labels!r}: each must be a distinct integer "
                               f"(not {WARMUP_ORIGIN!r}, not repeated), so each names one model")
        prev = WARMUP_ORIGIN
        for o in origins:
            mo = {a.get("arm_id"): a.get("model_origin") for a in o["arms"]}
            if set(mo) != {"incumbent", "challenger"}:
                raise ArmsMismatch(f"case R: origin {o.get('origin')!r} arms {sorted(map(str, mo))}")
            if mo["challenger"] != o.get("origin") or mo["incumbent"] != prev:
                raise ArmsMismatch(f"case R: origin {o.get('origin')!r}: the incumbent voted with origin "
                                   f"{mo['incumbent']!r}'s model and the challenger with {mo['challenger']!r}'s; "
                                   f"lag 1 requires {prev!r} and {o.get('origin')!r} (owner q8)")
            seen.append([o.get("origin"), mo["incumbent"], mo["challenger"]])
            prev = o.get("origin")
    else:
        if eff not in (None, "off"):
            raise ArmsMismatch(f"case {decl['case']}: ARMS_RESULT retrain_arms effective {eff!r} (must be off)")
        for o in origins:
            for a in o["arms"]:
                if a.get("model_origin") is not None and a.get("model_origin") != o.get("origin"):
                    raise ArmsMismatch(f"case {decl['case']}: origin {o.get('origin')!r} arm "
                                       f"{a.get('arm_id')!r} voted with origin {a.get('model_origin')!r}'s model")
    return {"requested": "fresh_vs_stale" if decl["case"] == "R" else "off",
            "effective": eff or "off", "lag_origins": lag,
            "model_origins": seen or None}     # [s296a F3] [origin, incumbent's, challenger's] (case R)


def _retrain_tested(decl, origins, res=None) -> dict:
    """[s296a F1] Case R, after the wf child: the block lengths the try actually tested, from the
    origins validate_arms_result checked (b_i, b_next), must be the lengths the declaration
    recorded; the gate result (the pass record) names them with the cadence and tolerance.
    [s301a B1] The warm-up block the driver cut (ARMS_RESULT retrain_arms.warmup: start_index,
    end_index) must be the declared one (declaration retrain.warmup_block); the pass record names
    its length. A declaration or result without it refuses (ARMS_MISMATCH, never assumed).
    Case S: nothing."""
    if decl["case"] != "R":
        return {}
    tested = [int(o["b_next"]) - int(o["b_i"]) for o in origins]
    rd = decl.get("retrain") or {}
    if tested != rd.get("block_lengths_tested"):
        raise ArmsMismatch(f"case R: the wf cut blocks of {tested} draws, the declaration recorded "
                           f"{rd.get('block_lengths_tested')}")
    wd = rd.get("warmup_block")
    if not isinstance(wd, dict):
        raise ArmsMismatch("case R: the declaration records no warm-up block (a declaration from before s301a)")
    rt = res.get("retrain_arms") if isinstance(res, dict) else None
    wg = rt.get("warmup") if isinstance(rt, dict) else None
    if not isinstance(wg, dict) or not all(_is_int(wg.get(k)) for k in ("start_index", "end_index")):
        raise ArmsMismatch(f"case R: ARMS_RESULT retrain_arms names no warm-up block ({wg!r}); the first lag "
                           f"tested is unknown")
    got = [int(wg["start_index"]), int(wg["end_index"])]
    if got != [wd["start_index"], wd["end_index"]] or got[1] != int(origins[0]["b_i"]):
        raise ArmsMismatch(f"case R: the wf cut the warm-up block {got}, the declaration recorded "
                           f"[{wd['start_index']}, {wd['end_index']}) before the first origin {origins[0]['b_i']}")
    return {"cadence_draws": rd["cadence_draws"], "block_lengths_tested": tested,
            "warmup_block_length": got[1] - got[0],
            "tolerance_draws": rd["tolerance_draws"], "max_stray_draws": rd["max_stray_draws"]}


def planned_geometry(cfg, span, keys) -> dict:
    """[s99f] The origin cuts of the try, declared before it runs. Same rule as the wf driver's
    cut_blocks (scripts/diagnostics/e2e_walk_forward.py:191-206, frame :700-707) on the slice
    span with --block-cut date: B = --blocks, else round(span / --block-length); cut j at
    start + round(j * n / B), moved forward to the next date change. The wf result must report
    exactly these cuts (validate_arms_result). Refused before any line (nothing charged):
    no --blocks/--block-length in wf.base_args (the gate does not guess wf's default), an origin
    subset (--origins/--origin-stride: the origins must tile the span), and (attack L-5) a slice
    edge that is not a date change (a date would be split between training and grading)."""
    s0, s1 = int(span[0]), int(span[1])
    if s1 > len(keys):
        raise _refuse("GEOMETRY_REFUSED", f"span {span} runs past the dataset ({len(keys)} rows)")
    for edge in (s0, s1):
        if 0 < edge < len(keys) and keys[edge][0] == keys[edge - 1][0]:
            raise _refuse("GEOMETRY_REFUSED", f"slice edge {edge} splits the date {keys[edge][0]} "
                                              f"(attack s97x L-5: an edge must be a date change)")
    if _wf_arg(cfg, "--origins") not in (None, "all") or \
            _wf_arg(cfg, "--origin-stride") not in (None, "1"):
        raise _refuse("GEOMETRY_REFUSED", "wf.base_args select an origin subset (--origins / "
                                          "--origin-stride); a gate try's origins tile the span")
    n = s1 - s0
    nb, bl = _wf_arg(cfg, "--blocks"), _wf_arg(cfg, "--block-length")
    try:
        if nb not in (None, "0"):
            B = int(nb)
            how = f"--blocks {B}"
        elif bl is not None:
            B = max(1, round(n / int(bl)))
            how = f"--block-length {int(bl)}"
        else:
            raise _refuse("GEOMETRY_REFUSED", "wf.base_args name neither --blocks nor "
                                              "--block-length; the try's geometry is undeclared")
    except ValueError:
        raise _refuse("GEOMETRY_REFUSED", f"--blocks {nb!r} / --block-length {bl!r} not integers")
    if B < 1:
        raise _refuse("GEOMETRY_REFUSED", f"{how}: block count {B} < 1")
    cuts = [s0]
    if B > 1:
        if n < 2 * B:
            raise _refuse("GEOMETRY_REFUSED", f"{how}: {B} blocks on {n} rows")
        for j in range(1, B):
            c = s0 + round(j * n / B)
            while c < s1 and keys[c][0] == keys[c - 1][0]:
                c += 1
            if c <= cuts[-1] or c >= s1:
                raise _refuse("GEOMETRY_REFUSED", f"{how}: block cut {j} at {c} is empty")
            cuts.append(c)
    cuts.append(s1)
    return {"cuts": cuts, "block_lengths": [b - a for a, b in zip(cuts, cuts[1:])],
            "block_cut": "date", "rule": how, "pass_test": cfg["pass_test"],
            # [s99f4 X2-1] the settings the calibration geometry is built from, as declared
            "calibration_basis": {k: cfg[k] for k in gstats.CAL_BASIS_KEYS}}


def _refuse_impossible_pass(cfg, geometry):
    """[s99f] attack ST-2: a geometry where no outcome can PASS is refused before a try is
    charged: fewer draws than n_min, or block_signflip with 2^-B > node alpha."""
    bl = geometry["block_lengths"]
    if sum(bl) < cfg["n_min"]:
        raise _refuse("NO_POSSIBLE_PASS", f"{sum(bl)} draws < n_min {cfg['n_min']}: every "
                                          f"outcome is INSUFFICIENT")
    if cfg["pass_test"] == "block_signflip":
        if len(bl) > cfg["block_signflip_max_blocks"]:
            raise _refuse("NO_POSSIBLE_PASS", f"{len(bl)} blocks > block_signflip_max_blocks "
                                              f"{cfg['block_signflip_max_blocks']}")
        if gstats.signflip_reject_count(len(bl), cfg["node_alpha"]) == 0:
            raise _refuse("NO_POSSIBLE_PASS", f"block_signflip with {len(bl)} origins: the "
                                              f"smallest p 1/2^{len(bl)} > node alpha "
                                              f"{cfg['node_alpha']}")
    # [s99f4 X2-6] the chance leg's p is 1 when k covers the draw space; the supermartingale's
    # best case (every draw a challenger-only hit) must reach 1/node_alpha
    if cfg["primary_k"] >= cfg["draw_space"]:
        raise _refuse("NO_POSSIBLE_PASS", f"primary_k {cfg['primary_k']} >= draw_space "
                                          f"{cfg['draw_space']}: the chance leg p is 1")
    if cfg["pass_test"] == "test_supermartingale" and not gstats.supermartingale_paired(
            [1] * sum(bl), [0] * sum(bl), cfg["supermartingale_lambda"], cfg["node_alpha"])["reject"]:
        raise _refuse("NO_POSSIBLE_PASS", f"test_supermartingale lambda "
                                          f"{cfg['supermartingale_lambda']}: even the best case "
                                          f"on {sum(bl)} draws stays below 1/node alpha")


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO / p


def _sha_or_none(p):
    p = _abs(p)
    return sha256_file(p) if p.is_file() else None


# [s296a F2] flags the gate itself reads from or sets in the wf argv; always treated as options
# of the driver, even when the configured driver's source cannot be read
WF_FLAGS_GATE_READS = ("--blocks", "--block-length", "--origins", "--origin-stride", "--dataset",
                       "--dataset-sha256", "--retrain-arms", "--out-dir")
_DRIVER_OPTS_CACHE = {}


def _driver_options(cfg):
    """[s296a F2] (options, append_options) declared with add_argument(...) in the configured wf
    driver, read as source (ast; the e2e_pipeline_caps.parser_options rule), plus the gate's own
    flags. Cached by the driver's sha256."""
    import ast
    drv = _abs(cfg["wf"].get("driver") or "/nonexistent/wf_driver.py")
    key = (str(drv), _sha_or_none(drv))
    hit = _DRIVER_OPTS_CACHE.get(key)
    if hit is not None:
        return hit
    opts, app = set(WF_FLAGS_GATE_READS) | set(WF_PINNED_BY_GATE), set()
    for f in (cfg["wf"].get("arms_file_flag"), cfg["wf"].get("declaration_flag")):
        if isinstance(f, str) and f.startswith("--"):
            opts.add(f)
    try:
        tree = ast.parse(drv.read_text(), filename=str(drv))
    except (OSError, SyntaxError, ValueError):
        tree = None
    for n in (ast.walk(tree) if tree is not None else ()):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument":
            names = {a.value for a in n.args if isinstance(a, ast.Constant) and isinstance(a.value, str)
                     and a.value.startswith("-")}
            opts |= names
            if any(k.arg == "action" and isinstance(k.value, ast.Constant) and k.value.value in ("append", "count")
                   for k in n.keywords):
                app |= names
    _DRIVER_OPTS_CACHE[key] = (frozenset(opts), frozenset(app))
    return _DRIVER_OPTS_CACHE[key]


def _opt_name(x):
    return x.split("=", 1)[0] if isinstance(x, str) and x.startswith("--") else None


def _wf_arg_problem(cfg, flag):
    """[s296a F2] Why reading `flag` from wf.base_args by text would not match the driver's argparse
    (which takes abbreviations and keeps the LAST of a doubled flag): `flag` named twice, or a
    token that is not a driver option but a prefix of `flag` (an abbreviation of it). None if fine."""
    opts, app = _driver_options(cfg)
    names = [_opt_name(x) for x in cfg["wf"]["base_args"]]
    if flag not in app and names.count(flag) > 1:
        return f"wf.base_args name {flag} {names.count(flag)} times (the driver would keep the last)"
    ab = sorted({n for n in names if n and n != flag and n not in opts and flag.startswith(n)})
    if ab:
        return f"wf.base_args name {ab[0]}, an abbreviation of {flag} (the driver refuses abbreviations)"
    return None


def _wf_arg(cfg, flag, code="WF_ARG_AMBIGUOUS"):
    """The value wf.base_args give `flag`. [s296a F2] Refused (`code`, before any journal line when
    read by declare_try) when the flag is named twice or abbreviated: a text read would see one
    value and the driver another."""
    why = _wf_arg_problem(cfg, flag)
    if why:
        raise _refuse(code, f"{why}. What to do next: name {flag} once, in full, in wf.base_args")
    a = cfg["wf"]["base_args"]
    for i, x in enumerate(a):
        if x == flag and i + 1 < len(a):
            return a[i + 1]
        if isinstance(x, str) and x.startswith(flag + "="):
            return x.split("=", 1)[1]
    return None


def _check_wf_base_args(cfg):
    """[s296a F2] Every option in wf.base_args is named once (append options excepted) and in full:
    no token that is not a driver option but a prefix of one. Run first in declare_try, so a
    doubled or abbreviated setting declares nothing and spends no slice try. Unknown options
    are left to the driver (it refuses them)."""
    opts, app = _driver_options(cfg)
    # [s301a B2] argparse adds -h/--help itself (no add_argument names them): --help, -h, a short
    # cluster starting -h, or any prefix of --help that is not a driver option prints help and
    # exits 0 with no result (or the driver refuses the abbreviation), after TRY_DECLARED
    for x in cfg["wf"]["base_args"]:
        t = x.split("=", 1)[0] if isinstance(x, str) else None
        if t is None or t in opts:
            continue
        if (t.startswith("-h") or (t.startswith("--") and len(t) > 2 and "--help".startswith(t))):
            raise _refuse("WF_ARG_HELP", f"wf.base_args name {t!r}, which the driver reads as --help (help is "
                                         f"printed and no result written; the slice try would be spent). What "
                                         f"to do next: remove it from configs/walk_forward_gate.json wf.base_args")
    names = [n for n in (_opt_name(x) for x in cfg["wf"]["base_args"]) if n]
    for n in names:
        if n not in app and names.count(n) > 1:
            raise _refuse("WF_ARG_DOUBLED", f"wf.base_args name {n} {names.count(n)} times (the driver keeps "
                                            f"the last; the gate would read the first). What to do next: "
                                            f"name it once in configs/walk_forward_gate.json wf.base_args")
        if n not in opts and any(o.startswith(n) for o in opts):
            full = sorted(o for o in opts if o.startswith(n))
            raise _refuse("WF_ARG_ABBREVIATED", f"wf.base_args name {n}, an abbreviation of {full}. What to do "
                                                f"next: write the option in full in wf.base_args")


# ---------------------------------------------------------------- wf gate hooks (U1) ----
def _hook_context():
    """The gate's context for its own wf child (HOOK_CONTEXT_ENV, set by run_try): the config
    path and the try. Outside a gate try: {} (default config, no gate try; the active slice is
    then refused by the reservation)."""
    raw = os.environ.get(HOOK_CONTEXT_ENV)
    if not raw:
        return {}
    try:
        ctx = json.loads(raw)
    except ValueError:
        raise _refuse("HOOK_CONTEXT_BAD", f"{HOOK_CONTEXT_ENV} is not JSON")
    if not isinstance(ctx, dict) or set(ctx) - {"config_path", "gate_try"}:
        raise _refuse("HOOK_CONTEXT_BAD", f"{HOOK_CONTEXT_ENV} keys {sorted(ctx)}")
    return ctx


def check_reservation(dataset_path, dataset_sha256, ranges, purpose):
    """[s99f D-ALIAS, attack R-6] U1's hook (READY_ITEM7_U1_DRIVER §C; called once from
    e2e_walk_forward.py load_arms). A thin alias over utils.gate_reservation.check_range: every
    non-empty train, labels and grade range of every origin is checked, half-open, under the
    reservation of the config the gate ran with and the gate try it declared (the gate's wf
    child gets both in HOOK_CONTEXT_ENV; D-GATETRY verifies the try against the journal).
    Any refusal raises (the driver exits 2)."""
    ctx = _hook_context()
    res = _unit("utils.gate_reservation", "U4")
    cp = ctx.get("config_path")
    if cp:
        res.require_committed_reservation(Path(cp))          # [s101x X1-3]
    gt = ctx.get("gate_try")
    if gt is not None and not (isinstance(gt, dict) and gt.get("child_token")):
        # [s101x X1-2] a gate try reaches the hook only with the gate's per-try child token
        raise _refuse("GATE_TRY_UNVERIFIED", f"{HOOK_CONTEXT_ENV} names a gate try with no per-try "
                                             f"child token; only the gate's own wf child carries one")
    checked = []
    for r in ranges:
        for part in ("train", "labels", "grade"):
            a, b = (int(x) for x in r[part])
            if b > a:
                res.check_range(a, b, purpose=purpose, dataset_path=Path(dataset_path),
                                dataset_sha256=dataset_sha256, gate_try=gt,
                                config_path=Path(cp) if cp else None)
                checked.append({"origin": r.get("origin"), "part": part, "range": [a, b]})
    # the record names the try, never its token (the driver writes this record to its outputs)
    return {"checked": checked, "purpose": purpose,
            "gate_try": None if gt is None else {k: v for k, v in gt.items() if k != "child_token"},
            "config_path": cp}


def _require_generation_is_survivor_npz(cfg, digest=None):
    """[s104a owner F5] The horizon is read from consumer.survivor_generation_dir; that generation
    must be the survivor file's own: its provenance.json artifact_sha256 equals the sha256 of
    consumer.survivor_npz (and of `digest`, the NPZ the caller names, when given). Otherwise
    HORIZON_UNKNOWN: a generation dir not tied to the survivors gives another file's horizon
    (the gate-side cousin of s101x X1-7, selfplay_orchestrator.py)."""
    con = cfg["consumer"]
    gdir, npz = con.get("survivor_generation_dir"), con.get("survivor_npz")
    if not gdir or not npz:
        raise _refuse("HORIZON_UNKNOWN", "consumer.survivor_generation_dir / survivor_npz unset")
    try:
        art = json.loads((_abs(gdir) / "provenance.json").read_bytes()).get("artifact_sha256")
    except (OSError, ValueError, AttributeError):
        art = None
    have = sha256_file(_abs(npz)) if _abs(npz).is_file() else None
    if not isinstance(art, str) or have != art or (digest is not None and digest != art):
        raise _refuse("HORIZON_UNKNOWN", f"generation {gdir}: artifact_sha256 "
                                         f"{str(art)[:12]} is not the survivor file's sha256 "
                                         f"{str(have)[:12]}"
                                         + ("" if digest is None else f" / the named NPZ's "
                                            f"{str(digest)[:12]}"))
    return art


def search_input_horizon(npz_path, generation_digest, dataset_sha256):
    """[s99f D-ALIAS, attack R-6] U1's hook: horizon_exclusive (int) of the survivors wf uses, a
    thin alias over utils.search_horizon on the config's consumer.survivor_generation_dir. The
    NPZ must be that generation's (sha256 = consumer.survivor_npz's) and the dataset the gate's
    (--dataset in wf.base_args, sha256 checked); otherwise HORIZON_UNKNOWN (refuse).
    [s104a owner F5] A config named by the hook context must carry the committed reservation
    (its horizon_source included), and the generation dir must be the NPZ's own (its
    provenance artifact_sha256 = the NPZ's sha256)."""
    ctx = _hook_context()
    cp = ctx.get("config_path")
    if cp:                                  # the same rule as check_reservation (s101x X1-3)
        _unit("utils.gate_reservation", "U4").require_committed_reservation(Path(cp))
    cp = cp or (REPO / "configs" / "walk_forward_gate.json")
    cfg = load_gate_config(cp)
    con = cfg["consumer"]
    if not con.get("survivor_generation_dir") or not con.get("survivor_npz"):
        raise _refuse("HORIZON_UNKNOWN", "consumer.survivor_generation_dir / survivor_npz unset")
    if sha256_file(npz_path) != generation_digest or \
            sha256_file(_abs(con["survivor_npz"])) != generation_digest:
        raise _refuse("HORIZON_UNKNOWN", f"NPZ {npz_path} is not consumer.survivor_npz "
                                         f"(sha256 {str(generation_digest)[:12]})")
    _require_generation_is_survivor_npz(cfg, generation_digest)     # [s104a owner F5]
    ds = _wf_arg(cfg, "--dataset")
    if not ds or sha256_file(_abs(ds)) != dataset_sha256:
        raise _refuse("HORIZON_UNKNOWN", f"dataset sha256 {str(dataset_sha256)[:12]} is not the "
                                         f"gate's --dataset {ds}")
    hz = _unit("utils.search_horizon", "U4")
    h = hz.horizon_exclusive(Path(con["survivor_generation_dir"]), source=cfg["horizon_source"],
                             dataset_path=_abs(ds))
    hz.require_agreement(h)             # [s99f3 R-9/F-3] a trial-table disagreement refuses here too
    return int(h["horizon_exclusive"])


# ------------------------------------------------------------------------- children ------
def _python(cfg):
    return cfg["wf"]["python"] or sys.executable


# [s99f DRIVER-2] wf options the gate itself sets from the declaration (pinned after base_args;
# argparse keeps the last value). base_args may repeat one only with the same value.
WF_PINNED_BY_GATE = ("--range-start", "--range-end", "--gate-primary-k", "--arms-distinct-k-rule",
                     "--block-cut")


def _wf_argv(cfg, arms_file, out_dir, decl_path, *, span, case="S"):
    """The wf child's argv: wf.base_args, then what the gate pins from the declaration: the frame
    is the try's span (--range-start/--range-end = span, so the origins tile it; brief §2.2),
    the primary k is the gate's (--gate-primary-k = primary_k, the k its arms file declares), the
    driver's distinct-k rule is `exact` (plan v3 §B.7 step 5, PLAN_ITEM7_v3 :275 "same distinct
    k = 100 on every pair"; aggregate() refuses a row whose distinct k != primary_k, so a
    raw_pool_size run could only end ERROR; U1 READY U1-3 leaves the rule to the gate), and
    --block-cut date (attack L-5). A base_args value for one of these that differs refuses
    GEOMETRY_REFUSED (called at declaration, before any journal line)."""
    wf = cfg["wf"]
    pinned = {"--range-start": str(int(span[0])), "--range-end": str(int(span[1])),
              "--gate-primary-k": str(cfg["primary_k"]), "--arms-distinct-k-rule": "exact",
              "--block-cut": "date"}
    for flag, want in pinned.items():
        got = _wf_arg(cfg, flag)
        if got is not None and str(got) != want:
            raise _refuse("GEOMETRY_REFUSED", f"wf.base_args {flag} {got!r} differs from the value the "
                                              f"gate sets for this try ({want})")
    tail = [x for f in WF_PINNED_BY_GATE for x in (f, pinned[f])]
    # [s284a U1b] the older-model arm: on for case R only (the driver's default is off). base_args
    # may not name it; a case S argv stays exactly as before
    if _wf_arg(cfg, RETRAIN_ARMS_FLAG, code="RETRAIN_ARMS_REFUSED") is not None:   # [s296a F2] abbrev too
        raise _refuse("RETRAIN_ARMS_REFUSED", f"wf.base_args names {RETRAIN_ARMS_FLAG}; the gate sets it from "
                                              f"the case (R: fresh_vs_stale, S: off)")
    if case == "R":
        tail += [RETRAIN_ARMS_FLAG, "fresh_vs_stale"]
    # [s296a F2] the driver refuses a setting named twice: a base_args flag the gate pins (checked
    # equal above) is given once, in the gate's tail; one the gate sets itself refuses
    for flag in (wf["arms_file_flag"], "--out-dir", wf["declaration_flag"]):
        if _wf_arg(cfg, flag, code="WF_ARG_DOUBLED") is not None:
            raise _refuse("WF_ARG_DOUBLED", f"wf.base_args name {flag}; the gate sets it for each try. What "
                                            f"to do next: remove it from wf.base_args")
    base, i, ba = [], 0, [str(x) for x in wf["base_args"]]
    while i < len(ba):
        if ba[i] in pinned and i + 1 < len(ba):
            i += 2
            continue
        if _opt_name(ba[i]) in pinned:
            i += 1
            continue
        base.append(ba[i])
        i += 1
    return ([_python(cfg), str(_abs(wf["driver"]))] + base +
            [wf["arms_file_flag"], str(arms_file), "--out-dir", str(out_dir),
             wf["declaration_flag"], str(decl_path)] + tail)


# [s99f4 X2-4] G31's own list (PLAN_ITEM7_v2_20261201.md :440; CLAUDE.md hard rule 3): always
# forbidden; config `forbidden_child_tokens` may only add to it.
FORBIDDEN_CHILD_FLOOR = ("--run-pipeline", "watcher_agent.py", "ssh", "scp", "launch_fleet_manual.sh")


def _audit_argv(cfg, argv):
    """G31: with fleet_route off, no child is watcher_agent --run-pipeline, ssh, scp or the
    fleet launcher. Checked on every token and on basenames."""
    toks = [str(t) for t in argv]
    bad = []
    for t in toks:
        base = os.path.basename(t)
        for f in FORBIDDEN_CHILD_FLOOR + tuple(cfg.get("forbidden_child_tokens") or ()):
            if t == f or base == f or (f.startswith("--") and t.startswith(f + "=")):
                bad.append(t)
    if bad:
        raise ChildRefused(f"child argv contains forbidden token(s) {bad} (fleet_route off, G31)")
    return sha256_bytes(canon(toks))


def _run_child(paths, cfg, argv, log_path, children, hook_context=None):
    """One child, stdout+stderr to a log inside the sealed try folder (Q1 text rule).
    STOP is checked before the child; the journal lock is never held here (Q6). The child gets
    a scrubbed environment (child_env); `hook_context` (wf only) is passed to the gate hooks
    the driver loads from this module (check_reservation, search_input_horizon)."""
    if _io().stop_present(paths):
        raise _stop_error("STOP set between children")
    asha = _audit_argv(cfg, argv)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env, stripped = child_env(cfg)
    if hook_context is not None:
        env[HOOK_CONTEXT_ENV] = json.dumps(hook_context, sort_keys=True)
    t0 = utc_now()
    with open(log_path, "wb") as log:
        # [s99f] attack L-7: everything a counted child writes (wf out-dir, grader output) is
        # owner-only (umask 077), like tries/<s>/<i> (0700).
        p = subprocess.run([str(x) for x in argv], stdout=log, stderr=subprocess.STDOUT,
                           cwd=str(REPO), timeout=cfg["wf"]["child_timeout_s"], env=env,
                           preexec_fn=lambda: os.umask(0o077))
    children.append({"argv": [str(x) for x in argv], "argv_sha256": asha, "rc": p.returncode,
                     "log": str(log_path), "started_utc": t0, "ended_utc": utc_now(),
                     "env_stripped": stripped})
    return p.returncode


def child_env(cfg):
    """[s99f] attack R-7/F-6: a counted child never inherits a self-test switch. Every variable
    whose name starts with a prefix in `child_env_strip_prefixes` (default ["E2E_"]) is removed.
    Returns (env, sorted names removed)."""
    # [s99f4 X2-4] the code defaults always apply; the config may only add prefixes
    pre = tuple(OPTIONAL_DEFAULTS["child_env_strip_prefixes"]) + \
        tuple(cfg.get("child_env_strip_prefixes") or ()) + (HOOK_CONTEXT_ENV,)
    env = {k: v for k, v in os.environ.items() if not k.startswith(pre)}
    return env, sorted(k for k in os.environ if k.startswith(pre))


# ---------------------------------------------------------------------- wf result --------
ARM_FIELDS = ("arm_id", "role", "config_id", "pool_size", "pools_path", "pools_sha256", "step2",
              "device_readback", "history_sha256")


def _selftest_markers(res):
    """[s99f] attack R-7/F-6: wf records a self-test mutant (`mutant`) and stub gate hooks
    (`producer.gate_hooks.test_stub`, `gate_hooks_test_stub`) in its outputs."""
    found = []
    prod = res.get("producer") if isinstance(res.get("producer"), dict) else {}
    for where, obj in (("", res), ("producer.", prod)):
        if obj.get("mutant"):
            found.append(f"{where}mutant={obj.get('mutant')!r}")
        gh = obj.get("gate_hooks")
        if isinstance(gh, dict) and gh.get("test_stub"):
            found.append(f"{where}gate_hooks.test_stub")
        if obj.get("gate_hooks_test_stub"):
            found.append(f"{where}gate_hooks_test_stub")
    return found


def expected_arm(decl, arm_id):
    """[s99f] attack B-1b: the role and settings of an arm come from the gate's own arms file
    (`_arms_file`), by arm_id; the label the driver reports is checked against it."""
    if arm_id == "incumbent":
        return "incumbent", dict(decl["incumbent"]["settings"])
    if arm_id == "challenger":
        return "challenger", dict(decl["challenger_settings"])
    return None, None


def _check_arm_step2(decl, a, origin):
    """[s99f] attack B-1a: the arm's reported Step 2 is what the declaration says for that arm."""
    role, settings = expected_arm(decl, a.get("arm_id"))
    if role is None:
        raise ArmsMismatch(f"origin {origin}: arm_id {a.get('arm_id')!r} is not in the gate's "
                           f"arms file")
    if a.get("role") != role:
        raise ArmsMismatch(f"origin {origin}: arm_id {a.get('arm_id')!r} reported as role "
                           f"{a.get('role')!r}; the gate's arms file names it {role!r}")
    s2 = a.get("step2")
    if not isinstance(s2, dict):
        raise WfResultIncomplete(f"origin {origin} arm {a.get('arm_id')}: step2 is not an object")
    # [s99f4 X2-7; s104a owner F2] the driver's own G07 verdict: refused unless it is present
    # and True (the real driver always writes it, e2e_walk_forward.py write_gate_result)
    if s2.get("ok") is not True:
        raise ArmsMismatch(f"origin {origin} arm {a.get('arm_id')}: step2.ok "
                           f"{s2['ok'] if 'ok' in s2 else 'absent'!r}")
    dr = a.get("device_readback")                     # G29, the same rule (owner F2)
    if not isinstance(dr, dict) or dr.get("ok") is not True:
        raise ArmsMismatch(f"origin {origin} arm {a.get('arm_id')}: device_readback.ok "
                           f"{dr.get('ok', 'absent') if isinstance(dr, dict) else 'absent'!r}")
    want_apply = settings.get("step2_apply", "off")
    if s2.get("apply") != want_apply:
        raise ArmsMismatch(f"origin {origin} arm {a.get('arm_id')}: step2.apply "
                           f"{s2.get('apply')!r} but the declaration's {role} is {want_apply!r}")
    want_cfg = step2_config_sha(settings.get("step2_config"))
    if s2.get("config_blob_sha256") != want_cfg:
        raise ArmsMismatch(f"origin {origin} arm {a.get('arm_id')}: step2.config_blob_sha256 "
                           f"{s2.get('config_blob_sha256')!r} != declared {want_cfg!r}")


def pools_arm_id(a):
    """[s99f DRIVER-2] The arm id every line of the arm's pools_path carries, which the grader's
    arms list must declare and its per_draw rows then carry. The real driver reports it as
    `pools_arm_id` (its vote's per-partition id, e2e_walk_forward.py write_gate_result); a result
    without the field means the pool lines carry `arm_id` itself. Either way the grader refuses a
    pool line of another arm id (rc 2 -> AGGREGATE_REFUSED), so a wrong value fails closed."""
    return a.get("pools_arm_id") or a["arm_id"]


def step2_config_sha(c):
    """The Step 2 config blob sha of a settings value: null, a sha, or {config_sha256, pin_sha256}."""
    return c.get("config_sha256") if isinstance(c, dict) else c


def validate_arms_result(res, decl, dsha) -> list:
    """§2.2: every required field present, else WF_RESULT_INCOMPLETE; bindings checked; each
    arm's role and Step 2 match the gate's own arms file (ARMS_MISMATCH); a result made under a
    wf self-test switch is refused (ARMS_MISMATCH)."""
    if not isinstance(res, dict):
        raise WfResultIncomplete("ARMS_RESULT is not an object")
    marks = _selftest_markers(res)
    if marks:
        raise ArmsMismatch(f"ARMS_RESULT was made under a wf self-test switch: {marks}")
    for f in ("run_record_sha256", "dataset_sha256", "gate_declaration_sha256",
              "device_declared", "origins"):
        if f not in res:
            raise WfResultIncomplete(f"ARMS_RESULT lacks {f}")
    if res["gate_declaration_sha256"] != dsha:
        raise WfResultIncomplete("ARMS_RESULT gate_declaration_sha256 differs from the declaration")
    if res["dataset_sha256"] != decl["dataset"]["sha256"]:
        raise WfResultIncomplete("ARMS_RESULT dataset_sha256 differs from the declaration")
    if res["device_declared"] != decl["device"]:
        raise WfResultIncomplete("ARMS_RESULT device differs from the declaration")
    origins = res["origins"]
    if not isinstance(origins, list) or not origins:
        raise WfResultIncomplete("ARMS_RESULT origins empty")
    span = decl["span"]
    prev = None
    for o in origins:
        for f in ("origin", "b_i", "b_next", "arms"):
            if f not in o:
                raise WfResultIncomplete(f"origin lacks {f}")
        if prev is not None and o["b_i"] != prev:
            raise WfResultIncomplete(f"origin {o['origin']} starts at {o['b_i']}, previous ended "
                                     f"at {prev} (an origin dropped?)")
        prev = o["b_next"]
        roles = sorted(a.get("role") for a in o["arms"])
        if roles != ["challenger", "incumbent"]:
            raise WfResultIncomplete(f"origin {o['origin']}: arms {roles} != challenger+incumbent")
        for a in o["arms"]:
            miss = [f for f in ARM_FIELDS if f not in a]
            if miss:
                raise WfResultIncomplete(f"origin {o['origin']} arm {a.get('arm_id')}: lacks {miss}")
            if "pools_arm_id" in a and (not isinstance(a["pools_arm_id"], str) or not a["pools_arm_id"]):
                raise WfResultIncomplete(f"origin {o['origin']} arm {a.get('arm_id')}: pools_arm_id "
                                         f"{a['pools_arm_id']!r} is not a non-empty string")
            if "incumbent" in decl and "challenger_settings" in decl:
                _check_arm_step2(decl, a, o["origin"])
    if origins[0]["b_i"] != span[0] or origins[-1]["b_next"] != span[1]:
        raise WfResultIncomplete(f"origins cover [{origins[0]['b_i']},{origins[-1]['b_next']}) "
                                 f"!= declared span {span}")
    geo = decl.get("geometry")
    if isinstance(geo, dict):
        # [s99f] the origin cuts are the declared ones (the calibration geometry is declared)
        got = [o["b_i"] for o in origins] + [origins[-1]["b_next"]]
        if got != geo.get("cuts"):
            raise WfResultIncomplete(f"origin cuts {got} != declared geometry {geo.get('cuts')}")
    return origins


# ------------------------------------------------------------------------ grading --------
def _inspected_blocks(paths):
    p = Path(paths.inspected)
    out = []
    if p.is_file():
        for line in p.read_bytes().splitlines():
            if line.strip():
                out.append([int(x) for x in json.loads(line)["span"]])
    return out


def seed_inspected(paths, cfg):
    """R13 outside ledger, seeded once from AUD1 (config `inspected_seed`).
    [s109p root fix] the spans are the committed file's as loaded (governed_config)."""
    cfg = governed_config(cfg, where="seed_inspected")
    io = _io()
    p = Path(paths.inspected)
    if p.is_file():
        return False
    spans = cfg["inspected_seed"]["spans"]
    ssha = sha256_bytes(canon(spans))
    for s in spans:
        io.append_jsonl_fsync(p, {"schema": INSPECTED_SCHEMA, "span": s,
                                  "source": cfg["inspected_seed"]["source"],
                                  "sha256_of_seed_list": ssha})
    return True


def grade_origin(paths, cfg, decl, td, arm, origin, children) -> dict:
    """One counted grader call per (arm, origin) (§B.7 step 4). Output under
    tries/<slice>/<i>/grade/<arm>/origin_<j>/out/ (the grader needs a new out-dir), log beside it."""
    io = _io()
    gdir = td / "grade" / arm["role"] / f"origin_{origin['origin']}"
    gdir.mkdir(parents=True, exist_ok=True)
    gb = {"schema": "tfm.e2e.grade_block.v1",
          "name": f"gate {decl['slice']} try {decl['try_index']} origin {origin['origin']}",
          "start_index": origin["b_i"], "end_index": origin["b_next"],
          "sessions": _grade_sessions(decl),
          "frequency_control_block": {"start_index": 0, "end_index": origin["b_i"]}}
    io.atomic_write_json(gdir / "grade_block.json", gb)
    arms = {"schema": "tfm.e2e.arms.v1", "arms": [{
        "arm_id": pools_arm_id(arm), "config_id": arm["config_id"],
        "upstream_unseen_from_index": decl["graded_from_index"],
        "min_k": 1, "max_k": max(decl["primary_k"], int(arm["pool_size"])),
        "previously_inspected_blocks": _inspected_blocks(paths),
        "description": f"gate {arm['role']} origin {origin['origin']}"}],
        "family_alpha": cfg["alpha"], "correction": "bonferroni"}
    io.atomic_write_json(gdir / "arms.json", arms)
    io.atomic_write_json(gdir / "abstention.json",
                         dict({"schema": "tfm.e2e.abstention.v1"}, **decl["abstention"]))
    out = gdir / "out"
    pools = Path(arm["pools_path"])
    if not pools.is_file() or sha256_file(pools) != arm["pools_sha256"]:
        raise WfResultIncomplete(f"pools {pools} missing or sha256 differs from ARMS_RESULT")
    argv = [_python(cfg), str(_abs(cfg["grader"]["path"])), "--pools", str(pools),
            "--pools-sha256", arm["pools_sha256"], "--dataset", decl["dataset"]["path"],
            "--dataset-sha256", decl["dataset"]["sha256"], "--grade-block",
            str(gdir / "grade_block.json"), "--arms", str(gdir / "arms.json"),
            "--abstention", str(gdir / "abstention.json"), "--out-dir", str(out),
            "--run-label", f"gate {decl['slice']} try {decl['try_index']}",
            "--control-reps", str(cfg["grader"]["control_reps"]),
            "--workers", str(cfg["grader"]["workers"]), "--no-provenance",
            "--mode", "counted", "--per-draw-detail", "off"]
    rc = _run_child(paths, cfg, argv, gdir / "grader.log", children)
    if rc != 0:
        raise AggregateRefused(f"grader rc {rc} for {arm['role']} origin {origin['origin']} "
                               f"(2 = input error, 3 = control failed)")
    sm = out / "summary.json"
    pd = out / "per_draw.jsonl"
    idx = {"schema": GRADE_INDEX_SCHEMA, "role": arm["role"], "arm_id": arm["arm_id"],
           "config_id": arm["config_id"], "origin": origin["origin"],
           "block": [origin["b_i"], origin["b_next"]], "pools_sha256": arm["pools_sha256"],
           "summary_sha256": sha256_file(sm), "per_draw_sha256": sha256_file(pd),
           "grade_block_sha256": sha256_file(gdir / "grade_block.json"),
           "arms_sha256": sha256_file(gdir / "arms.json"), "out_dir": str(out),
           "argv_sha256": children[-1]["argv_sha256"]}
    io.atomic_write_json(gdir / "grade_index.json", idx)
    return idx


def _grade_sessions(decl):
    return decl["dataset"]["sessions"]                       # pooled: every session present


def dataset_sessions(ds_path):
    """Distinct session names of the dataset (keys only; no draw value is used)."""
    rows = json.loads(Path(ds_path).read_bytes())
    return sorted({str(r["session"]) for r in rows})


# --------------------------------------------------------------------- aggregation -------
def aggregate(cfg, decl, origins, grade_index) -> dict:
    """§B.7 step 5. Reads the grader's per-draw rows ONLY (never above_chance or a headline),
    re-checks every binding, pairs the arms per declared target and computes both legs itself
    (G08 e, G10, G19). `grade_index`: {(role, origin): index dict}."""
    k_primary = decl["primary_k"]
    h_c, h_i, bid, pairs = [], [], [], []
    for o in origins:
        rows = {}
        for a in o["arms"]:
            key = (a["role"], o["origin"])
            if key not in grade_index:
                raise AggregateRefused(f"no grade for {key} (origin dropped)")
            gi = grade_index[key]
            out = Path(gi["out_dir"])
            sm_p, pd_p = out / "summary.json", out / "per_draw.jsonl"
            if sha256_file(sm_p) != gi["summary_sha256"] or sha256_file(pd_p) != gi["per_draw_sha256"]:
                raise AggregateRefused(f"{key}: grader output changed after grading (binding)")
            sm = json.loads(sm_p.read_bytes())
            if sm.get("mode") != "COUNTED" or (out / "DEVELOPMENT").exists():
                raise AggregateRefused(f"{key}: grader output is not counted (R22)")
            if sm.get("controls_ok") is not True:
                raise AggregateRefused(f"{key}: grader controls not OK")
            if ((sm.get("outputs") or {}).get("per_draw.jsonl") or {}).get("sha256") != gi["per_draw_sha256"]:
                raise AggregateRefused(f"{key}: per_draw.jsonl differs from the summary's binding")
            if gi["config_id"] != a["config_id"] or gi["pools_sha256"] != a["pools_sha256"]:
                raise AggregateRefused(f"{key}: binding forged (config_id or pools sha)")
            got = {}
            for line in pd_p.read_bytes().splitlines():
                r = json.loads(line)
                if r.get("arm_id") != pools_arm_id(a) or r.get("config_id") != a["config_id"]:
                    raise AggregateRefused(f"{key}: row of another arm/config")
                t = r.get("combined_index")
                if not (o["b_i"] <= t < o["b_next"]):
                    raise AggregateRefused(f"{key}: row {t} outside origin block")
                if t in got:
                    raise AggregateRefused(f"{key}: two rows for target {t}")
                got[t] = r
            rows[a["role"]] = got
        c, inc = rows["challenger"], rows["incumbent"]
        # [s99f] attack F-4: the declared targets are every draw of the origin block; each must
        # have a row in both arms (a target missing from both arms is no longer unnoticed)
        targets = list(range(o["b_i"], o["b_next"]))
        extra = sorted((set(c) | set(inc)) - set(targets))
        if extra:
            raise AggregateRefused(f"rows for targets {extra[:5]} outside origin {o['origin']}")
        for t in targets:
            if t not in c or t not in inc:
                raise AggregateRefused(f"target {t}: a declared target is missing from "
                                       f"{'both arms' if t not in c and t not in inc else 'one arm'}")
            rc, ri = c[t], inc[t]
            if rc.get("status") != "graded" or ri.get("status") != "graded":
                if (rc.get("status") == "abstained" or ri.get("status") == "abstained") and \
                        decl["abstention"].get("allow_abstention"):
                    continue
                # [s99f] F-4: `pending` in both arms is no longer skipped silently
                raise AggregateRefused(f"target {t}: status {rc.get('status')}/{ri.get('status')} "
                                       f"(undeclared abstention or missing grade)")
            if rc.get("k") != ri.get("k"):
                raise AggregateRefused(f"target {t}: unequal distinct k {rc.get('k')} vs {ri.get('k')}")
            if rc.get("k") != k_primary:
                raise AggregateRefused(f"target {t}: distinct k {rc.get('k')} != primary_k {k_primary}")
            if rc.get("hit") not in (0, 1) or ri.get("hit") not in (0, 1):
                raise AggregateRefused(f"target {t}: hit not 0/1")
            h_c.append(rc["hit"])
            h_i.append(ri["hit"])
            bid.append(o["origin"])
            pairs.append(t)
    v = gstats.decide(h_c, h_i, bid, k=k_primary, pass_test=decl["pass_test"],
                      node_alpha=decl["node_alpha"], n_min=decl["n_min"],
                      draw_space=decl["draw_space"], lam_rule=decl["supermartingale_lambda"],
                      max_blocks=cfg["block_signflip_max_blocks"])
    rec = gstats.recompute_exact(v["hits_challenger"], v["n_common"], k_primary,
                                 v["discordant_challenger_only"], v["discordant_incumbent_only"],
                                 decl["draw_space"])
    v["recompute"] = rec
    if abs(rec["p_chance"] - _p_chance_exact_leg(v, decl)) > 1e-12 or \
            (decl["pass_test"] == "per_draw_exact" and abs(rec["p_paired"] - v["p_paired"]) > 1e-12):
        raise AggregateRefused(f"independent recompute disagrees: {rec} vs {v['p_chance']}, {v['p_paired']}")
    v["signflip_crosscheck"] = _signflip_crosscheck(cfg, decl, v, h_c, h_i, bid, k_primary)
    v["pairs_sha256"] = sha256_bytes(canon(pairs))
    v["block_lengths"] = [sum(1 for b in bid if b == o["origin"]) for o in origins]
    return v


def skipped_draws(origins, grade_index):
    """[s104a owner R8] The skipped-draw counter a try's TRY_ENDED line carries: per declared
    origin block, the targets that are not `graded` in BOTH arms (abstained, pending, missing a
    row, or an unreadable row). A record, never a decision: one skipped draw still ends the try
    INSUFFICIENT or ERROR exactly as before (owner R8 "keep"). Read from the grader's per-draw
    rows only (combined_index and status; no draw value). A block whose grade was never produced
    (the try stopped before grading it) has count null; the total is then null too.
    Returns {"count": int|None, "blocks": [{"origin", "block": [b_i, b_next], "count"}] for every
    block with a count != 0}."""
    total, blocks = 0, []
    for o in origins or []:
        targets = range(int(o["b_i"]), int(o["b_next"]))
        graded = []
        for a in o.get("arms", []):
            gi = (grade_index or {}).get((a.get("role"), o.get("origin")))
            pd_p = Path(gi["out_dir"]) / "per_draw.jsonl" if isinstance(gi, dict) and \
                gi.get("out_dir") else None
            if pd_p is None or not pd_p.is_file():
                graded = None
                break
            ok = set()
            for line in pd_p.read_bytes().splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict) and r.get("status") == "graded" and \
                        r.get("arm_id") == pools_arm_id(a):
                    ok.add(r.get("combined_index"))
            graded.append(ok)
        if graded is None or not graded:
            n = None
        else:
            both = set.intersection(*graded)
            n = sum(1 for t in targets if t not in both)
        if n != 0:
            blocks.append({"origin": o.get("origin"), "block": [o["b_i"], o["b_next"]], "count": n})
        total = None if (total is None or n is None) else total + n
    return {"count": total, "blocks": blocks}


def _signflip_crosscheck(cfg, decl, v, h_c, h_i, bid, k_primary) -> dict:
    """[s106a owner ruling 1, OWNER_RULING_item7_s105a_3q_20261205.txt] Exact, independent
    cross-check of the block_signflip p-values: gstats.recompute_signflip_exact enumerates all
    2^n sign flips in integers when n <= config signflip_crosscheck_max_blocks. A try whose gate
    p-value (paired, or the sign-flip part of the chance leg) differs from the exact one by more
    than config signflip_crosscheck_tolerance is refused (AggregateRefused, as G19). Above the max
    the record says the cross-check was not run (run: false, with the reason); it is kept in the
    sealed statistics either way. Other pass tests have no sign-flip p: recorded as not run."""
    if decl["pass_test"] != "block_signflip":
        return {"run": False, "reason": f"pass_test {decl['pass_test']}: no sign-flip p-value"}
    try:
        mx, tol = cfg["signflip_crosscheck_max_blocks"], cfg["signflip_crosscheck_tolerance"]
    except KeyError as e:
        raise AggregateRefused(f"config lacks {e.args[0]}: the block_signflip cross-check "
                               f"cannot be decided (owner ruling 1)")
    try:
        x = gstats.recompute_signflip_exact(h_c, h_i, bid, k=k_primary,
                                            draw_space=decl["draw_space"], max_blocks=mx)
    except gstats.StatsError as e:
        raise AggregateRefused(f"block_signflip cross-check: {e.detail}")
    x["tolerance"] = tol
    if not x["run"]:
        return x
    if x["n_blocks"] != v.get("n_blocks"):
        raise AggregateRefused(f"block_signflip cross-check: {x['n_blocks']} blocks vs the "
                               f"gate's {v.get('n_blocks')}")
    for key in ("p_paired", "p_chance_signflip"):
        if not abs(x[key] - v[key]) <= tol:                  # NaN fails too
            raise AggregateRefused(f"block_signflip cross-check disagrees on {key}: gate "
                                   f"{v[key]!r} vs exact {x[key + '_exact']} "
                                   f"({x[key]!r}), tolerance {tol}")
    return x


def _p_chance_exact_leg(v, decl):
    if decl["pass_test"] == "block_signflip":               # chance leg = sign flip AND binomial;
        return v["p_chance_binomial"]                       # recompute checks the binomial part
    return v["p_chance"]


# ------------------------------------------------------------------- calibration ---------
def require_state_root(cfg):
    """[s99f] R-4/R-5 (shared rule with U3's resolver): the gate state root is an absolute path
    from config state_root. null or a relative path would give every clone or worktree its own
    journal, try budget and alpha on the same slice; refused STATE_ROOT_UNSET."""
    sr = cfg.get("state_root")
    if not isinstance(sr, str) or not os.path.isabs(sr):
        raise StateRootUnset(f"state_root {sr!r}: the gate needs one absolute state root shared "
                             f"by every tree (set it in {cfg.get('_config_path', 'the config')})")
    return sr


def require_config_state_folder(paths, cfg, *, where):
    """[s109r A4-2d, owner ruling 2026-12-06 07:17] One state folder per committed config: the
    gate paths a calibration is made in (or looked up in) must be the folder the committed
    config's state_root names (realpath compared). state_root is a key a named config may never
    change (utils/gate_reservation.NAMED_CONFIG_NEVER_FREE) and the config is the committed file
    as loaded (governed_config), so a second state folder for the same committed config, with no
    calibration run in it yet, can no longer be used to get a fresh calibration seed. Refused
    STATE_FOLDER_NOT_CONFIGURED (paths shown, they are not draw values)."""
    sr = require_state_root(cfg)
    got, want = os.path.realpath(str(paths.root)), os.path.realpath(os.path.expanduser(sr))
    if got != want:
        raise _refuse("STATE_FOLDER_NOT_CONFIGURED",
                      f"{where}: gate state folder {got} is not the committed config's "
                      f"state_root {want}; a second state folder for the same committed config "
                      f"would give a fresh calibration seed (owner ruling 2026-12-06, A4-2d)")
    return want


def calibration_dir(paths) -> Path:
    return Path(paths.root) / "calibration"


CAL_POOLS_RECORD_SCHEMA = "tfm.wf.calibration_real_arm_pools_record.v1"   # scripts/diagnostics/wf_arm_pools.py
CAL_POOLS_MADE_BY = "scripts/diagnostics/wf_arm_pools.py calibration-pools"


def _real_pools_record(cfg, path: Path, data: bytes, lines: list) -> dict:
    """[s301a B5] The pools file is read only with the record wf_arm_pools.py calibration-pools wrote
    beside it (<file>.record.json): its schema and maker; the output's sha256 and line count are the
    file's; the dataset it was made from is not the reserved one and bound as unrelated
    (dataset_binding offset_valid false); the reservation it was checked against is this config's;
    every line's arm and block is one the record names (blocks 0..n-1, incumbent and challenger).
    Anything else refuses CAL_POOLS_UNRECORDED: a hand-written file is not read."""
    def bad(why):
        return _refuse("CAL_POOLS_UNRECORDED", f"calibration_real_arm_pools {path}: {why}. What to do next: "
                                               f"make the file with scripts/diagnostics/wf_arm_pools.py "
                                               f"calibration-pools and keep its .record.json beside it")
    rp = Path(str(path) + ".record.json")
    try:
        rec = json.loads(rp.read_bytes())
    except (OSError, ValueError) as e:
        raise bad(f"its record {rp.name} is missing or unreadable ({type(e).__name__})")
    if not isinstance(rec, dict) or rec.get("schema") != CAL_POOLS_RECORD_SCHEMA or \
            rec.get("made_by") != CAL_POOLS_MADE_BY:
        raise bad(f"its record is not a {CAL_POOLS_RECORD_SCHEMA} written by {CAL_POOLS_MADE_BY}")
    out = rec.get("output") if isinstance(rec.get("output"), dict) else {}
    if out.get("sha256") != hashlib.sha256(data).hexdigest() or out.get("lines") != len(lines):
        raise bad("the file does not hash to (or has not the line count of) the output its record names")
    real = (cfg.get("reservation") or {}).get("dataset_sha256") if isinstance(cfg.get("reservation"), dict) else None
    if rec.get("reserved_dataset_sha256") != real:
        raise bad("its record was checked against another reservation than this config's")
    b = rec.get("dataset_binding") if isinstance(rec.get("dataset_binding"), dict) else {}
    if not rec.get("dataset_sha256") or rec.get("dataset_sha256") == real or b.get("offset_valid") is not False:
        raise bad("its record does not show a dataset bound as unrelated to the reserved one")
    nb = rec.get("blocks")
    want = {(a, i) for a in ("challenger", "incumbent") for i in range(nb)} if _is_int(nb) and nb > 0 else None
    got = {(r.get("arm"), r.get("block")) for r in lines}
    if want is None or got != want or len(got) != len(lines):
        raise bad(f"its lines name (arm, block) pairs other than the record's {nb} blocks of two arms")
    return rec


def _real_pools(cfg):
    p = cfg["calibration_real_arm_pools"]
    if not p:
        return None
    data = _abs(p).read_bytes()
    lines = [json.loads(x) for x in data.splitlines() if x.strip()]
    if not all(isinstance(r, dict) for r in lines):
        raise _refuse("CAL_POOLS_UNRECORDED", f"calibration_real_arm_pools {p}: a line is not a record")
    _real_pools_record(cfg, _abs(p), data, lines)                 # [s301a B5]
    out = {}
    for r in lines:
        out[(r["arm"], int(r["block"]))] = r["pool"]
    return out


def _calibration_runs(paths):
    p = calibration_dir(paths) / "runs.jsonl"
    out = []
    if p.is_file():
        for line in p.read_bytes().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue                                     # a torn line is not a run
            if isinstance(r, dict) and r.get("schema") == CAL_RUN_SCHEMA:
                out.append(r)
    return out


def _governing_run(paths, cfg, geometry_sha256):
    """[s99f attack F-7] The calibration run that governs a geometry under this config: the FIRST
    run journaled for it (calibration/runs.jsonl, append-only) by this stats version, with this
    rule and required scenario list and at least the configured replicates, WHATEVER its seed.
    A later run cannot replace it; a config seed that differs from its seed is not a new chance
    (calibration_for: not passed). Changing the scenario list or rule is a new requirement.
    [s99f4 X2-2] "Full" is judged when the run is made (its journal line's `full`), so raising
    calibration_replicates later does not free the geometry (READY_ITEM7_FIX §8 owner Q7: the
    first full calibration run for a layout counts); calibration_for still asks the replicates
    the config now names. A line without `full` (older) is judged against the config."""
    req = sorted(cfg["calibration_scenarios"]["required"])
    # [s109p A5-2c] when the gate journal holds CALIBRATION_RUN lines for this geometry they
    # are the runs (runs.jsonl is then only a mirror); runs.jsonl alone is read only for a
    # geometry with no journaled run, and such a run never counts (calibration_for)
    jr = _journal_cal_runs(paths, geometry_sha256)
    for r in (jr if jr else _calibration_runs(paths)):
        full = r["full"] if isinstance(r.get("full"), bool) else (
            _is_int(r.get("replicates")) and r["replicates"] >= cfg["calibration_replicates"])
        if (r.get("geometry_sha256") == geometry_sha256 and
                r.get("stats_version") == gstats.STATS_VERSION and
                r.get("rule") == cfg["calibration_rule"] and r.get("required") == req and full):
            return r
    return None


def _journal_cal_runs(paths, geometry_sha256=None):
    """[s109p A5-2c] The CALIBRATION_RUN lines of the gate journal for this geometry, in journal
    order (the journal's chain and head mark are verified by journal_read). [s109r A4-2d]
    geometry_sha256 None: every CALIBRATION_RUN line of the state folder."""
    return [r for r in _io().journal_read(paths)
            if r.get("type") == "CALIBRATION_RUN" and
            (geometry_sha256 is None or r.get("geometry_sha256") == geometry_sha256)]


def _seed_fixing_run(paths, geometry_sha256=None):
    """[s109r A4-2d, owner ruling 2026-12-06 (a)] geometry_sha256 None: the first run in the
    state folder, of ANY geometry (the folder's seed). [s109e A3-2, owner R7 "first full calibration counts; reruns with a new seed do not"] The
    FIRST run journaled for this geometry (calibration/runs.jsonl), of ANY replicate count, stats
    version, rule or scenario list. Its seed is the geometry's seed for good: a run below the
    configured replicates (CLI --replicates) is journaled too, so trying seeds on short runs and
    then naming the one that passed is refused (run_calibration) and never counts
    (calibration_for). None when the geometry has no run yet."""
    for r in _calibration_runs(paths):
        if geometry_sha256 is None or r.get("geometry_sha256") == geometry_sha256:
            return r
    return None


def _seed_fixing_record(paths, geometry_sha256=None):
    """[s109r A4-2d] geometry_sha256 None: the earliest record of ANY geometry. [s109n A4-2c] The EARLIEST write-once calibration record for this geometry in
    calibration/records/ (by its created_utc), whatever calibration/runs.jsonl says now:
    runs.jsonl has no hash chain or head mark, so deleting it, moving a line or starting a new
    file must not choose another first run. Returns (record or None, problem or None). A record
    file that does not parse, is not named by its own sha256, or has no created_utc string is a
    problem (fail closed: the caller then lets no seed through); so are two records for the
    geometry with the same earliest created_utc and different seeds."""
    d = calibration_dir(paths) / "records"
    if not d.is_dir():
        return None, None
    best, tie_seeds = None, set()
    for f in sorted(d.iterdir()):
        if f.name.startswith(".") or f.suffix != ".json":
            continue                                       # atomic_write_json's temp files
        try:
            data = f.read_bytes()
            rec = json.loads(data)
        except (OSError, ValueError):
            return None, f"calibration record {f.name} does not read as JSON"
        if not isinstance(rec, dict) or sha256_bytes(data) != f.stem:
            return None, f"calibration record {f.name} is not named by its own sha256"
        if geometry_sha256 is not None and rec.get("geometry_sha256") != geometry_sha256:
            continue
        t = rec.get("created_utc")
        if not isinstance(t, str) or not t:
            return None, f"calibration record {f.name} has no created_utc"
        if best is None or t < best["created_utc"]:
            best, tie_seeds = rec, {repr(rec.get("seed"))}
        elif t == best["created_utc"]:
            tie_seeds.add(repr(rec.get("seed")))
    if best is not None and len(tie_seeds) > 1:
        return None, (f"two calibration records for geometry {str(geometry_sha256)[:12]} share the "
                      f"earliest time {best['created_utc']} with seeds {sorted(tie_seeds)}")
    return best, None


def _seed_fixed_mismatch(paths, geometry_sha256, seed):
    """A reason string when `seed` is not the seed fixed by the geometry's first run, else None.
    A first run with no integer seed fixes nothing usable: every seed mismatches (fail closed).
    [s109n A4-2c] The first run is looked up twice: the first runs.jsonl line for the geometry
    (_seed_fixing_run) and the earliest write-once record (_seed_fixing_record). When both exist
    they must name the same seed; a record problem, or a disagreement (a moved or removed line),
    lets no seed through (fail closed)."""
    # [s109r A4-2d, owner ruling 2026-12-06 07:17, option (a)] the seed is fixed by the first
    # calibration run in the STATE FOLDER, of any geometry, for every later geometry there: a
    # twin geometry (another n_min, another slice's block lengths, an owner commit of another
    # n_min) is no longer a fresh seed key. All three sources below are read folder-wide.
    first = _seed_fixing_run(paths)
    frec, problem = _seed_fixing_record(paths)
    if problem:
        return f"{problem}; no seed counts until the owner resolves it (s109n A4-2c)"
    # [s109p A5-2c] the gate journal's first CALIBRATION_RUN line for the geometry fixes the
    # seed; runs.jsonl's first line and the earliest record must name the same seed, else no
    # seed counts (a forged earlier record, a moved or dropped line: fail closed)
    jr = _journal_cal_runs(paths)
    if jr:
        js = jr[0].get("seed")
        for what, other in (("calibration/runs.jsonl's first run", first),
                            ("the earliest record in calibration/records/", frec)):
            if other is not None and other.get("seed") != js:
                return (f"{what} in this state folder names seed "
                        f"{other.get('seed')!r}, but the gate journal's first CALIBRATION_RUN "
                        f"(seq {jr[0].get('seq')}) used seed {js!r}: runs.jsonl was changed or a "
                        f"record was added; no seed counts (s109p A5-2c)")
        if not _is_int(js) or not _is_int(seed) or js != seed:
            return (f"the first calibration run in this state folder (gate journal seq "
                    f"{jr[0].get('seq')}, geometry {str(jr[0].get('geometry_sha256'))[:12]}, "
                    f"replicates {jr[0].get('replicates')}) used seed "
                    f"{js!r}; seed {seed!r} is not a new chance for geometry "
                    f"{geometry_sha256[:12]} or any other (owner R7; owner ruling 2026-12-06 "
                    f"A4-2d (a))")
        return None
    if first is None and frec is None:
        return None
    if first is not None and frec is not None and first.get("seed") != frec.get("seed"):
        return (f"calibration/runs.jsonl's first run in this state folder names "
                f"seed {first.get('seed')!r}, but its earliest write-once record "
                f"({frec.get('created_utc')}) used seed {frec.get('seed')!r}: runs.jsonl was "
                f"changed; no seed counts (s109n A4-2c)")
    src = first if first is not None else frec
    fs = src.get("seed")
    if not _is_int(fs) or not _is_int(seed) or fs != seed:
        what = (f"replicates {src.get('replicates')}, record "
                f"{str(src.get('record_sha256'))[:12]}" if first is not None else
                f"earliest record, {frec.get('created_utc')}")
        return (f"the first calibration run in this state folder (geometry "
                f"{str(src.get('geometry_sha256'))[:12]}, {what}) used seed {fs!r}; seed {seed!r} "
                f"is not a new chance for geometry {geometry_sha256[:12]} or any other (owner R7; "
                f"owner ruling 2026-12-06 A4-2d (a))")
    return None


def run_calibration(paths, cfg, *, block_lengths, workers=None, replicates=None) -> dict:
    """G19b: run the harness for the configured pass_test and geometry. [s99f F-7] The record is
    write-once (calibration/records/<sha256>.json, mode 0444) and the run is journaled in
    calibration/runs.jsonl; a geometry that already has a governing run refuses
    CALIBRATION_EXISTS before any work (a rerun with another seed cannot replace it)."""
    require_state_root(cfg)                                 # [s99f] D-STATE
    # [s109n A4-2a/b, owner F5] a calibration is made only under the committed config file: a
    # named config (another calibration_real_arm_pools, calibration_replicates, ...) would be
    # journaled in the shared calibration/runs.jsonl and govern (or burn) the committed
    # geometry. Refused before any work or journal line. The file must also be the bytes the
    # dict was loaded from (A4-1b).
    # [s109p A5-2a/b, root fix] and the dict must BE that file: every value used below (pools,
    # replicates, scenarios, rule, geometry keys) is read from the file as loaded. Only the
    # seed may be named through the dict (owner R7; DICT_FREE_KEYS). A shorter run is asked for
    # with `replicates=` (CLI --replicates), and "full" is judged against the committed count.
    cfg = governed_config(cfg, where="run_calibration", keep=DICT_FREE_KEYS)
    require_config_state_folder(paths, cfg, where="run_calibration")    # [s109r A4-2d]
    io = _io()
    cs = cfg["calibration_scenarios"]
    g = gstats.geometry_record(block_lengths, cfg["primary_k"], cfg["draw_space"],
                               cfg["pass_test"], cfg["node_alpha"], cfg["n_min"],
                               cfg["supermartingale_lambda"])
    if replicates is not None and (not _is_int(replicates) or replicates < 1):
        raise _refuse("CONFIG_NOT_AS_LOADED", f"replicates {replicates!r}: a positive integer")
    reps = replicates or cfg["calibration_replicates"]
    if reps >= cfg["calibration_replicates"]:
        prior = _governing_run(paths, cfg, g["geometry_sha256"])
        if prior is not None:
            raise _refuse("CALIBRATION_EXISTS", f"geometry {g['geometry_sha256'][:12]} already has "
                                                f"run {prior.get('record_sha256', '')[:12]} "
                                                f"(passed {prior.get('passed')}); it governs")
        # [s109e A3-2] a run that could govern must use the seed of the geometry's first run of
        # any size; refused before any work. A shorter run with another seed may still be made
        # (it is journaled, never governs, and calibration_for never counts it).
        why = _seed_fixed_mismatch(paths, g["geometry_sha256"], cfg["calibration_seed"])
        if why:
            raise _refuse("CALIBRATION_SEED_FIXED", why)
    # [s99f4 X2-5] a required scenario that cannot run is refused before anything is journaled
    # (a journaled run that cannot pass would govern and burn the geometry)
    try:
        rec = gstats.calibrate(block_lengths=block_lengths, k=cfg["primary_k"],
                               draw_space=cfg["draw_space"], pass_test=cfg["pass_test"],
                               node_alpha=cfg["node_alpha"], n_min=cfg["n_min"],
                               lam_rule=cfg["supermartingale_lambda"],
                               replicates=reps, seed=cfg["calibration_seed"], required=cs["required"],
                               report_only=cs["report_only"], rule=cfg["calibration_rule"],
                               real_pools=_real_pools(cfg), workers=workers,
                               max_blocks=cfg["block_signflip_max_blocks"])
    except gstats.StatsError as e:
        raise _refuse(e.code, e.detail)
    miss = [x["scenario"] for x in rec["scenarios"] if x.get("required") and
            x.get("status") == "MISSING"]
    if miss:                                                # [s99f4 X2-5] not journaled
        raise _refuse("CALIBRATION_MISSING", f"required scenario(s) {miss} could not run: "
                                             f"{[x.get('error') for x in rec['scenarios'] if x['scenario'] in miss]}")
    rec["config_sha256"] = cfg["_config_sha256"]
    rec["replicates_meet_config"] = rec["replicates"] >= cfg["calibration_replicates"]
    rec["created_utc"] = utc_now()
    rec["chance_leg_size"] = gstats.chance_leg_size(block_lengths, cfg["primary_k"],
                                                    cfg["draw_space"], cfg["node_alpha"],
                                                    cfg["pass_test"])
    sha = io.sha256_obj(rec)
    rp = calibration_dir(paths) / "records" / f"{sha}.json"
    run_line = {
        "schema": CAL_RUN_SCHEMA, "geometry_sha256": rec["geometry_sha256"],
        "record_sha256": sha, "stats_version": rec["stats_version"], "seed": rec["seed"],
        "rule": rec["rule"], "required": sorted(rec["required"]),
        "replicates": rec["replicates"], "passed": rec["passed"],
        "full": rec["replicates_meet_config"],              # [s99f4 X2-2] judged now, kept
        "config_sha256": rec["config_sha256"], "time_utc": rec["created_utc"]}
    # [s109p A5-2c] the run is bound into the gate journal (hash chained, head mark): one
    # CALIBRATION_RUN line with the record's sha256. The geometry's first run (owner R7) and its
    # governing run are read from these lines (_journal_cal_runs); runs.jsonl and the record
    # files can no longer choose them (a record named by its own sha256 is easy to forge).
    # Under the journal lock the governing / seed checks are made again (read-decide-append).
    with io.journal_lock(paths, timeout_s=cfg["lock_timeout_s"]):
        if reps >= cfg["calibration_replicates"]:
            prior = _governing_run(paths, cfg, g["geometry_sha256"])
            if prior is not None:
                raise _refuse("CALIBRATION_EXISTS", f"geometry {g['geometry_sha256'][:12]} "
                                                    f"already has run "
                                                    f"{str(prior.get('record_sha256'))[:12]}; it "
                                                    f"governs")
            why = _seed_fixed_mismatch(paths, g["geometry_sha256"], cfg["calibration_seed"])
            if why:
                raise _refuse("CALIBRATION_SEED_FIXED", why)
        if not rp.exists():
            if io.atomic_write_json(rp, rec) != sha:
                raise _refuse("CALIBRATION_WRITE", f"{rp}: bytes differ from their name")
            os.chmod(rp, 0o444)
        io.journal_append(paths, {"type": "CALIBRATION_RUN",
                                  **{k: v for k, v in run_line.items() if k not in
                                     ("schema", "time_utc")},
                                  "record_time_utc": rec["created_utc"]})
        io.append_jsonl_fsync(calibration_dir(paths) / "runs.jsonl", run_line)   # mirror
    rec["_sha256"] = sha
    return rec


def calibration_for(paths, cfg, block_lengths, *, basis=None) -> dict:
    """Passing calibration record for this geometry and pass_test, or {passed: False}. [s99f F-7]
    Only the governing run's write-once record counts (_governing_run), and the record itself
    must be this stats version's, for exactly this geometry, with the config's seed, rule,
    replicates and required scenarios each passed; its own `passed` flag is not trusted alone.
    [s109p root fix] Every value is read from the committed file as loaded (governed_config),
    except the seed (owner R7, DICT_FREE_KEYS) and, when `basis` is given, the try's DECLARED
    pass_test and calibration basis (gstats.calibration_status, s99f4 X2-1). A config that is
    not that file as loaded, or gate paths of another state root: not passed (fail closed).
    [s109p A5-2c] The governing run must be bound in the gate journal (a CALIBRATION_RUN line
    with its record_sha256)."""
    try:
        cfg = governed_config(cfg, where="calibration_for", keep=DICT_FREE_KEYS,
                              basis=basis)
        require_config_state_folder(paths, cfg, where="calibration_for")   # [s109r A4-2d]
    except GateError as e:
        return {"geometry_sha256": "", "record_sha256": None, "passed": False,
                "why": f"{getattr(e, 'reason', None) or getattr(e, 'code', '')}: {e}"}
    g = gstats.geometry_record(block_lengths, cfg["primary_k"], cfg["draw_space"], cfg["pass_test"],
                               cfg["node_alpha"], cfg["n_min"], cfg["supermartingale_lambda"])
    no = {"geometry_sha256": g["geometry_sha256"], "record_sha256": None, "passed": False}
    run = _governing_run(paths, cfg, g["geometry_sha256"])
    if run is None:
        return dict(no, why="no calibration run for this geometry and stats version")
    if "calibration_seed" in cfg and run.get("seed") != cfg["calibration_seed"]:
        return dict(no, record_sha256=run.get("record_sha256"),
                    why=f"the first run for this geometry used seed {run.get('seed')}, the config "
                        f"now names {cfg['calibration_seed']}: a seed change is not a new chance")
    # [s109e A3-2] the governing run's seed must be the seed fixed by the geometry's first run of
    # any replicate count (a full run made with a seed shopped on shorter runs never counts)
    why = _seed_fixed_mismatch(paths, g["geometry_sha256"], run.get("seed"))
    if why:
        return dict(no, record_sha256=run.get("record_sha256"), why=why)
    if not any(j.get("record_sha256") == run.get("record_sha256")
               for j in _journal_cal_runs(paths, g["geometry_sha256"])):
        return dict(no, record_sha256=run.get("record_sha256"),
                    why="the governing run is not bound in the gate journal (no CALIBRATION_RUN "
                        "line with its record_sha256; s109p A5-2c)")
    p = calibration_dir(paths) / "records" / f"{run.get('record_sha256')}.json"
    if not p.is_file() or sha256_file(p) != run.get("record_sha256"):
        return dict(no, why=f"governing record {p} missing or changed")
    try:
        rec = json.loads(p.read_bytes())
    except ValueError:
        rec = {}
    rg = rec.get("geometry") if isinstance(rec.get("geometry"), dict) else {}
    # [s104a owner F1] a record counts only when all 8 brief scenarios were required and passed,
    # whatever list the caller's config holds (a config dict that skipped the loader included)
    req = set(cfg["calibration_scenarios"]["required"]) | set(gstats.REQUIRED_SCENARIOS)
    scen = {x.get("scenario"): x for x in rec.get("scenarios", []) if isinstance(x, dict)}
    ok = (rec.get("passed") is True and rec.get("rule") == cfg["calibration_rule"] and
          rec.get("stats_version") == gstats.STATS_VERSION and
          rec.get("geometry_sha256") == g["geometry_sha256"] and rg == g and
          _is_int(rec.get("replicates")) and rec["replicates"] >= cfg["calibration_replicates"] and
          ("calibration_seed" not in cfg or rec.get("seed") == cfg["calibration_seed"]) and
          set(rec.get("required", [])) >= req and
          all(scen.get(n, {}).get("passed_rule") is True for n in req))
    return {"geometry_sha256": g["geometry_sha256"], "record_sha256": run["record_sha256"],
            "passed": bool(ok), "why": None if ok else "governing record does not pass under "
                                                       "this config"}


def _declared_block_lengths(decl):
    geo = decl.get("geometry") if isinstance(decl, dict) else None
    bl = geo.get("block_lengths") if isinstance(geo, dict) else None
    return bl if isinstance(bl, list) and bl else None


def check_promotion_calibration(paths, cfg, decl) -> dict:
    """Brief §4.1 promotion_requires_calibration (U2 checks; U3 refuses INTENT). [s99f] The
    geometry is the try's DECLARED geometry (declaration.geometry, the same field U3 reads); it
    applies to a settings PASS and to a retrain (case R) PASS alike (attack P-2).
    [s109p root fix] promotion_requires_calibration, pass_test and the geometry keys are read
    from the committed file as loaded (governed_config), never from the caller's dict."""
    cfg = governed_config(cfg, where="check_promotion_calibration")
    if not cfg["promotion_requires_calibration"]:
        return {"required": False}
    bl = _declared_block_lengths(decl)
    if bl is None:
        raise CalibrationMissing("the try declares no geometry; no calibration can match")
    c = calibration_for(paths, cfg, bl)
    if not c["passed"]:
        raise CalibrationMissing(f"pass_test {cfg['pass_test']}: {c['why']} "
                                 f"(geometry {str(c['geometry_sha256'])[:12]})")
    return c


# ----------------------------------------------------------------------- run a try -------
def _arms_file(decl):
    return {"schema": "tfm.gate.arms_file.v1", "case": decl["case"],
            "gate_declaration_sha256": decl["_declaration_sha256"],
            "device": decl["device"], "primary_k": decl["primary_k"],
            "arms": [{"arm_id": "incumbent", "role": "incumbent",
                      "settings": decl["incumbent"]["settings"]},
                     {"arm_id": "challenger", "role": "challenger",
                      "settings": decl["challenger_settings"]}],
            "retrain_arms": "fresh_vs_stale" if decl["case"] == "R" else None}


def _masked(cfg):
    return cfg.get("journal_verdict_shape", "brief") == "continue_only_masked"


def _journal_verdict(cfg, verdict):
    """[s99f] D-RELEASE (U2 READY D2, owner P1). `journal_verdict_shape: brief` (default):
    TRY_ENDED.verdict is the four-valued verdict and `published` carries the released value
    (brief §2.1). `continue_only_masked` (U2's build): under continue_only the journal verdict is
    the published value too, so the subtype stays only in the sealed gate_result.json."""
    if _masked(cfg):
        return verdict if cfg["verdict_release"] == "full" or verdict == "PASS" else "CONTINUE"
    return verdict


def _end_try(paths, cfg, decl, verdict, gr_sha, skipped=None):
    """`skipped` [s104a owner R8]: skipped_draws() of the try, or None when it is not known (a
    try ended before its wf result was read, or one ended by reconcile without one).
    [s105a owner 3q-2, OWNER_RULING_item7_3q_20261205.txt] The TRY_ENDED line carries it in the
    default journal shape (brief) only. Under `continue_only_masked` the journal is what the
    chooser reads, and a non-zero count would tell it the try was not a FAIL, so the key is left
    out of the line; the sealed gate_result.json keeps it in both shapes (run_try)."""
    io = _io()
    close = verdict == "PASS" and cfg["slice_close_on"] == "verdict"
    line = {"type": "TRY_ENDED", "slice": decl["slice"], "try_index": decl["try_index"],
            "decision_id": None,
            "verdict": _journal_verdict(cfg, verdict),
            "gate_result_sha256": gr_sha, "published": _published(cfg, verdict),
            "slice_state": "CLOSED" if close else "OPEN", "span": decl["span"]}
    if not _masked(cfg):
        line["skipped_draws"] = skipped                    # [s104a owner R8; s105a 3q-2]
    with io.journal_lock(paths, timeout_s=cfg["lock_timeout_s"]):
        rec = io.journal_append(paths, line)
        io.append_jsonl_fsync(paths.exposures, {
            "schema": EXPOSURE_SCHEMA, "slice": decl["slice"], "try_index": decl["try_index"],
            "span": decl["span"], "state": "CLOSED"})
    if close:
        _sync_closed_slices(paths, cfg)
    return rec


def sync_closed_slices(paths, cfg):
    """B.7a: when a slice closes, its gate exposures move to the outside ledger (G12 d).
    Idempotent; called after a closing TRY_ENDED and at every start.
    [s109p root fix] the slices are the committed file's as loaded (governed_config); the
    gate's own callers pass the dict they already govern to _sync_closed_slices."""
    cfg = governed_config(cfg, where="sync_closed_slices")
    return _sync_closed_slices(paths, cfg)


def _sync_closed_slices(paths, cfg):
    io = _io()
    recs = io.journal_read(paths)
    have = set()
    p = Path(paths.inspected)
    if p.is_file():
        for line in p.read_bytes().splitlines():
            if line.strip():
                have.add(json.loads(line).get("source"))
    moved = []
    for name in cfg["slices"]:
        v = _slice_view(cfg, recs, name)
        if v["state"] != "CLOSED":
            continue
        src = f"gate_slice_closed:{name}"
        if src in have:
            continue
        spans = []
        if Path(paths.exposures).is_file():
            for line in Path(paths.exposures).read_bytes().splitlines():
                e = json.loads(line)
                if e.get("slice") == name and e.get("span") not in spans:
                    spans.append(e["span"])
        ssha = sha256_bytes(canon(spans))
        for s in spans:
            io.append_jsonl_fsync(p, {"schema": INSPECTED_SCHEMA, "span": s, "source": src,
                                      "sha256_of_seed_list": ssha})
        moved.append(name)
    return moved


# [s109p A5-1] the declared values a try is run with, compared with the config it runs under
DECLARED_CONFIG_KEYS = ("reuse_policy", "node_alpha", "pass_test", "supermartingale_lambda",
                        "primary_k", "view_k", "sessions", "n_min", "draw_space", "device",
                        "allowlist")


def _bound_declaration(paths, decl):
    """[s109p A5-1] The declaration a try is RUN with is declaration.json as written, never the
    caller's in-memory dict: the file is read once, its bytes must hash to the caller's
    _declaration_sha256, and that sha256 must be the one the journal's TRY_DECLARED line for
    (slice, try_index) carries (the journal is hash chained). Only the try's identity (slice,
    try_index) and its in-memory secrets (_declaration_sha256, _child_token, _journal_seq) come
    from the caller; any other key of the caller's dict that differs from the file refuses
    (CONFIG_NOT_AS_LOADED for a config-derived key, else DECLARATION_NOT_AS_WRITTEN). Returns (declaration, None), or (a minimal stand-in, why) when it does not
    bind: the stand-in takes the span from the journal line so the ERROR ending is on the
    declared span."""
    if not isinstance(decl, dict):
        raise _refuse("DECLARATION_NOT_BOUND", "run_try: the declaration is not a dict")
    name, idx, dsha = decl.get("slice"), decl.get("try_index"), decl.get("_declaration_sha256")
    lines = [r for r in _io().journal_read(paths)
             if r.get("type") == "TRY_DECLARED" and r.get("slice") == name
             and r.get("try_index") == idx]
    span = lines[0].get("span") if len(lines) == 1 else decl.get("span")
    stand_in = {"slice": name, "try_index": idx, "span": span, "_declaration_sha256": dsha,
                "_child_token": decl.get("_child_token"), "dataset": {"sha256": None},
                "reuse_node_id": lines[0].get("reuse_node_id") if len(lines) == 1 else None,
                "node_alpha": lines[0].get("node_alpha") if len(lines) == 1 else None,
                "pass_test": None}
    if len(lines) != 1 or not isinstance(dsha, str) or \
            lines[0].get("declaration_sha256") != dsha:
        return stand_in, (f"declaration of slice {name!r} try {idx!r} is not the one the "
                          f"journal's TRY_DECLARED line binds ({len(lines)} line(s))")
    try:
        data = (_try_dir(paths, name, idx) / "declaration.json").read_bytes()
    except OSError as e:
        return stand_in, f"declaration.json unreadable: {e}"
    if sha256_bytes(data) != dsha:
        return stand_in, "declaration changed after TRY_DECLARED (G09)"
    try:
        disk = json.loads(data)
    except ValueError:
        return stand_in, "declaration.json is not JSON"
    if not isinstance(disk, dict) or disk.get("slice") != name or disk.get("try_index") != idx:
        return stand_in, "declaration.json names another slice or try"
    # the caller's dict must BE that file (the same rule as governed_config for the config):
    # every key but the in-memory secrets compared as canonical JSON; keys named, never values
    diff = sorted(k for k in (set(decl) | set(disk)) if not str(k).startswith("_")
                  and (k not in decl or k not in disk or canon(decl[k]) != canon(disk[k])))
    if diff:
        code = ("CONFIG_NOT_AS_LOADED" if set(diff) & (set(DECLARED_CONFIG_KEYS) |
                                                      {"config_sha256"})
                else "DECLARATION_NOT_AS_WRITTEN")
        return stand_in, (f"{code}: the declaration in use differs from declaration.json as "
                          f"written (bound by the journal) in {diff} (values not shown)")
    out = dict(disk)
    for k in ("_declaration_sha256", "_child_token", "_journal_seq"):
        if k in decl:
            out[k] = decl[k]
    return out, None


def _end_config(cfg):
    """[s109p] The config an ERROR ending uses when the caller's config did not govern: the
    committed file as loaded (or the caller's file as loaded, under the U2 doubles that have no
    committed path); the caller's dict only when neither loads."""
    try:
        dcp = getattr(_unit("utils.gate_reservation", "U4"), "default_config_path", None)
        if dcp is not None:
            return load_gate_config(dcp())
    except Exception:                                                    # noqa: BLE001
        pass
    try:
        return _require_config_in_use(cfg, where="run_try (ending)")
    except Exception:                                                    # noqa: BLE001
        return cfg


def run_try(paths, cfg, decl: dict) -> dict:
    """§B.7: exposures, reservation check, wf, per-origin counted grades, aggregate,
    GATE_RESULT, TRY_ENDED. Any failure after TRY_DECLARED ends the try ERROR (the try is spent).
    [s109p A5-1, root fix] The try runs with declaration.json as bound by the journal
    (_bound_declaration), never the caller's dict, and under the committed config as loaded
    (governed_config), never the caller's dict; the two must agree (config_sha256 and every
    DECLARED_CONFIG_KEYS value)."""
    io = _io()
    decl, decl_why = _bound_declaration(paths, decl)
    try:
        cfg, cfg_why = governed_config(cfg, where="run_try"), None
    except GateError as e:
        cfg, cfg_why = _end_config(cfg), e
    td = _try_dir(paths, decl["slice"], decl["try_index"])
    dsha = decl["_declaration_sha256"]
    io.append_jsonl_fsync(paths.exposures, {"schema": EXPOSURE_SCHEMA, "slice": decl["slice"],
                                            "try_index": decl["try_index"], "span": decl["span"],
                                            "state": "OPEN"})
    children = []
    gr = {"schema": RESULT_SCHEMA, "slice": decl["slice"], "try_index": decl["try_index"],
          "declaration_sha256": dsha, "reuse_node_id": decl.get("reuse_node_id"),
          "node_alpha": decl.get("node_alpha"), "pass_test": decl.get("pass_test"),
          "dataset_sha256": (decl.get("dataset") or {}).get("sha256"), "children": children}
    origins, gidx = None, {}                                # [s104a owner R8] for the counter
    try:
        if decl_why:
            raise TryRefused(decl_why)
        if cfg_why is not None:
            raise cfg_why
        # [s109n A4-1b/c] the config this try runs under is the one it was declared under (its
        # declared config_sha256), and the dict is that file as loaded; otherwise the try ends
        # ERROR here, before any child runs. [s109p A5-1] both read from the bound files.
        if decl.get("config_sha256") != cfg.get("_config_sha256"):
            raise _refuse("CONFIG_NOT_AS_LOADED",
                          f"run_try: the try was declared under config "
                          f"{str(decl.get('config_sha256'))[:12]}, the config in use is "
                          f"{str(cfg.get('_config_sha256'))[:12]}")
        diff = [k for k in DECLARED_CONFIG_KEYS if k not in decl or canon(decl[k]) != canon(cfg[k])]
        if diff:
            raise _refuse("CONFIG_NOT_AS_LOADED", f"run_try: the declaration differs from the "
                                                  f"config in {diff}")
        res = _unit("utils.gate_reservation", "U4")
        res.check_range(decl["span"][0], decl["span"][1], purpose="gate_try",
                        dataset_path=Path(decl["dataset"]["path"]),
                        dataset_sha256=decl["dataset"]["sha256"],
                        gate_try={"slice": decl["slice"], "try_index": decl["try_index"],
                                  "declaration_sha256": dsha,
                                  "child_token": decl.get("_child_token")},     # [s101x X1-2]
                        config_path=Path(cfg["_config_path"]))
        out_dir = _abs(cfg["wf"]["out_root"]) / decl["slice"] / f"try_{decl['try_index']}"
        if out_dir.exists():
            raise TryRefused(f"wf out-dir {out_dir} exists")
        # [s99f] attack L-7: the wf out-dir is sealed scope (brief §2.2): <out_root>/<slice> and
        # the out-dir are owner-only (0700) like tries/<s>/<i>; the child runs under umask 077
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(out_dir.parent, 0o700)
        arms_p = td / "arms_file.json"
        io.atomic_write_json(arms_p, _arms_file(decl))
        ctx = {"config_path": cfg["_config_path"],
               "gate_try": {"slice": decl["slice"], "try_index": decl["try_index"],
                            "declaration_sha256": dsha,
                            "child_token": decl.get("_child_token")}}       # [s101x X1-2] env only
        rc = _run_child(paths, cfg, _wf_argv(case_cfg(cfg, decl["case"]), arms_p, out_dir,   # [s306a]
                                             td / "declaration.json", span=decl["span"], case=decl["case"]),
                        td / "wf.log", children, hook_context=ctx)
        if out_dir.exists():
            os.chmod(out_dir, 0o700)
        if rc != 0:
            raise WfResultIncomplete(f"wf rc {rc}")
        if sha256_file(td / "declaration.json") != dsha:
            raise TryRefused("declaration changed while wf ran (G09)")
        rp = out_dir / cfg["wf"]["result_file"]
        if not rp.is_file():
            raise WfResultIncomplete(f"{rp} not written")
        arms_result = json.loads(rp.read_bytes())
        origins = validate_arms_result(arms_result, decl, dsha)
        # [s284a U1b, s296a F1, s301a B1, s306a] one builder for run_try and the crash re-check
        gr["retrain_arms"] = _retrain_record(decl, origins, arms_result)
        gr["arms_result_sha256"] = sha256_file(rp)
        gidx = {}
        for o in origins:
            for a in o["arms"]:
                gidx[(a["role"], o["origin"])] = grade_origin(paths, cfg, decl, td, a, o, children)
        stats = aggregate(cfg, decl, origins, gidx)
        gr["origins"] = [{"origin": o["origin"], "block": [o["b_i"], o["b_next"]],
                          "arms": {a["role"]: {"config_id": a["config_id"],
                                               "pools_sha256": a["pools_sha256"],
                                               "summary_sha256": gidx[(a["role"], o["origin"])]["summary_sha256"],
                                               "per_draw_sha256": gidx[(a["role"], o["origin"])]["per_draw_sha256"]}
                                   for a in o["arms"]}} for o in origins]
        gr["statistics"] = stats
        gr["n_common"] = stats["n_common"]
        gr["p_chance"] = stats["p_chance"]
        gr["p_paired"] = stats["p_paired"]
        verdict = stats["verdict"]
        # [s99f3 G18] INSUFFICIENT releases nothing; the geometry guard protects PASS/FAIL only
        if verdict != "INSUFFICIENT" and stats["block_lengths"] != _declared_block_lengths(decl):
            raise AggregateRefused(f"graded block lengths {stats['block_lengths']} != declared "
                                   f"geometry {_declared_block_lengths(decl)}")
        gr["calibration"] = calibration_for(paths, cfg, stats["block_lengths"])
        # [s99f ST-1] the chance leg's size under N0 at this geometry (<= node alpha always)
        gr["chance_leg_size"] = gstats.chance_leg_size(stats["block_lengths"], decl["primary_k"],
                                                       decl["draw_space"], decl["node_alpha"],
                                                       decl["pass_test"])
    except GateError as e:
        if getattr(e, "code", "") == "STOP_PRESENT":
            verdict, gr["error"] = "ERROR", f"stopped: {e}"
        else:
            verdict, gr["error"] = "ERROR", str(e)
    except Exception as e:                                               # noqa: BLE001
        verdict, gr["error"] = "ERROR", f"{type(e).__name__}: {e}"
    gr["verdict"] = verdict
    # [s104a owner R8] the skipped-draw counter, whatever the verdict (ERROR included); counting
    # never changes the verdict, and a counter that cannot be computed is recorded as unknown
    try:
        gr["skipped_draws"] = skipped_draws(origins, gidx) if origins is not None else None
    except Exception as e:                                               # noqa: BLE001
        gr["skipped_draws"] = {"count": None, "blocks": [], "error": f"{type(e).__name__}: {e}"}
    gr["ended_utc"] = utc_now()
    gr_sha = io.atomic_write_json(td / "gate_result.json", gr)
    ended = _end_try(paths, cfg, decl, verdict, gr_sha, skipped=gr["skipped_draws"])
    _log(paths, f"slice {decl['slice']} try {decl['try_index']} ended: "
                f"{_published(cfg, verdict)}")
    return {"try_ended": ended, "published": _published(cfg, verdict),
            "gate_result_sha256": gr_sha, "_verdict": verdict}


def _reverify_sealed_pass(paths, cfg, r, td, prior):
    """[s99f4 X3-2] A gate_result.json PASS found for an open try is re-derived the way run_try
    derived it, from the sealed files only: the declaration (sha256 = the TRY_DECLARED line's), the
    wf ARMS_RESULT (sha256 = the result's arms_result_sha256; validate_arms_result), every grade
    index (its summary and per-draw sha256 = the result's), then aggregate() recomputes the
    statistics, which must equal the sealed ones and say PASS with n_common >= n_min on the declared
    geometry. The sealed calibration must be what calibration_for finds now (a claimed passing
    record must still be the governing one). Returns None when it holds, else the reason.
    [s306a, attack s304a C4] Every case R check run_try makes is made again (_recheck_retrain):
    the declaration's cadence, block lengths and warm-up against the committed config's cadence,
    case R block length and tolerance; the older-model arm, lag 1, each model's origin, the cut
    blocks and the warm-up block of the ARMS_RESULT (_retrain_record); and the sealed
    retrain_arms must equal the recomputed one."""
    try:
        dsha = r.get("declaration_sha256")
        if sha256_file(td / "declaration.json") != dsha:
            return "declaration.json does not hash to the TRY_DECLARED line"
        decl = json.loads((td / "declaration.json").read_bytes())
        decl["_declaration_sha256"] = dsha
        if prior.get("node_alpha") != decl["node_alpha"] or prior.get("pass_test") != decl["pass_test"]:
            return "node_alpha or pass_test differs from the declaration"
        rp = _abs(cfg["wf"]["out_root"]) / r["slice"] / f"try_{r['try_index']}" / cfg["wf"]["result_file"]
        if not rp.is_file() or sha256_file(rp) != prior.get("arms_result_sha256"):
            return f"{rp} is missing or does not hash to arms_result_sha256"
        arms_result = json.loads(rp.read_bytes())
        origins = validate_arms_result(arms_result, decl, dsha)
        why = _recheck_retrain(cfg, decl, origins, arms_result, prior)          # [s306a C4]
        if why:
            return why
        sealed = {o["origin"]: o for o in prior.get("origins") or []}
        gidx = {}
        for o in origins:
            for a in o["arms"]:
                gi = json.loads((td / "grade" / a["role"] / f"origin_{o['origin']}" /
                                 "grade_index.json").read_bytes())
                so = ((sealed.get(o["origin"]) or {}).get("arms") or {}).get(a["role"]) or {}
                if (so.get("summary_sha256"), so.get("per_draw_sha256")) != \
                        (gi.get("summary_sha256"), gi.get("per_draw_sha256")):
                    return f"grade {a['role']} origin {o['origin']} is not the sealed one"
                gidx[(a["role"], o["origin"])] = gi
        stats = aggregate(cfg, decl, origins, gidx)
        if canon(json.loads(canon(stats))) != canon(prior["statistics"]) or \
                (prior.get("n_common"), prior.get("p_chance"), prior.get("p_paired")) != \
                (stats["n_common"], stats["p_chance"], stats["p_paired"]):
            return "the statistics recomputed from the sealed files differ from the result's"
        if stats["verdict"] != "PASS" or stats["n_common"] < decl["n_min"] or \
                stats["block_lengths"] != _declared_block_lengths(decl):
            return (f"recomputed verdict {stats['verdict']}, n_common {stats['n_common']} "
                    f"(n_min {decl['n_min']}), block lengths {stats['block_lengths']}")
        cal = calibration_for(paths, cfg, stats["block_lengths"])
        pc = prior.get("calibration") if isinstance(prior.get("calibration"), dict) else {}
        if pc.get("geometry_sha256") != cal["geometry_sha256"] or (
                pc.get("passed") is True and (not cal["passed"]
                                              or pc.get("record_sha256") != cal["record_sha256"])):
            return "the sealed calibration is not the governing record for this geometry"
    except Exception as e:                                               # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    return None


def _recheck_retrain(cfg, decl, origins, arms_result, prior):
    """[s306a, attack s304a C4] The case R checks of a fresh try, made again on the sealed files at
    restart. Returns None when they hold, else the reason. Case S: the arm must be off (the same
    _check_retrain_effective run_try makes) and the sealed record must match."""
    try:
        if decl.get("case") == "R":
            rd = decl.get("retrain")
            if not isinstance(rd, dict):
                return "case R declaration records no retrain block"
            # the declaration's cadence, lengths and warm-up, re-derived under the committed config:
            # cadence = wf.retrain_block_length, every cut block and the warm-up within the tolerance
            again = _retrain_declared_for(cfg, {"block_lengths": rd.get("block_lengths_tested")},
                                          rd.get("warmup_block"))
            if canon(again) != canon(rd):
                diff = sorted(k for k in set(again) | set(rd) if canon(again.get(k)) != canon(rd.get(k)))
                return f"case R: the declaration's retrain record differs from the committed config in {diff}"
        ra = _retrain_record(decl, origins, arms_result)
    except GateError as e:
        return f"case {decl.get('case')}: {e}"
    if decl.get("case") != "R" and "retrain_arms" not in prior:
        return None                       # case S sealed before s284a: nothing recorded to compare
    if canon(json.loads(canon(ra))) != canon(prior.get("retrain_arms")):
        return f"case {decl.get('case')}: the sealed retrain_arms differ from the ones recomputed from the sealed files"
    return None


def reconcile_open_tries(paths, cfg) -> list:
    """A TRY_DECLARED with no TRY_ENDED, found by the instance-lock holder at start, is a crash:
    the try stays spent (G15 crash keeps its line) and is ended ERROR.
    [s109p root fix] under the committed config as loaded (governed_config)."""
    cfg = governed_config(cfg, where="reconcile_open_tries")
    io = _io()
    recs = io.journal_read(paths)
    ended = {(r.get("slice"), r.get("try_index")) for r in recs if r.get("type") == "TRY_ENDED"}
    out = []
    for r in recs:
        if r.get("type") == "TRY_DECLARED" and (r["slice"], r["try_index"]) not in ended:
            td = _try_dir(paths, r["slice"], r["try_index"])
            decl = {"slice": r["slice"], "try_index": r["try_index"], "span": _rec_span(r, cfg)}
            td.mkdir(parents=True, exist_ok=True)
            # [s99f] attack B-3: a result computed in full before the crash (gate_result.json
            # bound to this declaration, its verdict the statistics' verdict) is the try's
            # verdict; only an incomplete try is ended ERROR. Nothing is overwritten unkept.
            prior = _read_json_or_none(td / "gate_result.json")
            unverified = None
            if (isinstance(prior, dict) and prior.get("verdict") in VERDICTS
                    and prior.get("declaration_sha256") == r.get("declaration_sha256")
                    and isinstance(prior.get("statistics"), dict)
                    and (prior["verdict"] != "PASS" or prior["statistics"].get("verdict") == "PASS")
                    and not prior.get("error")):
                sha = sha256_file(td / "gate_result.json")
                # [s99f4 X3-2] a PASS is counted only after the sealed evidence is re-checked
                unverified = (_reverify_sealed_pass(paths, cfg, r, td, prior)
                              if prior["verdict"] == "PASS" else None)
                if unverified is None:
                    out.append(_end_try(paths, cfg, decl, prior["verdict"], sha,
                                        skipped=prior.get("skipped_draws")))     # [s104a R8]
                    continue
            if (td / "gate_result.json").exists():
                os.replace(td / "gate_result.json",
                           td / f"gate_result.pre_reconcile_{int(time.time())}.json")
            gr = {"schema": RESULT_SCHEMA, "slice": r["slice"], "try_index": r["try_index"],
                  "declaration_sha256": r.get("declaration_sha256"), "verdict": "ERROR",
                  "error": "crash: no TRY_ENDED found at restart" + (
                      f"; the sealed PASS did not re-verify: {unverified}" if unverified else ""),
                  "ended_utc": utc_now()}
            sha = io.atomic_write_json(td / "gate_result.json", gr)
            out.append(_end_try(paths, cfg, decl, "ERROR", sha))
    _sync_closed_slices(paths, cfg)
    return out


# --------------------------------------------------------------------- read sealed -------
def read_sealed(paths, cfg, slice_name, *, reason, who="owner") -> dict:
    """Records SLICE_EXPOSURE_READ FIRST (it closes the slice to promotional tries, Q1), then
    returns the sealed detail (gate results) of that slice.
    [s109p root fix] the slices are the committed file's as loaded (governed_config)."""
    io = _io()
    require_state_root(cfg)
    cfg = governed_config(cfg, where="read_sealed")
    if slice_name not in cfg["slices"]:
        raise _refuse("UNKNOWN_SLICE", slice_name)
    if not reason:
        raise _refuse("REASON_REQUIRED", "--read-sealed needs --reason")
    require_state_root(cfg)                                 # [s99f] D-STATE
    with io.journal_lock(paths, timeout_s=cfg["lock_timeout_s"]):
        sl = cfg["slices"][slice_name]
        io.journal_append(paths, {"type": "SLICE_EXPOSURE_READ", "slice": slice_name,
                                  "who": who, "reason": reason,
                                  "span": [sl["start"], sl["end"]]})
    _sync_closed_slices(paths, cfg)
    out = {"slice": slice_name, "tries": []}
    base = Path(paths.tries) / slice_name
    if base.is_dir():
        for d in sorted((x for x in base.iterdir() if x.name.isdigit()), key=lambda x: int(x.name)):
            g = d / "gate_result.json"
            out["tries"].append({"try_index": int(d.name),
                                 "gate_result": json.loads(g.read_bytes()) if g.is_file() else None})
    return out


# -------------------------------------------------------------------------- intake -------
def _stop_intervals(paths):
    """[s99f] F3/D14 (attack F-1): the STOP epochs come from U3's one reader
    (walk_forward_gate_io.stop_intervals, the writer's own SET/CLEAR events); U2 no longer parses
    stop_history itself. Returned as (set, clear|None) datetimes for classify_request."""
    out = []
    for iv in _io().stop_intervals(paths):
        s = parse_utc(iv.get("set_utc"))
        if s is None:
            continue
        out.append((s, parse_utc(iv.get("clear_utc")) if iv.get("clear_utc") else None))
    return out


def _intake_state(recs):
    st = [r for r in recs if r.get("type") == "INTAKE_STATE"]
    return st[-1] if st else {"state": "SETUP", "intake_epoch": None}


def set_intake_state(paths, cfg, state):
    """[s109p root fix] consumer ids from the committed file as loaded (governed_config)."""
    cfg = governed_config(cfg, where="set_intake_state")
    return _set_intake_state(paths, cfg, state)


def _set_intake_state(paths, cfg, state):
    io = _io()
    with io.journal_lock(paths, timeout_s=cfg["lock_timeout_s"]):
        recs = io.journal_read(paths)
        cur = _intake_state(recs)
        if cur.get("state") == state:
            return cur
        con = cfg["consumer"]
        return io.journal_append(paths, {"type": "INTAKE_STATE", "state": state,
                                         "intake_epoch": utc_now() if state == "LIVE_INTAKE"
                                         else cur.get("intake_epoch"),
                                         "workspace_id": con["workspace_id"],
                                         "lineage_id": con["lineage_id"]})


def _request_kind(req):
    ev = req.get("evaluation") or {}
    return "regime" if ev.get("trigger_type") == "regime_shift" or \
        str(ev.get("trigger_type", "")).upper() == "REGIME_SHIFT" else "retrain"


def _entitlement(recs):
    e = [r for r in recs if r.get("type") == "ENTITLEMENT"]
    return e[-1].get("state") if e else "untested"


def classify_request(paths, cfg, recs, req, req_sha, cycle_ctx, cycle_rec, now=None) -> str:
    """§B.8 + Beta Q9c: one class per request, from the journal, the STOP epochs and the cycle."""
    io = _io()
    con = cfg["consumer"]
    created = parse_utc(req.get("created_at"))
    for (s, e) in _stop_intervals(paths):
        if created is not None and created >= s and (e is None or created < e):
            return "STOPPED"
    if io.stop_present(paths):
        return "STOPPED"
    seen = [r for r in recs if r.get("type") == "REQUEST_SEEN"]
    if any(r.get("request_id") == req.get("request_id") for r in seen):
        return "REPLAY"
    if not isinstance(cycle_ctx, dict) or cycle_ctx.get("workspace") != con["workspace"]:
        return "FOREIGN_WORKSPACE"
    lineage = ((cycle_ctx.get("dataset") or {}).get("lineage_id"))
    if not con["lineage_id"] or lineage != con["lineage_id"]:
        return "REPLAY"
    st = _intake_state(recs)
    epoch = parse_utc(st.get("intake_epoch"))
    if st.get("state") != "LIVE_INTAKE" or epoch is None or created is None or created < epoch:
        return "PRE_INTAKE"
    labels = (cycle_rec or {}).get("labels") or []
    if not cfg["intake_counted_labels"] or not set(labels) & set(cfg["intake_counted_labels"]):
        return "REPLAY"                                     # uncounted cycle (G35 e)
    if cfg["intake_requires_try1_declared"]:
        active = [n for n, s in cfg["slices"].items() if s["state"] == "active"]
        if not any(r.get("type") == "TRY_DECLARED" and r.get("slice") in active and
                   r.get("try_index") == 1 for r in recs):
            return "PRE_INTAKE"
    kind = _request_kind(req)
    if kind == "regime":
        return "REGIME_ROUTE_OFF"
    ent = _entitlement(recs)
    if ent == "off":
        return "NOT_ENTITLED"
    if ent == "standing":
        return "ADMITTED"                                  # applied without a try (U3 entitlement)
    # untested: this request would spend the policy try
    ended = {(x.get("slice"), x.get("try_index")) for x in recs if x.get("type") == "TRY_ENDED"}
    declared_for = {r.get("request_id") for r in recs if r.get("type") == "TRY_DECLARED"}
    open_try = any(r.get("type") == "TRY_DECLARED" and r.get("request_id") and
                   (r.get("slice"), r.get("try_index")) not in ended for r in recs)
    lim = timedelta(days=cfg["c13_request_min_interval_days"])
    now = now or datetime.now(timezone.utc)
    recent = [r for r in seen if r.get("class") == "ADMITTED" and r.get("kind") == kind and
              parse_utc(r.get("time_utc")) is not None and now - parse_utc(r.get("time_utc")) < lim]
    if open_try or any(r.get("request_id") not in declared_for for r in recent):
        return "DUPLICATE"                                 # one action per request wave (G26)
    if recent:
        return "RATE_LIMITED"                              # OQ-2 limit for try-spending requests
    return "ADMITTED"


def intake_poll(paths, cfg, loop_runs_dir) -> list:
    """Reads <loop_runs>/<cycle>/c13_request_audit_only.json (agents/watcher_loop.py:901), binds
    each by id and sha256, and appends one REQUEST_SEEN line per new request (same sha twice ->
    one line). Returns the new lines.
    [s109p root fix] classified under the committed file as loaded (governed_config)."""
    cfg = governed_config(cfg, where="intake_poll")
    return _intake_poll(paths, cfg, loop_runs_dir)


def _intake_poll(paths, cfg, loop_runs_dir) -> list:
    io = _io()
    root = Path(loop_runs_dir)
    if not root.is_dir():
        return []
    new = []
    for cdir in sorted(p for p in root.iterdir() if p.is_dir()):
        rp = cdir / "c13_request_audit_only.json"
        if not rp.is_file():
            continue
        raw = rp.read_bytes()
        rsha = sha256_bytes(raw)
        with io.journal_lock(paths, timeout_s=cfg["lock_timeout_s"]):
            recs = io.journal_read(paths)
            if any(r.get("type") == "REQUEST_SEEN" and r.get("request_sha256") == rsha for r in recs):
                continue
            try:
                req = json.loads(raw)
            except ValueError:
                req = {}
            if req.get("schema") != C13_REQUEST_SCHEMA:
                cls = "REPLAY"
            else:
                ctx = _read_json_or_none(cdir / "context.json")
                cyc = _read_json_or_none(cdir / "cycle.json")
                cls = classify_request(paths, cfg, recs, req, rsha, ctx, cyc)
            line = {"type": "REQUEST_SEEN", "request_id": req.get("request_id"),
                    "request_sha256": rsha, "class": cls, "kind": _request_kind(req),
                    "path": str(rp), "created_at": req.get("created_at")}
            rec = io.journal_append(paths, line)
            io.append_jsonl_fsync(paths.requests, rec)
        new.append(rec)
    return new


def _read_json_or_none(p):
    try:
        return json.loads(Path(p).read_bytes())
    except (OSError, ValueError):
        return None


# -------------------------------------------------------------------------- service ------
def _apply_module():
    return _unit("agents.walk_forward_gate_apply", "U3")


def after_try(paths, cfg, result, decl):
    """PASS -> calibration check (U2) -> apply_pass (U3). Case R -> entitlement record (U3).
    [s99f P-2] a case R PASS needs the same calibration as a settings PASS before its standing
    entitlement is recorded (U3's retrain_intent is the APPLY lane's).
    [s109p root fix] cadence, due rule, lineage, verdict release and the apply settings come
    from the committed file as loaded (governed_config), and the case from the bound
    declaration.json (_bound_declaration), never from the caller's dicts."""
    cfg = governed_config(cfg, where="after_try")
    decl, why = _bound_declaration(paths, decl)
    if why:
        raise _refuse("DECLARATION_NOT_BOUND", f"after_try: {why}")
    # the verdict is the sealed one: the journal's TRY_ENDED line for this try and the
    # gate_result.json it binds by sha256, never the caller's result dict
    ended = [r for r in _io().journal_read(paths) if r.get("type") == "TRY_ENDED"
             and r.get("slice") == decl["slice"] and r.get("try_index") == decl["try_index"]]
    sealed, ok = None, False
    try:
        if len(ended) == 1:
            data = (_try_dir(paths, decl["slice"], decl["try_index"]) /
                    "gate_result.json").read_bytes()                       # one read
            ok = sha256_bytes(data) == ended[0].get("gate_result_sha256")
            sealed = json.loads(data) if ok else None
            ok = ok and isinstance(sealed, dict)
    except (OSError, ValueError):
        ok = False
    if not ok or not isinstance(result, dict) or sealed.get("verdict") != result.get("_verdict"):
        raise _refuse("RESULT_NOT_BOUND", "after_try: the result is not the try's sealed result "
                                          "(journal TRY_ENDED + gate_result.json)")
    result = dict(result, _verdict=sealed["verdict"], try_ended=ended[0])
    if result["_verdict"] != "PASS" and decl.get("case") != "R":
        return {"applied": False}
    if decl.get("case") == "R":
        v = result["_verdict"]
        if v == "PASS":
            check_promotion_calibration(paths, cfg, decl)
        ap = _apply_module()
        if _masked(cfg):
            # U2's build (D7): under continue_only every non-PASS turns the policy off, so no
            # subtype reaches the record
            decides = v in ("PASS", "FAIL") or cfg["verdict_release"] == "continue_only"
        else:
            # brief §2.1 (default; the journal verdict is four-valued): a PASS or a FAIL decides
            decides = v in ("PASS", "FAIL")
        if decides:
            return {"entitlement": ap.record_entitlement(
                paths, cfg, cadence_draws=cfg["retrain_cadence_draws"],
                trigger_policy=cfg["entitlement_due_rule"], due_rule=cfg["entitlement_due_rule"],
                checkpoint_lineage=cfg["consumer"]["lineage_id"],
                state="standing" if v == "PASS" else "off",
                slice=decl["slice"], try_index=decl["try_index"],
                # [s296a F1] the block lengths the try cut (declaration, checked against the wf
                # cuts by run_try): the entitled cadence is named with what was tested
                block_lengths_tested=(decl.get("retrain") or {}).get("block_lengths_tested"),
                warmup_block_length=((decl.get("retrain") or {}).get("warmup_block") or {}).get("rows"))}
        return {"entitlement": None}
    check_promotion_calibration(paths, cfg, decl)
    return {"apply": _apply_module().apply_pass(paths, cfg, result["try_ended"])}


def _serve_once(paths, cfg):
    io = _io()
    want = "LIVE_INTAKE" if cfg["c13_requests"] == "on" else "SETUP"
    if io.stop_present(paths):
        want = "STOPPED"
    _set_intake_state(paths, cfg, want)
    ws = cfg["consumer"]["workspace"]
    seen = _intake_poll(paths, cfg, Path(ws) / "loop_runs") if ws else []
    for r in seen:
        _log(paths, f"request {r.get('request_id')} recorded {r.get('class')}")
    for r in seen:
        if r.get("class") != "ADMITTED" or r.get("kind") != "retrain":
            continue
        recs = io.journal_read(paths)
        if io.stop_present(paths):                         # rechecked at dequeue (Q6 item 3)
            continue
        if _entitlement(recs) == "standing":
            continue                                       # the loop's entitlement_due governs (U3)
        if cfg["intake_requires_try1_declared"] and not any(
                x.get("type") == "TRY_DECLARED" and x.get("try_index") == 1 for x in recs):
            continue
        try:
            decl = declare_try(paths, cfg, {"schema": CHALLENGER_SCHEMA, "case": "R",
                                            "changes": {}}, request_id=r.get("request_id"))
        except GateError as e:
            _log(paths, f"request {r.get('request_id')}: try refused {getattr(e, 'code', '')}")
            continue
        res = run_try(paths, cfg, decl)
        try:
            after_try(paths, cfg, res, decl)
        except GateError as e:
            _log(paths, f"after try: {getattr(e, 'code', '')}")


def serve(paths, cfg, *, poll_seconds: float, max_cycles: int | None = None) -> int:
    """Holds the instance lock for its life (one service); never the journal lock across a
    child. Reconciles first (U3 reconcile, then open tries).
    [s109p root fix] the whole service runs under the committed file as loaded."""
    require_state_root(cfg)                                 # [s99f] D-STATE
    cfg = governed_config(cfg, where="serve")
    io = _io()
    with io.instance_lock(paths, role="serve"):
        _apply_module().reconcile(paths, cfg)
        seed_inspected(paths, cfg)
        reconcile_open_tries(paths, cfg)
        n = 0
        while max_cycles is None or n < max_cycles:
            _serve_once(paths, cfg)
            n += 1
            if max_cycles is not None and n >= max_cycles:
                break
            time.sleep(poll_seconds)
    return 0


def test_once(paths, cfg, challenger) -> dict:
    """--test: one owner try under the instance lock (declare, run, after).
    [s109p root fix] under the committed file as loaded (governed_config)."""
    require_state_root(cfg)                                 # [s99f] D-STATE
    cfg = governed_config(cfg, where="test_once")
    io = _io()
    with io.instance_lock(paths, role="test"):
        seed_inspected(paths, cfg)
        reconcile_open_tries(paths, cfg)
        decl = declare_try(paths, cfg, challenger)
        res = run_try(paths, cfg, decl)
        post = None
        try:
            post = after_try(paths, cfg, res, decl)
        except GateError as e:
            post = {"refused": getattr(e, "code", ""), "detail": str(e)}
        res["after"] = post
        return res
