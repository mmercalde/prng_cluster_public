#!/usr/bin/env python3
"""
utils/step2_config.py -- Step 2's tuned settings reach Steps 3 and 5 (item 4, first version).

Owner: O1 2026-11-22 ("fix step 2 so that the remaing steps can utilie the data");
scope 2026-11-28 (logs/e2e_session/OWNER_RULING_item4_scope_20261128.txt): Step 3 uses the
seven scorer settings behind the switch step2_apply (default off), Step 5 records the settings
it trained on. The four NN settings are the next piece. Step 6 is not changed here.
Plan: docs/drafts/item4_v1/PLAN_ITEM4_STEP2_REACH_20261128.md section 4 (pieces A0, A, B).
Ported and trimmed from the private WIP snapshot 930fa8b (utils/step2_config.py, Stage 1).

With step2_apply = "off" (the default everywhere) no consumer calls this module and Steps 3
and 5 behave byte for byte as before.

THE PIN FILE (optimal_scorer_config.pin.json) sits beside the flat config. Step 2 writes it only
under `run_scorer_meta_optimizer.sh --step2-config-mode pin`. The flat config keeps exactly
today's shape (study.best_params, indent 2). The pin holds:
  schema_version, config_file,
  config_sha256         sha256 of the flat config's bytes (the config identity),
  study_name, best_trial_number,
  survivors_npz_sha256  sha256 of the survivor NPZ Step 2 tuned on,
  params (the 11 values), search_space (Step 2's ranges at the time, read from
  generate_scorer_jobs.define_search_space, never restated here), producer, inputs,
  digest                sha256 of the canonical JSON of everything above.

STEP 3 (step2_apply on): the job generator calls load_pinned(config, expect_npz=survivors),
which refuses a missing pin, a config whose bytes differ from config_sha256, an NPZ whose
sha256 differs from survivors_npz_sha256, or bad values. Every job then gets one argument,
--scorer-config-json '<the seven scorer keys + config_sha256>' (delivery_json). The worker
checks it (parse_delivery), builds its feature scorer with config_dict= the seven, keeps a
default-settings scorer for the label (W1 is open: do not touch the label), and stamps every row
metadata.step2 = {"config_sha256": ..., "applied": true} (row_record).

STEP 5 (step2_apply on): reads the pin, refuses before fitting if any scored row's
metadata.step2.config_sha256 is absent or differs from the pin's (check_scored_rows), and puts
step5_record() into data_context, so the sidecar carries the config identity and the 11 values.

INPUT BINDING (item 4b, 2026-11-29; Beta X-ITEM4-STEP2 R1 Q2/Q4), on only: every job also
carries --chunk-sha256 (its chunk bytes) and --step2-pin-digest; the worker scores only bytes
that hash to it, rows carry metadata.step2_binding = {pin_digest, chunk_sha256}, the Step 3
aggregate refuses missing, stale or foreign results (check_aggregate) and writes
survivors_with_scores.step2_binding.json, and Step 5 refuses rows whose pin digest is not the
supplied pin's (check_row_bindings). See the section "item 4b binding" below.

OFF-MODE CHUNK BINDING (s81b, 2026-12-03; owner ruling 2026-12-03 11:29, land before run 1
of the Step 0-6 tests), off only: every off job also carries --chunk-sha256 alone (no pin —
off has no Step 2 pin). The worker scores only bytes that hash to it, so a rig holding an
older chunk of the same name (a failed chunk copy used to be ignored, run_step3_full_scoring.sh
off arm) fails the job and the coordinator retries it on localhost. The Step 3 shell drops a
node whose chunk copy fails (as the on arm does), and the Step 3 aggregate (off) refuses
scored rows or a scored seed set that differ from the NPZ (run_step3_full_scoring.sh Phase 5).
See bind_off_chunks / check_off_chunk_arg below.

HISTORY BINDING (item 4c, 2026-11-29; Beta X-ITEM4-STEP2 R2 Q4), on only: every job also
carries the sha256 of the train and holdout files named on the Step 3 CLI; the worker uses
only bytes that hash to them; rows carry metadata.step2_history; the aggregate checks the
train bytes it reads and records both hashes in its sidecar; Step 5 refuses rows with more
than one history of either kind, histories other than the current Step 3 record's, or a
scored file whose sha256 is not that record's aggregate_sha256 (check_step3_handoff).
Fix 2 (Beta X-ITEM4C R1 Q2): Step 3 publishes that record only after its Phase 6 validator
passes (pending_path_for, publish_step3_record: temp file + rename, step3_result = status
validated with the run's paths and digests); Step 5 refuses a record without it.

max_offset is delivered and recorded but has no Step 3 effect today: best_offset is a constant
0 in survivor_scorer.py (Beta X-STEP2-WIRING R1 section 2). Owner O2 parks it; not fixed here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

PIN_SCHEMA = "step2_pin/1"
STEP2_APPLY_MODES = ("off", "on")
STEP2_APPLY_DEFAULT = "off"

# The seven settings the SurvivorScorer constructor reads from config_dict
# (survivor_scorer.py:183-197).
SCORER_KEYS = ("residue_mod_1", "residue_mod_2", "residue_mod_3", "max_offset",
               "temporal_window_size", "temporal_num_windows", "min_confidence_threshold")
# The scorer names features residue_{mod}_*; two equal moduli would collide into one set of
# names, so the three must be distinct and positive.
RESIDUE_KEYS = ("residue_mod_1", "residue_mod_2", "residue_mod_3")
INT_SCORER_KEYS = ("residue_mod_1", "residue_mod_2", "residue_mod_3", "max_offset",
                   "temporal_window_size", "temporal_num_windows")
# Settings that are recorded but change nothing in Step 3 today (see module docstring).
INACTIVE_SCORER_KEYS = ("max_offset",)
ROW_KEY = "step2"   # metadata.step2 on each Step 3 row


class Step2ConfigError(RuntimeError):
    """The Step 2 config, its pin, a delivery or a scored row does not check out."""


# ----------------------------------------------------------------------------- primitives
def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pin_path_for(config_path) -> Path:
    """optimal_scorer_config.json -> optimal_scorer_config.pin.json (same directory)."""
    p = Path(config_path)
    return p.with_name(p.stem + ".pin.json")


def config_bytes(params: Dict[str, Any]) -> bytes:
    """The bytes Step 2 writes for the flat config: json.dump(best.params, f, indent=2)."""
    return json.dumps(params, indent=2).encode()


def check_apply_mode(mode: str) -> str:
    if mode not in STEP2_APPLY_MODES:
        raise Step2ConfigError(f"step2_apply must be one of {STEP2_APPLY_MODES}, got {mode!r}")
    return mode


# ----------------------------------------------------------------------------- values
def check_scorer_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    """The seven scorer keys: all present, ints where the scorer needs ints, a finite float for
    the threshold, three distinct positive moduli, positive window sizes. Returns a copy."""
    if not isinstance(settings, dict):
        raise Step2ConfigError("scorer settings are not a JSON object")
    missing = [k for k in SCORER_KEYS if k not in settings]
    if missing:
        raise Step2ConfigError(f"scorer settings missing: {missing}")
    for k in INT_SCORER_KEYS:
        v = settings[k]
        if isinstance(v, bool) or not isinstance(v, int):
            raise Step2ConfigError(f"{k}={v!r}: expected an int")
    v = settings["min_confidence_threshold"]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise Step2ConfigError(f"min_confidence_threshold={v!r}: expected a finite number")
    mods = [settings[k] for k in RESIDUE_KEYS]
    if any(m <= 0 for m in mods):
        raise Step2ConfigError(f"residue moduli must be positive, got {mods}")
    if len(set(mods)) != len(mods):
        raise Step2ConfigError(f"residue moduli must be distinct, got {mods}")
    for k in ("temporal_window_size", "temporal_num_windows"):
        if settings[k] <= 0:
            raise Step2ConfigError(f"{k}={settings[k]} must be positive")
    if settings["max_offset"] < 0:
        raise Step2ConfigError(f"max_offset={settings['max_offset']} must be >= 0")
    return {k: settings[k] for k in SCORER_KEYS}


class _RecordingTrial:
    """Stands in for an optuna Trial so define_search_space declares its own ranges."""

    def __init__(self):
        self.space: Dict[str, Dict[str, Any]] = {}

    def suggest_int(self, name, low, high, step=1, log=False):
        self.space[name] = {"type": "int", "low": int(low), "high": int(high),
                            "step": int(step), "log": bool(log)}
        return int(low)

    def suggest_float(self, name, low, high, step=None, log=False):
        self.space[name] = {"type": "float", "low": float(low), "high": float(high),
                            "step": step, "log": bool(log)}
        return float(low)

    def suggest_categorical(self, name, choices):
        self.space[name] = {"type": "categorical", "choices": list(choices)}
        return choices[0]


def declared_search_space() -> Dict[str, Dict[str, Any]]:
    """Step 2's ranges as generate_scorer_jobs.define_search_space declares them today."""
    from generate_scorer_jobs import define_search_space
    t = _RecordingTrial()
    define_search_space(t)
    return t.space


def _check_value(name: str, value: Any, spec: Dict[str, Any]) -> None:
    t = spec.get("type")
    if t == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise Step2ConfigError(f"{name}={value!r}: expected an int")
        if not spec["low"] <= value <= spec["high"]:
            raise Step2ConfigError(f"{name}={value} outside [{spec['low']}, {spec['high']}]")
    elif t == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise Step2ConfigError(f"{name}={value!r}: expected a finite number")
        if not spec["low"] <= value <= spec["high"]:
            raise Step2ConfigError(f"{name}={value} outside [{spec['low']}, {spec['high']}]")
    elif t == "categorical":
        if value not in spec["choices"]:
            raise Step2ConfigError(f"{name}={value!r} not one of {spec['choices']}")
    else:
        raise Step2ConfigError(f"{name}: unknown range type {t!r} in the pin")


def check_params(params: Dict[str, Any], space: Dict[str, Any]) -> None:
    """All searched values present, nothing extra, each inside its recorded range, and the
    seven scorer keys pass check_scorer_settings."""
    if not isinstance(params, dict):
        raise Step2ConfigError("params is not a JSON object")
    missing = sorted(set(space) - set(params))
    extra = sorted(set(params) - set(space))
    if missing or extra:
        raise Step2ConfigError(f"params do not match the declared search space: "
                               f"missing {missing}, extra {extra}")
    for name, spec in space.items():
        _check_value(name, params[name], spec)
    check_scorer_settings(params)


# ----------------------------------------------------------------------------- producer
def file_identity(path) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise Step2ConfigError(f"input {p} is missing")
    return {"path": str(p), "realpath": os.path.realpath(p), "sha256": sha256_file(p),
            "size": p.stat().st_size}


def build_pin(params: Dict[str, Any], *, config_file: str, producer: Dict[str, Any],
              inputs: Dict[str, Any], space: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    space = declared_search_space() if space is None else space
    check_params(params, space)
    npz_sha = ((inputs or {}).get("survivors_npz") or {}).get("sha256")
    if not isinstance(npz_sha, str) or len(npz_sha) != 64:
        raise Step2ConfigError("inputs.survivors_npz.sha256 is missing")
    body = {
        "schema_version": PIN_SCHEMA,
        "config_file": Path(config_file).name,
        "config_sha256": sha256_bytes(config_bytes(params)),
        "study_name": producer.get("study_name"),
        "best_trial_number": producer.get("best_trial_number"),
        "survivors_npz_sha256": npz_sha,
        "params": dict(params),
        "search_space": space,
        "producer": producer,
        "inputs": inputs,
    }
    body["digest"] = sha256_bytes(canonical(body))
    return body


def write_config_and_pin(params: Dict[str, Any], config_path, *, producer: Dict[str, Any],
                         inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Write the flat config (unchanged shape) and its pin, each atomically. The pin binds the
    config's bytes, so a crash between the two renames leaves a pair load_pinned refuses."""
    config_path = Path(config_path)
    pin = build_pin(params, config_file=config_path.name, producer=producer, inputs=inputs)
    pin_path = pin_path_for(config_path)
    tmp_c = config_path.with_name(config_path.name + f".tmp.{os.getpid()}")
    tmp_p = pin_path.with_name(pin_path.name + f".tmp.{os.getpid()}")
    tmp_c.write_bytes(config_bytes(params))
    tmp_p.write_bytes(json.dumps(pin, indent=2, sort_keys=True).encode())
    os.replace(tmp_c, config_path)
    os.replace(tmp_p, pin_path)
    return pin


# ----------------------------------------------------------------------------- consumer
@dataclass(frozen=True)
class PinnedConfig:
    config_path: str
    pin_path: str
    pin: Dict[str, Any]
    search_space_matches_current: Optional[bool]

    @property
    def config_sha256(self) -> str:
        return self.pin["config_sha256"]

    @property
    def digest(self) -> str:
        return self.pin["digest"]

    @property
    def params(self) -> Dict[str, Any]:
        return self.pin["params"]

    def scorer_settings(self) -> Dict[str, Any]:
        return {k: self.params[k] for k in SCORER_KEYS}

    def delivery_json(self) -> str:
        """The one argument each Step 3 job receives: the seven keys + config_sha256."""
        d = self.scorer_settings()
        d["config_sha256"] = self.config_sha256
        return canonical(d).decode()

    def step5_record(self) -> Dict[str, Any]:
        """data_context['step2'] in Step 5: the config identity and all 11 values."""
        return {
            "step2_apply": "on",
            "config_sha256": self.config_sha256,
            "pin_digest": self.digest,
            "study_name": self.pin.get("study_name"),
            "best_trial_number": self.pin.get("best_trial_number"),
            "survivors_npz_sha256": self.pin.get("survivors_npz_sha256"),
            "params": dict(self.params),
            "scorer_keys_applied_in_step3": [k for k in SCORER_KEYS if k not in INACTIVE_SCORER_KEYS],
            "scorer_keys_inactive": list(INACTIVE_SCORER_KEYS),
            "nn_keys_applied_in_step5": [],   # piece C (next): the four NN settings
            "search_space_matches_current": self.search_space_matches_current,
        }


def _read_json(path: Path, what: str) -> Any:
    if not path.is_file():
        raise Step2ConfigError(f"{what} {path} is missing")
    try:
        return json.loads(path.read_bytes())
    except (ValueError, UnicodeDecodeError) as e:
        raise Step2ConfigError(f"{what} {path} is not valid JSON: {e}") from e


def load_pinned(config_path, *, expect_npz=None, compare_current_space: bool = True) -> PinnedConfig:
    """Validate a Step 2 config and its pin; with expect_npz, also require the pin's survivor
    NPZ sha256 to equal the file at expect_npz. Raises Step2ConfigError naming the reason."""
    config_path = Path(config_path)
    pin_path = pin_path_for(config_path)
    if not config_path.is_file():
        raise Step2ConfigError(f"Step 2 config {config_path} is missing")
    raw = config_path.read_bytes()
    config = _read_json(config_path, "Step 2 config")
    pin = _read_json(pin_path, "Step 2 pin")
    if not isinstance(pin, dict) or pin.get("schema_version") != PIN_SCHEMA:
        raise Step2ConfigError(f"{pin_path}: unknown schema_version "
                               f"{pin.get('schema_version') if isinstance(pin, dict) else None!r}")
    body = {k: v for k, v in pin.items() if k != "digest"}
    if pin.get("digest") != sha256_bytes(canonical(body)):
        raise Step2ConfigError(f"{pin_path}: digest does not match its contents (edited?)")
    if sha256_bytes(raw) != pin.get("config_sha256"):
        raise Step2ConfigError(f"{config_path} bytes do not match the pin's config_sha256 "
                               f"(a different or edited config)")
    if config != pin.get("params"):
        raise Step2ConfigError(f"{config_path} values differ from the pin's params")
    space = pin.get("search_space")
    if not isinstance(space, dict) or not space:
        raise Step2ConfigError(f"{pin_path}: search_space missing")
    check_params(config, space)
    # Only the survivor NPZ is bound. The pin's inputs also record both history files, but
    # Step 2's objective does not read them (scorer_trial_worker.py main(), args 2+3), so
    # they are recorded, not checked (930fa8b lead answer Q3, 2026-11-24).
    if expect_npz is not None:
        want = pin.get("survivors_npz_sha256")
        if not Path(expect_npz).is_file():
            raise Step2ConfigError(f"survivor NPZ {expect_npz} is missing")
        got = sha256_file(expect_npz)
        if want != got:
            raise Step2ConfigError(f"the pin was made from survivor NPZ {want}, but this run "
                                   f"reads {expect_npz} = {got}")
    matches = None
    if compare_current_space:
        try:
            matches = declared_search_space() == space
        except Exception:                                     # noqa: BLE001 -- report only
            matches = None
    return PinnedConfig(str(config_path), str(pin_path), pin, matches)


def parse_delivery(text: str) -> Dict[str, Any]:
    """Step 3 worker side: validate --scorer-config-json. Returns {settings, config_sha256}."""
    try:
        d = json.loads(text)
    except ValueError as e:
        raise Step2ConfigError(f"--scorer-config-json is not valid JSON: {e}") from e
    if not isinstance(d, dict):
        raise Step2ConfigError("--scorer-config-json is not a JSON object")
    want = set(SCORER_KEYS) | {"config_sha256"}
    if set(d) != want:
        raise Step2ConfigError(f"--scorer-config-json keys must be exactly {sorted(want)}, "
                               f"got {sorted(d)}")
    sha = d["config_sha256"]
    if not isinstance(sha, str) or len(sha) != 64:
        raise Step2ConfigError("--scorer-config-json: config_sha256 missing or malformed")
    return {"settings": check_scorer_settings(d), "config_sha256": sha}


def row_record(delivery: Dict[str, Any]) -> Dict[str, Any]:
    """metadata.step2 on each Step 3 row built with the delivered settings."""
    return {"config_sha256": delivery["config_sha256"], "applied": True}


def check_scored_rows(rows: Iterable[Dict[str, Any]], expect_config_sha256: str) -> int:
    """Every scored row must carry metadata.step2.config_sha256 == expect and applied true."""
    n, bad = 0, []
    for r in rows:
        n += 1
        rec = {}
        if isinstance(r, dict):
            rec = (r.get("metadata") or {}).get(ROW_KEY) or {}
        got = rec.get("config_sha256") if isinstance(rec, dict) else None
        if got != expect_config_sha256 or rec.get("applied") is not True:
            if len(bad) < 3:
                bad.append((r.get("seed") if isinstance(r, dict) else None, got))
            else:
                bad.append(None)
    if n == 0:
        raise Step2ConfigError("no scored rows to check")
    if bad:
        first = bad[0]
        raise Step2ConfigError(
            f"{len(bad)} of {n} scored rows are not from Step 2 config "
            f"{expect_config_sha256[:12]}... (first: seed {first[0]}, "
            f"metadata.{ROW_KEY}.config_sha256 {first[1]!r}); refusing to train on mixed or "
            f"unstamped rows")
    return n


def _row_stamp(r: Any):
    """(stamped, identity) of one row. Unstamped = no metadata.step2 key (today's rows).
    identity = (config_sha256, applied) of a dict stamp, or ('malformed', repr) otherwise."""
    md = r.get("metadata") if isinstance(r, dict) else None
    if not isinstance(md, dict) or ROW_KEY not in md:
        return False, None
    rec = md[ROW_KEY]
    if isinstance(rec, dict):
        return True, (rec.get("config_sha256"), rec.get("applied"))
    return True, ("malformed", repr(rec)[:40])


def check_row_stamps(rows: Iterable[Dict[str, Any]], mode: str) -> Dict[str, int]:
    """[item 4 fix B1] Step 5, both modes, before any fitting: the rows must be all unstamped
    or all stamped with one config identity; under mode 'off' no row may carry a stamp
    (Step 3 writes metadata.step2 only under on, full_scoring_worker.py:718-721). Raises
    Step2ConfigError naming the reason. Returns {rows, stamped, unstamped}."""
    n = stamped = 0
    idents: Dict[Any, Any] = {}           # identity -> first seed seen with it
    first_unstamped = None
    for r in rows:
        n += 1
        s, ident = _row_stamp(r)
        seed = r.get("seed") if isinstance(r, dict) else None
        if not s:
            if first_unstamped is None:
                first_unstamped = seed
        else:
            stamped += 1
            if ident not in idents:
                idents[ident] = seed
        if len(idents) > 1:
            (a, sa), (b, sb) = list(idents.items())[:2]
            raise Step2ConfigError(
                f"the rows carry more than one Step 2 config identity "
                f"({a[0]!r} at seed {sa}, {b[0]!r} at seed {sb}); refusing to train on "
                f"rows scored under different configs")
        if stamped and first_unstamped is not None:
            raise Step2ConfigError(
                f"the rows mix stamped (metadata.{ROW_KEY}) and unstamped rows (first "
                f"unstamped: seed {first_unstamped}; first stamped: seed "
                f"{next(iter(idents.values()))}); refusing to train on mixed rows")
    # after the full scan, so a file with two configs or a mix names that reason in both modes
    if stamped and mode != "on":
        (ident, seed), = idents.items()
        raise Step2ConfigError(
            f"all {n} rows carry metadata.{ROW_KEY} (config_sha256 {ident[0]!r}, applied "
            f"{ident[1]!r}, first at seed {seed}): they were scored by Step 3 with Step 2 "
            f"settings, but this Step 5 run has --step2-apply off; pass --step2-apply on "
            f"(with the matching --step2-config) to train on them")
    return {"rows": n, "stamped": stamped, "unstamped": n - stamped}


# ----------------------------------------------------------------------------- item 4b binding
# [item 4b, 2026-11-29; Beta X-ITEM4-STEP2 R1 Q2/Q4] step2_apply on. [s81b, 2026-12-03] off
# carries only the chunk part: every off job carries CHUNK_ARG alone (bind_off_chunks) and the
# worker refuses other bytes (check_off_chunk_arg); off rows stay unstamped.
#   B1 chunk binding: each on job carries the sha256 of the chunk bytes it was generated with
#      (CHUNK_ARG); the worker scores only bytes that hash to it, else it refuses (no rows).
#      The Step 3 aggregate (on) accepts a chunk's rows only if they carry the job's chunk
#      sha256 and the chunk's seeds.
#   B2 pin binding: each on job carries the pin digest (PIN_ARG); every row records it under
#      metadata.step2_binding; Step 5 (on) refuses rows whose pin digest is not the supplied
#      pin's, even when the config bytes are equal (recorded N1).
# The binding sits in its own row key, so metadata.step2 keeps exactly its item-4 shape.
BINDING_KEY = "step2_binding"     # metadata.step2_binding on each on row
CHUNK_ARG = "--chunk-sha256"
PIN_ARG = "--step2-pin-digest"
AGGREGATE_SIDECAR_SUFFIX = ".step2_binding.json"
AGGREGATE_SCHEMA = "step2_binding/1"


def _is_hex64(v: Any) -> bool:
    return (isinstance(v, str) and len(v) == 64
            and all(c in "0123456789abcdef" for c in v))


def bind_jobs(jobs: List[Dict[str, Any]], pin_digest: str) -> None:
    """Generator side (on): give each job the sha256 of its chunk file as written and the pin
    digest, as worker args and as job fields. Raises Step2ConfigError if a chunk is missing."""
    if not _is_hex64(pin_digest):
        raise Step2ConfigError(f"pin digest {pin_digest!r} malformed")
    for j in jobs:
        cf = j.get("chunk_file")
        if not cf or not Path(cf).is_file():
            raise Step2ConfigError(f"{j.get('job_id')}: chunk file {cf!r} missing")
        h = sha256_file(cf)
        j["args"] = list(j["args"]) + [CHUNK_ARG, h, PIN_ARG, pin_digest]
        j["chunk_sha256"] = h
        j["step2_pin_digest"] = pin_digest


def check_binding_args(chunk_sha256: Any, pin_digest: Any) -> Dict[str, str]:
    """Worker side (on): both binding args present and well formed."""
    if not _is_hex64(chunk_sha256):
        raise Step2ConfigError(f"{CHUNK_ARG} missing or malformed ({chunk_sha256!r}); an on job "
                               f"must name the chunk bytes it was generated with")
    if not _is_hex64(pin_digest):
        raise Step2ConfigError(f"{PIN_ARG} missing or malformed ({pin_digest!r})")
    return {"chunk_sha256": chunk_sha256, "pin_digest": pin_digest}


def bind_off_chunks(jobs: List[Dict[str, Any]]) -> None:
    """Generator side (off, s81b): give each job the sha256 of its chunk file as written, as a
    worker arg and as a job field (no pin — an off run has no Step 2 pin). Raises
    Step2ConfigError if a chunk is missing."""
    for j in jobs:
        cf = j.get("chunk_file")
        if not cf or not Path(cf).is_file():
            raise Step2ConfigError(f"{j.get('job_id')}: chunk file {cf!r} missing")
        h = sha256_file(cf)
        j["args"] = list(j["args"]) + [CHUNK_ARG, h]
        j["chunk_sha256"] = h


def check_off_chunk_arg(chunk_sha256: Any, pin_digest: Any) -> Dict[str, str]:
    """Worker side (off, s81b): --chunk-sha256 present and well formed; --step2-pin-digest is
    refused without a Step 2 delivery (a half-bound job cannot run)."""
    if pin_digest is not None:
        raise Step2ConfigError(f"{PIN_ARG} given without --scorer-config-json (an off job "
                               f"carries only {CHUNK_ARG})")
    if not _is_hex64(chunk_sha256):
        raise Step2ConfigError(f"{CHUNK_ARG} missing or malformed ({chunk_sha256!r})")
    return {"chunk_sha256": chunk_sha256}


def verify_chunk_bytes(data: bytes, binding: Dict[str, str], path: Any = "") -> None:
    """Worker side (on and off): the bytes read are the bytes the job was generated with."""
    got = sha256_bytes(data)
    if got != binding["chunk_sha256"]:
        raise Step2ConfigError(f"chunk {path} sha256 {got} != the job's {CHUNK_ARG} "
                               f"{binding['chunk_sha256']} (a stale or other generation's "
                               f"chunk); refusing to score it")


def binding_record(binding: Dict[str, str]) -> Dict[str, str]:
    """metadata.step2_binding on each on row."""
    return {"pin_digest": binding["pin_digest"], "chunk_sha256": binding["chunk_sha256"]}


def check_row_bindings(rows: Iterable[Dict[str, Any]], expect_pin_digest: str) -> Dict[str, Any]:
    """Step 5 side (on): every row carries metadata.step2_binding with the supplied pin's
    digest and a well-formed chunk sha256. Returns {rows, chunks}."""
    n, bad, chunks = 0, [], set()
    for r in rows:
        n += 1
        md = r.get("metadata") if isinstance(r, dict) else None
        rec = md.get(BINDING_KEY) if isinstance(md, dict) else None
        pd = rec.get("pin_digest") if isinstance(rec, dict) else None
        ch = rec.get("chunk_sha256") if isinstance(rec, dict) else None
        if pd != expect_pin_digest or not _is_hex64(ch):
            if not bad:
                bad.append((r.get("seed") if isinstance(r, dict) else None, pd))
            else:
                bad.append(None)
        else:
            chunks.add(ch)
    if n == 0:
        raise Step2ConfigError("no scored rows to check")
    if bad:
        seed, pd = bad[0]
        raise Step2ConfigError(
            f"{len(bad)} of {n} scored rows are not bound to the supplied pin digest "
            f"{expect_pin_digest[:12]}... (first: seed {seed}, metadata.{BINDING_KEY}.pin_digest "
            f"{pd!r}); refusing to credit this pin with rows from another pin or chunk")
    return {"rows": n, "chunks": len(chunks)}


def check_aggregate(jobs: List[Dict[str, Any]], results_dir) -> Dict[str, Any]:
    """Step 3 aggregate side (on), before survivors_with_scores.json is written. For each job:
    its result file is present; its local chunk file still hashes to the job's chunk sha256;
    every row carries metadata.step2_binding = the job's {pin_digest, chunk_sha256}; the rows'
    seeds are the chunk's seeds. One pin digest across all jobs; no result file that is not a
    job's. Returns the summary the aggregate sidecar records."""
    results_dir = Path(results_dir)
    if not jobs:
        raise Step2ConfigError("scoring_jobs.json holds no jobs")
    pins = {j.get("step2_pin_digest") for j in jobs}
    if len(pins) != 1 or not _is_hex64(next(iter(pins))):
        raise Step2ConfigError(f"the jobs carry {len(pins)} pin digests ({sorted(map(str, pins))[:2]}); "
                               f"an on run needs exactly one")
    pin = next(iter(pins))
    want_files, out = set(), []
    for j in jobs:
        jid = j.get("job_id")
        ch = j.get("chunk_sha256")
        a = list(j.get("args") or [])
        if not _is_hex64(ch) or CHUNK_ARG not in a or a[a.index(CHUNK_ARG) + 1] != ch \
                or PIN_ARG not in a or a[a.index(PIN_ARG) + 1] != pin:
            raise Step2ConfigError(f"{jid}: job not bound (chunk_sha256 / {CHUNK_ARG} / {PIN_ARG})")
        cf = Path(j.get("chunk_file") or "")
        if not cf.is_file():
            raise Step2ConfigError(f"{jid}: local chunk {cf} missing")
        cbytes = cf.read_bytes()
        if sha256_bytes(cbytes) != ch:
            raise Step2ConfigError(f"{jid}: local chunk {cf} no longer hashes to the job's "
                                   f"chunk_sha256 {ch[:12]}...")
        chunk = json.loads(cbytes)
        want_seeds = sorted(int(s["seed"] if isinstance(s, dict) else s) for s in chunk)
        name = Path(j.get("expected_output") or "").name
        want_files.add(name)
        rf = results_dir / name
        if not rf.is_file():
            raise Step2ConfigError(f"{jid}: result {rf} missing (the worker refused or failed); "
                                   f"refusing a partial aggregate")
        try:
            rows = json.loads(rf.read_bytes())
        except ValueError as e:
            raise Step2ConfigError(f"{jid}: result {rf} is not JSON: {e}") from e
        if not isinstance(rows, list):
            raise Step2ConfigError(f"{jid}: result {rf} is not a list")
        want_rec = {"pin_digest": pin, "chunk_sha256": ch}
        for r in rows:
            md = r.get("metadata") if isinstance(r, dict) else None
            rec = md.get(BINDING_KEY) if isinstance(md, dict) else None
            if rec != want_rec:
                raise Step2ConfigError(
                    f"{jid}: row seed {r.get('seed') if isinstance(r, dict) else None} carries "
                    f"metadata.{BINDING_KEY} {rec!r}, not this job's chunk {ch[:12]}... / pin "
                    f"{pin[:12]}... (a stale or other generation's result)")
        got_seeds = sorted(int(r["seed"]) for r in rows if isinstance(r, dict) and "seed" in r)
        if got_seeds != want_seeds:
            raise Step2ConfigError(f"{jid}: result seeds ({len(got_seeds)}) are not the chunk's "
                                   f"seeds ({len(want_seeds)})")
        out.append({"job_id": jid, "chunk_sha256": ch, "rows": len(rows)})
    extra = sorted(p.name for p in results_dir.glob("chunk_*.json") if p.name not in want_files)
    if extra:
        raise Step2ConfigError(f"result files that are no job's: {extra[:3]}; refusing to mix them in")
    return {"schema_version": AGGREGATE_SCHEMA, "pin_digest": pin, "jobs": len(jobs),
            "rows": sum(c["rows"] for c in out), "chunks": out}


# ----------------------------------------------------------------------------- item 4c history
# [item 4c, 2026-11-29; Beta X-ITEM4-STEP2 R2 Q4] step2_apply on only. Off jobs carry none of
# this and no off code path calls it.
#   The generator hashes the train and holdout files named on the CLI; every on job carries
#   TRAIN_ARG / HOLDOUT_ARG. The worker hashes the bytes it parses and refuses (no rows) on a
#   mismatch or a missing value. Rows carry metadata.step2_history = both hashes. The Step 3
#   aggregate checks the TRAIN_HISTORY bytes it reads and the rows, and its sidecar records
#   both hashes. Step 5 (on) needs one value of each across rows, equal to the current Step 3
#   sidecar's, and the scored file's sha256 equal to the sidecar's aggregate_sha256.
HISTORY_KEY = "step2_history"     # metadata.step2_history on each on row
TRAIN_ARG = "--train-history-sha256"
HOLDOUT_ARG = "--holdout-history-sha256"
HIST_FIELDS = (("train", "train_history_sha256", TRAIN_ARG),
               ("holdout", "holdout_history_sha256", HOLDOUT_ARG))


def sidecar_path_for(scored_path) -> Path:
    """survivors_with_scores.json -> survivors_with_scores.step2_binding.json (the name the
    Step 3 aggregate writes, run_step3_full_scoring.sh)."""
    p = Path(scored_path)
    return p.with_name(p.stem + AGGREGATE_SIDECAR_SUFFIX)


# [item 4c fix 2, F2; Beta X-ITEM4C R1 Q2] the record is published only after Step 3's
# Phase 6 output validator accepts the aggregate. Phase 5 writes it under PENDING_SUFFIX;
# publish_step3_record() adds step3_result and renames it into place (same dir, atomic).
PENDING_SUFFIX = ".pending"
STEP3_RESULT_KEY = "step3_result"
STEP3_VALIDATED = "validated"


def pending_path_for(scored_path) -> Path:
    """survivors_with_scores.json -> survivors_with_scores.step2_binding.json.pending"""
    s = sidecar_path_for(scored_path)
    return s.with_name(s.name + PENDING_SUFFIX)


def publish_step3_record(scored_path) -> Dict[str, Any]:
    """Step 3 shell, on, after Phase 6 passed: read the pending record, check that the scored
    file still hashes to its aggregate_sha256, add step3_result (status validated, the run's
    artifact paths and digests), write a temp file in the record's dir, fsync, rename it onto
    the record name, then drop the pending file. A failure before the rename publishes nothing."""
    scored = Path(scored_path)
    pend, final = pending_path_for(scored), sidecar_path_for(scored)
    if not pend.is_file():
        raise Step2ConfigError(f"no pending Step 3 record {pend} (Phase 5 writes it under on)")
    rec = json.loads(pend.read_bytes())
    if not isinstance(rec, dict):
        raise Step2ConfigError(f"the pending Step 3 record {pend} is not an object")
    got = sha256_file(scored)
    if not _is_hex64(rec.get("aggregate_sha256")) or got != rec.get("aggregate_sha256"):
        raise Step2ConfigError(f"the scored file {scored} sha256 {got[:12]}... is not the pending "
                               f"record's aggregate_sha256 {str(rec.get('aggregate_sha256'))[:12]}...; "
                               f"not publishing")
    rec[STEP3_RESULT_KEY] = {
        "status": STEP3_VALIDATED,
        "validator": "run_step3_full_scoring.sh Phase 6",
        "aggregate_file": str(scored.resolve()),
        "aggregate_sha256": got,
        "record_file": str(final.resolve()),
        "results_dir": rec.get("results_dir"),
        "scoring_jobs_sha256": rec.get("scoring_jobs_sha256"),
        "train_history_sha256": rec.get("train_history_sha256"),
        "holdout_history_sha256": rec.get("holdout_history_sha256"),
        "pin_digest": rec.get("pin_digest"),
    }
    data = (json.dumps(rec, indent=2, sort_keys=True) + "\n").encode()
    tmp = final.with_name(f".{final.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, final)
    finally:
        if tmp.exists():
            tmp.unlink()
    # published: the run is a success from here on. A pending file that cannot be removed is
    # harmless (Step 5 never reads it; the next on run removes it first), so no error now.
    try:
        pend.unlink()
    except OSError:
        pass
    return rec


# [item 4c fix 3; attack s12t B-1] under on the CLI-named histories are copied to, and read
# from, an on-only dir inside the Step 3 ramdisk: <ramdisk>/ON_HISTORY_DIR/<key>/<basename>,
# key = "<train sha256>_<holdout sha256>". An on run never writes the default names that the
# preload loads and the off jobs read (generate_step3_scoring_jobs.py /dev/shm/prng/step3/<name>),
# so an off run that the preload does not reload (ramdisk_preload.sh:106 headroom skip; :136,
# :148-150 WATCHER-managed incomplete remote copy) still reads what it read at d1dfa3f.
ON_HISTORY_DIR = "step2_on_history"


def on_history_subdir(shas: Dict[str, str]) -> str:
    """The on-only dir (relative to the Step 3 ramdisk) for one train + holdout pair."""
    for _which, field, _arg in HIST_FIELDS:
        if not _is_hex64(shas.get(field)):
            raise Step2ConfigError(f"{field} missing or malformed ({shas.get(field)!r})")
    return f"{ON_HISTORY_DIR}/{shas['train_history_sha256']}_{shas['holdout_history_sha256']}"


def on_history_layout(jobs: List[Dict[str, Any]]) -> Dict[str, str]:
    """Step 3 shell side (on), before any history copy: every job names its train and holdout
    files inside the on-only dir keyed by the job's own history hashes, all jobs alike. Returns
    {"subdir": <ON_HISTORY_DIR/key>, "train": <basename>, "holdout": <basename>}."""
    if not jobs:
        raise Step2ConfigError("no jobs")
    want = None
    for j in jobs:
        sub = on_history_subdir({field: j.get(field) for _w, field, _a in HIST_FIELDS})
        got = {"subdir": sub}
        a = list(j.get("args") or [])
        for which, _field, _arg in HIST_FIELDS:
            flag = f"--{which}-history"
            if a.count(flag) != 1:
                raise Step2ConfigError(f"{j.get('job_id')}: {flag} given {a.count(flag)} times")
            p = Path(a[a.index(flag) + 1])
            if p.parent.name != sub.split("/", 1)[1] or p.parent.parent.name != ON_HISTORY_DIR:
                raise Step2ConfigError(f"{j.get('job_id')}: {flag} {p} is not in the on-only "
                                       f"history dir {sub}")
            got[which] = p.name
        if want is None:
            want = got
        elif got != want:
            raise Step2ConfigError(f"{j.get('job_id')}: history layout {got} differs from the "
                                   f"first job's {want}")
    return want


def bind_history(jobs: List[Dict[str, Any]], train_path, holdout_path) -> Dict[str, str]:
    """Generator side (on): the sha256 of the train and holdout files named on the CLI, as
    worker args and job fields on every job. Refuses a missing file, and two different files
    with one basename (the jobs name both by basename under one ramdisk dir).
    [item 4c fix 3] Each job's --train-history / --holdout-history path moves from
    <ramdisk>/<basename> to <ramdisk>/<on_history_subdir>/<basename>; the Step 3 shell copies
    the CLI files there (never over the default names an off run reads)."""
    paths = {"train": train_path, "holdout": holdout_path}
    shas = {}
    for which, field, _arg in HIST_FIELDS:
        p = paths[which]
        if not p or not Path(p).is_file():
            raise Step2ConfigError(f"{which} history {p!r} missing; an on run binds both files")
        shas[field] = sha256_file(p)
    if Path(train_path).name == Path(holdout_path).name and \
            shas["train_history_sha256"] != shas["holdout_history_sha256"]:
        raise Step2ConfigError(f"train and holdout history share the basename "
                               f"{Path(train_path).name!r} but differ; the jobs would read one "
                               f"file for both")
    sub = on_history_subdir(shas)                                 # [item 4c fix 3]
    for j in jobs:
        a = list(j["args"])
        for which, _field, _arg in HIST_FIELDS:
            i = a.index(f"--{which}-history") + 1
            p = Path(a[i])
            a[i] = str(p.parent / sub / p.name)
        for _which, field, arg in HIST_FIELDS:
            a += [arg, shas[field]]
            j[field] = shas[field]
        j["args"] = a
    return shas


def check_history_args(train_sha: Any, holdout_sha: Any) -> Dict[str, str]:
    """Worker side (on): both history hashes present and well formed."""
    for v, arg in ((train_sha, TRAIN_ARG), (holdout_sha, HOLDOUT_ARG)):
        if not _is_hex64(v):
            raise Step2ConfigError(f"{arg} missing or malformed ({v!r}); an on job must name "
                                   f"the history bytes it was generated with")
    return {"train_history_sha256": train_sha, "holdout_history_sha256": holdout_sha}


def read_verified_history(path, want_sha: str, which: str) -> bytes:
    """Worker and aggregate side (on): read the file once; its bytes must hash to want_sha.
    The caller parses the returned bytes, so what is checked is what is used."""
    with open(path, "rb") as f:
        data = f.read()
    got = sha256_bytes(data)
    if got != want_sha:
        raise Step2ConfigError(f"{which} history {path} sha256 {got} != the job's {want_sha} "
                               f"(a stale or other file under that name); refusing to use it")
    return data


def check_aggregate_history(jobs: List[Dict[str, Any]], results_dir,
                            train_bytes: bytes) -> Dict[str, str]:
    """Step 3 aggregate side (on), after check_aggregate: one train and one holdout hash
    across the jobs (field = arg); the TRAIN_HISTORY bytes the aggregate reads hash to the
    train hash; every row carries metadata.step2_history = both. Returns both hashes."""
    results_dir = Path(results_dir)
    want = {}
    for which, field, arg in HIST_FIELDS:
        vals = set()
        for j in jobs:
            a = list(j.get("args") or [])
            v = a[a.index(arg) + 1] if arg in a else None
            if v != j.get(field) or not _is_hex64(v):
                raise Step2ConfigError(f"{j.get('job_id')}: job not bound to its {which} history ({arg})")
            vals.add(v)
        if len(vals) != 1:
            raise Step2ConfigError(f"the jobs carry {len(vals)} {which} history hashes; an on run needs one")
        want[field] = vals.pop()
    got = sha256_bytes(train_bytes)
    if got != want["train_history_sha256"]:
        raise Step2ConfigError(f"the train history the aggregate reads (TRAIN_HISTORY) has sha256 "
                               f"{got}, not the jobs' {want['train_history_sha256']}; refusing to "
                               f"compute global features from other bytes")
    for j in jobs:
        rf = results_dir / Path(j.get("expected_output") or "").name
        for r in json.loads(rf.read_bytes()):
            md = r.get("metadata") if isinstance(r, dict) else None
            rec = md.get(HISTORY_KEY) if isinstance(md, dict) else None
            if rec != want:
                raise Step2ConfigError(f"{j.get('job_id')}: row seed "
                                       f"{r.get('seed') if isinstance(r, dict) else None} carries "
                                       f"metadata.{HISTORY_KEY} {rec!r}, not the jobs' history hashes")
    return want


def check_step3_handoff(rows: Iterable[Dict[str, Any]], scored_path, sidecar_path) -> Dict[str, Any]:
    """Step 5 side (on): every row carries metadata.step2_history; one train and one holdout
    hash across rows; the sidecar carries step3_result.status validated for its aggregate
    ([item 4c fix 2]: published after Step 3's Phase 6 passed); both hashes equal the current
    Step 3 sidecar's; the scored file's sha256 equals the sidecar's aggregate_sha256. Returns
    the record for data_context."""
    n, seen = 0, {"train_history_sha256": {}, "holdout_history_sha256": {}}
    for r in rows:
        n += 1
        md = r.get("metadata") if isinstance(r, dict) else None
        rec = md.get(HISTORY_KEY) if isinstance(md, dict) else None
        seed = r.get("seed") if isinstance(r, dict) else None
        for which, field, _arg in HIST_FIELDS:
            v = rec.get(field) if isinstance(rec, dict) else None
            if not _is_hex64(v):
                raise Step2ConfigError(f"row seed {seed} has no metadata.{HISTORY_KEY}.{field}; "
                                       f"refusing rows not bound to their {which} history")
            seen[field].setdefault(v, seed)
            if len(seen[field]) > 1:
                (a, sa), (b, sb) = list(seen[field].items())[:2]
                raise Step2ConfigError(f"the rows carry more than one {which} history ({a[:12]}... "
                                       f"at seed {sa}, {b[:12]}... at seed {sb}); refusing rows "
                                       f"scored against different {which} files")
    if n == 0:
        raise Step2ConfigError("no scored rows to check")
    rows_h = {f: next(iter(v)) for f, v in seen.items()}
    sidecar_path = Path(sidecar_path)
    if not sidecar_path.is_file():
        raise Step2ConfigError(f"the Step 3 binding record {sidecar_path} is missing (Step 3 on "
                               f"writes it last; a refused or unfinished Step 3 leaves none)")
    side = json.loads(sidecar_path.read_bytes())
    if not isinstance(side, dict):
        raise Step2ConfigError(f"the Step 3 binding record {sidecar_path} is not an object")
    # [item 4c fix 2, F2] only a record published after Step 3's Phase 6 passed
    res = side.get(STEP3_RESULT_KEY)
    if not isinstance(res, dict) or res.get("status") != STEP3_VALIDATED \
            or res.get("aggregate_sha256") != side.get("aggregate_sha256"):
        raise Step2ConfigError(f"the Step 3 binding record {sidecar_path} has no "
                               f"{STEP3_RESULT_KEY}.status {STEP3_VALIDATED!r} for its aggregate "
                               f"(Step 3 publishes it only after Phase 6 accepts the output); "
                               f"refusing a Step 3 result that was not validated")
    for which, field, _arg in HIST_FIELDS:
        if side.get(field) != rows_h[field]:
            raise Step2ConfigError(f"the rows' {which} history {rows_h[field][:12]}... is not the "
                                   f"current Step 3 run's ({str(side.get(field))[:12]}..., "
                                   f"{sidecar_path}); refusing rows scored against another "
                                   f"{which} file")
    got = sha256_file(scored_path)
    if not _is_hex64(side.get("aggregate_sha256")) or got != side.get("aggregate_sha256"):
        raise Step2ConfigError(f"the scored file {scored_path} sha256 {got[:12]}... is not the "
                               f"current Step 3 aggregate_sha256 "
                               f"{str(side.get('aggregate_sha256'))[:12]}... ({sidecar_path}); "
                               f"refusing to train on another scored file")
    return {"rows_train_history_sha256": rows_h["train_history_sha256"],
            "rows_holdout_history_sha256": rows_h["holdout_history_sha256"],
            "step3_aggregate_sha256": got, "step3_binding_record": str(sidecar_path)}


def iter_rows(path) -> Iterable[Dict[str, Any]]:
    """Stream a survivors_with_scores.json list (ijson if present, else json)."""
    try:
        import ijson
    except ImportError:
        ijson = None
    if ijson is None:
        with open(path, "rb") as f:
            yield from json.load(f)
        return
    # [B150 r2 s475a] ijson refuses NaN/Infinity tokens; json.load reads them. On an ijson parse error the rows not
    # yet given are read with json.load, so both read paths give the row checks the same rows
    given = 0
    try:
        with open(path, "rb") as f:
            for row in ijson.items(f, "item", use_float=True):
                given += 1
                yield row
        return
    except (ValueError, ijson.JSONError):
        pass
    with open(path, "rb") as f:
        data = json.load(f)
    if isinstance(data, list):
        yield from data[given:]


# ----------------------------------------------------------------------------- CLI
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Check a pinned Step 2 config (read only).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="validate config + pin; print the identity")
    c.add_argument("--config", required=True)
    c.add_argument("--expect-npz", default=None)
    r = sub.add_parser("check-rows", help="validate scored rows against the pin")
    r.add_argument("--config", required=True)
    r.add_argument("--rows", required=True)
    r.add_argument("--expect-npz", default=None)
    a = ap.parse_args(argv)
    try:
        p = load_pinned(a.config, expect_npz=a.expect_npz)
        out = {"config_sha256": p.config_sha256, "pin_digest": p.digest,
               "search_space_matches_current": p.search_space_matches_current}
        if a.cmd == "check-rows":
            out["rows_checked"] = check_scored_rows(iter_rows(a.rows), p.config_sha256)
    except Step2ConfigError as e:
        print(f"STEP2 CONFIG REFUSED: {e}", file=sys.stderr)
        return 3
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
