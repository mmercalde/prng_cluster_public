#!/usr/bin/env python3
"""
Chapter 13 Diagnostics Engine — Phase 2
Compares predictions to reality and generates structured diagnostics

RESPONSIBILITIES:
1. Compare Step 6 predictions against actual draw outcome
2. Compute confidence calibration metrics
3. Track survivor performance (hits, decays, reinforcements)
4. Detect feature drift and pipeline health issues
5. Generate summary flags and recommended actions
6. Archive diagnostics history

VERSION: 1.0.0
DATE: 2026-01-12
DEPENDS ON: prediction_pool.json, lottery_history.json, survivors_with_scores.json, watcher_policies.json

INPUTS (Read-Only):
- prediction_pool.json (Step 6) — Predictions to validate
- confidence_map.json (Step 6) — Confidence scores
- lottery_history.json — Ground truth with latest draw
- best_model.meta.json (Step 5) — Model provenance
- survivors_with_scores.json (Step 3) — Current survivor state
- watcher_policies.json — Thresholds for flags

OUTPUTS:
- post_draw_diagnostics.json — Current run diagnostics
- diagnostics_history/<timestamp>_diagnostics.json — Archived copy
"""

import argparse
import contextlib
import fcntl
import hashlib
import io
import json
import os
import shutil
import stat
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from statistics import mean, median, stdev
from collections import Counter

# =============================================================================
# CONFIGURATION
# =============================================================================

SCHEMA_VERSION = "1.0.0"

# Default file paths
DEFAULT_PREDICTION_POOL = "prediction_pool.json"
DEFAULT_CONFIDENCE_MAP = "confidence_map.json"
DEFAULT_LOTTERY_HISTORY = "lottery_history.json"
DEFAULT_MODEL_META = "best_model.meta.json"
DEFAULT_SURVIVORS = "survivors_with_scores.json"
DEFAULT_POLICIES = "watcher_policies.json"
DEFAULT_OUTPUT = "post_draw_diagnostics.json"
DEFAULT_HISTORY_DIR = "diagnostics_history"

# Phase 9A: Selfplay telemetry
LEARNING_TELEMETRY_FILE = "telemetry/learning_health_latest.json"

# Previous diagnostics for comparison
PREVIOUS_DIAGNOSTICS = ".previous_diagnostics.json"
# How often this process has replaced that file: the daemon's proof that its cycle counted the draw
PREVIOUS_SAVES = [0]

# [grading link 2026-11-28] where the graded pool comes from. 'legacy' (default) = today's
# prediction_pool.json + lottery_history.json draws[-1], unchanged. 'sealed' = Step 6's sealed
# tfm.e2e.pool.v1 ledger graded by pool_contract against the pointer-named dataset version.
POOL_SOURCES = ("legacy", "sealed")
DEFAULT_DATASET_POINTER = "daily3_current.json"
DEFAULT_SEALED_LEDGER = "predictions/sealed_pools.jsonl"
DEFAULT_POOL_GRADES = "predictions/pool_grades.jsonl"
# [grading fix 4, F1] when each outcome first became known to TFM (written by the intake when it
# first reads a draw, before release); a live grade without an entry for its target is unproven
DEFAULT_OUTCOME_KNOWN = "predictions/outcome_known.jsonl"
# B133 fix round 4 (owner 2026-12-20 1:05 PM, item 1, F5): prediction_validation's grade_state when
# the due answer is unsettled on this grading version and the grade found elsewhere is a hit
GRADE_STATE_UNSETTLED = "UNSETTLED"


# =============================================================================
# DATA LOADING
# =============================================================================

def _text_mode_str(raw: bytes) -> str:
    """[hash policy B10, fix A1] Decode bytes exactly as open(path, 'r') did (locale encoding, strict
    errors, universal newlines), so the files that loaded or failed before the hash still do."""
    return io.TextIOWrapper(io.BytesIO(raw)).read()


def look_up(path: str) -> Optional[os.stat_result]:
    """Look a file up. None only when nothing has that name; a look that fails for any other reason
    raises and names the file (os.path.exists would call the file absent)."""
    try:
        return os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as e:
        raise OSError(f"looking up {os.path.abspath(path)} failed ({type(e).__name__}: {e}), so it is "
                      f"not known whether it is there. If this happens again, fix the permission or the "
                      f"disk fault") from e


# A running daemon may still try the draw itself, so there its own next line says what to do
RUN_AGAIN = "then run the same command again; in a running daemon, do only what its next line says"


@contextlib.contextmanager
def storage(path: str, then: str = f"Fix the permission or the disk fault, {RUN_AGAIN}",
            broken: Optional[str] = None):
    """A storage error in the block still stops the run; its message names the file and says what a
    person does. The kind of error stays the same, so exit codes do too. `broken` is given where the
    block reads the file: what a person does when its content is cut short or damaged."""
    try:
        yield
    except OSError as e:
        why = e.__cause__ or e         # look_up's own cause
        raise type(e)(f"{os.path.abspath(path)} cannot be used: {type(why).__name__}: {why}. {then}") from why
    except (ValueError, TypeError) as e:
        if broken is None:
            raise
        raise ValueError(f"{os.path.abspath(path)} cannot be used, it is cut short or damaged: "
                         f"{type(e).__name__}: {e}. {broken}") from e


PUT_BACK = f"Put back a good copy, or have it written again, {RUN_AGAIN}"


def load_json_safe(path: str, default: Any = None, sha_sink: Optional[Dict[str, Any]] = None, pairs=None) -> Any:
    """Load JSON file with graceful fallback.

    [hash policy B10] sha_sink, when given, gets sha_sink[path] = sha256 of the bytes parsed
    (None when the file is absent and the default is used)."""
    with storage(path):
        there = os.path.exists(path) if default is not None else look_up(path)
        if there:
            with open(path, 'rb') as f:
                raw = f.read()
    if not there:
        if default is not None:
            if sha_sink is not None:
                sha_sink[path] = None
            return default
        raise FileNotFoundError(f"Required file not found: {path}")
    
    with storage(path, broken=PUT_BACK):
        data = json.loads(_text_mode_str(raw), object_pairs_hook=pairs)
    if sha_sink is not None:
        sha_sink[path] = hashlib.sha256(raw).hexdigest()
    return data



def load_learning_telemetry(path: str = LEARNING_TELEMETRY_FILE,
                            sha_sink: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """
    Load selfplay learning telemetry (Phase 9A).
    
    Returns None if file doesn't exist (selfplay not yet run).
    Telemetry is OBSERVATIONAL ONLY - does not affect decisions.
    """
    if sha_sink is not None:
        sha_sink[path] = None  # [hash policy B10] stays None unless the bytes below are used
    if not os.path.exists(path):
        return None
    
    try:
        with open(path, 'rb') as f:
            raw = f.read()
        data = json.loads(_text_mode_str(raw))
        if sha_sink is not None:
            sha_sink[path] = hashlib.sha256(raw).hexdigest()
        return data
    except (json.JSONDecodeError, IOError) as e:
        print(f"   ⚠️  Failed to load learning telemetry: {e}")
        return None


def load_predictions(path: str, sha_sink: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Load prediction pool from Step 6.
    
    Expected format:
    {
        "predictions": [
            {"value": 123, "confidence": 0.85, "rank": 1, "survivor_id": ...},
            ...
        ],
        "pool_size": 20,
        "generated_at": "..."
    }

    Only a pool that is truly absent is an empty pool. One that cannot be looked up or read stops
    the run: counted as empty, it would turn a hit into a miss.
    """
    try:
        if look_up(path) is None:
            data = load_json_safe(path, {"predictions": [], "pool_size": 0}, sha_sink)
        else:                          # no default: it is there, so "not found" is an error too
            data = load_json_safe(path, sha_sink=sha_sink)
    except OSError as e:
        why = e.__cause__ or e         # the storage error itself
        raise OSError(f"prediction pool {os.path.abspath(path)} cannot be read: {type(why).__name__}: {why}. "
                      f"This run stopped and this draw is not counted. To repair: fix the permission or "
                      f"the disk fault, {RUN_AGAIN}") from e
    
    # Handle alternate formats
    if "predictions" not in data and isinstance(data, list):
        data = {"predictions": data, "pool_size": len(data)}
    
    return data


def load_confidence_map(path: str, sha_sink: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    """
    Load confidence scores from Step 6.
    
    Expected format: {"value_or_id": confidence_score, ...}
    """
    return load_json_safe(path, {}, sha_sink)


def load_latest_draw(history_path: str, sha_sink: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Extract the most recent draw from lottery history.
    
    Returns:
        Dict with draw info including value and metadata
    """
    history = load_json_safe(history_path, sha_sink=sha_sink)
    
    draws = history.get("draws", [])
    if not draws:
        raise ValueError(f"No draws found in {history_path}")
    
    latest = draws[-1]
    
    # Normalize draw value
    draw_digits = latest.get("draw", latest.get("digits", latest.get("value", [])))
    if isinstance(draw_digits, int):
        # Convert single int to digit list
        draw_digits = [
            (draw_digits // 100) % 10,
            (draw_digits // 10) % 10,
            draw_digits % 10
        ]
    
    raw_value = latest.get("raw_value")
    if raw_value is None and draw_digits:
        raw_value = sum(d * (10 ** (len(draw_digits) - 1 - i)) 
                       for i, d in enumerate(draw_digits))
    
    return {
        "draw_id": latest.get("draw_id", f"draw_{len(draws)}"),
        "draw": draw_digits,
        "raw_value": raw_value,
        "timestamp": latest.get("timestamp", datetime.now(timezone.utc).isoformat()),
        "draw_source": latest.get("draw_source", "external"),
        "draw_index": len(draws) - 1
    }


# [B161] sealed_block["due_record_step1_generation"] when the graded record has no such key
STEP1_GENERATION_ABSENT = "absent"


DRAW_TIME_SWITCH = "grade_draw_time"       # watcher_policies.json block; "mode": "on" | "off"


def _made_up_stream(ledger_dir):
    """The marker, {"path", "sha256"}, when a replay or practice workspace declares ledger_dir as its own stream's:
    it names, by absolute paths, the workspace it lies in and this folder (os.path.samefile; a path with a missing
    part or a part that is no folder frees nothing); else None. A file of that name alone, or one that says a name
    twice, says nothing. A marker that is there and cannot be read raises, and so does any other error of the two
    folder lookups (an I/O or permission fault, also a loop of links or a name too long), through storage(): nothing
    is graded, nothing final is written, a later look decides; an error never frees a stream (Beta R3 Q2, SEAL-ON
    R1 Q3)."""
    from scripts.make_loop_workspace import MARKER, MARKER_SCHEMA
    home = ledger_dir.parent
    for root in (home, *home.parents[2:3]):         # practice: <workspace>/data/practice/<stream>/predictions
        path, sums = os.path.join(root, MARKER), {}
        try:
            marker = load_json_safe(path, sha_sink=sums, pairs=_said_once)
        except (FileNotFoundError, ValueError):     # absent, or bytes that say nothing; any other OSError raises
            continue
        try:
            named = [marker["workspace"], marker["stream"]["ledger_dir"]]
            if ([marker["schema"], marker["mode"]] == [MARKER_SCHEMA, "replay"] and all(map(os.path.isabs, named))
                    and _same_folder(named[0], root) and _same_folder(named[1], ledger_dir)):
                return {"path": path, "sha256": sums[path]}
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return None


def _same_folder(named, here):
    """os.path.samefile; a missing part or a part that is no folder: False; any other OSError raises (storage)."""
    with storage(named):
        try:
            return os.path.samefile(named, here)
        except (FileNotFoundError, NotADirectoryError):
            return False


def _said_once(pairs):
    """[items 52/53] A name that stands twice in one object says nothing: None, and not the last of the two."""
    names = [k for k, _ in pairs]
    return {k: v if names.count(k) == 1 else None for k, v in pairs}


def stream_draw_times(ledger_dir):
    """[items 52/53] The one decision for every caller of the grader, the loop or a person: (the scraper config in
    the stream's own folder when DRAW_TIME_SWITCH is on in the watcher_policies.json beside it, else None; that
    policy file by its sha256, else None). Off is an absent file, an absent block or "off"; a file that is there
    and cannot be read, or another word, raises and nothing is graded. Never for a made-up stream: (None, its marker
    by its sha256)."""
    exempt = _made_up_stream(ledger_dir)
    if exempt:
        return None, exempt
    path = os.path.join(ledger_dir.parent, DEFAULT_POLICIES)
    with storage(path):
        try:
            os.lstat(path)
        except FileNotFoundError:
            return None, None
    sums = {}
    policies = load_json_safe(path, sha_sink=sums, pairs=_said_once)
    section = policies.get(DRAW_TIME_SWITCH, {"mode": "off"}) if isinstance(policies, dict) else None
    if not isinstance(section, dict) or section.get("mode") not in ("off", "on"):
        raise ValueError(f"{path}: {DRAW_TIME_SWITCH}.mode must be 'off' or 'on', written once; nothing is graded")
    from scripts.make_loop_workspace import stage_release
    return (os.path.join(ledger_dir.parent, stage_release().SCRAPER_CONFIG_REL) if section["mode"] == "on" else None,
            {"path": path, "sha256": sums[path]})


def _draw_times_from(path):
    """[items 52/53] (date, session) -> the scheduled draw time (aware, UTC), from the draw times of
    the scraper config at path (utils.scraper_config.load_config; utils.draw_source_decide
    .scheduled_epoch). Raises ValueError with a plain reason; never a grade without the check."""
    from utils.draw_source_decide import scheduled_epoch
    from utils.scraper_config import ConfigError, load_config
    try:
        cfg = load_config(path)
    except ConfigError as e:
        raise ValueError(f"the draw times cannot be read from {path} ({e}); nothing is graded") from None
    schedule = cfg.settings.schedule

    def at(key):
        try:
            return datetime.fromtimestamp(scheduled_epoch(key, schedule), timezone.utc)
        except (KeyError, TypeError, ValueError, AttributeError):
            raise ValueError(f"{path} has no draw time for {key!r}; nothing is graded") from None
    at.sha256 = cfg.sha256
    return at


def load_sealed_grading(
    dataset_pointer: str = DEFAULT_DATASET_POINTER,
    sealed_ledger: str = DEFAULT_SEALED_LEDGER,
    pool_grades: str = DEFAULT_POOL_GRADES,
    sealed_arm: Optional[str] = None,
    producer_search_dirs: Optional[List[str]] = None,
    write_grades: bool = True,
    outcome_known_log: str = DEFAULT_OUTCOME_KNOWN,
    carry_step1_generation: bool = False,
    all_new_draws: bool = False,
    *, quiet: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """[grading link] 'sealed' pool source.

    The grading version is resolve_pointer(dataset_pointer) (not lottery_history.json). Every
    ledger record with no final grade yet is graded (also a release of many back draws at
    once) and each new grade is appended to pool_grades; the same grading version twice adds
    nothing. The draw this run reports on (the "due" draw) is the latest draw of the grading
    version in real time (midday before evening on a date).

    Returns (predictions, actual_draw, sealed_block). predictions is the graded record's pool
    (legacy item shape) when its grade is GRADED_HIT / GRADED_MISS, else [].

    write_grades=False (fix 2, B4: --dry-run) grades the same way and writes nothing, so the
    real run after it still writes the grade and moves consecutive_misses for it.

    fix 4: sealed_arm is the predeclared PRIMARY arm (F4). Without it, a ledger with exactly one
    arm uses that arm; with several arms there is no primary and nothing is counted. The counted
    summary (summary_current) is the primary arm's only; summary_by_arm keeps every arm apart, and
    summary_arm_draw_pairs is the cross-arm total, labelled. The miss streak is derived in draw
    order from the primary arm's durable grades (F8). outcome_known_log feeds the F1 check.

    [B161] carry_step1_generation=True (the orchestrator, --sealed-write-back on) adds the graded
    record's step1_generation and identity as due_record_* keys; False leaves the block as before.

    [M1 item 16] all_new_draws=True (the orchestrator, --loop-cycle-id given) asks for a grade of every
    draw that is new since the predecessor version; False asks for the due draw only, as before.

    [items 52/53] The stream itself says whether each durable seal time is compared with its draw's time
    (stream_draw_times), so the loop's grading and grading by hand follow one switch. The switch's file not
    readable, on and the times not readable, or no time for a target's session: an error, and nothing is graded."""
    import pool_contract as PC
    from miner.dataset_authority import resolve_pointer

    frozen = resolve_pointer(dataset_pointer)
    if quiet:
        from utils.dataset_publication import _read_frozen_records

        rows = _read_frozen_records(frozen)
    else:
        rows = PC.load_rows(frozen.path)
    dirs = [os.path.dirname(frozen.path)] + list(producer_search_dirs or [])
    due = PC.latest_draw_key(rows)
    new_keys = [due] if due else []
    pred = frozen.predecessor_sha256 if all_new_draws else None
    # the search passes over a file it cannot read, so one that finds nothing is made a second time
    before = (PC.find_dataset_by_sha256(pred, dirs) or PC.find_dataset_by_sha256(pred, dirs)) if pred else None
    if before:
        old = {PC.draw_key(r) for r in PC.load_rows(before)}
        new_keys = sorted({PC.draw_key(r) for r in rows} - old, key=PC.time_order_key) or new_keys
    if due is None:
        raise ValueError(f"No draws found in {frozen.path}")
    # fix 1 (B1): the publication records (version files beside the pointer's target) decide
    # when the target was first published, when the grading version is not the direct successor
    pubs = PC.Publications([os.path.dirname(frozen.path)])
    known = PC.OutcomeKnown(outcome_known_log)
    draw_times_config, draw_time_policy = stream_draw_times(Path(sealed_ledger).resolve().parent)
    draw_times = _draw_times_from(draw_times_config) if draw_times_config is not None else None
    out = PC.grade_sealed_ledger(sealed_ledger, pool_grades, frozen, rows,
                                 search_dirs=dirs, due_targets=new_keys,
                                 arms=[sealed_arm] if sealed_arm else None,
                                 publications=pubs, write=write_grades,
                                 outcome_known=known,
                                 **({"warn_torn": False} if quiet else {}),
                                 **({"draw_times": draw_times} if draw_times else {}))
    if before:      # the newest new draw that is sealed for the arm, by the grader's own read of the ledger
        due = next((k for k in reversed(new_keys) if (sealed_arm, *k) in out.get("sealed_targets", ())), due)
    # fix 4 (F4): one primary arm, predeclared (or the ledger's only arm)
    seen = sorted({g.get("arm_id") for g in out["current"] if isinstance(g.get("arm_id"), str)})
    if sealed_arm:
        primary, primary_source = sealed_arm, "declared"
    elif len(seen) == 1:
        primary, primary_source = seen[0], "only_arm_in_ledger"
    else:
        primary, primary_source = None, ("no arm declared and the ledger holds "
                                         f"{len(seen)} arms; nothing is counted")
    for_due = [g for g in out["current"]
               if (g.get("target") or {}).get("date") == due[0]
               and (g.get("target") or {}).get("session") == due[1]
               and g.get("state") != PC.SUPERSEDED
               and not g.get("recorded_only")          # B133 fix round 1: evidence only
               and (primary is None or g.get("arm_id") == primary)]
    for_due.sort(key=lambda g: (g.get("ledger_line") is None, g.get("ledger_line") or 0))
    grade = for_due[0] if for_due else None
    # row B133: with a primary arm, the governing grade on THIS grading version decides (as at
    # release), so a target that lost its seal reports ERROR_SEAL_DAMAGED, not a line-level
    # grade that claims no slot or an older version's grade
    # B133 fix round 2 (owner 2026-12-19 10:41 PM item 8): the same list K3 hands governing_grade:
    # every grade line of the file (file order) for the due key and the primary arm on this
    # grading version (PC.key_grade_lines), not the latest grade per ledger line
    this_v = PC.key_grade_lines(out["all"], due[0], due[1], primary, frozen.version_id, frozen.sha256)
    gov = PC.governing_grade(this_v) if (primary is not None and this_v) else None
    if gov is not None:
        grade = gov
    # B133 fix round 3 (owner 2026-12-20 8:19 AM; Beta R1 Q3): with a primary arm and no governing
    # grade on THIS grading version (e.g. only another version graded the line, so the final line
    # is not graded here again), the due answer is unsettled: the grade found across versions is
    # still reported (history; main's back-fill re-read, test_grading_link G41), but it is not this
    # version's decision, so counted_due and counted_due_new stay false (K3 needs a grade on this
    # version too). The summaries below stay the history across versions
    due_unsettled = None
    if primary is not None and gov is None:
        due_unsettled = ("no governing grade for the due key and the primary arm on grading version "
                         f"{frozen.version_id}" + (f" ({len(this_v)} line(s) on it, none decides)"
                                                   if this_v else " (no grade line on it)"))
    # B133 fix round 5 (owner 2026-12-20 3:16 PM block, item 3, Q1; Beta R2 Q1): while the release
    # record cannot be read, a due key it could govern (pool_contract release_record_unsettled) has
    # no counted answer: counted_due and counted_due_new stay false and no prediction list is read,
    # until a run reads the record again (the grades in the file are kept)
    if primary is not None and [primary, due[0], due[1]] in (out.get("release_record_unsettled") or []):
        due_unsettled = ("the release record cannot be read (" + str(out.get("release_record_error"))[:120]
                         + "); the due key may have been released as not counted")
    # B133 fix round 2 (item 6, X16): the summaries follow the same governing grade as the due
    # grade, so a key gets one answer across grading versions: for the due key, each arm's
    # governing grade on THIS version decides seal damaged or not in counted_view
    decided = {}
    for arm in seen + ([primary] if primary and primary not in seen else []):
        gv = PC.governing_grade(PC.key_grade_lines(out["all"], due[0], due[1], arm,
                                                   frozen.version_id, frozen.sha256))
        if gv is not None:
            decided[(arm, due[0], due[1])] = gv
    view = PC.counted_view(out["current"], decided)
    # fix 1 (B3): the due grade moves consecutive_misses only when its line was written by THIS
    # run (a rerun on the same version, or a back-fill version that adds no new draw, re-reads
    # an old grade and must not count the same draw again)
    grade_new = grade is not None and any(g is grade for g in out["new"])
    primary_grades = [g for g in view if primary is not None and g.get("arm_id") == primary]
    streak = PC.miss_streak(view, primary) if primary is not None else None
    counted_due = (grade is not None and primary is not None and grade.get("arm_id") == primary
                   and grade["state"] in PC.IN_HIT_RATE and due_unsettled is None)

    due_record: Dict[str, Any] = {}      # [B161] from the graded record's one read below
    predictions: List[Dict[str, Any]] = []
    counted_ledger_unreadable = False
    # B133 fix round 4 (owner 2026-12-20 1:05 PM, item 1, attack s474a F5): no prediction list
    # while the due answer is unsettled. The grade found then is another version's (history), and
    # the legacy prediction_validation block (exact_hits, hit_values, best_rank, pool_size) is
    # computed from this list by every reader, so an empty list is the one place that keeps that
    # version's hit out of all of them (the flag is also carried into that block, run_diagnostics)
    if grade is not None and grade["state"] in PC.IN_HIT_RATE and due_unsettled is None:
        rec = None
        # B133 fix round 1 (owner 2026-12-19 answer 2): a counted grade can stand after its ledger
        # line was damaged; the pool is read only from the bytes that were graded, and a line
        # that is gone, changed or unreadable gives no prediction list (the grade still stands)
        try:
            for lineno, _lsha, obj, _err in PC.read_ledger(sealed_ledger):
                if lineno == grade["ledger_line"] and _lsha == grade.get("line_sha256"):
                    rec = obj
                    break
        except OSError:
            rec = None
        if carry_step1_generation and isinstance(rec, dict):     # [B161] decides nothing here
            due_record = {
                "due_record_step1_generation": rec.get("step1_generation", STEP1_GENERATION_ABSENT),
                "due_record_sha256": rec.get("record_sha256"),
                "due_record_ledger_line": lineno,
                "due_record_line_sha256": _lsha}
        if isinstance(rec, dict) and isinstance(rec.get("pool"), list):
            predictions = [{"value": int(v), "rank": i + 1} for i, v in enumerate(rec["pool"])]
        else:
            counted_ledger_unreadable = True
            if not quiet:
                print("   ⚠️  the counted grade's ledger line can no longer be read; no prediction list "
                      "(the grade stands, row B133)", flush=True)

    idx = next(i for i, r in enumerate(rows) if (r["date"], r["session"]) == due)
    value = rows[idx]["draw"]
    actual_draw = {
        "draw_id": f"{due[0]}_{due[1]}",
        "draw": [(value // 100) % 10, (value // 10) % 10, value % 10],
        "raw_value": value,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "draw_source": "dataset_pointer",
        "draw_index": idx,
    }
    counts = {}
    for g in out["new"]:
        counts[g["state"]] = counts.get(g["state"], 0) + 1
    sealed_block = {
        "pool_source": "sealed",
        "dataset_pointer": dataset_pointer,
        "grading_version_id": frozen.version_id,
        "grading_dataset_sha256": frozen.sha256,
        "sealed_ledger": sealed_ledger,
        "pool_grades": pool_grades,
        "due_target": {"date": due[0], "session": due[1]},
        "due_grade": ({k: grade.get(k) for k in ("state", "reason", "arm_id", "record_sha256",
                                                 "ledger_line", "k_distinct", "baseline_p",
                                                 "membership_hit", "frozen_check")}
                      | {"newly_written": grade_new}
                      if grade else None),
        "new_grades": len(out["new"]),
        "grades_written": out["written"],                # fix 2 (B4): False on --dry-run
        "torn_grade_line": out["torn_grade_line"],       # fix 2 (n1): kept, skipped, warned
        "grade_tail_closed": out.get("grade_tail_closed"),  # fix 5 (B1): a whole grade cut before its newline, kept and ended
        "new_grades_by_state": counts,
        # fix 4 (F4): the counted summary is the primary arm's; arms are kept apart
        "primary_arm": primary,
        "primary_arm_source": primary_source,
        "summary_current": PC.summarize(primary_grades),
        "summary_by_arm": PC.summarize_by_arm(view),
        "summary_arm_draw_pairs": PC.summarize_arm_draw_pairs(view),
        # fix 4 (F5): the due draw has a counted grade of the primary arm (GRADED_*), and this run
        # wrote it; only then may a performance consumer act on this cycle
        "counted_due": counted_due,
        "counted_due_new": bool(counted_due and grade_new),
        # fix 4 (F8): derived in draw order from the primary arm's durable grades
        "miss_streak": streak,
        "ledger_open_tail": out.get("ledger_open_tail"),
        "outcome_known_log": outcome_known_log,
        **due_record,                    # [B161] empty unless asked for and the record was read
    }
    if draw_time_policy:                 # [items 52/53] the switch, or a made-up stream's marker, by its sha256
        sealed_block["draw_time_policy"] = draw_time_policy
    if draw_times:                       # [items 52/53] the config read, by its sha256 (hash policy)
        sealed_block["draw_times_config"] = {"path": draw_times_config, "sha256": draw_times.sha256}
    if quiet:
        sealed_block["counted_ledger_unreadable"] = counted_ledger_unreadable
        sealed_block["outcome_known_unreadable"] = bool(known.error)
        # The grader's current view replaces earlier grades for the same line or target slot.
        sealed_block["grade_error_states"] = sorted({
            g["state"] for g in out["current"]
            if isinstance(g.get("state"), str) and g["state"].startswith("ERROR_")
        })
        sealed_block["seal_file_damage"] = bool(out.get("seal_file_damage"))
    if pred and not before:         # only the newest draw was asked for: the loop grades again
        sealed_block["predecessor_not_found"] = True
    # fix round 3 (Beta R1 Q3): absent when the due key has a governing grade on this version
    if due_unsettled:
        sealed_block["due_unsettled"] = due_unsettled
        if not quiet:
            print(f"   ⚠️  DUE GRADE UNSETTLED: {due_unsettled}", flush=True)
    # B133 fix round 1 (attack F6; owner 2026-12-19 answer 4): an owner notice that could not be
    # written is shown here (and so in the --result-json 'sealed' block WATCHER reads), not only
    # in a log; absent when there is none. The next grade run writes the notice again.
    if out.get("owner_notice_failures"):
        sealed_block["owner_notice_failures"] = out["owner_notice_failures"]
        print(f"   ⚠️  OWNER NOTICE NOT WRITTEN: {len(out['owner_notice_failures'])} notice(s); "
              f"{out['owner_notice_failures'][0]['error']}", flush=True)
    # owner 2026-12-19 answer 2: a final counted grade that stands although its seal was damaged
    # after it (one notice each); absent when there is none
    if out.get("seal_damaged_after_final"):
        sealed_block["seal_damaged_after_final"] = out["seal_damaged_after_final"]
    # row B193 (Beta X-B133-SEAL-DAMAGE R3 Q2.2): a seal loss under a checked grade seen while the
    # release record cannot be read; told (owner notice) with no claim about counting; absent when none
    if out.get("seal_loss_seen"):
        sealed_block["seal_loss_seen"] = out["seal_loss_seen"]
        if not quiet:
            print(f"   ⚠️  SEAL LOSS SEEN, COUNT UNSETTLED: {len(out['seal_loss_seen'])} key(s); owner notice "
                  "written (the release record cannot be read, so no count is claimed)", flush=True)
    # owner 2026-12-19 answer 3: the release record (beside the grade file) could not be read;
    # absent when it was read
    if out.get("release_record_error"):
        sealed_block["release_record_error"] = out["release_record_error"]
        # fix round 2 (item 3, A5): keys whose line grades this run did not write (the next run
        # that reads the record decides them)
        sealed_block["release_record_held"] = out.get("release_record_held") or []
        # fix round 5 (Q1): every key held unsettled (no counted answer) while the record is unreadable
        sealed_block["release_record_unsettled"] = out.get("release_record_unsettled") or []
        if not quiet:
            print(f"   ⚠️  RELEASE RECORD UNREADABLE: {out['release_record_error'][:120]}; "
                  f"{len(sealed_block['release_record_held'])} key(s) not graded this run", flush=True)
    return predictions, actual_draw, sealed_block


def load_survivors(path: str, sha_sink: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Load survivors with scores from Step 3."""
    data = load_json_safe(path, {"survivors": []}, sha_sink)
    
    if "survivors" in data:
        return data["survivors"]
    elif isinstance(data, list):
        return data
    else:
        return []


def load_model_meta(path: str, sha_sink: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Load model metadata from Step 5."""
    return load_json_safe(path, {
        "model_type": "unknown",
        "feature_hash": None,
        "trained_at": None
    }, sha_sink)


# =============================================================================
# PREVIOUS DIAGNOSTICS: ONE RUN AT A TIME, REPLACED IN ONE STEP (M1 item 20)
# =============================================================================
# The file each run compares itself with. A run that saves holds PREVIOUS_DIAGNOSTICS + ".lock"
# from before it reads the file until after it has saved, so two runs cannot both add one miss to
# the same old count, and the file is replaced by rename, so a crash leaves the old one or the new.

class PreviousDiagnosticsError(ValueError):
    """The previous diagnostics cannot be used or written safely: this run stops."""


def _unusable_previous(why: str, repair: str = (
        "move it away, then either put back a good copy from the diagnostics history or run again "
        "without it (the comparison starts over)")) -> str:
    return (f"previous diagnostics {os.path.abspath(PREVIOUS_DIAGNOSTICS)} cannot be used: {why}. "
            f"The file was left as it is. To repair: {repair}")


# The values the next run compares with: section, key, accepted types, their name, value if absent.
_PREVIOUS_VALUES = (
    ("pipeline_health", "consecutive_misses", (int, float), "a number", 0),
    ("pipeline_health", "current_hit_rate", (int, float), "a number", 0),
    ("pipeline_health", "survivor_count", (int, float), "a number", 0),
    ("feature_diagnostics", "entropy", (int, float), "a number", 0),
    ("feature_diagnostics", "top_features", (dict, type(None)), "an object", None),
    ("survivor_performance", "hit_survivors", (list,), "a list", []),
)


_KEEP_PREVIOUS = ("the content may be good, so keep it; fix the permission or the disk fault, then run "
                  "again")


def _lstat_previous() -> Optional[os.stat_result]:
    """Look the previous diagnostics up. None only when nothing has that name; a lookup that fails for
    any other reason stops the run (os.path.exists would call it absent and start the count over)."""
    try:
        return os.lstat(PREVIOUS_DIAGNOSTICS)
    except FileNotFoundError:
        return None
    except OSError as e:
        raise OSError(_unusable_previous(
            f"looking it up failed, {type(e).__name__}: {e}", _KEEP_PREVIOUS)) from e


def load_previous_diagnostics(sha_sink: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Load previous diagnostics for comparison (None when there is no file). A file that is there
    but cannot be read as diagnostics stops the run, and the error names it."""
    if _lstat_previous() is not None:
        try:
            data = load_json_safe(PREVIOUS_DIAGNOSTICS, sha_sink=sha_sink)
        except (ValueError, RecursionError) as e:
            why = e.__cause__ or e
            raise PreviousDiagnosticsError(_unusable_previous(f"{type(why).__name__}: {why}")) from e
        except OSError as e:           # "not found" too: the lookup above found it
            why = e.__cause__ or e
            raise OSError(_unusable_previous(f"{type(why).__name__}: {why}", _KEEP_PREVIOUS)) from e
        if not isinstance(data, dict):
            raise PreviousDiagnosticsError(_unusable_previous(
                f"it holds a JSON {type(data).__name__}, not an object"))
        for section in ("survivor_performance", "feature_diagnostics", "pipeline_health"):
            if not isinstance(data.get(section, {}), dict):
                raise PreviousDiagnosticsError(_unusable_previous(f"its {section!r} is not an object"))
        for section, key, types, name, absent in _PREVIOUS_VALUES:
            if not isinstance(data.get(section, {}).get(key, absent), types):
                raise PreviousDiagnosticsError(_unusable_previous(
                    f"its {section}.{key} is not {name}"))
        return data
    if sha_sink is not None:
        sha_sink[PREVIOUS_DIAGNOSTICS] = None
    return None


def _check_previous_paths(*outputs: str) -> None:
    """Refuse, before anything is written, a previous-diagnostics path that is not a plain file and
    an output that is the previous file or its lock (by name, symlink or hard link)."""
    prev_st, lock_path = _lstat_previous(), PREVIOUS_DIAGNOSTICS + ".lock"
    if prev_st is not None and not stat.S_ISREG(prev_st.st_mode):
        raise PreviousDiagnosticsError(_unusable_previous("it is a link, a folder or a special file"))
    seen = lambda p: look_up(p) if os.path.exists(p) else None      # noqa: E731
    lock_st = seen(lock_path)
    for out in outputs:
        for own, own_st in ((PREVIOUS_DIAGNOSTICS, prev_st), (lock_path, lock_st)):
            if os.path.realpath(out) == os.path.realpath(own) or (
                    own_st is not None and (out_st := seen(out)) and os.path.samestat(out_st, own_st)):
                raise PreviousDiagnosticsError(
                    f"output {out} is the same file as {own}, which Chapter 13 keeps for itself; "
                    f"no diagnostics were written, choose another output")


@contextlib.contextmanager
def previous_diagnostics_lock(output_path: str = DEFAULT_OUTPUT):
    """Hold this working folder's Chapter 13 lock for the block (generate, then save). Never waits:
    while another run holds it, this one stops before it reads, grades or writes anything. The
    kernel drops the lock when the holder ends, however it ends; the lock file stays."""
    _check_previous_paths(output_path)
    lock_path = PREVIOUS_DIAGNOSTICS + ".lock"
    unusable = (f"Chapter 13 lock file {os.path.abspath(lock_path)} cannot be used; this run stopped "
                f"before grading or saving anything. It must be a plain file this user can write: fix "
                f"its owner or permissions, or remove it while no Chapter 13 run is active")
    try:
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o644)
    except OSError as e:
        raise OSError(f"{unusable} ({type(e).__name__}: {e})") from e
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"{unusable} (it is a special file)")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.ftruncate(fd, 0)
            os.pwrite(fd, f"pid {os.getpid()}, since {datetime.now(timezone.utc).isoformat()}\n".encode(), 0)
        except BlockingIOError:
            holder = os.pread(fd, 200, 0).decode("utf-8", "replace").strip() or "holder not recorded yet"
            raise PreviousDiagnosticsError(
                f"another Chapter 13 run is using {os.path.abspath(PREVIOUS_DIAGNOSTICS)} ({holder}); "
                f"this run stopped before grading or saving anything, run it again when that one "
                f"has ended") from None
        except OSError as e:
            raise OSError(f"{unusable} ({type(e).__name__}: {e})") from e
        yield
    finally:
        os.close(fd)


def _replace_previous_diagnostics(diagnostics: Dict[str, Any]) -> None:
    """Write the previous diagnostics to a temporary file beside it, sync, rename over it, sync the
    folder. Same bytes as json.dump(..., indent=2) into the file itself; permission bits kept."""
    prev = Path(PREVIOUS_DIAGNOSTICS)
    prev_st = _lstat_previous()
    mode = None if prev_st is None else stat.S_IMODE(prev_st.st_mode)
    tmp = prev.with_name(f"{prev.stem}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}{prev.suffix}")
    try:
        with open(tmp, 'x') as f:
            if mode is not None:
                os.fchmod(f.fileno(), mode)
            json.dump(diagnostics, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, prev)
        PREVIOUS_SAVES[0] += 1
    except BaseException as e:
        tmp.unlink(missing_ok=True)
        with storage(PREVIOUS_DIAGNOSTICS, "The new diagnostics could not take its place; the old file "
                     f"is unchanged. Fix the permission or the disk fault, {RUN_AGAIN}"):
            raise e
    try:
        fd = os.open(prev.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as e:
        raise OSError(f"{prev} was replaced by the new diagnostics, but the folder sync failed "
                      f"({e}): a power loss now could bring the old file back. This run is already "
                      f"counted in the new file; a legacy run repeated for the same draw counts it "
                      f"twice") from e


# =============================================================================
# PREDICTION VALIDATION
# =============================================================================

def compute_prediction_validation(
    predictions: List[Dict[str, Any]],
    actual_draw: Dict[str, Any],
    near_threshold: int = 5
) -> Dict[str, Any]:
    """
    Compare predictions against actual draw outcome.
    
    Args:
        predictions: List of predicted values with confidence/rank
        actual_draw: Actual draw result
        near_threshold: Distance threshold for "near hit"
    
    Returns:
        Prediction validation metrics
    """
    actual_value = actual_draw.get("raw_value", 0)
    pool_size = len(predictions)
    
    if pool_size == 0:
        return {
            "pool_size": 0,
            "exact_hits": 0,
            "near_hits_within_threshold": 0,
            "near_threshold": near_threshold,
            "best_rank": None,
            "median_rank": None,
            "pool_coverage": 0.0,
            "hit_values": [],
            "near_hit_values": []
        }
    
    exact_hits = 0
    near_hits = 0
    hit_values = []
    near_hit_values = []
    hit_ranks = []
    
    for pred in predictions:
        pred_value = pred.get("value", pred.get("raw_value", pred.get("prediction", 0)))
        rank = pred.get("rank", predictions.index(pred) + 1)
        
        distance = abs(pred_value - actual_value)
        
        if distance == 0:
            exact_hits += 1
            hit_values.append(pred_value)
            hit_ranks.append(rank)
        elif distance <= near_threshold:
            near_hits += 1
            near_hit_values.append(pred_value)
            hit_ranks.append(rank)
    
    # Compute rank statistics
    best_rank = min(hit_ranks) if hit_ranks else None
    median_rank = median(hit_ranks) if hit_ranks else None
    
    # Pool coverage: fraction of prediction space covered
    unique_predictions = len(set(
        p.get("value", p.get("raw_value", p.get("prediction", 0))) 
        for p in predictions
    ))
    pool_coverage = unique_predictions / 1000  # Assuming mod 1000
    
    return {
        "pool_size": pool_size,
        "exact_hits": exact_hits,
        "near_hits_within_threshold": near_hits,
        "near_threshold": near_threshold,
        "best_rank": best_rank,
        "median_rank": median_rank,
        "pool_coverage": round(pool_coverage, 4),
        "hit_values": hit_values,
        "near_hit_values": near_hit_values,
        "actual_value": actual_value
    }


# =============================================================================
# CONFIDENCE CALIBRATION
# =============================================================================

def compute_confidence_calibration(
    predictions: List[Dict[str, Any]],
    actual_draw: Dict[str, Any],
    confidence_map: Dict[str, float]
) -> Dict[str, Any]:
    """
    Analyze confidence score accuracy.
    
    Checks if high-confidence predictions actually hit more often.
    
    Returns:
        Confidence calibration metrics
    """
    actual_value = actual_draw.get("raw_value", 0)
    
    confidences = []
    hit_confidences = []
    miss_confidences = []
    
    for pred in predictions:
        pred_value = pred.get("value", pred.get("raw_value", pred.get("prediction", 0)))
        
        # Get confidence from prediction or confidence map
        conf = pred.get("confidence", 0.0)
        if conf == 0.0 and confidence_map:
            conf = confidence_map.get(str(pred_value), 0.0)
        
        confidences.append(conf)
        
        if pred_value == actual_value:
            hit_confidences.append(conf)
        else:
            miss_confidences.append(conf)
    
    if not confidences:
        return {
            "mean_confidence": 0.0,
            "max_confidence": 0.0,
            "min_confidence": 0.0,
            "confidence_spread": 0.0,
            "predicted_vs_actual_correlation": 0.0,
            "overconfidence_detected": False,
            "underconfidence_detected": False,
            "hit_mean_confidence": None,
            "miss_mean_confidence": None
        }
    
    mean_conf = mean(confidences)
    max_conf = max(confidences)
    min_conf = min(confidences)
    spread = max_conf - min_conf
    
    # Compare hit vs miss confidence
    hit_mean = mean(hit_confidences) if hit_confidences else None
    miss_mean = mean(miss_confidences) if miss_confidences else None
    
    # Correlation: do higher confidence predictions hit more?
    # Simplified: compare hit confidence to overall mean
    if hit_mean is not None and miss_mean is not None:
        # Positive if hits have higher confidence than misses
        correlation = (hit_mean - miss_mean) / max(spread, 0.01)
        correlation = max(-1.0, min(1.0, correlation))  # Clamp to [-1, 1]
    else:
        correlation = 0.0
    
    # Detect calibration issues
    overconfidence = max_conf > 0.8 and len(hit_confidences) == 0
    underconfidence = max_conf < 0.5 and len(hit_confidences) > 0
    
    return {
        "mean_confidence": round(mean_conf, 4),
        "max_confidence": round(max_conf, 4),
        "min_confidence": round(min_conf, 4),
        "confidence_spread": round(spread, 4),
        "predicted_vs_actual_correlation": round(correlation, 4),
        "overconfidence_detected": overconfidence,
        "underconfidence_detected": underconfidence,
        "hit_mean_confidence": round(hit_mean, 4) if hit_mean is not None else None,
        "miss_mean_confidence": round(miss_mean, 4) if miss_mean is not None else None
    }


# =============================================================================
# SURVIVOR PERFORMANCE
# =============================================================================

def compute_survivor_performance(
    survivors: List[Dict[str, Any]],
    actual_draw: Dict[str, Any],
    previous_diagnostics: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Track which survivors predicted correctly.
    
    Identifies:
    - Survivors that hit this draw
    - Candidates for reinforcement (multiple recent hits)
    - Candidates for decay (consistently wrong)
    
    Returns:
        Survivor performance metrics
    """
    actual_value = actual_draw.get("raw_value", 0)
    
    hit_survivors = []
    top_10_hits = 0
    
    # Track survivor predictions
    for i, survivor in enumerate(survivors[:100]):  # Check top 100
        # Get survivor's predicted value (if available)
        pred_value = survivor.get("predicted_value", survivor.get("value"))
        survivor_id = survivor.get("id", survivor.get("seed", i))
        
        if pred_value is not None and pred_value == actual_value:
            hit_survivors.append(survivor_id)
            if i < 10:
                top_10_hits += 1
    
    # Identify decay candidates (survivors with low recent performance)
    decay_candidates = []
    reinforce_candidates = []
    
    # Get previous hit survivors for comparison
    prev_hits = set()
    if previous_diagnostics:
        prev_perf = previous_diagnostics.get("survivor_performance", {})
        prev_hits = set(prev_perf.get("hit_survivors", []))
    
    # Survivors that hit now but didn't before = reinforce
    for sid in hit_survivors:
        if sid not in prev_hits:
            reinforce_candidates.append(sid)
    
    # For decay: would need historical tracking (simplified here)
    # In production, track consecutive misses per survivor
    
    top_10_rate = top_10_hits / 10 if len(survivors) >= 10 else 0.0
    
    return {
        "hit_survivors": hit_survivors,
        "hit_count": len(hit_survivors),
        "top_10_hit_rate": round(top_10_rate, 4),
        "decay_candidates": decay_candidates,
        "reinforce_candidates": reinforce_candidates,
        "total_survivors_checked": min(len(survivors), 100)
    }


# =============================================================================
# FEATURE DIAGNOSTICS
# =============================================================================

def compute_feature_diagnostics(
    model_meta: Dict[str, Any],
    previous_diagnostics: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Detect feature importance drift and schema changes.
    
    Returns:
        Feature diagnostic metrics
    """
    current_hash = model_meta.get("feature_hash", model_meta.get("schema_hash"))
    current_importance = model_meta.get("feature_importance", {})
    
    # Default values
    dominant_shift = False
    entropy_change = 0.0
    turnover = 0.0
    schema_match = True
    
    if previous_diagnostics:
        prev_feature = previous_diagnostics.get("feature_diagnostics", {})
        prev_hash = prev_feature.get("current_hash")
        prev_importance = prev_feature.get("top_features", {})
        
        # Check schema hash
        if prev_hash and current_hash:
            schema_match = prev_hash == current_hash
        
        # Check feature importance turnover
        if current_importance and prev_importance:
            # Get top 10 features from each
            curr_top = set(list(current_importance.keys())[:10])
            prev_top = set(list(prev_importance.keys())[:10])
            
            if curr_top and prev_top:
                changed = len(curr_top - prev_top)
                turnover = changed / 10.0
            
            # Check for dominant feature shift
            curr_top_val = max(current_importance.values()) if current_importance else 0
            prev_top_val = max(prev_importance.values()) if prev_importance else 0
            
            if prev_top_val > 0:
                change_ratio = abs(curr_top_val - prev_top_val) / prev_top_val
                dominant_shift = change_ratio > 0.3
    
    # Compute entropy of current feature importance
    if current_importance:
        values = list(current_importance.values())
        total = sum(values)
        if total > 0:
            normalized = [v / total for v in values]
            # Shannon entropy (simplified)
            entropy = -sum(p * (p if p > 0 else 1e-10) for p in normalized)
        else:
            entropy = 0.0
    else:
        entropy = 0.0
    
    # Entropy change from previous
    if previous_diagnostics:
        prev_entropy = previous_diagnostics.get("feature_diagnostics", {}).get("entropy", 0.0)
        entropy_change = entropy - prev_entropy
    
    return {
        "dominant_feature_shift": dominant_shift,
        "entropy": round(entropy, 4),
        "entropy_change": round(entropy_change, 4),
        "top_feature_turnover": round(turnover, 4),
        "schema_hash_match": schema_match,
        "current_hash": current_hash,
        "top_features": dict(list(current_importance.items())[:5]) if current_importance else {}
    }


# =============================================================================
# PIPELINE HEALTH
# =============================================================================

def compute_pipeline_health(
    prediction_validation: Dict[str, Any],
    survivors: List[Dict[str, Any]],
    previous_diagnostics: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Assess overall pipeline health metrics.
    
    Returns:
        Pipeline health indicators
    """
    # Window decay: how well are predictions performing over time?
    exact_hits = prediction_validation.get("exact_hits", 0)
    pool_size = prediction_validation.get("pool_size", 1)
    current_hit_rate = exact_hits / max(pool_size, 1)
    
    # Default values
    window_decay = 0.0
    survivor_churn = 0.0
    consecutive_misses = 0
    stability = "stable"
    
    # [grading fix 4, F8] sealed: the streak is derived in draw order from the primary arm's
    # durable grades, with or without previous diagnostics; the hit rate is the primary arm's
    # counted membership rate (no near hits). Legacy: unchanged (no such key).
    sealed_derived = "sealed_consecutive_misses" in prediction_validation
    if sealed_derived:
        if prediction_validation.get("sealed_counted_hit_rate") is not None:
            current_hit_rate = prediction_validation["sealed_counted_hit_rate"]
        if prediction_validation["sealed_consecutive_misses"] is not None:
            consecutive_misses = prediction_validation["sealed_consecutive_misses"]
        elif previous_diagnostics:
            consecutive_misses = previous_diagnostics.get("pipeline_health", {}).get(
                "consecutive_misses", 0)

    if previous_diagnostics:
        prev_health = previous_diagnostics.get("pipeline_health", {})
        
        # Track consecutive misses
        prev_misses = prev_health.get("consecutive_misses", 0)
        grade_state = prediction_validation.get("grade_state")  # [grading link] sealed only
        if sealed_derived:
            pass                       # fix 4 (F8): set above, from the durable grades
        elif grade_state is not None:
            # GRADED_MISS +1, GRADED_HIT reset; PENDING, ABSTAINED, SUPERSEDED and every
            # ERROR_* leave it unchanged (they are not misses). fix 1 (B3): a grade this run
            # did not write (grade_new False) leaves it unchanged: one move per target draw.
            if prediction_validation.get("grade_new") is False:
                consecutive_misses = prev_misses
            elif grade_state == "GRADED_MISS":
                consecutive_misses = prev_misses + 1
            elif grade_state == "GRADED_HIT":
                consecutive_misses = 0
            else:
                consecutive_misses = prev_misses
        elif exact_hits == 0:
            consecutive_misses = prev_misses + 1
        else:
            consecutive_misses = 0
        
        # Compute window decay (rolling hit rate decline)
        prev_hit_rate = prev_health.get("current_hit_rate", current_hit_rate)
        if prev_hit_rate > 0:
            window_decay = (prev_hit_rate - current_hit_rate) / prev_hit_rate
            window_decay = max(0.0, window_decay)  # Only track decay, not improvement
        
        # Survivor churn: how many survivors changed?
        prev_survivor_count = prev_health.get("survivor_count", len(survivors))
        # Simplified: would need survivor ID tracking for proper churn
        if prev_survivor_count > 0:
            survivor_churn = abs(len(survivors) - prev_survivor_count) / prev_survivor_count
    
    # Determine stability status
    if consecutive_misses >= 5:
        stability = "degraded"
    elif consecutive_misses >= 3 or window_decay > 0.3:
        stability = "warning"
    elif survivor_churn > 0.3:
        stability = "unstable"
    else:
        stability = "stable"
    
    return {
        "current_hit_rate": round(current_hit_rate, 4),
        "window_decay": round(window_decay, 4),
        "survivor_churn": round(survivor_churn, 4),
        "survivor_count": len(survivors),
        "model_stability": stability,
        "consecutive_misses": consecutive_misses
    }


# =============================================================================
# SUMMARY FLAGS & RECOMMENDATIONS
# =============================================================================

def generate_summary_flags(
    prediction_validation: Dict[str, Any],
    confidence_calibration: Dict[str, Any],
    survivor_performance: Dict[str, Any],
    feature_diagnostics: Dict[str, Any],
    pipeline_health: Dict[str, Any],
    policies: Dict[str, Any]
) -> List[str]:
    """
    Generate summary flags based on diagnostic results.
    
    Returns:
        List of flag strings indicating issues/status
    """
    flags = []
    
    # Get thresholds from policies
    triggers = policies.get("retrain_triggers", {})
    regime_triggers = policies.get("regime_shift_triggers", {})
    
    # Prediction quality flags
    if prediction_validation.get("exact_hits", 0) == 0:
        flags.append("NO_EXACT_HITS")
    
    if prediction_validation.get("pool_coverage", 0) < 0.01:
        flags.append("LOW_POOL_COVERAGE")
    
    hit_rate = prediction_validation.get("exact_hits", 0) / max(prediction_validation.get("pool_size", 1), 1)
    if hit_rate < triggers.get("hit_rate_collapse_threshold", 0.01):
        flags.append("WEAK_SIGNAL")
    
    # Confidence calibration flags
    if confidence_calibration.get("overconfidence_detected", False):
        flags.append("OVERCONFIDENT_MODEL")
    
    if confidence_calibration.get("underconfidence_detected", False):
        flags.append("UNDERCONFIDENT_MODEL")
    
    correlation = confidence_calibration.get("predicted_vs_actual_correlation", 0)
    if correlation < triggers.get("confidence_drift_threshold", 0.2):
        flags.append("CONFIDENCE_DRIFT")
    
    # Survivor flags
    if survivor_performance.get("hit_count", 0) == 0:
        flags.append("NO_SURVIVOR_HITS")
    
    if len(survivor_performance.get("reinforce_candidates", [])) > 0:
        flags.append("NEW_STRONG_SURVIVORS")
    
    # Feature flags
    if feature_diagnostics.get("dominant_feature_shift", False):
        flags.append("FEATURE_DRIFT")
    
    if not feature_diagnostics.get("schema_hash_match", True):
        flags.append("SCHEMA_MISMATCH")
    
    if feature_diagnostics.get("top_feature_turnover", 0) > 0.3:
        flags.append("HIGH_FEATURE_TURNOVER")
    
    # Pipeline health flags
    consecutive_misses = pipeline_health.get("consecutive_misses", 0)
    if consecutive_misses >= triggers.get("max_consecutive_misses", 5):
        flags.append("CONSECUTIVE_MISS_LIMIT")
    
    if pipeline_health.get("model_stability") == "degraded":
        flags.append("MODEL_DEGRADED")
    elif pipeline_health.get("model_stability") == "warning":
        flags.append("MODEL_WARNING")
    
    if pipeline_health.get("window_decay", 0) > regime_triggers.get("window_decay_threshold", 0.5):
        flags.append("HIGH_WINDOW_DECAY")
    
    if pipeline_health.get("survivor_churn", 0) > regime_triggers.get("survivor_churn_threshold", 0.4):
        flags.append("HIGH_SURVIVOR_CHURN")
    
    # Summary recommendation flags
    if "CONSECUTIVE_MISS_LIMIT" in flags or "CONFIDENCE_DRIFT" in flags:
        flags.append("RETRAIN_RECOMMENDED")
    
    if "HIGH_WINDOW_DECAY" in flags and "HIGH_SURVIVOR_CHURN" in flags:
        flags.append("REGIME_SHIFT_POSSIBLE")
    
    return sorted(set(flags))


def generate_recommended_actions(
    summary_flags: List[str],
    pipeline_health: Dict[str, Any],
    policies: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Generate recommended actions based on flags.
    
    Returns:
        Dict of recommended actions and parameter adjustments
    """
    actions = {
        "retrain_step_5": False,
        "rerun_step_3": False,
        "rerun_step_1": False,
        "human_review_required": False,
        "parameter_adjustments": {}
    }
    
    # Determine required actions
    if "RETRAIN_RECOMMENDED" in summary_flags:
        actions["retrain_step_5"] = True
        actions["rerun_step_3"] = True
    
    if "REGIME_SHIFT_POSSIBLE" in summary_flags:
        actions["rerun_step_1"] = True
        actions["human_review_required"] = True
    
    if "SCHEMA_MISMATCH" in summary_flags:
        actions["human_review_required"] = True
    
    if "MODEL_DEGRADED" in summary_flags:
        actions["retrain_step_5"] = True
        actions["rerun_step_3"] = True
    
    # Suggest parameter adjustments
    if "OVERCONFIDENT_MODEL" in summary_flags:
        actions["parameter_adjustments"]["confidence_threshold"] = "-0.1"
    
    if "UNDERCONFIDENT_MODEL" in summary_flags:
        actions["parameter_adjustments"]["confidence_threshold"] = "+0.1"
    
    if "WEAK_SIGNAL" in summary_flags:
        actions["parameter_adjustments"]["pool_size"] = "+10"
    
    if "LOW_POOL_COVERAGE" in summary_flags:
        actions["parameter_adjustments"]["pool_size"] = "+5"
    
    # Check v1 approval requirements
    v1_approval = policies.get("v1_approval_required", {})
    if v1_approval.get("retrain_execution", True) and actions["retrain_step_5"]:
        actions["human_review_required"] = True
    
    if v1_approval.get("regime_reset", True) and actions["rerun_step_1"]:
        actions["human_review_required"] = True
    
    return actions


# =============================================================================
# FINGERPRINT
# =============================================================================

def compute_data_fingerprint(
    actual_draw: Dict[str, Any],
    predictions: List[Dict[str, Any]]
) -> str:
    """Compute fingerprint for this diagnostic run."""
    data = {
        "draw": actual_draw.get("raw_value"),
        "draw_id": actual_draw.get("draw_id"),
        "prediction_count": len(predictions)
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:8]


# =============================================================================
# MAIN DIAGNOSTIC GENERATOR
# =============================================================================

PRE_RELEASE_UNAVAILABLE = "RELEASE STATUS UNAVAILABLE"
GOVERNED_GRADING_UNAVAILABLE = "GOVERNED GRADING UNAVAILABLE"
_PRE_RELEASE_CHECKED = "DATASET AND SEALED GRADING ONLY"
_PRE_RELEASE_HEALTHY = ("GRADED_HIT", "GRADED_MISS", "ABSTAINED")
_PRE_RELEASE_OTHER_STATES = (
    "PENDING", "SUPERSEDED", "ERROR_MISSING", "ERROR_MALFORMED", "ERROR_VALUE",
    "ERROR_STALE", "ERROR_NOT_FROZEN", "ERROR_SEAL_UNPROVEN", "ERROR_TARGET_MISMATCH",
    "ERROR_SEAL_DAMAGED",
)
_PRE_RELEASE_WARNINGS = (
    ("due_unsettled", "DUE GRADE UNSETTLED"),
    ("seal_damaged_after_final", "SEAL OR LEDGER DAMAGED"),
    ("counted_ledger_unreadable", "COUNTED LEDGER LINE UNREADABLE"),
    ("seal_loss_seen", "SEAL LOSS SEEN, COUNT UNSETTLED"),
    ("outcome_known_unreadable", "OUTCOME KNOWN LOG UNREADABLE"),
    ("torn_grade_line", "GRADE FILE TORN LAST LINE"),
    ("release_record_error", "RELEASE RECORD UNREADABLE"),
)


def _pre_release_preview(dataset_pointer, sealed_ledger, pool_grades, sealed_arm,
                         producer_search_dirs, outcome_known_log):
    from utils.staged_label import staged_label

    _, _, sealed = load_sealed_grading(
        dataset_pointer, sealed_ledger, pool_grades, sealed_arm, producer_search_dirs,
        write_grades=False, outcome_known_log=outcome_known_log, quiet=True,
    )
    state = (sealed.get("due_grade") or {}).get("state")
    statuses = []
    if state not in _PRE_RELEASE_HEALTHY:
        if type(state) is str and state in _PRE_RELEASE_OTHER_STATES:
            statuses.append(state)
        else:
            statuses.append("DUE GRADE MISSING" if state is None else "UNKNOWN DUE GRADE STATE")
    statuses.extend(word for flag, word in _PRE_RELEASE_WARNINGS if sealed.get(flag))
    if not statuses:
        for error in sealed.get("grade_error_states", ()):
            word = error if error in _PRE_RELEASE_OTHER_STATES else "INVALID GRADING DATA"
            if word not in statuses:
                statuses.append(word)
        if not statuses and sealed.get("seal_file_damage"):
            statuses.append("SEAL OR LEDGER DAMAGED")
        if not statuses and sealed.get("primary_arm") is None:
            statuses.append("DUE GRADE UNSETTLED")
    if statuses:
        return {"status": "\n".join(statuses)}
    return {"status": PRE_RELEASE_UNAVAILABLE,
            "version": staged_label(sealed["grading_version_id"]),
            "checked": _PRE_RELEASE_CHECKED}


def generate_diagnostics(
    prediction_pool_path: str = DEFAULT_PREDICTION_POOL,
    confidence_map_path: str = DEFAULT_CONFIDENCE_MAP,
    lottery_history_path: str = DEFAULT_LOTTERY_HISTORY,
    model_meta_path: str = DEFAULT_MODEL_META,
    survivors_path: str = DEFAULT_SURVIVORS,
    policies_path: str = DEFAULT_POLICIES,
    pool_source: str = "legacy",
    dataset_pointer: str = DEFAULT_DATASET_POINTER,
    sealed_ledger: str = DEFAULT_SEALED_LEDGER,
    pool_grades: str = DEFAULT_POOL_GRADES,
    sealed_arm: Optional[str] = None,
    producer_search_dirs: Optional[List[str]] = None,
    write_grades: bool = True,
    outcome_known_log: str = DEFAULT_OUTCOME_KNOWN,
    carry_step1_generation: bool = False,      # [B161] sealed only, see load_sealed_grading
    all_new_draws: bool = False,               # [M1 item 16] sealed only, see load_sealed_grading
    *, pre_release: bool = False,
) -> Dict[str, Any]:
    """
    Generate complete post-draw diagnostics.

    [grading link] pool_source 'legacy' (default) is today's behaviour. 'sealed' grades Step 6's
    sealed ledger (load_sealed_grading); prediction_validation then also carries grade_state,
    membership_hit, k_distinct, baseline_p, and the result carries a 'sealed_grading' block.
    
    Returns:
        Full diagnostics structure per Chapter 13 schema
    """
    if pre_release:
        if pool_source != "sealed" or write_grades:
            raise ValueError(GOVERNED_GRADING_UNAVAILABLE)
        return _pre_release_preview(dataset_pointer, sealed_ledger, pool_grades, sealed_arm,
                                    producer_search_dirs, outcome_known_log)

    timestamp = datetime.now(timezone.utc)
    run_id = f"chapter13_{timestamp.strftime('%Y%m%d_%H%M%S')}"
    
    print(f"\n{'='*60}")
    print(f"CHAPTER 13 DIAGNOSTICS — {run_id}")
    print(f"{'='*60}")
    
    # Load all inputs
    print("\n📂 Loading inputs...")
    
    if pool_source not in POOL_SOURCES:
        raise ValueError(f"pool_source {pool_source!r} not in {POOL_SOURCES}")
    # [hash policy B10] legacy route: sha256 of the bytes of each input it reads (None = absent)
    shas: Optional[Dict[str, Any]] = {} if pool_source == "legacy" else None
    sealed_block = None
    if pool_source == "sealed":
        predictions, sealed_actual, sealed_block = load_sealed_grading(
            dataset_pointer, sealed_ledger, pool_grades, sealed_arm, producer_search_dirs,
            write_grades=write_grades, outcome_known_log=outcome_known_log,
            carry_step1_generation=carry_step1_generation, all_new_draws=all_new_draws)
        _dg = sealed_block["due_grade"] or {}
        print(f"   ✅ Sealed pools: {sealed_block['new_grades']} new grade(s); due "
              f"{sealed_block['due_target']} -> {_dg.get('state')}")
    else:
        predictions_data = load_predictions(prediction_pool_path, shas)
        predictions = predictions_data.get("predictions", [])
    print(f"   ✅ Predictions: {len(predictions)} loaded")
    
    confidence_map = load_confidence_map(confidence_map_path, shas)
    print(f"   ✅ Confidence map: {len(confidence_map)} entries")
    
    actual_draw = sealed_actual if pool_source == "sealed" else load_latest_draw(lottery_history_path, shas)
    print(f"   ✅ Actual draw: {actual_draw['draw']} (ID: {actual_draw['draw_id']})")
    
    model_meta = load_model_meta(model_meta_path, shas)
    print(f"   ✅ Model meta: {model_meta.get('model_type', 'unknown')}")
    
    survivors = load_survivors(survivors_path, shas)
    print(f"   ✅ Survivors: {len(survivors)} loaded")
    
    policies = load_json_safe(policies_path, {}, shas)
    print(f"   ✅ Policies: loaded")
    
    # Phase 9A: Load selfplay telemetry (observational only)
    learning_telemetry = load_learning_telemetry(sha_sink=shas)
    if learning_telemetry:
        print(f"   ✅ Learning telemetry: {learning_telemetry.get('models_trained_total', 0)} models trained")
        if learning_telemetry.get('health_warnings'):
            print(f"      ⚠️  Warnings: {len(learning_telemetry['health_warnings'])}")
    else:
        print(f"   ⚠️  Learning telemetry: not available (selfplay not run)")
    
    previous = load_previous_diagnostics(shas)
    if previous:
        print(f"   ✅ Previous diagnostics: {previous.get('run_id', 'unknown')}")
    else:
        print(f"   ⚠️  No previous diagnostics to compare with ({PREVIOUS_DIAGNOSTICS} is missing or "
              f"empty): a first run, or the file was removed")
    
    # Compute all metrics
    print("\n📊 Computing metrics...")
    
    prediction_validation = compute_prediction_validation(predictions, actual_draw)
    if sealed_block is not None:  # [grading link] beside the legacy fields, which keep their meaning
        _dg = sealed_block["due_grade"] or {}
        prediction_validation["grade_state"] = _dg.get("state", "ERROR_MISSING")
        prediction_validation["membership_hit"] = _dg.get("membership_hit")
        # B133 fix round 4 (owner 2026-12-20 1:05 PM, item 1, attack s474a F5): while the due
        # answer is unsettled on this grading version, the block says so and reports no hit:
        # membership_hit is None and a GRADED_HIT found on another version reads UNSETTLED (the
        # pool was not read: load_sealed_grading). Any other state found stays as history (main's
        # back-fill re-read, test_grading_link G41); it claims no hit
        if sealed_block.get("due_unsettled"):
            prediction_validation["due_unsettled"] = sealed_block["due_unsettled"]
            prediction_validation["membership_hit"] = None
            if prediction_validation["grade_state"] == "GRADED_HIT":
                prediction_validation["grade_state"] = GRADE_STATE_UNSETTLED
        prediction_validation["k_distinct"] = _dg.get("k_distinct")
        prediction_validation["baseline_p"] = _dg.get("baseline_p")
        prediction_validation["grade_new"] = bool(_dg.get("newly_written"))  # fix 1 (B3)
        # fix 4 (F8): the streak derived from the primary arm's durable grades (None: no primary)
        _ms = sealed_block.get("miss_streak")
        prediction_validation["sealed_consecutive_misses"] = (
            _ms["consecutive_misses"] if isinstance(_ms, dict) else None)
        prediction_validation["sealed_counted_hit_rate"] = (
            (_ms["hits"] / _ms["counted"]) if isinstance(_ms, dict) and _ms["counted"] else None)
    print(f"   ✅ Prediction validation: {prediction_validation['exact_hits']} hits")
    
    confidence_calibration = compute_confidence_calibration(
        predictions, actual_draw, confidence_map
    )
    print(f"   ✅ Confidence calibration: mean={confidence_calibration['mean_confidence']}")
    
    survivor_performance = compute_survivor_performance(
        survivors, actual_draw, previous
    )
    print(f"   ✅ Survivor performance: {survivor_performance['hit_count']} hits")
    
    feature_diagnostics = compute_feature_diagnostics(model_meta, previous)
    print(f"   ✅ Feature diagnostics: turnover={feature_diagnostics['top_feature_turnover']}")
    
    pipeline_health = compute_pipeline_health(
        prediction_validation, survivors, previous
    )
    print(f"   ✅ Pipeline health: {pipeline_health['model_stability']}")
    
    # Generate flags and recommendations
    print("\n🚩 Generating flags...")
    
    summary_flags = generate_summary_flags(
        prediction_validation,
        confidence_calibration,
        survivor_performance,
        feature_diagnostics,
        pipeline_health,
        policies
    )
    print(f"   Flags: {summary_flags if summary_flags else '(none)'}")
    
    recommended_actions = generate_recommended_actions(
        summary_flags, pipeline_health, policies
    )
    print(f"   Actions: retrain={recommended_actions['retrain_step_5']}, "
          f"step3={recommended_actions['rerun_step_3']}, "
          f"step1={recommended_actions['rerun_step_1']}")
    
    # Build final diagnostics
    diagnostics = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "draw_id": actual_draw["draw_id"],
        "draw_timestamp": actual_draw["timestamp"],
        "draw_source": actual_draw.get("draw_source", "external"),
        "data_fingerprint": compute_data_fingerprint(actual_draw, predictions),
        "generated_at": timestamp.isoformat(),
        
        "prediction_validation": prediction_validation,
        "confidence_calibration": confidence_calibration,
        "survivor_performance": survivor_performance,
        "feature_diagnostics": feature_diagnostics,
        "pipeline_health": pipeline_health,
        
        "summary_flags": summary_flags,
        "recommended_actions": recommended_actions,
        
        # Phase 9A: Selfplay learning health (observational only)
        "selfplay_health": {
            "available": learning_telemetry is not None,
            "models_trained_total": learning_telemetry.get("models_trained_total", 0) if learning_telemetry else 0,
            "models_trained_last_hour": learning_telemetry.get("models_trained_last_hour", 0) if learning_telemetry else 0,
            "fitness_best": learning_telemetry.get("fitness_best", 0.0) if learning_telemetry else 0.0,
            "policy_entropy": learning_telemetry.get("policy_entropy") if learning_telemetry else None,
            "last_promotion_days_ago": learning_telemetry.get("last_promotion_days_ago") if learning_telemetry else None,
            "health_warnings": learning_telemetry.get("health_warnings", []) if learning_telemetry else [],
            "current_best_policy": learning_telemetry.get("current_best_policy") if learning_telemetry else None
        }
    }
    if sealed_block is not None:  # [grading link] sealed only; legacy output unchanged
        diagnostics["sealed_grading"] = sealed_block
    if shas is not None:  # [hash policy B10] legacy only, one added key: {role: {path, sha256}}
        _roles = (("prediction_pool", prediction_pool_path), ("confidence_map", confidence_map_path),
                  ("lottery_history", lottery_history_path), ("model_meta", model_meta_path),
                  ("survivors", survivors_path), ("policies", policies_path),
                  ("learning_telemetry", LEARNING_TELEMETRY_FILE),
                  ("previous_diagnostics", PREVIOUS_DIAGNOSTICS))
        diagnostics["input_sha256"] = {r: {"path": p, "sha256": shas.get(p)} for r, p in _roles}
    
    return diagnostics


# =============================================================================
# OUTPUT & ARCHIVAL
# =============================================================================

def save_diagnostics(
    diagnostics: Dict[str, Any],
    output_path: str = DEFAULT_OUTPUT,
    history_dir: str = DEFAULT_HISTORY_DIR,
    archive: bool = True
) -> Tuple[str, Optional[str]]:
    """
    Save diagnostics to file and optionally archive.
    Call it inside the previous_diagnostics_lock() block that generated them.
    
    Returns:
        Tuple of (output_path, archive_path or None)
    """
    archive_path = None
    if archive:
        # Archive with timestamp
        timestamp = diagnostics.get("generated_at", datetime.now(timezone.utc).isoformat())
        ts_clean = timestamp.replace(":", "").replace("-", "").replace("T", "_")[:15]
        archive_path = os.path.join(history_dir, f"{ts_clean}_diagnostics.json")
    _check_previous_paths(output_path, *([archive_path] if archive else []))

    # Save current diagnostics
    with storage(output_path), open(output_path, 'w') as f:
        json.dump(diagnostics, f, indent=2)
    print(f"\n💾 Saved: {output_path}")
    
    # Save as previous for next comparison
    _replace_previous_diagnostics(diagnostics)
    
    if archive:
        # Create history directory
        with storage(archive_path, f"This run is already saved: do not run again for this draw. Fix "
                     f"the permission or the disk fault, then copy {output_path} there by hand"):
            Path(history_dir).mkdir(exist_ok=True)
            shutil.copy(output_path, archive_path)
        print(f"📦 Archived: {archive_path}")
    
    return output_path, archive_path


def show_status(
    output_path: str = DEFAULT_OUTPUT,
    history_dir: str = DEFAULT_HISTORY_DIR
) -> None:
    """Show current diagnostics status."""
    print(f"\n{'='*60}")
    print("CHAPTER 13 DIAGNOSTICS — Status")
    print(f"{'='*60}")
    
    # Current diagnostics
    if os.path.exists(output_path):
        diag = load_json_safe(output_path)
        print(f"\n📄 Current Diagnostics ({output_path}):")
        print(f"   Run ID: {diag.get('run_id', 'N/A')}")
        print(f"   Draw ID: {diag.get('draw_id', 'N/A')}")
        print(f"   Generated: {diag.get('generated_at', 'N/A')}")
        
        pv = diag.get("prediction_validation", {})
        print(f"   Exact Hits: {pv.get('exact_hits', 'N/A')}/{pv.get('pool_size', 'N/A')}")
        
        ph = diag.get("pipeline_health", {})
        print(f"   Stability: {ph.get('model_stability', 'N/A')}")
        print(f"   Consecutive Misses: {ph.get('consecutive_misses', 'N/A')}")
        
        flags = diag.get("summary_flags", [])
        print(f"   Flags: {flags if flags else '(none)'}")
    else:
        print(f"\n📄 No current diagnostics ({output_path} not found)")
    
    # History
    if os.path.exists(history_dir):
        files = sorted(Path(history_dir).glob("*_diagnostics.json"))
        print(f"\n📦 Diagnostics History ({history_dir}):")
        print(f"   Total archived: {len(files)}")
        if files:
            print(f"   Latest: {files[-1].name}")
            print(f"   Oldest: {files[0].name}")
    else:
        print(f"\n📦 No history directory ({history_dir})")
    
    print()


# =============================================================================
# MAIN
# =============================================================================

class _PreReleaseParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "INVALID DIAGNOSTICS ARGUMENTS\n")


def _pre_release_requested(argv):
    return any(arg.partition("=")[0] == "--pre-release" for arg in argv)


def main():
    pre_release = _pre_release_requested(sys.argv[1:])
    parser_class = _PreReleaseParser if pre_release else argparse.ArgumentParser
    parser = parser_class(
        description="Chapter 13 Diagnostics Engine — Compare predictions to reality",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  --generate         Generate diagnostics for latest draw (default)
  --status           Show current diagnostics status
  --dry-run          Generate but don't save diagnostics

Inputs (all optional, use defaults if not specified):
  --predictions      Prediction pool from Step 6 (default: prediction_pool.json)
  --confidence       Confidence map from Step 6 (default: confidence_map.json)
  --history          Lottery history with latest draw (default: lottery_history.json)
  --model-meta       Model metadata from Step 5 (default: best_model.meta.json)
  --survivors        Survivors from Step 3 (default: survivors_with_scores.json)
  --policies         WATCHER policies (default: watcher_policies.json)

Output:
  --output           Output file (default: post_draw_diagnostics.json)
  --history-dir      Archive directory (default: diagnostics_history/)
  --no-archive       Don't archive to history directory

Examples:
  python3 chapter_13_diagnostics.py --generate
  python3 chapter_13_diagnostics.py --status
  python3 chapter_13_diagnostics.py --dry-run
  python3 chapter_13_diagnostics.py --generate --output custom_diagnostics.json
        """
    )
    
    # Mode selection
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--generate", action="store_true", default=True,
                           help="Generate diagnostics (default)")
    mode_group.add_argument("--status", action="store_true",
                           help="Show current status")
    mode_group.add_argument("--dry-run", action="store_true",
                           help="Generate but don't save")
    
    # Input files
    parser.add_argument("--predictions", type=str, default=DEFAULT_PREDICTION_POOL,
                       help=f"Prediction pool file (default: {DEFAULT_PREDICTION_POOL})")
    parser.add_argument("--confidence", type=str, default=DEFAULT_CONFIDENCE_MAP,
                       help=f"Confidence map file (default: {DEFAULT_CONFIDENCE_MAP})")
    parser.add_argument("--history", type=str, default=DEFAULT_LOTTERY_HISTORY,
                       help=f"Lottery history file (default: {DEFAULT_LOTTERY_HISTORY})")
    parser.add_argument("--model-meta", type=str, default=DEFAULT_MODEL_META,
                       help=f"Model metadata file (default: {DEFAULT_MODEL_META})")
    parser.add_argument("--survivors", type=str, default=DEFAULT_SURVIVORS,
                       help=f"Survivors file (default: {DEFAULT_SURVIVORS})")
    parser.add_argument("--policies", type=str, default=DEFAULT_POLICIES,
                       help=f"Policies file (default: {DEFAULT_POLICIES})")
    
    # Output options
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT,
                       help=f"Output file (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--history-dir", type=str, default=DEFAULT_HISTORY_DIR,
                       help=f"Archive directory (default: {DEFAULT_HISTORY_DIR})")
    parser.add_argument("--no-archive", action="store_true",
                       help="Don't archive to history directory")

    # [grading link] pool source (default legacy = unchanged)
    parser.add_argument("--pool-source", choices=list(POOL_SOURCES), default="legacy",
                       help="'legacy' (default): --predictions + --history draws[-1], unchanged. "
                            "'sealed': grade Step 6's sealed ledger against the pointer version")
    parser.add_argument("--dataset-pointer", type=str, default=DEFAULT_DATASET_POINTER,
                       help=f"[sealed] dataset pointer (default: {DEFAULT_DATASET_POINTER})")
    parser.add_argument("--sealed-ledger", type=str, default=DEFAULT_SEALED_LEDGER,
                       help=f"[sealed] Step 6 sealed pools (default: {DEFAULT_SEALED_LEDGER})")
    parser.add_argument("--pool-grades", type=str, default=DEFAULT_POOL_GRADES,
                       help=f"[sealed] append-only grade file (default: {DEFAULT_POOL_GRADES})")
    parser.add_argument("--sealed-arm", type=str, default=None,
                       help="[sealed] the predeclared PRIMARY arm: the counted summary, the due "
                            "grade and the miss streak are this arm's only (default: the ledger's "
                            "only arm; with several arms and none declared nothing is counted)")
    parser.add_argument("--outcome-known-log", type=str, default=DEFAULT_OUTCOME_KNOWN,
                       help=f"[sealed] when each outcome first became known to TFM (default: "
                            f"{DEFAULT_OUTCOME_KNOWN}); a seal must predate it to count")
    parser.add_argument("--producer-dataset-dir", action="append", default=None,
                       help="[sealed] extra directory to search for producer datasets by sha256 "
                            "(the pointer's directory is always searched)")
    
    if pre_release:
        parser.add_argument("--pre-release", action="store_true",
                            help="show only approved pre-release diagnostics")
    args = parser.parse_args()

    if pre_release:
        if args.status:
            print(PRE_RELEASE_UNAVAILABLE)
            return 0
        if not args.dry_run or args.pool_source != "sealed":
            print(GOVERNED_GRADING_UNAVAILABLE)
            return 2
        from miner.dataset_authority import DatasetAuthorityError, DatasetIdentityError

        try:
            public = generate_diagnostics(
                pool_source="sealed", dataset_pointer=args.dataset_pointer,
                sealed_ledger=args.sealed_ledger, pool_grades=args.pool_grades,
                sealed_arm=args.sealed_arm, producer_search_dirs=args.producer_dataset_dir,
                outcome_known_log=args.outcome_known_log, write_grades=False, pre_release=True,
            )
        except DatasetIdentityError:
            print("DATASET VERSION INVALID")
            return 99
        except DatasetAuthorityError:
            print("DATASET POINTER OR VERSION INVALID")
            return 99
        except FileNotFoundError:
            print("GRADING INPUT MISSING")
            return 1
        except ValueError:
            print("INVALID GRADING DATA")
            return 2
        except Exception:
            print("GRADING FAILED")
            return 99
        print(json.dumps(public, indent=2) if "version" in public else public["status"])
        return 0
    
    try:
        if args.status:
            show_status(args.output, args.history_dir)
            return 0
        
        # M1 item 20: one saving run at a time in this folder; a dry run writes nothing, so no lock
        with (contextlib.nullcontext() if args.dry_run else previous_diagnostics_lock(args.output)):
            # Generate diagnostics
            diagnostics = generate_diagnostics(
                prediction_pool_path=args.predictions,
                confidence_map_path=args.confidence,
                lottery_history_path=args.history,
                model_meta_path=args.model_meta,
                survivors_path=args.survivors,
                policies_path=args.policies,
                **({} if args.pool_source == "legacy" else dict(
                    pool_source=args.pool_source, dataset_pointer=args.dataset_pointer,
                    sealed_ledger=args.sealed_ledger, pool_grades=args.pool_grades,
                    sealed_arm=args.sealed_arm, producer_search_dirs=args.producer_dataset_dir,
                    outcome_known_log=args.outcome_known_log,
                    write_grades=not args.dry_run)),   # fix 2 (B4): a dry run writes no grade
            )
        
            if args.dry_run:
                print(f"\n{'='*60}")
                print("DRY RUN — Diagnostics not saved")
                print(f"{'='*60}")
                print(json.dumps(diagnostics, indent=2))
                return 0
        
            # Save and archive
            save_diagnostics(
                diagnostics,
                output_path=args.output,
                history_dir=args.history_dir,
                archive=not args.no_archive
            )
        
        print(f"\n✅ Diagnostics complete")
        return 0
        
    except FileNotFoundError as e:
        print(f"\n❌ File not found: {e}")
        return 1
    except ValueError as e:
        print(f"\n❌ Value error: {e}")
        return 2
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 99


if __name__ == "__main__":
    sys.exit(main())
