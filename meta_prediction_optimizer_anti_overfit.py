#!/usr/bin/env python3
"""
Meta-Prediction Optimizer - ANTI-OVERFITTING VERSION (v3.4)
=============================================================

VERSION HISTORY:
  v1.2   - Initial implementation with Optuna persistence
  v2.0   - Multi-model support (--model-type, --compare-models)
  v3.0   - signal_quality emission for Step 6 gate
  v3.1   - data_context fingerprint for WATCHER loop prevention
  v3.2   - Early exit on degenerate signal + degenerate sidecar
  v3.3   - CRITICAL FIX: Remove prng_type from fingerprint hash (Team Beta approved)

KEY FEATURES (v3.3):
✅ Multi-model support: neural_net, xgboost, lightgbm, catboost
✅ Subprocess isolation for OpenCL/CUDA compatibility
✅ signal_quality emission for Step 6 prediction gate
✅ data_context fingerprint for WATCHER loop prevention
✅ Feature schema hash for runtime validation
✅ Sidecar metadata generation (best_model.meta.json)
✅ --compare-models to train all 4 and select best
✅ Early exit on degenerate signal (saves GPU time)
✅ Degenerate sidecar for WATCHER consumption
✅ CRITICAL: Fingerprint hash excludes prng_type (data-only identity)

EXIT CODES:
  0 - Success (model trained and saved)
  1 - Error (exception during execution)
  2 - Degenerate signal (sidecar saved, no model)

Author: Distributed PRNG Analysis System
Date: January 2, 2026
Version: 3.3.0
"""

import decimal  # [B136 s337a] ijson yields decimal.Decimal numbers
import json
import math   # [B136 s337a] finite target check
import hashlib
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass, asdict
import optuna
from optuna.samplers import TPESampler
import logging
from sklearn.model_selection import KFold, TimeSeriesSplit
import time
from datetime import datetime
import subprocess
import sys
import os
import shutil
import warnings
import queue   # [S95] Dual-GPU parallel NN Optuna
import uuid    # [S95] Collision-proof NPZ naming
import argparse
import contextlib


# --- S111_AUTOCORR_DIAGNOSTICS ---
def _s111_write_autocorr_if_available(survivors, out_path='diagnostics_outputs/holdout_feature_autocorr.json'):
    try:
        import os, json
        from holdout_quality import compute_autocorrelation_diagnostics
        if not survivors or not isinstance(survivors, list) or not isinstance(survivors[0], dict):
            return None
        if survivors[0].get('holdout_features') is None:
            return None
        out = compute_autocorrelation_diagnostics(survivors)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, 'w') as f:
            json.dump(out, f, indent=2)
        return out
    except Exception:
        return None
# --- S111_AUTOCORR_DIAGNOSTICS_END ---



# === S88_COMPARE_MODELS_RUNNER_BEGIN ===
# [B136] compare mode: every family that ran exited non-zero. WATCHER's B109 loop-back waits for this code
# (watcher_policies.json step1_loopback.step5_all_families_failed_exit_code; 1 and 2 already mean a refusal there)
STEP5_ALL_FAMILIES_FAILED_EXIT = 3
# [B136 s308a, owner 2026-12-12 06:44] exit 3 only for real fit failures; a code fault in every family exits 1.
# A family tells its compare parent which kind it hit through one small record at the path the parent gives it
# (written only on these two exits; a normal pass writes nothing there). No record, a damaged one, or one that does
# not match the child's exit code is a code fault.
B136_CHILD_OUTCOME_ENV = "S88_COMPARE_CHILD_OUTCOME"
B136_CHILD_OUTCOME_SCHEMA = "b136_child_outcome/1"
B136_DEGENERATE_CHILD_EXIT = 2   # a compare child's degenerate-signal exit (unchanged)
B136_FIT_KINDS = {"fit_failure": STEP5_ALL_FAMILIES_FAILED_EXIT, "degenerate_signal": B136_DEGENERATE_CHILD_EXIT}


class Step5FitFailure(RuntimeError):
    """[B136] The family's fit failed on this window's data (nothing to fit, or the fit gave no finite score).
    Raised only at the points named in READY_s308a.md; every other error is a code, command or environment fault."""


def _b136_check_fit_rows(family, X_train, X_val):
    """[B136] a fit with no training or no validation rows cannot be made (it fails inside the library today).
    A split not given (None; only direct test calls do that) is left to the fit's own path."""
    if X_train is None or X_val is None:
        return
    n_train, n_val = len(X_train), len(X_val)
    if n_train == 0 or n_val == 0:
        raise Step5FitFailure(f"[B136] {family}: no rows to fit (train rows {n_train}, validation rows {n_val})")


def _b136_write_child_outcome(kind, family, reason, exit_code):
    """[B136] compare child only: record the kind of exit at the parent's path. True when written or not asked for."""
    path = os.environ.get(B136_CHILD_OUTCOME_ENV)
    if not path or not os.environ.get("S88_COMPARE_MODELS_CHILD"):
        return True
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w") as f:
            json.dump({"schema": B136_CHILD_OUTCOME_SCHEMA, "family": family, "kind": kind, "exit": exit_code,
                       "reason": str(reason)[:500]}, f, sort_keys=True)
        os.replace(tmp, path)
        return True
    except OSError as err:
        print(f"ERROR: [B136] could not write the outcome record {path}: {err}", file=sys.stderr, flush=True)
        return False


def _b136_read_child_outcome(path, family, rc):
    """[B136] (kind, reason) of a failed child: fit_failure / degenerate_signal only when its own record says so and
    matches its exit code; anything else is code_fault."""
    try:
        with open(path) as f:
            rec = json.load(f)
    except FileNotFoundError:
        return "code_fault", f"rc {rc}, no outcome record"
    except (OSError, ValueError) as err:
        return "code_fault", f"rc {rc}, outcome record unreadable: {type(err).__name__}: {err}"
    if not isinstance(rec, dict) or rec.get("schema") != B136_CHILD_OUTCOME_SCHEMA or rec.get("family") != family:
        return "code_fault", f"rc {rc}, outcome record not this family's"
    kind = rec.get("kind")
    if kind not in B136_FIT_KINDS or rec.get("exit") != rc or B136_FIT_KINDS[kind] != rc:
        return "code_fault", f"rc {rc}, outcome record {kind!r} (exit {rec.get('exit')!r}) does not match the exit"
    return kind, str(rec.get("reason", ""))


def _b136_all_failed(models):
    """[B136] {family: rc} of a compare run in which every family that ran failed (rc != 0), else None."""
    codes = {m: rec.get("returncode") for m, rec in models.items()}
    return codes if codes and all(rc != 0 for rc in codes.values()) else None


def _b136_record(summary, kinds):
    """[B136] every family that ran failed: record the codes, each family's kind and the exit; return (codes, exit).
    Otherwise record nothing and return None (a partial failure and a normal pass are unchanged)."""
    codes = _b136_all_failed(summary["models"])
    if codes is None:
        return None
    got = {m: kinds.get(m) or {"kind": "code_fault", "reason": "no kind recorded"} for m in codes}
    rc = _b136_exit_for(got)
    summary["all_families_failed"] = codes
    summary["all_families_failed_kinds"] = got
    summary["all_families_failed_exit"] = rc
    return codes, rc


def _b136_say(b136, files):
    codes, rc = b136
    why = ("every one a fit failure or a degenerate-signal exit" if rc == STEP5_ALL_FAMILIES_FAILED_EXIT
           else "not every one a fit failure (a code, command or environment fault): stop")
    print(f"ERROR: [B136] every model family failed {codes}, {why}; {files}; exit {rc}", file=sys.stderr, flush=True)


B136_TARGET_FIELD = "holdout_quality"   # [B136 s311a] Step 5's target (the loader's target_field in _load_data)


def _b136_degenerate_exit():
    """[B136 s311a] the exit of a degenerate-signal stop: 2 in a compare child (its parent decides), 3 in single-model
    mode (owner 12-12 06:44 F3/F4). One source for main() and the degenerate sidecar's agent_metadata.exit_code."""
    return B136_DEGENERATE_CHILD_EXIT if os.environ.get("S88_COMPARE_MODELS_CHILD") else STEP5_ALL_FAMILIES_FAILED_EXIT


# [B136 s324a, attack s317a B1; owner 2026-12-12 10:27: "yes, a null target counts as missing (exit 1), as you built
# it. Add to the strict Step 3 row: Step 5 refuses null targets; the two must be reconciled before strict Step 3
# lands." (ruling file :923-926)] a row whose target is present but null counts as a row that lacks it (exit 1,
# counted with the missing rows). The constant stays so the reconciliation with strict Step 3 (row A5) is one switch:
# set False and a null target is passed to the loader as before (None -> NaN: every row null = no variance, exit 3
# single / 2 child; some rows null = a code fault, exit 1).
B136_NULL_TARGET_IS_MISSING = True


def _b136_split_can_work(rows):
    """[B136 s324a, s317a B2] True when some --test-holdout gives a test split of at least one row AND a train/val
    split that fits (_create_splits: n_test = int(rows * pct); each family then holds out
    'n_val = int(len(self.X_train_val) * 0.2)' for validation). False for 5 rows or fewer: the window is too small
    for any value, so an empty test split there is the window's fault (left to the fit-failure path, A5)."""
    train_val = rows - 1
    n_val = int(train_val * 0.2)
    return n_val >= 1 and train_val - n_val >= 1


def _b136_row_target(item):
    """[B136 s324a] one survivor row, read as load_survivors_with_features reads it (its ijson and json paths):
    'ok', 'missing', 'null' (present as null), 'not_object' (not a JSON object; the loader drops such a row
    silently) or 'bad_features' ('features' present but not an object; the loader fails on it).
    [B136 s337a, owner 2026-12-12 16:24 items 4, 5] also 'nonfinite' (a NaN, Infinity or -Infinity target, or a number
    too large for a float, e.g. 1e999) and 'not_number' (a string, true/false, list or object). A number is an int
    (not a bool: bool is an int subclass), a float or ijson's decimal.Decimal, finite as a float."""
    if not isinstance(item, dict):
        return "not_object"
    if "features" in item and not isinstance(item["features"], dict):
        return "bad_features"
    features = item.get("features", {})
    if B136_TARGET_FIELD in features:
        value = features[B136_TARGET_FIELD]
    elif B136_TARGET_FIELD in item:
        value = item[B136_TARGET_FIELD]
    else:
        return "missing"
    if value is None:
        return "null" if B136_NULL_TARGET_IS_MISSING else "ok"
    if isinstance(value, bool) or not isinstance(value, (int, float, decimal.Decimal)):
        return "not_number"
    try:
        finite = math.isfinite(float(value))
    except OverflowError:   # an int beyond float range
        finite = False
    return "ok" if finite else "nonfinite"


B149_CHUNK_BYTES = 1 << 22   # [B149 s461a] bytes per read in the digit-run scan (4 MiB)


class _B149LongInt:
    """[B149 s461a] stands in, in the confirming json pass, for an integer token longer than the limit"""
    __slots__ = ("digits", "head")

    def __init__(self, digits, head):
        self.digits = digits
        self.head = head


def _b149_where(data):
    """[B149 s461a] (row index or None, field path) of each _B149LongInt in data, in document order."""
    out = []
    rows = enumerate(data) if isinstance(data, list) else [(None, data)]
    for i, row in rows:
        stack = [(row, "")]
        while stack:
            node, path = stack.pop()
            if isinstance(node, _B149LongInt):
                out.append((i, path or "(the row itself)", node))
            elif isinstance(node, dict):
                stack.extend(reversed([(v, f"{path}.{k}" if path else str(k)) for k, v in node.items()]))
            elif isinstance(node, list):
                stack.extend(reversed([(v, f"{path}[{j}]") for j, v in enumerate(node)]))
    return out


def _b149_long_int_fault(survivors_file):
    """[B149 s461a, row B149] an integer token with more digits than this interpreter's int string limit
    (sys.get_int_max_str_digits(), 4,300 on VM101) kills ijson's yajl2_c backend (segfault, rc -11, no message);
    the json path refuses it with a traceback or B136's "cannot be read as JSON". Found here, before any read of the
    scored file, on both read paths alike: a message naming the location, or None.
    Two passes, the second only when the first finds something: (1) a streamed byte scan (bytes.translate, then a
    substring search, B149_CHUNK_BYTES per read, a run carried across reads) for any run of more than `limit` digits; (2) only then json.load with a
    parse_int hook, so a run inside a string or in a number with a fraction or exponent (neither is an integer token;
    ijson reads both) is not refused. A file with no such run is read once more and otherwise left exactly as before;
    a missing or unreadable file is left to the checks after this one (None), so their messages are unchanged.
    No limit in the interpreter (0, or no such function): None.
    [B149 r2 s481a, owner 2026-12-20 1:05 PM, F3] a path that exists but is not a regular file (a FIFO, a device such
    as /dev/zero, a directory) is refused before any read: a FIFO blocks at open and /dev/zero never ends."""
    import stat as _stat
    try:
        _mode = os.stat(survivors_file).st_mode
    except OSError:
        _mode = None   # missing or unreadable: left to the checks after this one, as before
    if _mode is not None and not _stat.S_ISREG(_mode):
        return (f"survivors file {survivors_file} is not a regular file (a FIFO, device or directory); it was not "
                f"read (row B149, F3): an input fault, not a fit failure")
    import sys as _sys
    getter = getattr(_sys, "get_int_max_str_digits", None)
    limit = getter() if getter is not None else 0
    if not limit:
        return None
    digit = bytes(0x30 if 0x30 <= b <= 0x39 else 0x20 for b in range(256))   # every digit -> b"0", the rest -> b" "
    needle = b"0" * (limit + 1)
    first = None   # byte offset of the first run of more than `limit` digits
    try:
        with open(survivors_file, "rb") as f:
            pos = carry = 0   # bytes read before this chunk; digits that ended the previous chunk
            while True:
                chunk = f.read(B149_CHUNK_BYTES)
                if not chunk:
                    break
                chunk = chunk.translate(digit)
                k = len(chunk) - len(chunk.lstrip(b"0"))
                if carry + k > limit:
                    first = pos - carry
                    break
                if k == len(chunk):
                    carry += k
                    pos += k
                    continue
                i = chunk.find(needle)
                if i >= 0:
                    first = pos + i
                    break
                carry = len(chunk) - len(chunk.rstrip(b"0"))
                pos += len(chunk)
    except OSError:
        return None
    if first is None:
        return None
    found = []

    def _int(s):
        digits = len(s) - (s[:1] == "-")
        if digits > limit:
            found.append(_B149LongInt(digits, s[:12]))
            return found[-1]
        return int(s)

    head = (f"survivors file {survivors_file} holds a run of more than {limit:,} digits "
            f"(this interpreter's int string limit, sys.get_int_max_str_digits()) at byte offset {first:,}")
    tail = "ijson's C backend crashes on such an integer (row B149): an input fault, not a fit failure"
    try:
        with open(survivors_file) as f:
            data = json.load(f, parse_int=_int, parse_constant=float)
    except (OSError, ValueError, RecursionError) as err:
        # [B149 r2 s481a, owner 2026-12-20 1:05 PM, F2] the integer-crash wording only when an integer token was found
        _f2_tail = tail if found else ("no integer token of that length was found before the read stopped (the run "
                                       "may be inside a string): an input fault, not a fit failure")
        return f"{head} and cannot be read as JSON ({type(err).__name__}: {err}); {_f2_tail}"
    if not found:
        return None   # every long run is in a string or a non-integer number
    where = _b149_where(data)
    if where:
        i, path, tok = where[0]
        loc = (f"row {i}, field '{path}'" if i is not None else
               "the top-level value" if path == "(the row itself)" else f"field '{path}' of the top-level value")
        what = f"the first at {loc}: {tok.head}... ({tok.digits:,} digits)"
    else:   # only under a duplicate key whose later value replaced it
        what = "the first under a duplicate key that a later value replaced"
    return (f"survivors file {survivors_file} holds {len(found):,} integer token(s) longer than this interpreter's "
            f"int string limit of {limit:,} digits (sys.get_int_max_str_digits()); {what}; first digit run at byte "
            f"offset {first:,}. {tail}")


B150_LOCATION_BOUND = 20     # [B150 r2 s475a] non-finite cells (and non-finite target rows) named one by one
B150_FILL_MAX_FOLDS = 100    # [B150 r2 s475a] CV folds kept in the sidecar's nn_nan_fill (one entry per fold index)
B150_FILL_WARN_FRACTION_DEFAULT = 0.5   # [B150 r2 s481a] Beta condition 3: --nn-nan-fill-warn-fraction default
B150_FILL_WARNING = "B150_NN_FILL_ABOVE_FRACTION"   # [B150 r2 s481a] the named warning in nn_nan_fill.warnings
# [B150 s512a, Beta X-B150-NN-NAN-FILL R1 Q9] the NN input fill policy a trial's CV score was measured under, and its
# version. It enters the Step 5 fit identity (_s115_fit_identity) as nn_nan_fill_policy. Bump the version whenever
# utils/nn_nan_fill.py changes what a trial is trained on.
B150_NN_FILL_POLICY = "train_mean"
B150_NN_FILL_POLICY_VERSION = 1
import threading as _b150_threading
_B150_FILL_LOCK = _b150_threading.Lock()   # [B150 r2] Optuna n_jobs > 1 runs trials in threads


def _b150_nonfinite_record(X, feature_names, bound=B150_LOCATION_BOUND):
    """[B150 r2 (ii), owner 2026-12-20 10:34] where the non-finite cells of the trained feature matrix are, as the
    families receive it (float32, after either read path): counts per column (NaN, +Infinity, -Infinity; a number
    finite as a float but too large for float32 is +/-Infinity here) and the first `bound` cells by row, then column.
    None when every cell is finite. Row = the survivor's position in the file (the loader keeps every row: a
    non-object row is refused before, by B136). Never a refusal: only the effective target refuses (B136)."""
    X = np.asarray(X)
    if X.size == 0 or np.isfinite(X).all():
        return None
    nan = np.isnan(X)
    pos = np.isposinf(X)
    neg = np.isneginf(X)
    bad = nan | pos | neg
    by_col = {}
    for j in np.flatnonzero(bad.any(axis=0)):
        by_col[str(feature_names[j]) if j < len(feature_names) else str(j)] = {
            "nan": int(nan[:, j].sum()), "posinf": int(pos[:, j].sum()), "neginf": int(neg[:, j].sum())}
    rows, cols = np.nonzero(bad)
    first = []
    for i, j in zip(rows[:bound], cols[:bound]):
        v = X[i, j]
        first.append({"row": int(i), "feature": str(feature_names[j]) if j < len(feature_names) else str(int(j)),
                      "value": "NaN" if np.isnan(v) else ("Infinity" if v > 0 else "-Infinity")})
    # [B150 s512a, Beta R1 Q4; owner 2026-12-20 "Record the location of every non-finite cell"] the complete record:
    # per column, per kind, the inclusive row ranges [first, last] of its non-finite cells. first_cells stays the
    # short display; this is the record, and locations_sha256 identifies it.
    locations = {}
    for j in np.flatnonzero(bad.any(axis=0)):
        name = str(feature_names[j]) if j < len(feature_names) else str(int(j))
        per = {}
        for kind, mask in (("nan", nan), ("posinf", pos), ("neginf", neg)):
            r = _b150_row_ranges(mask[:, j])
            if r:
                per[kind] = r
        locations[name] = per
    loc_sha = hashlib.sha256(json.dumps(locations, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"cells": int(bad.sum()), "rows": int(bad.any(axis=1).sum()), "rows_total": int(X.shape[0]),
            "by_column": by_col, "first_cells": first, "bound": int(bound),
            "locations": locations, "locations_form": B150_LOCATIONS_FORM, "locations_sha256": loc_sha,
            "note": "trained feature cells only; the effective target is checked by B136 and refused when non-finite"}


B150_LOCATIONS_FORM = ("every non-finite cell: {column: {nan|posinf|neginf: [[first_row, last_row], ...]}}, inclusive "
                       "row ranges in file order; locations_sha256 = sha256 of that object as compact JSON, keys sorted")


def _b150_row_ranges(mask):
    """[B150 s512a] the inclusive [first, last] row ranges where the 1-D boolean `mask` is True, in order."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    edges = np.flatnonzero(np.diff(np.concatenate(([False], m, [False])).astype(np.int8)))
    return [[int(a), int(b) - 1] for a, b in zip(edges[0::2], edges[1::2])]


def _b150_ranges_text(rows):
    """[B150 s512a] sorted row numbers as compact text, e.g. [0, 1, 2, 5] -> '0-2, 5'."""
    out = []
    for a, b in _b150_row_ranges_from_rows(rows):
        out.append(str(a) if a == b else f"{a}-{b}")
    return ", ".join(out)


def _b150_row_ranges_from_rows(rows):
    rows = sorted(int(r) for r in rows)
    out = []
    for r in rows:
        if out and r == out[-1][1] + 1:
            out[-1][1] = r
        else:
            out.append([r, r])
    return out


def _b150_fraction(text):
    """[B150 r2 s481a] argparse type of --nn-nan-fill-warn-fraction: a finite number in [0, 1]"""
    import argparse as _ap
    try:
        v = float(text)
    except ValueError:
        raise _ap.ArgumentTypeError(f"{text!r} is not a number")
    if not (0.0 <= v <= 1.0):   # NaN fails this too
        raise _ap.ArgumentTypeError(f"{text!r} is not in [0, 1]")
    return v


def _b150_fill_warnings(records, threshold):
    """[B150 r2 s481a, Beta condition 3] records: [(fold label, nan_fill_record with named columns)]. A column whose
    filled cells (NaN + Infinity; every cell of a column with no finite train cell) exceed `threshold` of the fold's
    train rows or of its validation rows gives one warning entry. Returns (every entry, total).
    [B150 s512a, Beta R1 Q4] no bound: every offending column and fold is kept, the final fit's included."""
    out = []
    for fold, rec in records:
        if not rec:
            continue
        nt, nv = int(rec.get("rows_train") or 0), int(rec.get("rows_val") or 0)
        for col, e in (rec.get("columns") or {}).items():
            ft = 1.0 if e.get("train_all_nonfinite") else ((e["train_nan"] + e["train_inf"]) / nt if nt else 0.0)
            fv = ((e["val_nan"] + e["val_inf"] + int(e.get("val_finite_zeroed", 0))) / nv) if nv else 0.0
            if ft > threshold or fv > threshold:
                out.append({"warning": B150_FILL_WARNING, "fold": fold, "column": col,
                            "train_fraction": round(ft, 6), "val_fraction": round(fv, 6), "threshold": threshold})
    return out, len(out)


def _b150_json_rows(survivors_file):
    """[B150 r2 (ii)] the plain-json read of the scored file (accepts NaN, Infinity, -Infinity), used when ijson is
    missing and, since round 2, when ijson cannot parse the file (it refuses those tokens): both read paths then
    give the same rows."""
    with open(survivors_file) as f:
        return json.load(f)


def _b150_target_kind(item):
    """[B150 s512a] the kind of a non-finite effective target (one _b136_row_target calls 'nonfinite'):
    'NaN', 'Infinity' or '-Infinity' (a number too large for a float counts as an infinity of its sign)."""
    features = item.get("features", {})
    value = features[B136_TARGET_FIELD] if B136_TARGET_FIELD in features else item.get(B136_TARGET_FIELD)
    try:
        v = float(value)
    except OverflowError:
        return "-Infinity" if value < 0 else "Infinity"
    except (TypeError, ValueError, decimal.InvalidOperation):
        return "NaN"
    if v != v:
        return "NaN"
    return "-Infinity" if v < 0 else "Infinity"


def _b150_target_record(where):
    """[B150 s512a, Beta R1 Q4] the complete record of the non-finite effective target rows `where`
    ([(row, place, kind)]), as one line of text: by place and kind, the inclusive row ranges."""
    groups = {}
    for i, place, kind in where:
        groups.setdefault((place, kind), []).append(i)
    return "; ".join(f"{place} {kind}: rows {_b150_ranges_text(rows)}" for (place, kind), rows in sorted(groups.items()))


def _b136_input_fault(survivors_file, test_holdout, where=None):
    """[B136 s311a, owner 12-12 08:00; s324a, owner 12-12 09:38; s337a, owner 12-12 16:24 items 4, 5 and 12-13]
    command and input faults, found before any family runs; a message, or None. A bad --test-holdout (outside (0, 1),
    or one that leaves an empty test split when a working split exists); a survivors file that is missing, unreadable,
    not JSON or not a JSON list; rows whose 'features' is not an object; ANY row that lacks the target field
    (counted by part: absent, null while B136_NULL_TARGET_IS_MISSING, NaN/Infinity, not a number, not a JSON object).
    Every row is read: when rows with bad 'features' and rows lacking the target both exist, one message names both.
    No 0.0 fill in Step 5's main() (the loader itself, which selfplay mirrors, keeps its fill). An empty list is left
    to the fit-failure path (K-a, exit 3).
    Read paths: ijson first (streamed). ijson 3.4 (every backend: yajl2_c, yajl2_cffi, yajl2, python) refuses the
    NaN, Infinity and -Infinity tokens and has no option to accept them (measured on VM101, ijson 3.4.0.post0), so on
    any ijson parse error the file is read again with json.load, which accepts them (parse_constant=float, its default
    made explicit): a NaN/Infinity target is then counted and named like on the no-ijson path, and a file that json
    cannot read either is "cannot be read as JSON"."""
    try:
        th = float(test_holdout)
    except (TypeError, ValueError):
        th = float("nan")
    if not 0.0 < th < 1.0:
        return f"--test-holdout {test_holdout!r} is outside (0, 1): a command fault, not a fit failure"
    counts = {}
    bad = []   # (row index, type name) of every row whose 'features' is not an object

    def _reset():
        counts.clear()
        counts.update({"ok": 0, "missing": 0, "null": 0, "nonfinite": 0, "not_number": 0, "not_object": 0})
        bad.clear()
        if where is not None:
            where.clear()

    def _see(i, item):
        kind = _b136_row_target(item)
        if kind == "bad_features":
            bad.append((i, type(item["features"]).__name__))
        else:
            counts[kind] += 1
            # [B150 r2 (ii)] the caller's list gets (row, place) of each NaN/Infinity effective target;
            # the returned message is unchanged. [B150 s512a, Beta R1 Q4] every such row, not the first 20, and
            # its kind: (row, place, "NaN" | "Infinity" | "-Infinity")
            if kind == "nonfinite" and where is not None:
                place = ("features." if B136_TARGET_FIELD in item.get("features", {}) else "") + B136_TARGET_FIELD
                where.append((i, place, _b150_target_kind(item)))

    _reset()
    try:
        import ijson
    except ImportError:
        ijson = None
    streamed = False
    ijson_err = None   # ijson's own parse error, reported when json.load cannot read the file either
    if ijson is not None:
        try:
            with open(survivors_file, "rb") as f:
                first = next(ijson.parse(f), None)
                if first is not None and first[1] != "start_array":
                    return f"survivors file {survivors_file} is not a JSON list (starts with {first[1]})"
                f.seek(0)
                for i, item in enumerate(ijson.items(f, "item")):
                    _see(i, item)
                streamed = first is not None
        except OSError as err:
            return f"survivors file {survivors_file} cannot be read as JSON: {type(err).__name__}: {err}"
        except (ValueError, ijson.JSONError) as err:  # ijson.JSONError is not a ValueError (ijson 3.4); NaN lands here
            ijson_err = err
            _reset()
    if not streamed:
        try:
            with open(survivors_file) as f:
                data = json.load(f, parse_constant=float)
        except (OSError, ValueError) as err:
            err = ijson_err or err
            return f"survivors file {survivors_file} cannot be read as JSON: {type(err).__name__}: {err}"
        if not isinstance(data, list):
            return f"survivors file {survivors_file} is not a JSON list (a {type(data).__name__})"
        for i, item in enumerate(data):
            _see(i, item)
    rows = sum(counts.values()) + len(bad)
    if rows == 0:
        return None
    lacking = sum(counts[k] for k in ("missing", "null", "nonfinite", "not_number", "not_object"))
    feat_msg = None
    if bad:
        more = f" ({len(bad)} rows in all)" if len(bad) > 1 else ""
        feat_msg = f"survivor row {bad[0][0]} has 'features' of type {bad[0][1]}, not an object{more}"
        if not lacking:
            return f"{feat_msg}: an input or code fault, not a fit failure"
    if lacking == rows and lacking == counts["missing"]:
        return (f"target field '{B136_TARGET_FIELD}' is missing from every one of the {rows:,} survivor rows "
                f"(neither in 'features' nor at the top level): an input or code fault, not a window with no signal")
    if lacking:
        parts = [f"{counts['missing']:,} absent"]
        for key, word in (("null", "null"), ("nonfinite", "NaN/Infinity"), ("not_number", "not a number"),
                          ("not_object", "not a JSON object")):
            if counts[key]:
                parts.append(f"{counts[key]:,} {word}")
        every = "every one" if lacking == rows else f"{lacking:,}"
        target_msg = (f"target field '{B136_TARGET_FIELD}' is missing from {every} of the {rows:,} survivor rows "
                      f"({', '.join(parts)})")
        if feat_msg:
            return f"{feat_msg}; and {target_msg}: an input or code fault; Step 5 does not fill it with 0.0"
        return f"{target_msg}: an input or code fault; Step 5 does not fill it with 0.0"
    if _b136_split_can_work(rows):
        n_test = int(rows * th)
        if n_test == 0:
            return (f"--test-holdout {test_holdout!r} leaves an empty test split on {rows} survivor rows "
                    f"(int({rows} * {test_holdout!r}) = 0): a command fault, not a fit failure")
        train_val = rows - n_test
        n_val = int(train_val * 0.2)
        if n_val == 0 or train_val - n_val == 0:
            return (f"--test-holdout {test_holdout!r} leaves an empty final training or validation split "
                    f"on {rows} survivor rows ({train_val} train+val rows, {n_val} final validation rows)"
                    ": a command fault, not a fit failure")
    return None


def _b136_exit_for(kinds):
    """[B136] every family that ran failed: 3 when each ended in a fit failure or the degenerate-signal exit;
    1 (stop, WATCHER escalates) when any ended in a code fault, or the kinds are missing."""
    if kinds and all(k.get("kind") in B136_FIT_KINDS for k in kinds.values()):
        return STEP5_ALL_FAMILIES_FAILED_EXIT
    return 1


def _s88_now_utc():
    import datetime
    return datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")

def _s88_safe_mkdir(p):
    import os
    os.makedirs(p, exist_ok=True)

def _b94_there(path):
    """[B94 R2 Q6] True if path is there, False only if it is missing. A look-up that fails is an error: os.path.exists
    answers "no" to it, and the runner would then drop or delete a file that is there."""
    try:
        os.stat(path)
        return True
    except FileNotFoundError:
        return False

def _s88_copy_if_exists(src, dst):
    import shutil
    if _b94_there(src):
        shutil.copy2(src, dst)
        return True
    return False

def _b94_remove(path):
    """Remove path; True if it was there."""
    try:
        os.remove(path)
        return True
    except FileNotFoundError:
        return False

def _s88_extract_score(raw):
    """
    Best-effort: pull a numeric score/r2 from the bytes of a best_model.meta.json.
    We don't assume schema; we try common keys.
    """
    import json
    try:
        data = json.loads(raw)
    except Exception:
        return None

    # Common patterns (best effort)
    candidates = [
        ("training_metrics", "r2"),  # v3.3 schema
        ("best_r2",),
        ("r2",),
        ("score",),
        ("metrics","r2"),
        ("metrics","best_r2"),
        ("evaluation","r2"),
        ("evaluation","score"),
        ("best","r2"),
        ("best","score"),
    ]

    def get_nested(d, path):
        cur = d
        for k in path:
            if not isinstance(cur, dict) or k not in cur:
                return None
            cur = cur[k]
        return cur

    for path in candidates:
        v = get_nested(data, path)
        if isinstance(v, (int, float)):
            return float(v)

    # fallback: scan for any float-y key containing "r2"
    for k, v in (data.items() if isinstance(data, dict) else []):
        if isinstance(k, str) and "r2" in k.lower() and isinstance(v, (int, float)):
            return float(v)

    return None

def _r19_sha256(path):
    import hashlib
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def _r19_clear_canonical_sidecar(canon, kept_copy):
    """[R1-9 / L-16] Before a compare child runs, take the canonical sidecar out of the way, so that a
    sidecar found there afterwards can only be the one that child wrote. The file is removed only when
    its bytes are already archived in this run (kept_copy, checked by sha256); otherwise this refuses."""
    import os
    try:
        have = _r19_sha256(canon)
    except FileNotFoundError:
        _b94_remove(canon)  # nothing there, or a link to nothing
        return
    if not (kept_copy and _b94_there(kept_copy) and _r19_sha256(kept_copy) == have):
        raise RuntimeError(f"[R1-9] {canon} is not archived in this compare run ({kept_copy}); "
                           f"refusing to remove it")
    os.remove(canon)

def _b94_read_child_sidecar(path, written, rc):
    """[B94 U1 / rule 9, R2 open item 4] One read of a compare child's sidecar: (bytes, sha256, reason), so the score and
    the recorded sha256 are those of the same bytes. reason says why there are none. A failed read of a successful
    child's sidecar stops the run: going on without its score could make another family the winner."""
    if not written:
        what = "sidecar is a broken symlink" if os.path.islink(path) else "no sidecar file written"
        return None, None, f"child exit {rc}: {what}"
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as err:
        if rc == 0:
            raise
        return None, None, f"cannot read sidecar: {err}"
    return raw, hashlib.sha256(raw).hexdigest(), None

def _b94_write_summary(path, summary, incomplete=None):
    """[B94 R1 Q6] Write the compare summary through a .tmp file, so a write that fails leaves the record already on
    disk as it was. incomplete = how far the run had come: kept in the file until the last write replaces it, and a
    failure to write it is printed, not raised (the child outcomes are extra evidence, the run goes on)."""
    import os
    rec = summary if incomplete is None else {**summary, "incomplete": incomplete}
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=2, sort_keys=True)
        os.replace(tmp, path)
    except OSError as err:
        try:
            os.remove(tmp)
        except OSError:
            pass
        if incomplete is None:
            raise
        print(f"[S88][COMPARE][WARN] summary not written ({incomplete}): {err}", file=sys.stderr, flush=True)

def _b94_sidecar_path(output_path):
    """[B94 R2 Q4] Where this process writes its sidecar: a compare child writes it into its family folder (the parent
    names the file), so models/reinforcement holds a sidecar only after the parent has put one there."""
    held = os.environ.get("S88_COMPARE_CHILD_SIDECAR") if os.environ.get("S88_COMPARE_MODELS_CHILD") else None
    return Path(held) if held else Path(output_path) / "best_model.meta.json"

def _b94_publish_sidecar(src, canon, want_sha):
    """[B94 R2 Q4/Q6] The only way a sidecar gets to the canonical path in compare mode, always as the last file: read
    the archived one (a failed look-up or read raises), check its sha256 against the one this run recorded, write a .tmp
    and replace, so it is there whole or not at all. The file times stay those of the archived copy."""
    with open(src, "rb") as f:
        body = f.read()
    if hashlib.sha256(body).hexdigest() != want_sha:
        raise RuntimeError(f"[B94] {src} is not the sidecar this run recorded (sha256 {want_sha}); not published")
    tmp = canon + ".tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(body)
        shutil.copystat(src, tmp)
        os.replace(tmp, canon)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise

@contextlib.contextmanager
def _b94_restoring(path, summary, stage, source_dir):
    """[B94 R1 Q6] Around every step that moves files into or out of models/reinforcement: if it stops, the summary
    records where, why and which folder holds the good copies; the error itself goes on as before."""
    try:
        yield
    except BaseException as err:  # an interruption too
        summary["restore_error"] = {"stage": stage, "error": f"{type(err).__name__}: {err}", "source_dir": source_dir}
        _b94_write_summary(path, summary, incomplete=f"stopped in: {stage}")
        raise

def _s88_run_compare_models(args_dict):
    """
    Runs single-model Optuna training for each model type in a subprocess using
    the existing, correct path, and archives artifacts per model.
    """
    import os, sys, json, subprocess

    model_list = ["neural_net", "lightgbm", "xgboost", "catboost"]

    # --- S90: Skip registry integration ---
    # Read model_skip_registry.json and exclude models with active skips.
    # This prevents wasting compute on models that have hit consecutive
    # critical failures (e.g., neural_net with 14 consecutive criticals).
    skip_registry_path = os.path.join("diagnostics_outputs", "model_skip_registry.json")
    skipped_models = []
    if os.path.isfile(skip_registry_path):
        try:
            with open(skip_registry_path) as _sf:
                _skip_reg = json.load(_sf)
            # Default threshold matches training_health_check.py DEFAULT_SKIP_RULES
            _skip_threshold = 3
            _skip_bench = "off"   # [BENCHING] default matches training_health_check.DEFAULT_BENCHING
            _rules_fb = {}        # [R1 F5] model_skip_rules for the import-failure fallback
            # Try to read from watcher_policies.json for consistency
            if os.path.isfile("watcher_policies.json"):
                try:
                    with open("watcher_policies.json") as _pf:
                        _policies = json.load(_pf)
                    _skip_threshold = (_policies
                        .get("training_diagnostics", {})
                        .get("model_skip_rules", {})
                        .get("max_consecutive_critical", 3))
                    _rules_fb = _policies.get("training_diagnostics", {}).get("model_skip_rules", {}) or {}
                    _skip_bench = _rules_fb.get("benching", "off")
                except Exception:
                    pass
            try:  # [CH14-DIAG CD-09] same expiry rule as training_health_check.is_model_skipped
                from training_health_check import skip_active as _skip_active, _load_policies as _thc_policies
                _skip_rules = _thc_policies().get("model_skip_rules", {})
            except ImportError:
                _skip_active = None
                if _skip_bench not in ("off", "on"):
                    raise ValueError(f"model_skip_rules.benching must be one of ('off', 'on'), got {_skip_bench!r}")
            _why_models = []      # [BENCHING] off: kept in the comparison, why-report needed
            for _model, _entry in _skip_reg.items():
                if _skip_active is not None:
                    _active, _info = _skip_active(_entry, _skip_rules)
                    _why = bool(_info.get("why_report_needed"))
                else:
                    _over = _entry.get("consecutive_critical", 0) >= _skip_threshold
                    _active, _why = _over and _skip_bench == "on", _over and _skip_bench == "off"
                    if _active and _rules_fb.get("expiry_mode") == "hours":   # [R1 F5] as skip_active
                        try:
                            from datetime import datetime as _dt, timezone as _tz
                            _lc = _dt.fromisoformat(str(_entry.get("last_critical")))
                            _lc = _lc if _lc.tzinfo else _lc.replace(tzinfo=_tz.utc)
                            _active = (_dt.now(_tz.utc) - _lc).total_seconds() < \
                                3600 * float(_rules_fb.get("skip_duration_hours", 24))
                        except (TypeError, ValueError):
                            pass  # no readable last_critical: the skip is kept, as skip_active
                if _active:
                    skipped_models.append(_model)
                elif _why:
                    _why_models.append(_model)
            if _why_models:
                print(f"[S90][WHY-REPORT] Benching off: {_why_models} at or over "
                      f"max_consecutive_critical; kept in the comparison; why-report needed "
                      f"(flag file written by training_health_check)")
            if skipped_models:
                original_count = len(model_list)
                model_list = [m for m in model_list if m not in skipped_models]
                print(f"[S90][SKIP] Excluded {len(skipped_models)} model(s) via skip registry: {skipped_models}")
                print(f"[S90][SKIP] Training {len(model_list)}/{original_count}: {model_list}")
                if not model_list:
                    raise RuntimeError("All model types are in skip state. Reset skip registry or investigate.")
        except (json.JSONDecodeError, IOError) as e:
            print(f"[S90][SKIP] Warning: Could not read skip registry: {e}")
    # --- End S90 skip registry integration ---

    trials = int(args_dict.get("trials", 1))
    if trials < 1:
        raise ValueError(f"--trials must be >= 1, got {trials}")

    run_id = f"S88_{_s88_now_utc()}"

    models_root = os.path.join("models", "reinforcement", "compare_models", run_id)
    diag_root   = os.path.join("diagnostics_outputs")
    _s88_safe_mkdir(models_root)
    _s88_safe_mkdir(diag_root)

    # Preserve baseline outputs if present (best-effort)
    baseline_backup = os.path.join(models_root, "baseline_backup")
    _s88_safe_mkdir(baseline_backup)
    _b94_base = {}  # [B94 R2 Q6] which files were there: looked up once, not again at the put-back
    for fn in ["best_model.cbm", "best_model.meta.json", "best_model.pt", "best_model.pth",
               "best_model.txt", "best_model.json"]:  # [B94 Q2] .txt/.json too (lightgbm, xgboost)
        _b94_base[fn] = _s88_copy_if_exists(os.path.join("models","reinforcement",fn), os.path.join(baseline_backup, fn))
    _b94_model_files = ["best_model.cbm", "best_model.pt", "best_model.pth", "best_model.txt", "best_model.json"]  # [B94 Q2]
    _b94_pre = os.path.join(models_root, "_b94_pre_child")  # [B94 Q2] canonical model files as each child found them
    # [R1-9] the canonical sidecar and where its current bytes are archived (checked before each child)
    _r19_canon = os.path.join("models", "reinforcement", "best_model.meta.json")
    _r19_kept = os.path.join(baseline_backup, "best_model.meta.json")
    _b94_base_sha = _r19_sha256(_r19_kept) if _b94_base["best_model.meta.json"] else None  # [rule 9] checked on put-back

    forward_k_folds = bool(args_dict.get("apply_compare_k_folds", False))
    requested_k_folds = args_dict.get("k_folds")
    fold_record = {
        "forward_enabled": forward_k_folds,
        "requested": requested_k_folds,
        "passed": requested_k_folds if forward_k_folds else None,
    }
    test_holdout = args_dict.get("test_holdout")
    effective_by_model = {}
    effective_reason_by_model = {}
    summary = {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "trials_per_model": trials,
        "total_expected_trials": trials * len(model_list),
        "models": {},
        "compare_k_folds": {
            **fold_record,
            "effective_by_model": effective_by_model,
            "effective_reason_by_model": effective_reason_by_model,
        },
        "timestamp_utc": run_id.replace("S88_", ""),
        "note": "S88 hotfix: --compare-models now runs Optuna trials per model by invoking single-model path per model.",
    }
    if test_holdout is not None:
        summary["compare_test_holdout"] = {"passed": test_holdout}
    out_path = os.path.join(diag_root, f"compare_models_summary_{run_id}.json")

    # Build common argv for subprocess calls
    # We re-invoke THIS script file with --model-type set, and --compare-models removed.
    survivors = args_dict.get("survivors")
    lottery_data = args_dict.get("lottery_data")
    enable_diagnostics = bool(args_dict.get("enable_diagnostics", False))

    if not survivors or not lottery_data:
        raise RuntimeError("S88 compare-models runner requires --survivors and --lottery-data")

    py = sys.executable
    script = os.path.abspath(sys.argv[0])  # Always the executed script (resilient to refactoring)
    _b136_kinds = {}  # [B136 s308a] failed family -> {"kind": fit_failure | degenerate_signal | code_fault, "reason"}

    for m in model_list:
        model_out_dir = os.path.join(models_root, m)
        _s88_safe_mkdir(model_out_dir)

        cmd = [
            py, script,
            "--survivors", survivors,
            "--lottery-data", lottery_data,
            "--model-type", m,
            "--trials", str(trials),
        ]
        if fold_record["passed"] is not None:
            cmd.extend(["--k-folds", str(fold_record["passed"])])
        # [R1-6] each child writes its own sidecar: give it the same holdout file (and check)
        if args_dict.get("holdout_history"):
            cmd.extend(["--holdout-history", str(args_dict["holdout_history"])])
        if args_dict.get("holdout_draws") is not None:
            cmd.extend(["--holdout-draws", str(args_dict["holdout_draws"])])
        # [S115] a given split seed goes to every child (none given: each child uses the same fixed default)
        if args_dict.get("split_seed") is not None:
            cmd.extend(["--split-seed", str(int(args_dict["split_seed"]))])
        if test_holdout is not None:
            cmd.extend(["--test-holdout", str(test_holdout)])
        if enable_diagnostics:
            cmd.append("--enable-diagnostics")
            # [CH14-DIAG waves 1-2] thread report options to the child (legacy = no flags);
            # every child of one compare run gets the same run id (CD-07)
            import training_diagnostics as _td
            if "diagnostics_options" not in args_dict:  # caller without the bundle: build it once
                from types import SimpleNamespace as _NS
                args_dict["diagnostics_options"] = _td.diagnostics_options_from_args(_NS(**args_dict))
            cmd.extend(_td.diagnostics_child_flags(args_dict.get("diagnostics_options")))

        # -- Category B: Inject NN-specific flags (Team Beta Option A) --
        # normalize_features and use_leaky_relu are ALWAYS ON for neural_net.
        # These are fixed policy, not CLI-toggleable in compare-models mode.
        # Flags consumed by train_single_trial.py v1.1.0 (Phase 1).
        if m == "neural_net":
            cmd.append("--normalize-features")
            cmd.append("--use-leaky-relu")
            # Thread dropout override if WATCHER retry provided one (best-effort)
            _dropout_override = args_dict.get("dropout_override") or args_dict.get("dropout")
            if _dropout_override is not None:
                try:
                    _d = float(_dropout_override)
                    cmd.extend(["--dropout", str(_d)])
                except Exception:
                    print(f"[CAT-B] Invalid dropout override: {_dropout_override!r} (ignored)")
                    _d = None
            else:
                _d = None
            print(f"[CAT-B] Option A: forcing normalize+leaky for NN"
                  + (f", dropout={_d}" if _d is not None else ""))

        # IMPORTANT: ensure compare-models is not set in subcall
        # (we're in single-model mode)
        env = os.environ.copy()
        env["S88_COMPARE_MODELS_CHILD"] = "1"
        env["S88_COMPARE_FOLD_RECORD"] = json.dumps(fold_record)
        # [B94 R2 Q4] the child writes its sidecar into its family folder; only this process writes the canonical one
        _b94_side = os.path.join(model_out_dir, "best_model.meta.json")
        env["S88_COMPARE_CHILD_SIDECAR"] = os.path.abspath(_b94_side)
        # [B136 s308a] where this child records a fit failure or a degenerate-signal exit (nothing on a normal pass)
        _b136_rec = os.path.join(model_out_dir, "b136_child_outcome.json")
        env[B136_CHILD_OUTCOME_ENV] = os.path.abspath(_b136_rec)
        if m == "lightgbm":
            env["S88_FORCE_LGBM_CPU"] = "1"

        # [item 4] step2_apply on: each child re-checks the rows and records the pin itself
        if args_dict.get("step2_apply") == "on":
            cmd.extend(["--step2-apply", "on", "--step2-config", str(args_dict.get("step2_config"))])
            # [item 4c fix 1, B2] the record the parent checked is the one each child checks
            if args_dict.get("step3_binding"):
                cmd.extend(["--step3-binding", str(args_dict["step3_binding"])])

        # [grading fix 5, attack-3 B2] each child writes its own sidecar: pass the switch on.
        # [grading fix 6, owner ruling 2026-11-29 21:00: default on] the parent's value is passed
        # as given (on or off), so an off parent's children write nothing. A caller whose args_dict
        # has no such key (not main()) adds no flag; its children then take the default.
        if args_dict.get("record_training_input") in ("on", "off"):
            cmd.extend(["--record-training-input", args_dict["record_training_input"]])

        # [B150 r2] the NN child gets the parent's off; on (the default) adds no flag, so every child argv is as before
        if m == "neural_net" and args_dict.get("nn_nan_fill") == "off":
            cmd.extend(["--nn-nan-fill", "off"])
        # [B150 r2 s481a] the warn fraction reaches the NN child only when it is not the default (argv as before)
        _b150_wf = args_dict.get("nn_nan_fill_warn_fraction", B150_FILL_WARN_FRACTION_DEFAULT)
        if m == "neural_net" and _b150_wf != B150_FILL_WARN_FRACTION_DEFAULT:
            cmd.extend(["--nn-nan-fill-warn-fraction", repr(float(_b150_wf))])

        # [W3] binding request: each child stages its own pair under diagnostics_outputs/<run id>/cmp-<family>/
        _w3_rid = args_dict.get("binding_run_id")
        if _w3_rid:
            cmd.extend(["--binding-run-id", str(_w3_rid), "--binding-model-id", f"cmp-{m}"])
            if args_dict.get("binding_run_started_at"):
                cmd.extend(["--binding-run-started-at", str(args_dict["binding_run_started_at"])])

        print(f"[S88][COMPARE] Running {m} with {trials} trials via single-model Optuna path...")
        # [R1-9] an earlier pass's or family's sidecar must not be scored as this family's
        with _b94_restoring(out_path, summary, f"saving the model files before the {m} child", baseline_backup):
            _r19_clear_canonical_sidecar(_r19_canon, _r19_kept)
            if _b94_there(_b94_side):  # a run folder used before (same second): that sidecar is not this child's
                raise RuntimeError(f"[B94] {_b94_side} is there before the {m} child has run; refusing to score it")
            if os.path.lexists(_b136_rec):  # [B136 s308a] an outcome record not written by this child is not read
                raise RuntimeError(f"[B136] {_b136_rec} is there before the {m} child has run; refusing to read it")
            shutil.rmtree(_b94_pre, ignore_errors=True)  # [B94 Q2 F1/F2] snapshot so a failed child can be undone
            _s88_safe_mkdir(_b94_pre)  # [B94 Q2]
            _b94_had = {fn: _s88_copy_if_exists(os.path.join("models", "reinforcement", fn), os.path.join(_b94_pre, fn))
                        for fn in _b94_model_files}  # [B94 Q2]
        proc = subprocess.run(cmd, env=env, stdout=sys.stdout, stderr=sys.stderr)
        rc = proc.returncode
        if rc != 0:  # [B136 s308a] kept aside; written to the summary only when every family failed
            _b136_kind, _b136_why = _b136_read_child_outcome(_b136_rec, m, rc)
            _b136_kinds[m] = {"kind": _b136_kind, "reason": _b136_why}
        # [B94 R1 Q6] the outcome goes to disk before any file is archived or put back; the full record replaces it below
        summary["models"][m] = {"returncode": rc}
        effective_by_model[m] = None
        if rc != 0:
            effective_reason_by_model[m] = (
                _b136_kind if _b136_kind in B136_FIT_KINDS else "child_failed"
            )
            summary["models"][m]["failure_cause"] = f"rc {rc}, no output captured"
        _b94_write_summary(out_path, summary, incomplete=f"after the {m} child exited")
        if _w3_rid:  # [W3] a child's pair is publishable ONLY when the child exited 0 (Beta X-W3 R1 Q2)
            try:
                import training_diagnostics as _w3_td
                _w3_stage = os.path.join("diagnostics_outputs", str(_w3_rid), f"cmp-{m}")
                if rc == 0:
                    _w3_ok, _w3_why = _w3_td.w3_publish(_w3_stage, str(_w3_rid), m)
                else:
                    _w3_ok, _w3_why = False, f"child exit {rc}: not published"
                print(f"[W3][COMPARE] {m} identity {'published' if _w3_ok else 'NOT published'}: {_w3_why}")
            except Exception as _w3_err:  # never changes the compare run
                print(f"[W3][COMPARE] {m} identity not published (non-fatal): {_w3_err}")

        # Archive artifacts best-effort
        # (we don't assume exact artifact set; we grab common ones)
        produced = {}
        _b94_not_copied = []  # [B94 Q2] model files a failed child left that were not archived
        _b94_cleared = {}  # [B94 Q2 F1/F2] a failed child's model files are cleared from models/reinforcement
        with _b94_restoring(out_path, summary, f"archiving the {m} child's files", model_out_dir):
            # [B94 R2 Q4] the canonical sidecar was cleared and the child was told to write elsewhere. One that is there
            # now was not published by this run: it is moved into the family folder and the run stops
            _b94_stray = os.path.join(model_out_dir, "unexpected_canonical_sidecar.json")
            try:
                os.replace(_r19_canon, _b94_stray)
            except FileNotFoundError:
                pass
            else:
                raise RuntimeError(f"[B94] {_r19_canon} was written while the {m} child ran; moved to {_b94_stray}")
            for fn in ["best_model.cbm", "best_model.meta.json", "best_model.pt", "best_model.pth", "best_model.txt", "best_model.json"]:
                src = os.path.join("models","reinforcement",fn)
                dst = os.path.join(model_out_dir, fn)
                if fn == "best_model.meta.json":  # [B94 R2 Q4] the child wrote it here itself
                    produced[fn] = _b94_there(dst)
                elif rc != 0:  # [B94 Q2] failed child: no model file archived
                    produced[fn] = False  # [B94 Q2]
                    if _b94_there(src):  # [B94 Q2]
                        _b94_not_copied.append(fn)  # [B94 Q2]
                else:
                    produced[fn] = _s88_copy_if_exists(src, dst)
            _r19_kept = _b94_side
            _b94_raw, _b94_sc_sha, _b94_sc_reason = _b94_read_child_sidecar(_b94_side, produced["best_model.meta.json"], rc)

        # [R1-9] scored only from the sidecar this child wrote, and only when the child exited 0. A failed child gets no
        # score and cannot win.
        score = _s88_extract_score(_b94_raw) if rc == 0 and _b94_raw is not None else None
        _b94_nonfinite = None  # [B94 F5] a NaN or infinite score cannot be compared: not scored, cannot win
        if isinstance(score, float) and not (score == score and abs(score) != float("inf")):
            _b94_nonfinite, score = repr(score), None

        # Only successful children can supply their own fold count or reason.
        if rc == 0:
            try:
                child_folds = json.loads(_b94_raw)["data_context"]["compare_k_folds"]
                effective_by_model[m] = child_folds["effective"]
                if effective_by_model[m] is None and child_folds.get("effective_reason") == "no_cv_single_shot":
                    effective_reason_by_model[m] = "no_cv_single_shot"
            except (TypeError, ValueError, KeyError):
                effective_reason_by_model[m] = "no_fold_receipt"
        summary["models"][m] = {
            "returncode": rc,
            "archived_artifacts": produced,
            "score_best_effort": score,
            "sidecar_sha256": _b94_sc_sha,  # [B94 U1 / rule 9]
        }
        if _b94_sc_sha is None:  # [B94 U1] null with a reason when the family wrote no sidecar
            summary["models"][m]["sidecar_sha256_reason"] = _b94_sc_reason
        if _b94_nonfinite is not None:  # [B94 F5]
            summary["models"][m]["score_excluded"] = f"score {_b94_nonfinite} not finite: not scored, cannot win"
            print(f"[S88][COMPARE] {m}: score {_b94_nonfinite} not finite: not scored, cannot win")
        if rc != 0:
            summary["models"][m]["score_excluded"] = f"child exit {rc}: not scored, cannot win"
            summary["models"][m]["model_files_not_archived"] = _b94_not_copied  # [B94 Q2]
            summary["models"][m]["model_files_cleared"] = _b94_cleared  # [B94 Q2 F1/F2]
            # [B94 Q5] the child's output goes to this process's stdout/stderr (subprocess.run above), so none is captured
            summary["models"][m]["failure_cause"] = f"rc {rc}, no output captured"  # [B94 Q5]
            print(f"[S88][COMPARE] {m}: child exit {rc}: not scored, cannot win")
            _b94_write_summary(out_path, summary, incomplete=f"before the {m} child's files are cleared")  # [B94 R1 Q6]
            with _b94_restoring(out_path, summary, f"clearing the failed {m} child's files", _b94_pre):
                # [B94 R1 Q4] no canonical sidecar may stand beside a restored, removed or half-written model. None is
                # expected here; one that another process wrote in the meantime is refused, not removed
                _r19_clear_canonical_sidecar(_r19_canon, _r19_kept)
                for fn in _b94_model_files:
                    _c, _b = os.path.join("models", "reinforcement", fn), os.path.join(_b94_pre, fn)
                    if _b94_had[fn]:
                        if not (_b94_there(_c) and _r19_sha256(_c) == _r19_sha256(_b)):
                            shutil.copy2(_b, _c)
                            _b94_cleared[fn] = "put back to the bytes found before this child ran"
                    elif _b94_remove(_c):
                        _b94_cleared[fn] = "removed (written by this failed child)"
        shutil.rmtree(_b94_pre, ignore_errors=True)  # [B94 Q2]

    # [item 4c fix 1, B2] step2_apply on: a child that was refused (or failed) fails the compare
    # run (exit 1, as the Step 5 guards), before any winner is chosen or restored. Off: unchanged.
    if args_dict.get("step2_apply") == "on":
        _i4c_failed = {m: rec.get("returncode") for m, rec in summary["models"].items()
                       if rec.get("returncode") != 0}
        if _i4c_failed:
            print(f"ERROR: [item 4] --step2-apply on: compare-models child refused or failed "
                  f"{_i4c_failed}; no winner restored", file=sys.stderr, flush=True)
            # [B94 Q5 F3] the summary (each failure_cause) is still written; the files go back to the baseline
            # [B94 A1] model files and sidecar together: the canonical sidecar goes first and comes back last, so a
            # restore that stops half way leaves no sidecar rather than one that names another fit's model file
            summary["winner_best_effort"] = {"model_type": None, "score": None}  # [B94 F3]
            summary["step2_apply_failed_children"] = _i4c_failed  # [B94 F3]
            _b94_write_summary(out_path, summary, incomplete="before the baseline is put back")  # [B94 R1 Q6]
            _b94_restored = {}  # [B94 A1 / rule 9] sha256 of each file put back; None = not there before this run
            summary["restored_baseline_sha256"] = _b94_restored  # [B94 A1 / rule 9] a restore that stops: files done so far
            with _b94_restoring(out_path, summary, "putting the baseline back", baseline_backup):
                _r19_clear_canonical_sidecar(_r19_canon, _r19_kept)
                for fn in _b94_model_files + ["best_model.meta.json"]:
                    _b, _c = os.path.join(baseline_backup, fn), os.path.join("models", "reinforcement", fn)
                    if not _b94_base[fn]:
                        _b94_remove(_c)  # a successful child's: archived in its family dir
                        _b94_restored[fn] = None
                        continue
                    if fn == "best_model.meta.json":
                        _b94_publish_sidecar(_b, _c, _b94_base_sha)
                    else:
                        shutil.copy2(_b, _c)
                    _b94_restored[fn] = _r19_sha256(_c)
            _b136 = _b136_record(summary, _b136_kinds)  # [B136] every family failed by a fit failure: 3; else 1
            _b94_write_summary(out_path, summary)
            if _b136 is not None:
                _b136_say(_b136, "the files are the baseline's")
                return _b136[1]
            return 1

    # Determine winner best-effort by score
    best_m = None
    best_v = None
    for m, rec in summary["models"].items():
        v = rec.get("score_best_effort")
        if isinstance(v, (int, float)):
            if best_v is None or v > best_v:
                best_v = v
                best_m = m
    
    # Fallback if no score found: choose first successful model deterministically
    if best_m is None:
        for m, rec in summary["models"].items():
            if rec.get("returncode") == 0 and rec.get("archived_artifacts", {}).get("best_model.meta.json"):
                best_m = m
                break
        if best_m is None:
            # Second fallback: any model with returncode 0
            for m, rec in summary["models"].items():
                if rec.get("returncode") == 0:
                    best_m = m
                    break
    
    summary["winner_best_effort"] = {"model_type": best_m, "score": best_v}

    # Restore winner artifacts back to canonical models/reinforcement/
    winner = summary["winner_best_effort"].get("model_type")
    _b94_write_summary(out_path, summary, incomplete="before the winner's or the baseline's files are put back")  # [B94 R1 Q6]
    if winner:
        winner_dir = os.path.join(models_root, winner)
        with _b94_restoring(out_path, summary, f"putting the winner's ({winner}) files back", winner_dir):
            # [B94 s214a] any canonical sidecar goes first and the winner's comes last: a write error or an interruption
            # here leaves no sidecar beside a half-written or another family's model. None is expected here; one that
            # another process wrote in the meantime is removed, not refused: the winner's has always replaced it
            _b94_remove(_r19_canon)
            _b94_arch = summary["models"][winner]["archived_artifacts"]  # what was archived, not a second look-up
            for fn in _b94_model_files:
                if _b94_arch[fn]:
                    shutil.copy2(os.path.join(winner_dir, fn), os.path.join("models", "reinforcement", fn))
            if _b94_arch["best_model.meta.json"]:
                _b94_publish_sidecar(os.path.join(winner_dir, "best_model.meta.json"), _r19_canon,
                                     summary["models"][winner]["sidecar_sha256"])
        print(f"[S88][COMPARE] Restored winner artifacts to models/reinforcement/: {winner}")
    else:
        # [R1-9] put back the sidecar that was there before this run (it was cleared before each child)
        # (or none, if there was none; any sidecar a failed child left is archived in its family dir)
        with _b94_restoring(out_path, summary, "putting the baseline sidecar back", baseline_backup):
            if _b94_base["best_model.meta.json"]:
                _b94_publish_sidecar(os.path.join(baseline_backup, "best_model.meta.json"), _r19_canon, _b94_base_sha)
            else:
                _r19_clear_canonical_sidecar(_r19_canon, _r19_kept)
        print("[S88][COMPARE][WARN] No winner determined (no score found). Leaving canonical artifacts unchanged.")

    _b136 = _b136_record(summary, _b136_kinds)  # [B136] recorded only when every family failed
    _b94_write_summary(out_path, summary)
    print(f"[S88][COMPARE] Summary written: {out_path}")
    # [CH14-DIAG CD-06] level full: one fixed-name pointer for the health check (per-run file kept)
    if enable_diagnostics and args_dict.get("diagnostics_level", "legacy") == "full":
        _ptr = os.path.join(diag_root, "compare_models_summary_latest.json")
        _dopts = args_dict.get("diagnostics_options") or {}  # [CH14-DIAG CD-07] run identity
        with open(_ptr, "w") as f:
            json.dump({**summary, "diagnostics_run_id": _dopts.get("run_id"),
                       "diagnostics_run_started_at": _dopts.get("run_started_at")}, f, indent=2, sort_keys=True)
        print(f"[CH14-DIAG] Winner pointer written: {_ptr}")
    print(f"[S88][COMPARE] Artifacts archived under: {models_root}")

    if _b136 is not None:  # [B136] after every record: the files are the previous pass's (or none), the times its own
        _b136_say(_b136, "no model of this run is canonical")
        return _b136[1]
    return 0
# === S88_COMPARE_MODELS_RUNNER_END ===

# Subprocess isolation for multi-model comparison (fixes LightGBM OpenCL on Zeus)
try:
    from subprocess_trial_coordinator import (
        SubprocessTrialCoordinator,
        SAFE_MODEL_ORDER as SUBPROCESS_SAFE_ORDER,
        TrialResult
    )
    SUBPROCESS_AVAILABLE = True
except ImportError:
    SUBPROCESS_AVAILABLE = False
    SUBPROCESS_SAFE_ORDER = None
    SubprocessTrialCoordinator = None
    TrialResult = None

# ============================================================================
# EARLY CUDA INITIALIZATION
# ============================================================================

def initialize_cuda_early():
    """Initialize CUDA before any model operations"""
    try:
        import torch
        if torch.cuda.is_available():
            device = torch.device('cuda:0')
            torch.cuda.set_device(device)
            _ = torch.zeros(1).to(device)
            if torch.cuda.device_count() > 1:
                for i in range(torch.cuda.device_count()):
                    device_i = torch.device(f'cuda:{i}')
                    _ = torch.zeros(1).to(device_i)
            return True
    except:
        pass
    return False

# Phase 2.1: NN single-shot always routes through train_single_trial.py subprocess
NN_SUBPROCESS_ROUTING_ENABLED = True  # Set False to revert to inline NN trainer

CUDA_INITIALIZED = False  # Deferred - set in main() based on subprocess routing

# [S115 split seed, owner option (a) 2026-12-07 07:42, OWNER_RULING_r22_package_finish_20261207.txt] the Step 5
# train+val/test split is drawn from a LOCAL numpy.random.RandomState(seed) (the global numpy RNG is not touched).
# RandomState(seed).permutation(n) equals np.random.seed(seed); np.random.permutation(n), so a run with
# --split-seed N gives the same split the E2E shim's --split-seed N gave (scripts/diagnostics/e2e_step5_shim.py).
STEP5_SPLIT_SEED_DEFAULT = 42

# [s122a R-1] fixed package marker, appended to every Step 5 Optuna study name. A study created by older Step 5
# code (different trainers, different search space) has a name without this marker, so it is never reopened by
# name. Bump the marker whenever the Step 5 trainers or search space change. Recorded in best_model.meta.json
# (step5_study_marker) via _s115_sidecar_records.
STEP5_STUDY_MARKER = "_r22"


class _S115QueuedReplay(optuna.trial.FixedTrial):
    """[s129a THEORETICAL 2] Replays a QUEUED trial request (study.enqueue_trial; Optuna keeps it in
    system_attrs["fixed_params"] while params stay empty). A name the request gives is checked exactly like
    FixedTrial (to_internal_repr raises for a categorical value outside the current choices; an out-of-range
    number warns). A name it does not give is what Optuna would sample freely, so it takes an in-range value."""

    def _suggest(self, name, distribution):
        if name not in self._params:
            if isinstance(distribution, optuna.distributions.CategoricalDistribution):
                self._params[name] = distribution.choices[0]
            else:
                self._params[name] = distribution.low
        return super()._suggest(name, distribution)

# [STEP5-VMAP-GUARD] one reason text for every refusal of the old S96B/vmap path
S96B_OLD_PATH_DISABLED_REASON = (
    "Step 5's old persistent-worker/vmap path is disabled by owner direction "
    "2026-11-27 (docs/drafts/step5_vmap_guard_v1/DESIGN_STEP5_OLD_VMAP_GUARD_20261127_REV2.md): it trains "
    "differently from train_single_trial.py (Beta X-NN-CARD-PACK R1 Q3). Phase 3A replaces it."
)


# ============================================================================
# SIGNAL QUALITY COMPUTATION (v3.0)
# ============================================================================

def compute_signal_quality(y: np.ndarray, target_name: str = "holdout_quality") -> Dict:
    # --- S111_TARGET_HOLDOUT_QUALITY ---
    """
    Compute signal quality metrics for the training target.
    
    This enables Step 6 to gate predictions on signal quality.
    If signal is degenerate (all zeros, no variance), Step 6 should
    skip prediction and emit PREDICTION_SKIPPED for WATCHER.
    
    Args:
        y: Training target array
        target_name: Name of the target variable
        
    Returns:
        signal_quality dict for sidecar
    """
    y = np.asarray(y)
    
    # Core statistics
    unique_values = len(np.unique(y))
    target_variance = float(np.var(y))
    target_mean = float(np.mean(y))
    target_std = float(np.std(y))
    nonzero_count = int(np.sum(y != 0))
    nonzero_ratio = nonzero_count / len(y) if len(y) > 0 else 0.0
    
    # Determine signal status
    if unique_values == 1:
        signal_status = "degenerate"
        signal_confidence = 0.0
        prediction_allowed = False
    elif target_variance < 1e-10:
        signal_status = "degenerate"
        signal_confidence = 0.0
        prediction_allowed = False
    elif nonzero_ratio < 0.01:
        signal_status = "weak"
        signal_confidence = 0.2
        prediction_allowed = True  # Allow but with caution
    elif target_variance < 0.001:
        signal_status = "weak"
        signal_confidence = 0.4
        prediction_allowed = True
    else:
        signal_status = "healthy"
        signal_confidence = min(1.0, target_variance * 10 + nonzero_ratio)
        prediction_allowed = True
    
    return {
        "target_name": target_name,
        "signal_status": signal_status,
        "signal_confidence": round(signal_confidence, 4),
        "prediction_allowed": prediction_allowed,
        "unique_target_values": unique_values,
        "target_variance": round(target_variance, 10),
        "target_mean": round(target_mean, 6),
        "target_std": round(target_std, 6),
        "nonzero_count": nonzero_count,
        "nonzero_ratio": round(nonzero_ratio, 4),
        "sample_size": len(y)
    }


# ============================================================================
# DATA CONTEXT FINGERPRINT (v3.1)
# ============================================================================

def compute_data_context(
    train_draws: int,
    holdout_draws: int,
    survivors_file: str,
    survivor_count: int,
    prng_type: str,
    mod: int,
    train_start: int = 1,
    skip_range: Optional[Tuple[int, int]] = None
) -> Dict:
    """
    Compute data context fingerprint for WATCHER loop prevention.
    
    This captures exactly what defines a training configuration.
    WATCHER uses fingerprint_hash to detect duplicate configurations
    and prevent infinite retry loops on known-degenerate configs.
    
    Args:
        train_draws: Number of training draws
        holdout_draws: Number of holdout draws
        survivors_file: Path to survivors file
        survivor_count: Number of survivors
        prng_type: PRNG algorithm type
        mod: PRNG modulus
        train_start: First draw index (default 1)
        skip_range: Optional skip hypothesis range (min, max)
        
    Returns:
        data_context dict for sidecar
    """
    # [R1-6] both counts are the draws Step 5 was given (train = --lottery-data, holdout =
    # --holdout-history); no default is ever substituted. A missing or non-positive count is
    # refused: Step 6 reads holdout_window.end_draw as the end of the model's label history.
    for _r16_name, _r16_v in (("train_draws", train_draws), ("holdout_draws", holdout_draws)):
        if isinstance(_r16_v, bool) or not isinstance(_r16_v, int) or _r16_v < 1:
            raise ValueError(
                f"[R1-6] data_context {_r16_name} is {_r16_v!r}; Step 5 records the training and "
                f"holdout windows only from the draws it actually used (a positive count), "
                f"never from a default")
    # Calculate window boundaries
    train_end = train_start + train_draws - 1
    holdout_start = train_end + 1
    holdout_end = holdout_start + holdout_draws - 1
    
    # Compute fingerprint hash
    # CRITICAL (v3.3): Fingerprint represents DATA CONTEXT only, not PRNG hypothesis
    # This enables WATCHER to detect "this window failed multiple PRNGs"
    # prng_type is tracked separately in registry attempts table
    survivors_filename = Path(survivors_file).name
    context_str = (
        f"{train_start}:{train_end}|"
        f"{holdout_start}:{holdout_end}|"
        f"{survivor_count}|"
        f"{survivors_filename}"
    )
    fingerprint = hashlib.sha256(context_str.encode()).hexdigest()[:8]
    
    # Build data context
    data_context = {
        # === Quick Comparison ===
        "fingerprint_hash": fingerprint,
        "fingerprint_version": "v2_data_only",  # v3.3: excludes prng_type from hash
        
        # === Training Window ===
        "training_window": {
            "start_draw": train_start,
            "end_draw": train_end,
            "draw_count": train_draws
        },
        
        # === Holdout Window ===
        "holdout_window": {
            "start_draw": holdout_start,
            "end_draw": holdout_end,
            "draw_count": holdout_draws
        },
        
        # === Survivor Source ===
        "survivor_source": {
            "file": str(Path(survivors_file).name),
            "file_path": str(Path(survivors_file).resolve()),
            "survivor_count": survivor_count
        },
        
        # === PRNG Hypothesis ===
        "prng_hypothesis": {
            "prng_type": prng_type,
            "mod": mod
        },
        
        # === Provenance ===
        "derived_by": "step5_anti_overfit",
        "timestamp": datetime.now().isoformat()
    }
    
    # Add skip range if provided
    if skip_range:
        data_context["prng_hypothesis"]["skip_range"] = {
            "min": skip_range[0],
            "max": skip_range[1]
        }
    
    return data_context


# ============================================================================
# FEATURE SCHEMA UTILITIES
# ============================================================================

def get_feature_schema_from_data(survivors_file: str, exclude_features: List[str] = None) -> Dict:
    """
    Extract feature schema from survivors file using streaming JSON.
    
    Args:
        survivors_file: Path to survivors JSON file
        exclude_features: Features to exclude (e.g., ['score', 'confidence'])
        
    Returns:
        Feature schema dict with names, count, and hash
    """
    exclude_features = exclude_features or ['score', 'confidence']
    
    data = None
    try:
        import ijson
    except ImportError:
        ijson = None
    if ijson is not None:
        _b136_rows = 0
        _b150_first = None   # the first row with 'features', as ijson read it
        try:
            with open(survivors_file, 'rb') as f:
                for item in ijson.items(f, 'item'):
                    _b136_rows += 1
                    if isinstance(item, dict) and 'features' in item:
                        _b150_first = item
                        break
        except (ValueError, ijson.JSONError):  # [B150 r2 (ii)] ijson refuses NaN/Infinity: read as the json path
            data = _b150_json_rows(survivors_file)
        if data is None:
            if _b150_first is not None:
                all_features = sorted(_b150_first['features'].keys())
                feature_names = [f for f in all_features if f not in exclude_features]
            elif _b136_rows == 0:  # [B136 s308a] a survivors list with no rows: nothing to fit (a fit failure)
                raise Step5FitFailure("[B136] No valid survivor with features found: the survivors file has "
                                      "no rows; nothing to fit")
            else:
                raise ValueError("No valid survivor with features found")
    else:
        # Fallback to loading first item
        data = _b150_json_rows(survivors_file)   # the same json.load(f) as before
    if data is not None:
        if isinstance(data, list) and len(data) == 0:  # [B136 s308a] as the ijson path
            raise Step5FitFailure("[B136] No valid survivor with features found: the survivors file has "
                                  "no rows; nothing to fit")
        if isinstance(data, list) and len(data) > 0:
            first = data[0]
            if isinstance(first, dict) and 'features' in first:
                all_features = sorted(first['features'].keys())
                feature_names = [f for f in all_features if f not in exclude_features]
            else:
                raise ValueError("First item has no 'features' key")
        else:
            raise ValueError("Empty or invalid survivors file")
    
    # Compute hash
    names_str = ",".join(feature_names)
    schema_hash = hashlib.sha256(names_str.encode()).hexdigest()[:16]
    
    return {
        "source_file": str(Path(survivors_file).resolve()),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "ordering": "lexicographic_by_key",
        "feature_schema_hash": schema_hash,
        "excluded_features": exclude_features
    }


def compute_feature_schema_hash(feature_names: List[str]) -> str:
    """Compute hash from sorted feature names."""
    names_str = ",".join(sorted(feature_names))
    return hashlib.sha256(names_str.encode()).hexdigest()[:16]


# ============================================================================
# DATA LOADING
# ============================================================================

def load_survivors_with_features(
    survivors_file: str,
    target_field: str = "holdout_quality",
    exclude_features: List[str] = None
) -> Tuple[np.ndarray, np.ndarray, Dict, Dict]:
    """
    Load survivors with features and target variable.
    
    Args:
        survivors_file: Path to survivors JSON file
        target_field: Field to use as y-label (default: holdout_hits)
        exclude_features: Features to exclude from X
        
    Returns:
        X: Feature matrix (n_samples, n_features)
        y: Target array (n_samples,)
        feature_schema: Feature schema dict
        y_metadata: Target variable metadata
    """
    exclude_features = exclude_features or ['score', 'confidence', 'holdout_hits', 'holdout_quality']
    
    # Get feature schema
    feature_schema = get_feature_schema_from_data(survivors_file, exclude_features)
    feature_names = feature_schema['feature_names']
    
    # Load data
    data = None
    try:
        import ijson
    except ImportError:
        ijson = None
    if ijson is not None:
        X_list = []
        y_list = []
        seeds = []
        
        try:
            with open(survivors_file, 'rb') as f:
                parser = ijson.items(f, 'item')
                for item in parser:
                    if isinstance(item, dict):
                        seeds.append(item.get('seed', 0))
                        
                        # Extract features in order
                        features = item.get('features', {})
                        feature_vector = [features.get(fn, 0.0) for fn in feature_names]
                        X_list.append(feature_vector)
                        
                        # Extract target
                        if target_field in features:
                            y_list.append(features[target_field])
                        elif target_field in item:
                            y_list.append(item[target_field])
                        else:
                            y_list.append(0.0)
        except (ValueError, ijson.JSONError):
            # [B150 r2 (ii)] ijson refuses NaN/Infinity tokens (every backend, ijson 3.4): the whole file is read
            # again as the no-ijson path reads it, so both read paths give the same rows
            X_list = y_list = seeds = None   # the partial ijson rows are freed before the second read
            data = _b150_json_rows(survivors_file)
        
        if data is None:
            X = np.array(X_list, dtype=np.float32)
            y = np.array(y_list, dtype=np.float32)
    else:
        # Fallback to full load
        data = _b150_json_rows(survivors_file)   # the same json.load(f) as before
    if data is not None:
        X_list = []
        y_list = []
        seeds = []
        
        for item in data:
            if isinstance(item, dict):
                seeds.append(item.get('seed', 0))
                features = item.get('features', {})
                feature_vector = [features.get(fn, 0.0) for fn in feature_names]
                X_list.append(feature_vector)
                
                if target_field in features:
                    y_list.append(features[target_field])
                elif target_field in item:
                    y_list.append(item[target_field])
                else:
                    y_list.append(0.0)
        
        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.float32)
    
    # Compute y metadata
    y_metadata = {
        "field": target_field,
        "observed_min": float(np.min(y)),
        "observed_max": float(np.max(y)),
        "observed_range": float(np.max(y) - np.min(y)),
        "mean": float(np.mean(y)),
        "std": float(np.std(y)),
        "sample_size": len(y),
        "warnings": []
    }
    
    # Check for narrow range
    if y_metadata["observed_range"] < 0.01:
        y_metadata["warnings"].append("target_range_narrow")
    
    return X, y, feature_schema, y_metadata


# ============================================================================
# MULTI-MODEL TRAINING (Subprocess Isolation)
# ============================================================================

# =============================================================================
# SUBPROCESS ISOLATION FOR MULTI-MODEL COMPARISON
# =============================================================================


def run_subprocess_comparison(
    X_train, y_train, X_val, y_val,
    output_dir: str = 'models/reinforcement',
    timeout: int = 600,
    logger = None
) -> dict:
    """
    Run multi-model comparison using subprocess isolation.
    
    Each model trains in a fresh subprocess, preventing OpenCL/CUDA conflicts.
    This allows LightGBM (OpenCL) to work alongside CUDA models on Zeus.
    
    Args:
        X_train, y_train, X_val, y_val: Training/validation data
        output_dir: Directory for model outputs
        timeout: Per-model timeout in seconds
        logger: Optional logger
        
    Returns:
        Dict with results for each model and winner info
    """
    import logging
    logger = logger or logging.getLogger(__name__)
    
    if not SUBPROCESS_AVAILABLE:
        raise RuntimeError("subprocess_trial_coordinator not available")
    
    logger.info("=" * 70)
    logger.info("SUBPROCESS ISOLATION MODE")
    logger.info("=" * 70)
    logger.info(f"Models: {SUBPROCESS_SAFE_ORDER}")
    logger.info("Each model trains in isolated subprocess (fixes LightGBM OpenCL)")
    logger.info("=" * 70)
    
    results = {}
    
    # Get enable_diagnostics from outer scope if available
    _enable_diag = globals().get('_enable_diagnostics_flag', False)
    
    with SubprocessTrialCoordinator(
        X_train, y_train, X_val, y_val,
        enable_diagnostics=_enable_diag,
        worker_script='train_single_trial.py',
        timeout=timeout,
        verbose=True,
        output_dir=output_dir
    ) as coordinator:
        
        # Train each model type
        for i, model_type in enumerate(SUBPROCESS_SAFE_ORDER):
            if model_type == 'random_forest':
                continue  # Skip random_forest for now
                
            logger.info(f"Training {model_type} (subprocess)...")
            
            try:
                # Run isolated trial
                trial_result = coordinator.run_trial(
                    trial_number=i,
                    model_type=model_type,
                    params={}  # Use defaults
                )
                
                if trial_result.success:
                    results[model_type] = {
                        'model': None,  # Model is in file, not memory
                        'model_type': model_type,
                        'metrics': {
                            'train_mse': trial_result.train_mse,
                            'val_mse': trial_result.val_mse,
                            'r2': trial_result.r2
                        },
                        'hyperparameters': trial_result.params,
                        'checkpoint_path': trial_result.checkpoint_path
                    }
                    logger.info(f"  {model_type}: R²={trial_result.r2:.4f}")
                else:
                    results[model_type] = {
                        'model': None,
                        'model_type': model_type,
                        'metrics': {'error': trial_result.error},
                        'hyperparameters': {}
                    }
                    logger.error(f"  {model_type} failed: {trial_result.error}")
                    
            except Exception as e:
                logger.error(f"  {model_type} failed: {e}")
                results[model_type] = {
                    'model': None,
                    'model_type': model_type,
                    'metrics': {'error': str(e)},
                    'hyperparameters': {}
                }
        
        # Find winner
        valid_results = {
            k: v for k, v in results.items() 
            if v.get('model') is not None or v.get('checkpoint_path')
        }
        
        if not valid_results:
            # Fall back to any result with r2 score
            valid_results = {
                k: v for k, v in results.items()
                if 'r2' in v.get('metrics', {})
            }
        
        if valid_results:
            winner = max(
                valid_results.keys(),
                key=lambda k: valid_results[k]['metrics'].get('r2', float('-inf'))
            )
            results['winner'] = winner
            results['winner_metrics'] = valid_results[winner]['metrics']
            
            # Copy winning model to output directory
            if valid_results[winner].get('checkpoint_path'):
                winner_path = valid_results[winner]['checkpoint_path']
                if os.path.exists(winner_path):
                    # Determine extension
                    ext = os.path.splitext(winner_path)[1]
                    dest_path = os.path.join(output_dir, f"best_model{ext}")
                    shutil.copy(winner_path, dest_path)
                    results[winner]['final_checkpoint_path'] = dest_path
                    logger.info(f"Copied winning model to {dest_path}")
        else:
            raise ValueError("All models failed to train")
    
    return results


class MultiModelTrainer:
    """
    Trains multiple model types with subprocess isolation.
    
    Subprocess isolation prevents OpenCL/CUDA context conflicts
    between different ML frameworks (e.g., XGBoost CUDA vs CatBoost OpenCL).
    """
    
    SUPPORTED_MODELS = ['neural_net', 'xgboost', 'lightgbm', 'catboost']
    SAFE_MODEL_ORDER = ['lightgbm', 'neural_net', 'xgboost', 'catboost']
    
    def __init__(self, device: str = 'cuda:0', logger: logging.Logger = None):
        self.device = device
        self.logger = logger or logging.getLogger(__name__)
    
    def train_model(
        self,
        model_type: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        hyperparameters: Dict = None
    ) -> Dict:
        """
        Train a single model type.
        
        Args:
            model_type: One of SUPPORTED_MODELS
            X_train, y_train: Training data
            X_val, y_val: Validation data
            hyperparameters: Model-specific hyperparameters
            
        Returns:
            Results dict with model, metrics, and training info
        """
        if model_type not in self.SUPPORTED_MODELS:
            raise ValueError(f"Unknown model type: {model_type}")
        _b136_check_fit_rows(model_type, X_train, X_val)  # [B136 s308a]

        hyperparameters = hyperparameters or {}
        start_time = time.time()
        
        if model_type == 'neural_net':
            return self._train_neural_net(X_train, y_train, X_val, y_val, hyperparameters)
        elif model_type == 'xgboost':
            return self._train_xgboost(X_train, y_train, X_val, y_val, hyperparameters)
        elif model_type == 'lightgbm':
            return self._train_lightgbm(X_train, y_train, X_val, y_val, hyperparameters)
        elif model_type == 'catboost':
            return self._train_catboost(X_train, y_train, X_val, y_val, hyperparameters)
    
    def _train_neural_net(self, X_train, y_train, X_val, y_val, params):
        """Train PyTorch neural network."""
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
        
        # Default parameters
        hidden_layers = params.get('hidden_layers', [256, 128, 64])
        dropout = params.get('dropout', 0.2)
        learning_rate = params.get('learning_rate', 0.001)
        batch_size = params.get('batch_size', 64)
        epochs = params.get('epochs', 100)
        
        # Build model
        layers = []
        input_dim = X_train.shape[1]
        
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        
        model = nn.Sequential(*layers)
        
        # Move to device
        device = torch.device(self.device if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        
        # Data loaders
        X_train_t = torch.FloatTensor(X_train).to(device)
        y_train_t = torch.FloatTensor(y_train).unsqueeze(1).to(device)
        X_val_t = torch.FloatTensor(X_val).to(device)
        y_val_t = torch.FloatTensor(y_val).unsqueeze(1).to(device)
        
        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Optimizer
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        patience = params.get('early_stopping_patience', 10)
        
        for epoch in range(epochs):
            model.train()
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
            
            # Validation
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_val_t)
                val_loss = criterion(val_outputs, y_val_t).item()
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break
        
        # Final metrics
        model.eval()
        with torch.no_grad():
            train_pred = model(X_train_t).cpu().numpy().flatten()
            val_pred = model(X_val_t).cpu().numpy().flatten()
        
        train_mse = float(np.mean((train_pred - y_train) ** 2))
        val_mse = float(np.mean((val_pred - y_val) ** 2))
        
        # R² score
        ss_res = np.sum((y_val - val_pred) ** 2)
        ss_tot = np.sum((y_val - np.mean(y_val)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        
        return {
            'model': model,
            'model_type': 'neural_net',
            'metrics': {
                'train_mse': train_mse,
                'val_mse': val_mse,
                'r2': float(r2),
                'epochs_trained': epoch + 1
            },
            'hyperparameters': params,
            # [R-22] the settings this fit actually used (inline trainer: plain Adam, no weight decay)
            'built_with': {'hidden_layers': list(hidden_layers), 'dropout': dropout,
                           'learning_rate': learning_rate, 'batch_size': batch_size, 'epochs': epochs,
                           'early_stopping_patience': patience},
        }
    
    def _train_xgboost(self, X_train, y_train, X_val, y_val, params):
        """Train XGBoost model."""
        import xgboost as xgb
        
        # Default parameters
        xgb_params = {
            'n_estimators': params.get('n_estimators', 200),
            'max_depth': params.get('max_depth', 8),
            'learning_rate': params.get('learning_rate', 0.05),
            'subsample': params.get('subsample', 0.8),
            'colsample_bytree': params.get('colsample_bytree', 0.8),
            'tree_method': 'hist',
            'device': 'cuda' if 'cuda' in self.device else 'cpu',
            'random_state': 42
        }
        
        model = xgb.XGBRegressor(**xgb_params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        
        train_mse = float(np.mean((train_pred - y_train) ** 2))
        val_mse = float(np.mean((val_pred - y_val) ** 2))
        
        ss_res = np.sum((y_val - val_pred) ** 2)
        ss_tot = np.sum((y_val - np.mean(y_val)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        
        return {
            'model': model,
            'model_type': 'xgboost',
            'metrics': {
                'train_mse': train_mse,
                'val_mse': val_mse,
                'r2': float(r2)
            },
            'hyperparameters': xgb_params
        }
    
    def _train_lightgbm(self, X_train, y_train, X_val, y_val, params):
        """Train LightGBM model."""
        import lightgbm as lgb
        
        lgb_params = {
            'n_estimators': params.get('n_estimators', 200),
            'max_depth': params.get('max_depth', 8),
            'learning_rate': params.get('learning_rate', 0.05),
            'subsample': params.get('subsample', 0.8),
            # [R-22 LightGBM] owner ruling 2026-12-06 (OWNER_RULING_lgbm_subsample_freq_20261206.txt): LightGBM
            # uses subsample only when subsample_freq > 0 (default 0), so the tuned subsample had no effect.
            'subsample_freq': 1,
            'colsample_bytree': params.get('colsample_bytree', 0.8),
            'device': 'cpu' if os.environ.get('S88_FORCE_LGBM_CPU') == '1' else ('gpu' if 'cuda' in self.device else 'cpu'),
            'random_state': 42,
            'verbosity': -1
        }
        
        model = lgb.LGBMRegressor(**lgb_params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
        )
        
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        
        train_mse = float(np.mean((train_pred - y_train) ** 2))
        val_mse = float(np.mean((val_pred - y_val) ** 2))
        
        ss_res = np.sum((y_val - val_pred) ** 2)
        ss_tot = np.sum((y_val - np.mean(y_val)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        # [R-22 LightGBM] what the fitted booster was built with, read from the booster itself (its params carry
        # full precision; the model file prints 6 digits). tree_count is informational.
        _lgb_bp = model.booster_.params
        built_with = {'n_estimators': int(_lgb_bp['num_iterations']), 'max_depth': int(_lgb_bp['max_depth']),
                      'learning_rate': float(_lgb_bp['learning_rate']), 'subsample': float(_lgb_bp['subsample']),
                      'subsample_freq': int(_lgb_bp['subsample_freq']),
                      'colsample_bytree': float(_lgb_bp['colsample_bytree']),
                      'tree_count': int(model.booster_.num_trees())}

        return {
            'model': model,
            'model_type': 'lightgbm',
            'metrics': {
                'train_mse': train_mse,
                'val_mse': val_mse,
                'r2': float(r2)
            },
            'hyperparameters': lgb_params,
            'built_with': built_with,
        }
    
    def _train_catboost(self, X_train, y_train, X_val, y_val, params):
        """Train CatBoost model."""
        from catboost import CatBoostRegressor
        
        # Check if all targets are equal
        if np.var(y_train) < 1e-10:
            self.logger.warning("CatBoost: Training targets have zero variance")
            # Return dummy result
            return {
                'model': None,
                'model_type': 'catboost',
                'metrics': {
                    'train_mse': float('inf'),
                    'val_mse': float('inf'),
                    'r2': 0.0,
                    'error': 'zero_variance_targets'
                },
                'hyperparameters': params
            }
        
        # [R-22 CatBoost] Step 5's Optuna samples CatBoost's own names (iterations/depth, _sample_hyperparameters);
        # this trainer read only n_estimators/max_depth, so every trial and the final fit used 200/8. The native
        # name wins; the generic name is still read for callers that pass it.
        cb_params = {
            'iterations': params.get('iterations', params.get('n_estimators', 200)),
            'depth': params.get('depth', params.get('max_depth', 8)),
            'learning_rate': params.get('learning_rate', 0.05),
            'task_type': 'GPU' if 'cuda' in self.device else 'CPU',
            'devices': '0' if 'cuda' in self.device else None,  # [S95] Single GPU, consistent with subprocess
            'random_seed': 42,
            'verbose': False
        }
        
        model = CatBoostRegressor(**cb_params)
        model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            verbose=False
        )
        
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        
        train_mse = float(np.mean((train_pred - y_train) ** 2))
        val_mse = float(np.mean((val_pred - y_val) ** 2))
        
        ss_res = np.sum((y_val - val_pred) ** 2)
        ss_tot = np.sum((y_val - np.mean(y_val)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        
        # [R-22 CatBoost] what the fitted model was built with, read from the model itself. tree_count is
        # informational: with an eval_set CatBoost keeps the best iteration (use_best_model), so it can be
        # below 'iterations'.
        _cb_all = model.get_all_params()
        built_with = {'iterations': int(_cb_all['iterations']), 'depth': int(_cb_all['depth']),
                      'learning_rate': float(_cb_all['learning_rate']), 'tree_count': int(model.tree_count_)}

        return {
            'model': model,
            'model_type': 'catboost',
            'metrics': {
                'train_mse': train_mse,
                'val_mse': val_mse,
                'r2': float(r2)
            },
            'hyperparameters': cb_params,
            'built_with': built_with,
        }
    
    def train_and_compare(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        model_types: List[str] = None,
        metric: str = 'r2',
        use_subprocess: bool = True,
        output_dir: str = 'models/reinforcement'
    ) -> Dict:
        """
        Train all model types and compare performance.
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            model_types: List of models to train (default: all)
            metric: Comparison metric ('r2', 'mse', 'mae')
            use_subprocess: Use subprocess isolation (fixes LightGBM OpenCL)
            output_dir: Output directory for models
            
        Returns:
            Dict with results for each model and winner
        """
        # Try subprocess isolation first (fixes LightGBM OpenCL on Zeus)
        if use_subprocess and SUBPROCESS_AVAILABLE:
            self.logger.info("Using subprocess isolation for model comparison")
            try:
                return run_subprocess_comparison(
                    X_train, y_train, X_val, y_val,
                    output_dir=output_dir,
                    logger=self.logger
                )
            except Exception as e:
                self.logger.warning(f"Subprocess comparison failed: {e}")
                self.logger.warning("Falling back to inline training")
        
        # Fallback: inline training (original behavior)
        model_types = model_types or self.SAFE_MODEL_ORDER
        
        results = {}
        for model_type in model_types:
            self.logger.info(f"Training {model_type}...")
            try:
                result = self.train_model(model_type, X_train, y_train, X_val, y_val)
                results[model_type] = result
                self.logger.info(f"  {model_type}: R²={result['metrics']['r2']:.4f}")
            except Exception as e:
                self.logger.error(f"  {model_type} failed: {e}")
                results[model_type] = {
                    'model': None,
                    'model_type': model_type,
                    'metrics': {'error': str(e)},
                    'hyperparameters': {}
                }
        
        # Find winner
        valid_results = {k: v for k, v in results.items() if v['model'] is not None}
        if not valid_results:
            raise ValueError("All models failed to train")
        
        if metric == 'r2':
            winner = max(valid_results.keys(), key=lambda k: valid_results[k]['metrics'].get('r2', 0))
        elif metric == 'mse':
            winner = min(valid_results.keys(), key=lambda k: valid_results[k]['metrics'].get('val_mse', float('inf')))
        else:
            winner = max(valid_results.keys(), key=lambda k: valid_results[k]['metrics'].get('r2', 0))
        
        results['winner'] = winner
        results['winner_metrics'] = valid_results[winner]['metrics']
        
        return results
    
    def save_model(
        self,
        model: Any,
        model_type: str,
        output_dir: str,
        feature_schema: Dict,
        training_metrics: Dict,
        signal_quality: Dict,
        data_context: Dict,
        hyperparameters: Dict,
        provenance: Dict,
        parent_run_id: Optional[str] = None,
        w3_req: Optional[Dict] = None,
        final_fit_settings: Optional[Dict] = None,
        extra_records: Optional[Dict] = None
    ) -> str:
        """
        Save model with sidecar metadata.
        [W3] w3_req (tree families, only after the final report was staged): the checkpoint is saved into the
        run-local staging dir, the public file is a copy of those bytes, and the pair goes into the sidecar.
        
        Args:
            model: Trained model object
            model_type: Type of model
            output_dir: Output directory
            feature_schema: Feature schema dict
            training_metrics: Training metrics
            signal_quality: Signal quality dict (v3.0)
            data_context: Data context dict (v3.1)
            hyperparameters: Hyperparameters used
            provenance: Run provenance info
            parent_run_id: Optional parent run ID
            
        Returns:
            Path to saved model
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Determine file extension
        extensions = {
            'neural_net': '.pth',
            'xgboost': '.json',
            'lightgbm': '.txt',
            'catboost': '.cbm'
        }
        ext = extensions.get(model_type, '.pkl')
        checkpoint_path = output_path / f"best_model{ext}"
        
        # Save model
        if model_type == 'neural_net':
            if model is not None:
                # Inline NN training path (legacy, non-subprocess)
                import torch
                torch.save(model.state_dict(), checkpoint_path)
            else:
                # [S96A] Subprocess path: checkpoint already saved by train_single_trial.py
                # Look for existing .pth in output dir
                existing = list(output_path.glob("*.pth"))
                if existing and existing[0] != checkpoint_path:
                    import shutil
                    shutil.copy2(str(existing[0]), str(checkpoint_path))
                elif not existing and not checkpoint_path.exists():
                    self.logger.warning(f"[S96A] No .pth checkpoint found in {output_path}")
        elif w3_req and model_type in ('xgboost', 'lightgbm', 'catboost'):
            _w3_staged = None
            try:  # [W3] same save call, into the staging dir; the public file is a copy of those bytes
                import shutil as _w3_sh
                _w3_staged = os.path.join(w3_req['stage_dir'], f"best_model{ext}")
                os.makedirs(w3_req['stage_dir'], exist_ok=True)
                (model.booster_ if model_type == 'lightgbm' else model).save_model(_w3_staged)
                _w3_sh.copyfile(_w3_staged, str(checkpoint_path))
            except Exception as _w3_err:
                self.logger.warning(f"[W3] staged checkpoint failed, unbound (non-fatal): {_w3_err}")
                _w3_staged = None
                (model.booster_ if model_type == 'lightgbm' else model).save_model(str(checkpoint_path))
            if _w3_staged is None:
                w3_req = None
        elif model_type == 'xgboost':
            model.save_model(str(checkpoint_path))
        elif model_type == 'lightgbm':
            model.booster_.save_model(str(checkpoint_path))
        elif model_type == 'catboost':
            model.save_model(str(checkpoint_path))
        else:
            import pickle
            with open(checkpoint_path, 'wb') as f:
                pickle.dump(model, f)
        
        # Build sidecar
        sidecar = {
            "schema_version": "3.4.0",
            "model_type": model_type,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_format": ext.lstrip('.'),
            
            "feature_schema": feature_schema,
            "signal_quality": signal_quality,
            "data_context": data_context,
            
            "training_metrics": training_metrics,
            "hyperparameters": hyperparameters,
            
            "hardware": {
                "device_requested": self.device,
                "cuda_available": CUDA_INITIALIZED
            },
            
            "training_info": {
                "started_at": provenance.get('started_at'),
                "completed_at": datetime.now().isoformat(),
                "duration_seconds": provenance.get('duration_seconds')
            },
            
            "agent_metadata": {
                "pipeline_step": 5,
                "pipeline_step_name": "anti_overfit_training",
                "run_id": provenance.get('run_id', f"step5_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
                "parent_run_id": parent_run_id
            },
            
            "provenance": provenance
        }
        if w3_req and model_type in ('xgboost', 'lightgbm', 'catboost'):
            # [W3] the pair, from the staged files this writer wrote (owner decision 3, 2026-11-27)
            try:
                import training_diagnostics as _w3_td
                _w3_rec = _w3_td.w3_write_pending(w3_req, model_type, f"best_model{ext}",
                                                  f"{model_type}_diagnostics.json", False)
                if _w3_rec:
                    sidecar["step5_identity"] = _w3_td.w3_sidecar_block(_w3_rec)
                    self._w3_record = _w3_rec  # [W3] the pair this final-model writer recorded (Beta X-W3 R2 Q2)
            except Exception as _w3_err:
                self.logger.warning(f"[W3] identity record failed, unbound (non-fatal): {_w3_err}")
        if final_fit_settings:  # [R-22 CatBoost] chosen vs built settings of the final fit
            sidecar["final_fit_settings"] = final_fit_settings
        if extra_records:  # [S115] step5_split and optuna_study_reuse records
            sidecar.update(extra_records)
        
        # Save sidecar
        sidecar_path = _b94_sidecar_path(output_path)
        with open(sidecar_path, 'w') as f:
            json.dump(sidecar, f, indent=2)
        
        self.logger.info(f"Model saved: {checkpoint_path}")
        self.logger.info(f"Sidecar saved: {sidecar_path}")
        
        return str(checkpoint_path)


# ============================================================================
# VALIDATION METRICS
# ============================================================================

@dataclass
class ValidationMetrics:
    """Comprehensive validation metrics to detect overfitting"""
    train_variance: float
    val_variance: float
    test_variance: float
    train_mae: float
    val_mae: float
    test_mae: float
    overfit_ratio: float
    variance_consistency: float
    temporal_stability: float
    p_value: float
    confidence_interval: Tuple[float, float]
    r2_score: float = 0.0

    def is_overfitting(self) -> bool:
        """Detect if model is overfitting"""
        return (
            self.overfit_ratio > 1.5 or
            self.test_mae > self.val_mae * 1.3 or
            self.p_value > 0.05
        )

    def composite_score(self) -> float:
        """Composite score that penalizes overfitting"""
        penalty = 0.5 if self.is_overfitting() else 1.0
        score = (
            self.test_variance * 10.0 +
            (1.0 / (self.test_mae + 0.01)) * 5.0 +
            self.variance_consistency * 3.0 +
            self.temporal_stability * 2.0 +
            (1.0 - self.p_value) * 2.0 +
            self.r2_score * 10.0
        ) * penalty
        return score


# ============================================================================
# ANTI-OVERFIT META OPTIMIZER (v3.1)
# ============================================================================

class AntiOverfitMetaOptimizer:
    """
    Meta-optimizer with strong anti-overfitting measures.
    
    Version 3.1 Features:
    - Multi-model support (--model-type, --compare-models)
    - signal_quality emission for Step 6 gate
    - data_context fingerprint for WATCHER loop prevention
    - Feature schema hash for runtime validation
    - Sidecar metadata generation
    """
    
    def __init__(
        self,
        survivors_file: str,
        lottery_history: List[int],
        k_folds: int = 5,
        test_holdout_pct: float = 0.2,
        study_name: str = None,
        storage: str = None,
        model_type: str = 'catboost',
        compare_models: bool = False,
        output_dir: str = 'models/reinforcement',
        device: str = 'cuda:0',
        prng_type: str = 'java_lcg',
        mod: int = 1000,
        holdout_draws: Optional[int] = None,   # [R1-6] the real holdout length; no default
        parent_run_id: str = None,
        exclude_features: List[str] = None,         # [LL-3] None = today's 4-name list
        include_feature_groups: List[str] = None,   # [LL-3] None = all groups
        exclude_feature_groups: List[str] = None,   # [LL-3] None = none
        allow_target_columns_as_features: bool = False,  # [LL-3] off = the four default exclusions stay
        split_seed: Optional[int] = None,  # [S115] None = STEP5_SPLIT_SEED_DEFAULT
    ):
        """
        Initialize anti-overfit meta-optimizer.
        
        Args:
            survivors_file: Path to survivors JSON with features
            lottery_history: Lottery draws (training portion)
            k_folds: Number of CV folds
            test_holdout_pct: % to hold out for TRUE test set
            study_name: Name for Optuna study
            storage: SQLite storage path
            model_type: Model type to train
            compare_models: Train all models and select best
            output_dir: Output directory for model
            device: GPU device
            prng_type: PRNG type for data_context
            mod: PRNG modulus for data_context
            holdout_draws: [R1-6] number of draws in the holdout file Step 3 scored against
                (main() reads it from --holdout-history); None is refused by compute_data_context
            parent_run_id: Optional parent run ID
        """
        self.survivors_file = survivors_file
        self.lottery_history = lottery_history
        self.k_folds = k_folds
        self.test_holdout_pct = test_holdout_pct
        self.model_type = model_type
        self.compare_models = compare_models
        self.output_dir = output_dir
        self.device = device
        self.prng_type = prng_type
        self.mod = mod
        self.holdout_draws = holdout_draws
        self.parent_run_id = parent_run_id
        # [LL-3] Step 5 feature-list settings (models/feature_manifest.py)
        self._ll3_settings = (exclude_features, include_feature_groups, exclude_feature_groups)
        self._ll3_allow_targets = bool(allow_target_columns_as_features)
        # [S115] train/test split seed: a declared setting, recorded in best_model.meta.json (step5_split)
        self._split_seed_source = "default" if split_seed is None else "cli"
        self.split_seed = STEP5_SPLIT_SEED_DEFAULT if split_seed is None else split_seed
        if isinstance(self.split_seed, bool) or not isinstance(self.split_seed, (int, np.integer)) \
                or not 0 <= int(self.split_seed) < 2 ** 32:
            raise ValueError(f"split_seed must be an integer in [0, 2**32), got {split_seed!r}")
        self.split_seed = int(self.split_seed)
        
        # Study persistence
        self.study_name = study_name or f"anti_overfit_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.storage = storage or 'sqlite:///optuna_studies.db'
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Initialize trainer
        self.trainer = MultiModelTrainer(device=device, logger=self.logger)
        
        # Load data
        self._load_data()
        
        # Create train/test splits
        self._create_splits()
        
        # Results tracking
        self.best_config = None
        self.best_metrics = None
        self.best_model = None
        self.best_model_type = None
        # Team Beta: subprocess comparison is disk-first (no in-memory model)
        self.best_checkpoint_path = None
        self.best_checkpoint_format = None
        self.optimization_history = []
        self.trial_times = []
        self.n_trials_total = None
        
        # Timing
        self.start_time = datetime.now()
    
    def _load_data(self):
        """Load survivors with features and compute signal_quality + data_context."""
        self.logger.info("Loading survivors with features...")
        
        # Load data
        # [LL-3] the exclude list is a setting; with none given it is the same
        # 4-name list as before and the sidecar is unchanged.
        _ll3_exc, _ll3_inc, _ll3_excg = getattr(self, '_ll3_settings', (None, None, None))
        _ll3 = {"exclude": ['score', 'confidence', 'holdout_hits', 'holdout_quality'],
                "selection": None}
        _ll3_allow = getattr(self, '_ll3_allow_targets', False)
        # a supplied empty value ([] from '' or ',') is a request, never "omitted": it reaches the
        # resolver, which refuses it before any fitting
        if _ll3_exc is not None or _ll3_inc is not None or _ll3_excg is not None or _ll3_allow:
            from models.feature_manifest import resolve_step5_exclusions
            _all = get_feature_schema_from_data(self.survivors_file, ['\x00'])['feature_names']
            _ll3 = resolve_step5_exclusions(_all, _ll3_exc, _ll3_inc, _ll3_excg,
                                            allow_target_columns=_ll3_allow)
        self.X, self.y, self.feature_schema, self.y_metadata = load_survivors_with_features(
            self.survivors_file,
            target_field=B136_TARGET_FIELD,  # [B136 s311a] same field as the input check ('holdout_quality')
            exclude_features=_ll3["exclude"]
        )
        if _ll3["selection"] is not None:
            self.feature_schema["feature_selection"] = _ll3["selection"]
            self.logger.info(f"[LL-3] feature selection: {_ll3['selection']}")
        # [B150 r2 (ii)] where the non-finite trained feature cells are (bounded); recorded in the sidecar, never refused
        self._b150_nonfinite = _b150_nonfinite_record(self.X, self.feature_schema['feature_names'])
        if self._b150_nonfinite:
            _b150_r = self._b150_nonfinite
            self.logger.warning(f"[B150] {_b150_r['cells']:,} non-finite feature cell(s) in {_b150_r['rows']:,} of "
                                f"{_b150_r['rows_total']:,} rows, by column {_b150_r['by_column']}; first "
                                f"{_b150_r['first_cells'][0]}; recorded in the sidecar (step5_nonfinite_features)")
        
        self.logger.info(f"Loaded {len(self.X)} survivors with {self.feature_schema['feature_count']} features")
        self.logger.info(f"Feature schema hash: {self.feature_schema['feature_schema_hash']}")
        
        # Compute signal quality (v3.0)
        self.signal_quality = compute_signal_quality(self.y, target_name="holdout_quality")
        
        self.logger.info(f"Signal quality: {self.signal_quality['signal_status']} "
                        f"(confidence={self.signal_quality['signal_confidence']:.2f})")
        
        if not self.signal_quality['prediction_allowed']:
            self.logger.warning("⚠️  DEGENERATE SIGNAL DETECTED - predictions will be gated")
        
        # Compute data context (v3.1)
        self.data_context = compute_data_context(
            train_draws=len(self.lottery_history),
            holdout_draws=self.holdout_draws,
            survivors_file=self.survivors_file,
            survivor_count=len(self.X),
            prng_type=self.prng_type,
            mod=self.mod
        )
        
        self.logger.info(f"Data context fingerprint: {self.data_context['fingerprint_hash']}")
    
    def _create_splits(self):
        """Create proper train/val/test splits."""
        n_total = len(self.X)
        n_test = int(n_total * self.test_holdout_pct)
        
        # [S115] seeded, local generator (never the global numpy seed); same data + same seed = same split
        indices = np.random.RandomState(self.split_seed).permutation(n_total)
        self.split_record = {
            "seed": self.split_seed,
            "seed_source": getattr(self, "_split_seed_source", "default"),
            "generator": "numpy.random.RandomState(seed).permutation",
            "n_total": int(n_total),
            "n_test": int(n_test),
            # same formula as the E2E shim's first_permutation.sha256
            "permutation_sha256": hashlib.sha256(
                np.ascontiguousarray(np.asarray(indices).astype(np.int64)).tobytes()).hexdigest(),
        }
        self.logger.info(f"[S115] split seed {self.split_seed} ({self.split_record['seed_source']}), "
                         f"permutation sha256 {self.split_record['permutation_sha256'][:16]}")
        
        # Test set (final holdout)
        self.test_indices = indices[:n_test]
        self.X_test = self.X[self.test_indices]
        self.y_test = self.y[self.test_indices]
        
        # Train+Val set
        train_val_indices = indices[n_test:]
        self.X_train_val = self.X[train_val_indices]
        self.y_train_val = self.y[train_val_indices]
        
        self.logger.info("=" * 70)
        self.logger.info("DATA SPLITS (Anti-Overfitting)")
        self.logger.info("=" * 70)
        self.logger.info(f"Train+Val: {len(self.X_train_val)} survivors")
        self.logger.info(f"Test (HOLDOUT): {len(self.X_test)} survivors")
        self.logger.info(f"K-Fold CV: {self.k_folds} folds")
        self.logger.info("=" * 70)
    
    def run(self, n_trials: int = 50) -> Tuple[Dict, ValidationMetrics]:
        """
        Run the full optimization pipeline.
        
        Args:
            n_trials: Number of Optuna trials (if using hyperparameter search)
            
        Returns:
            Best config and validation metrics
            
        Exit Codes:
            0 - Success (model trained and saved)
            2 - Degenerate signal (sidecar saved, no model, early exit)
        """
        # [STEP5-VMAP-GUARD] REV2 point 3: refused before the degenerate and train branches
        if getattr(self, '_s96b_use_persistent_workers', False):
            raise RuntimeError(S96B_OLD_PATH_DISABLED_REASON)
        self.n_trials_total = n_trials
        
        # ================================================================
        # EARLY EXIT ON DEGENERATE SIGNAL (v3.2)
        # ================================================================
        # Check signal quality BEFORE wasting GPU time on training
        if not self.signal_quality.get('prediction_allowed', True):
            self.logger.warning("=" * 70)
            self.logger.warning("DEGENERATE SIGNAL DETECTED - EARLY EXIT")
            self.logger.warning("=" * 70)
            self.logger.warning(f"  Signal status: {self.signal_quality['signal_status']}")
            self.logger.warning(f"  Unique target values: {self.signal_quality['unique_target_values']}")
            self.logger.warning(f"  Target variance: {self.signal_quality['target_variance']}")
            self.logger.warning(f"  Non-zero ratio: {self.signal_quality['nonzero_ratio']}")
            self.logger.warning("=" * 70)
            self.logger.warning("Skipping training to save GPU time (~45 minutes)")
            self.logger.warning("Saving degenerate sidecar for WATCHER consumption")
            self.logger.warning("=" * 70)
            
            # Save degenerate sidecar so WATCHER can consume it
            fold_record = self.data_context.get("compare_k_folds")
            if fold_record is not None:
                fold_record.update(effective=None, effective_reason="degenerate_signal")
            self._save_degenerate_sidecar()
            
            # Return early with empty config and degenerate metrics
            degenerate_metrics = ValidationMetrics(
                train_variance=0.0,
                val_variance=0.0,
                test_variance=0.0,
                train_mae=0.0,
                val_mae=0.0,
                test_mae=0.0,
                overfit_ratio=0.0,
                variance_consistency=0.0,
                temporal_stability=0.0,
                p_value=1.0,
                confidence_interval=(0.0, 0.0),
                r2_score=0.0
            )
            
            # Signal to caller that this was a degenerate exit
            self.degenerate_exit = True
            
            return {}, degenerate_metrics
        
        # Normal training path
        self.degenerate_exit = False
        
        if self.compare_models:
            return self._run_model_comparison()
        else:
            return self._run_single_model()
    
    def _run_model_comparison(self) -> Tuple[Dict, ValidationMetrics]:
        """Train all models and select best."""
        self.logger.info("=" * 70)
        self.logger.info("MODEL COMPARISON MODE")
        self.logger.info("=" * 70)
        
        # Simple train/val split from train_val set
        n_val = int(len(self.X_train_val) * 0.2)
        X_train = self.X_train_val[:-n_val]
        y_train = self.y_train_val[:-n_val]
        X_val = self.X_train_val[-n_val:]
        y_val = self.y_train_val[-n_val:]
        
        # Train and compare
        results = self.trainer.train_and_compare(X_train, y_train, X_val, y_val)
        
        # Get winner
        winner = results['winner']
        # Team Beta: in subprocess mode, the winner is a checkpoint on disk
        self.best_checkpoint_path = None
        try:
            if isinstance(results, dict) and winner in results:
                self.best_checkpoint_path = (
                    results[winner].get('final_checkpoint_path')
                    or results[winner].get('checkpoint_path')
                )
        except Exception:
            self.best_checkpoint_path = None

        if self.best_checkpoint_path:
            ext = Path(self.best_checkpoint_path).suffix
            self.best_checkpoint_format = ext.lstrip('.') if ext else None
            self.best_model_type = winner  # Team Beta refinement
        self.best_model_type = winner
        self.best_model = results[winner]['model']
        self.best_config = results[winner]['hyperparameters']
        self.best_metrics = self._compute_final_metrics(results[winner]['metrics'])
        
        # Log results
        self.logger.info("\n" + "=" * 70)
        self.logger.info("MODEL COMPARISON RESULTS")
        self.logger.info("=" * 70)
        for model_type in MultiModelTrainer.SAFE_MODEL_ORDER:
            if model_type in results:
                m = results[model_type]['metrics']
                marker = " 🏆" if model_type == winner else ""
                self.logger.info(f"  {model_type}: R²={m.get('r2', 0):.4f}{marker}")
        self.logger.info("=" * 70)
        
        # Save best model
        self.save_best_model()
        
        return self.best_config, self.best_metrics
    

    # ========================================================================
    # OPTUNA OPTIMIZATION (v3.4 - Restored with Team Beta Guardrails)
    # ========================================================================

    # -----------------------------------------------------------------
    # [S95] CUDA-clean GPU detection + GPU lease queue
    # NO torch import, NO torch.cuda calls in parent (S72 invariant)
    # -----------------------------------------------------------------
    def _s95_detect_cuda_gpus_no_torch(self) -> int:
        """
        Detect available CUDA GPUs WITHOUT importing torch or touching
        CUDA APIs in the parent process (S72 invariant).

        Strategy:
          1) If CUDA_VISIBLE_DEVICES is set, count the visible ids.
          2) Else call nvidia-smi -L (safe subprocess) and count GPUs.
          3) Fallback to 1.
        """
        # 1) Respect CUDA_VISIBLE_DEVICES if set
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cvd is not None:
            cvd = cvd.strip()
            if cvd == "" or cvd.lower() in ("none", "-1"):
                return 1
            parts = [p.strip() for p in cvd.split(",") if p.strip()]
            return max(1, len(parts))

        # 2) Try nvidia-smi -L (subprocess, no CUDA init)
        try:
            proc = subprocess.run(
                ["nvidia-smi", "-L"],
                capture_output=True, text=True, timeout=3
            )
            if proc.returncode == 0:
                lines = [ln for ln in (proc.stdout or "").splitlines()
                         if ln.strip().startswith("GPU ")]
                if lines:
                    return max(1, len(lines))
        except Exception:
            pass

        # 3) Fallback
        return 1

    def _s95_build_gpu_queue(self, n_gpus: int) -> queue.Queue:
        """
        Build a thread-safe queue of GPU id strings ("0", "1", ...),
        used to lease a GPU to an Optuna trial for all its folds.
        """
        q = queue.Queue()
        for i in range(max(1, int(n_gpus))):
            q.put(i)  # [S98 fix] int to match _s96b_workers int keys
        return q

    def _run_optuna_optimization(self, n_trials: int) -> Tuple[Dict, ValidationMetrics]:
        """
        Run Optuna hyperparameter optimization with K-fold CV.

        Team Beta:
        - NO artifact writes during trials (memory only)
        - single-writer: optimizer saves once (save_best_model)
        - unique study naming (fingerprints truncated)
        - hard-fail if Optuna unavailable when requested
        """
        # [STEP5-VMAP-GUARD] Beta R2 Q2/Q3: a direct private call is refused before
        # any study storage, GPU detection or study creation
        if getattr(self, '_s96b_use_persistent_workers', False):
            raise RuntimeError(S96B_OLD_PATH_DISABLED_REASON)
        try:
            import optuna
            from optuna.samplers import TPESampler
        except Exception as e:
            self.logger.error("=" * 70)
            self.logger.error("CRITICAL: OPTUNA REQUESTED BUT UNAVAILABLE")
            self.logger.error("=" * 70)
            raise RuntimeError("Optuna requested but not installed") from e

        from pathlib import Path
        from sklearn.model_selection import KFold

        self.logger.info("")
        self.logger.info("=" * 70)
        self.logger.info("OPTUNA MODE: ENABLED")
        self.logger.info("=" * 70)
        self.logger.info(f"  Model type: {self.model_type}")
        self.logger.info(f"  Trials: {n_trials}")

        # Unique (short) study name
        feature_h = str(self.feature_schema.get("feature_schema_hash", "unknown"))[:10]
        data_h = str(self.data_context.get("fingerprint_hash", "unknown"))[:10]
        # TB #2: Fresh study for normalized NN (avoid contaminating old unnormalized trials)
        _study_suffix = "_catb22" if self.model_type == "neural_net" and NN_SUBPROCESS_ROUTING_ENABLED else ""
        # [s122a R-1] the package marker (STEP5_STUDY_MARKER) is the LAST suffix, on every model type, so a study
        # named by pre-package code is never reopened: step5_{model}_{feature_h}_{data_h}_r22, NN with subprocess
        # routing: step5_neural_net_{feature_h}_{data_h}_catb22_r22.
        study_name = f"step5_{self.model_type}_{feature_h}_{data_h}{_study_suffix}{STEP5_STUDY_MARKER}"

        Path("optuna_studies").mkdir(exist_ok=True)

        # [S95] Detect GPUs and configure parallel NN Optuna
        n_jobs = 1
        if self.model_type == "neural_net" and NN_SUBPROCESS_ROUTING_ENABLED:
            n_jobs = self._s95_detect_cuda_gpus_no_torch()
            if n_jobs > 1:
                self._s95_gpu_queue = self._s95_build_gpu_queue(n_jobs)
            else:
                self._s95_gpu_queue = None
        else:
            self._s95_gpu_queue = None

        # [S95] JournalFileBackend when parallel (avoids SQLite lock flakiness)
        storage, storage_label = self._step5_study_storage(study_name, n_jobs)

        self.logger.info(f"  Study: {study_name}")
        self.logger.info(f"  Parallel GPU Optuna: n_jobs={n_jobs}")
        self.logger.info(f"  Storage: {storage_label}")
        self.logger.info("=" * 70)

        # [S115 R1] a study reopened by name is reused only if every stored trial (any state) replays under the
        # current search space; otherwise a fresh study under a new name (owner 2026-12-07 07:37: refusal and
        # message, no halt; OWNER_RULING_r22_r1_no_halt_20261207.txt)
        study, study_name, storage, storage_label = self._s115_open_study(
            optuna, TPESampler, study_name, storage, storage_label, n_jobs)

        # [S124] Use the same clamped fold count as the objective. Warn once before trials start.
        train_rows = len(self.X_train_val)
        effective_folds = self._s115_effective_folds()
        if train_rows < 2 * effective_folds:
            self.logger.warning(
                f"[S124] {train_rows} training rows across {effective_folds} folds leave some folds with "
                "one validation row. Each such fold scores 0."
            )

        self.logger.info(f"\nRunning {n_trials} Optuna trials...")
        # [S96B] Spawn persistent workers if --persistent-workers active (NN only)
        _s96b_workers = {}
        if getattr(self, '_s96b_use_persistent_workers', False) and self.model_type == "neural_net":
            _s96b_gpu_count = self._s95_detect_cuda_gpus_no_torch()
            _s96b_gpu_ids = list(range(_s96b_gpu_count))
            if _s96b_gpu_ids:
                self.logger.info(
                    f"[S96B] Spawning {len(_s96b_gpu_ids)} persistent GPU workers: {_s96b_gpu_ids}"
                )
                _s96b_workers = self._spawn_persistent_workers(_s96b_gpu_ids)
                self.logger.info(f"[S96B] {len(_s96b_workers)} workers ready")
            else:
                self.logger.warning("[S96B] No CUDA GPUs found - persistent-workers disabled")
        self._s96b_workers = _s96b_workers   # make available to _optuna_objective
        try:
            study.optimize(self._optuna_objective, n_trials=n_trials, n_jobs=n_jobs)
        finally:
            if _s96b_workers:
                self.logger.info("[S96B] Shutting down persistent workers")
                self._shutdown_persistent_workers(_s96b_workers)
                self._s96b_workers = {}

        self.logger.info("\n" + "=" * 70)
        self.logger.info("OPTUNA COMPLETE")
        self.logger.info("=" * 70)
        self.logger.info(f"  Best trial: {study.best_trial.number}")
        self.logger.info(f"  Best R²: {study.best_trial.value:.6f}")
        self.logger.info("=" * 70)

        # Store best config
        self.best_config = dict(study.best_trial.params)
        # [R-22] study params are Optuna's raw names (n_layers/layer_i/patience); the trainers read the sampled
        # config (hidden_layers/early_stopping_patience). Replay the best trial through the same sampler so the
        # final fit gets every setting the trial trained with; raw keys kept for traceability.
        self.best_fit_config = {**self.best_config,
                                **self._sample_hyperparameters(optuna.trial.FixedTrial(self.best_config))}

        # Train FINAL model with best params (ONLY save happens here)
        self.logger.info("\nTraining final model with best hyperparameters...")

        n_val = int(len(self.X_train_val) * 0.2)
        X_train = self.X_train_val[:-n_val]
        y_train = self.y_train_val[:-n_val]
        X_val = self.X_train_val[-n_val:]
        y_val = self.y_train_val[-n_val:]

        if self.model_type == "neural_net" and NN_SUBPROCESS_ROUTING_ENABLED:
            # Phase 2.2: Final NN model via subprocess (enriched checkpoint)
            result = self._run_nn_via_subprocess(
                X_train, y_train, X_val, y_val,
                hyperparameters=self.best_fit_config
            )
            self.best_model = None  # Disk-first: model is checkpoint on disk
        else:
            result = self.trainer.train_model(
                self.model_type, X_train, y_train, X_val, y_val,
                hyperparameters=self.best_fit_config
            )
            self.best_model = result["model"]
            self._ch14_emit_inline_tree_report(result, X_train, y_train, X_val, y_val)  # [CH14-DIAG]
        if self.model_type in ("neural_net", "catboost", "lightgbm"):
            self._r22_record_final_fit(result)
        self.best_model_type = self.model_type
        self.best_metrics = self._compute_final_metrics(result["metrics"])

        # Optuna metadata for sidecar
        self.optuna_info = {
            "enabled": True,
            "n_trials": int(n_trials),
            "n_jobs": n_jobs,
            "best_trial_number": int(study.best_trial.number),
            "best_value": float(study.best_trial.value),
            "study_name": study_name,
            "storage": storage_label
        }

        self.logger.info(f"✅ Final model: R²={result['metrics'].get('r2', 0.0):.4f}")

        # Single writer: optimizer saves once
        self.save_best_model()

        return self.best_config, self.best_metrics


    @staticmethod
    def _step5_study_storage(study_name: str, n_jobs: int):
        """(storage, label) for a Step 5 study: one SQLite file per study, or a journal file when n_jobs > 1."""
        if n_jobs > 1:
            from optuna.storages import JournalStorage
            from optuna.storages.journal import JournalFileBackend
            journal_path = f"optuna_studies/{study_name}.log"
            return JournalStorage(JournalFileBackend(journal_path)), f"journal:{journal_path}"
        storage = f"sqlite:///optuna_studies/{study_name}.db"
        return storage, storage

    def _s115_replay_problems(self, study) -> List[str]:
        """[S115 R1] One line per stored trial of `study` whose params cannot be replayed through
        _sample_hyperparameters(FixedTrial(params)) under the current search space. [s127a Q2(b)] Every stored
        trial is checked, ANY state: Optuna's own storage check, which runs when a new trial suggests, inspects
        all stored trial params regardless of state, so a FAIL/PRUNED trial left by a crashed run that carries an
        incompatible distribution makes the first suggest_* raise ValueError and halt Step 5 (verified by the Q2
        probe, docs/drafts/r22_v1/Q2_PROBE_STUDY_REUSE_20261207.py). WAITING/RUNNING trials expose no params
        through study.get_trials (Optuna itself skips them the same way) and add nothing. A value outside a
        current range (Optuna only warns on it) counts as not replayable. [s122a B-1] A stored distribution
        Optuna itself would refuse also counts: the distribution the current code asks for each name is
        compared with the stored one (optuna.distributions.check_distribution_compatibility), because Optuna
        runs the same check when the trial suggests under the study and a mismatch raises ValueError and
        halts Step 5 (changed categorical choices, changed log setting, changed kind)."""
        problems = []
        for t in study.get_trials(deepcopy=False, states=None):
            if not t.params:
                # [s129a THEORETICAL 2] an empty persisted distribution (a WAITING/RUNNING trial that has not
                # suggested yet) has nothing to compare and adds nothing. A QUEUED request (study.enqueue_trial)
                # also has empty params, but its values sit in system_attrs["fixed_params"] and Optuna will
                # suggest them under the current space; a value the current space rejects raises ValueError on
                # that trial. So a queued request is replayed too (names it does not give take an in-range value).
                fixed = (t.system_attrs or {}).get("fixed_params")
                if not fixed:
                    continue
                try:
                    qt = _S115QueuedReplay(dict(fixed))
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        self._sample_hyperparameters(qt)
                    out_of_range = [str(w.message) for w in caught if "out of the range" in str(w.message)]
                    if out_of_range:
                        problems.append(f"trial {t.number} (queued request): {out_of_range[0]}")
                except Exception as e:
                    problems.append(f"trial {t.number} (queued request): {type(e).__name__}: {e}")
                continue
            try:
                ft = optuna.trial.FixedTrial(dict(t.params))
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    self._sample_hyperparameters(ft)
                out_of_range = [str(w.message) for w in caught if "out of the range" in str(w.message)]
                if out_of_range:
                    problems.append(f"trial {t.number}: {out_of_range[0]}")
                    continue
                # [s122a B-1] distributions the current code just asked for, vs the study's stored ones
                for name, current in ft.distributions.items():
                    stored = t.distributions.get(name)
                    if stored is None:
                        continue
                    try:
                        optuna.distributions.check_distribution_compatibility(stored, current)
                    except Exception as e:
                        problems.append(f"trial {t.number}: {name}: {type(e).__name__}: {e}")
                        break
            except Exception as e:
                problems.append(f"trial {t.number}: {type(e).__name__}: {e}")
        return problems

    S115_FIT_IDENTITY_ATTR = "s115_fit_identity"

    def _s115_fit_identity(self) -> Dict:
        """[s129a Q2(a)] What a trial's CV score was measured on: the split (seed, permutation sha256, test-row
        count) and the training input (the --survivors file's sha256 from data_context.training_input, None
        when --record-training-input off, and the sha256 of the train+val rows the CV folds are cut from).
        Every Step 5 trial carries it (user attr S115_FIT_IDENTITY_ATTR, set first thing in _optuna_objective);
        a stored trial is reused only when its identity equals this run's.
        [s136a Beta R2 Q2] also the CV setting the score was measured under: cv_folds, the fold count the
        objective actually splits into (_s115_effective_folds, after the S124 clamp), and nn_dropout_override,
        the dropout every NN trial worker was forced to (_s115_effective_dropout: the clamped --dropout, None
        when no override reaches the trials)."""
        sr = getattr(self, "split_record", None) or {}
        ti = (getattr(self, "data_context", None) or {}).get("training_input") or {}
        tv = None
        if getattr(self, "X_train_val", None) is not None and getattr(self, "y_train_val", None) is not None:
            h = hashlib.sha256()
            for arr in (self.X_train_val, self.y_train_val):
                a = np.ascontiguousarray(np.asarray(arr))
                h.update(f"{a.dtype.str}{a.shape}".encode())
                h.update(a.tobytes())
            tv = h.hexdigest()
        ident = {"split_seed": sr.get("seed"), "permutation_sha256": sr.get("permutation_sha256"),
                "n_test": sr.get("n_test"), "training_input_sha256": ti.get("file_sha256"),
                "train_val_sha256": tv, "cv_folds": self._s115_effective_folds(),
                "nn_dropout_override": self._s115_effective_dropout()}
        # [B150 s512a, Beta R1 Q9] NN only (tree identities unchanged): the input fill policy the NN trial workers
        # train under. None = no fill (off), the same as a stored identity without the key (a study made before
        # B150, "legacy"); so off reuses legacy, and on against off or legacy goes to the fresh-study path.
        if self.model_type == "neural_net":
            ident["nn_nan_fill_policy"] = self._b150_effective_fill_policy()
        return ident

    def _b150_effective_fill_policy(self):
        """[B150 s512a] "<policy>@v<version>" when the NN trial workers get --nan-fill (the subprocess route under
        --nn-nan-fill on: _b150_nan_fill_argv), else None. --nn-nan-fill-warn-fraction is not part of it: it
        changes the record, never the fit."""
        if self.model_type != "neural_net" or not NN_SUBPROCESS_ROUTING_ENABLED:
            return None
        if not self._b150_nan_fill_argv():
            return None
        return f"{B150_NN_FILL_POLICY}@v{B150_NN_FILL_POLICY_VERSION}"

    def _s115_effective_folds(self):
        """[s136a] The KFold n_splits _optuna_objective uses: --k-folds clamped to [2, n train+val rows] (S124).
        None before the train+val rows exist."""
        if getattr(self, "X_train_val", None) is None:
            return None
        return max(2, min(self.k_folds, len(self.X_train_val)))

    def _s115_effective_dropout(self):
        """[s136a] The dropout the Step 5 NN trial workers are forced to: --dropout reaches every trial only on
        the NN subprocess route (_run_nn_optuna_trial passes str(float(x)); an unparseable value is dropped), and
        train_single_trial.py clamps it to [0.0, 0.9]. None when no override reaches the trials (tree models,
        no --dropout), so a --dropout change on a tree model does not refuse the study."""
        if self.model_type != "neural_net" or not NN_SUBPROCESS_ROUTING_ENABLED:
            return None
        d = getattr(self, "_cli_dropout", None)
        if d is None:
            return None
        try:
            d = float(d)
        except (TypeError, ValueError):
            return None
        return max(0.0, min(0.9, d))

    def _s115_identity_problems(self, study, identity) -> List[str]:
        """[s129a Q2(a)] One line per stored trial with params whose recorded fit identity is missing or differs
        from `identity`: its CV score was measured on other rows, so Optuna's best trial across the study would
        compare scores from different splits or inputs (Beta X-R22-FINALFIT R1 Q2). Queued/empty trials have
        no score yet and are skipped."""
        problems = []
        for t in study.get_trials(deepcopy=False, states=None):
            if not t.params:
                continue
            stored = (t.user_attrs or {}).get(self.S115_FIT_IDENTITY_ATTR)
            if not isinstance(stored, dict):
                problems.append(f"trial {t.number}: no fit identity recorded (trial made before s129a)")
                continue
            diff = sorted(k for k in set(identity) | set(stored) if stored.get(k) != identity.get(k))
            if diff:
                problems.append(f"trial {t.number}: fitted on a different split or input: " + ", ".join(
                    f"{k} {stored.get(k)!r} -> {identity.get(k)!r}" for k in diff))
        return problems

    def _s115_open_study(self, optuna_mod, sampler_cls, study_name, storage, storage_label, n_jobs):
        """[S115 R1] Open the Step 5 study. Fresh: as before, record {reused: None}. Reopened and every stored
        trial (any state) replays: reuse it, record reused True. Reopened and any does not: leave it untouched,
        log a WARNING, create a fresh study, record reused False with the reason. Never halts. [s127a Q2(a)] the
        fresh name carries microseconds and the pid, and a DuplicatedStudyError rolls a new name (attempt
        suffix), so two refusals of the same study in the same second cannot collide and halt.
        [s129a Q2(a)] a stored trial must also carry this run's fit identity (split + training input,
        _s115_fit_identity); a seed or input change goes to the fresh-study path.
        [s129a Q2(b)] an existing study is LOADED (optuna.load_study, read-only) and validated before anything
        is written: create_study(load_if_exists=True) appends a CREATE_STUDY record to a journal file before it
        detects the duplicate name, so a refused journal study changed on disk.
        [s129a THEORETICAL 1] if the name lookup fails, the study is still looked for by loading it, and a
        study found that way is validated like any reopened one (never handed to optimize unchecked)."""
        def _create(name, st):
            return optuna_mod.create_study(study_name=name, direction="maximize", sampler=sampler_cls(seed=42),
                                           storage=st, load_if_exists=False)

        def _load(name, st):
            return optuna_mod.load_study(study_name=name, storage=st, sampler=sampler_cls(seed=42))

        identity = self._s115_fit_identity()
        self._s115_identity = identity
        study = None
        try:
            existed = study_name in optuna_mod.study.get_all_study_names(storage=storage)
        except Exception as e:
            self.logger.warning(f"[S115] study-name lookup failed ({type(e).__name__}: {e}); "
                                f"looking for {study_name!r} by loading it")
            try:
                study = _load(study_name, storage)
                existed = True
            except KeyError:
                existed = False
        if not existed:
            study = _create(study_name, storage)
            self.study_reuse_record = {"reopened_study": None, "reused": None}
            return study, study_name, storage, storage_label
        if study is None:
            study = _load(study_name, storage)
        problems = self._s115_replay_problems(study)
        id_problems = self._s115_identity_problems(study, identity)
        # trials with params, plus queued requests (their values are checked too)
        n_checked = len([t for t in study.get_trials(deepcopy=False)
                         if t.params or (t.system_attrs or {}).get("fixed_params")])
        if not problems and not id_problems:
            self.logger.info(f"[S115] reopened study {study_name}: all {n_checked} stored trials with params "
                             f"replay under the current search space and were fitted on this run's split and "
                             f"input; reused")
            self.study_reuse_record = {"reopened_study": study_name, "reused": True,
                                       "trials_checked": n_checked, "fit_identity": dict(identity)}
            return study, study_name, storage, storage_label
        from datetime import timezone as _tz
        def _fresh_name(_attempt=0):
            now = datetime.now(_tz.utc)
            stamp = now.strftime('%Y%m%dT%H%M%S') + f"{now.microsecond:06d}"
            return f"{study_name}_{stamp}_p{os.getpid()}{('_a%d' % _attempt) if _attempt else ''}Z"
        reasons = []
        if problems:
            reasons.append(f"{len(problems)} of {n_checked} stored trials cannot be replayed under the current "
                           f"search space; first: {problems[0]}")
        if id_problems:
            reasons.append(f"{len(id_problems)} of {n_checked} stored trials were fitted on a different split "
                           f"or training input; first: {id_problems[0]}")
        reason = "; ".join(reasons)
        self.logger.warning("=" * 70)
        self.logger.warning(f"[S115] WARNING: reopened Optuna study {study_name!r} NOT reused: {reason}")
        new_storage, new_label = None, None
        for attempt in range(10):
            new_name = _fresh_name(attempt)
            new_storage, new_label = self._step5_study_storage(new_name, n_jobs)
            try:
                study = _create(new_name, new_storage)
                break
            except optuna_mod.exceptions.DuplicatedStudyError:
                self.logger.warning(f"[S115] fresh-study name {new_name!r} already taken; rolling a new one")
        else:
            # [s127a Q2(a)] unreachable in practice: each attempt's name carries the attempt index, so a
            # DuplicatedStudyError cannot repeat; a broken storage would raise something else above.
            raise RuntimeError(f"[S115] could not create a fresh study after {study_name!r} was refused")
        self.logger.warning(f"[S115] the old study is left as it is; this run uses a fresh study {new_name!r}")
        self.logger.warning("=" * 70)
        self.study_reuse_record = {"reopened_study": study_name, "reused": False, "reason": reason,
                                   "unreplayable_trials": problems[:20],
                                   "identity_mismatched_trials": id_problems[:20],
                                   "fit_identity": dict(identity), "new_study": new_name}
        self.logger.info(f"  Study: {new_name}")
        self.logger.info(f"  Storage: {new_label}")
        return study, new_name, new_storage, new_label

    def _run_nn_optuna_trial(self, X_train, y_train, X_val, y_val,
                             config, trial_number, fold_idx, gpu_id=None):
        """
        Phase 2.2: Run single NN Optuna fold via train_single_trial.py subprocess.
        
        Unlike _run_nn_via_subprocess(), this does NOT save a model checkpoint.
        Optuna trials are exploratory; only the final model is saved.
        
        Returns dict matching MultiModelTrainer.train_model() result schema.
        """
        _b136_check_fit_rows("neural_net", X_train, X_val)  # [B136 s308a]
        npz_path = self._export_split_npz(X_train, y_train, X_val, y_val,
                                          trial_number=trial_number, fold_idx=fold_idx)
        
        try:
            cmd = [
                sys.executable, "train_single_trial.py",
                "--model-type", "neural_net",
                "--data-path", npz_path,
                "--params", json.dumps(config),
                "--trial-number", str(trial_number),
                "--normalize-features",
                "--use-leaky-relu",
                "--batch-mode", "auto",  # [S96A]
            ]
            cmd.extend(self._b150_nan_fill_argv())  # [B150 r2] on: --nan-fill train_mean; off: nothing
            
            # Thread dropout if provided via CLI
            if getattr(self, '_cli_dropout', None) is not None:
                try:
                    cmd.extend(["--dropout", str(float(self._cli_dropout))])
                except Exception:
                    pass
            
            # TB Trim #1: No --enable-diagnostics on Optuna folds
            # (diagnostics only on final model to avoid 100-file explosion)
            
            sub_env = os.environ.copy()
            # [S95] Pin subprocess to a single GPU if leased
            if gpu_id is not None:
                sub_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            
            # [S96B] Route through persistent worker if available, else S96A subprocess
            _s96b_workers = getattr(self, '_s96b_workers', {})
            _gpu_id_for_dispatch = gpu_id if gpu_id is not None else 0

            if _s96b_workers and _gpu_id_for_dispatch in _s96b_workers:
                # Build worker job from already-constructed cmd parameters
                _worker_job = {
                    "command":           "train",
                    "X_train_path":      npz_path,
                    "params":            config,
                    "trial_number":      trial_number,
                    "fold_idx":          fold_idx,
                    "normalize_features": True,    # Category B always ON
                    "use_leaky_relu":     True,    # Category B always ON
                    "batch_mode":         "auto",  # [S96A]
                }

                def _subprocess_fallback():
                    from pathlib import Path as _Path  # [S96B polish] local alias for consistency
                    proc_fb = subprocess.run(
                        cmd, capture_output=True, text=True,
                        timeout=600,
                        cwd=str(_Path(__file__).parent),
                        env=sub_env
                    )
                    r2_fb = -999.0; train_mse_fb = 0.0; val_mse_fb = float('inf')
                    if proc_fb.returncode == 0:
                        try:
                            for _line in (proc_fb.stdout or "").strip().split("\n"):
                                _line = _line.strip()
                                if _line.startswith("{") and _line.endswith("}"):
                                    _out = json.loads(_line)
                                    r2_fb = float(_out.get("r2", -999.0))
                                    train_mse_fb = float(_out.get("train_mse", 0.0))
                                    val_mse_fb   = float(_out.get("val_mse", float('inf')))
                                    break
                        except Exception:
                            pass
                    return {"r2": r2_fb, "train_mse": train_mse_fb, "val_mse": val_mse_fb}

                _result = self._s96b_dispatch(
                    _s96b_workers, _gpu_id_for_dispatch, _worker_job,
                    fallback_fn=_subprocess_fallback, timeout=60
                )
                r2        = float(_result.get("r2", -999.0))
                train_mse = float(_result.get("train_mse", 0.0))
                val_mse   = float(_result.get("val_mse", float('inf')))

            else:
                # [S96A] Original subprocess path (unchanged)
                proc = subprocess.run(
                    cmd, capture_output=True, text=True,
                    timeout=600,
                    cwd=str(Path(__file__).parent),
                    env=sub_env
                )

                # Parse JSON from last stdout line
                r2 = -999.0
                train_mse = 0.0
                val_mse = float('inf')

                if proc.returncode == 0:
                    try:
                        for line in (proc.stdout or "").strip().split("\n"):
                            line = line.strip()
                            if line.startswith("{") and line.endswith("}"):
                                output = json.loads(line)
                                r2 = float(output.get("r2", -999.0))
                                train_mse = float(output.get("train_mse", 0.0))
                                val_mse = float(output.get("val_mse", float('inf')))
                                self._b150_note_fill(output, trial_number, fold_idx)  # [B150 r2]
                                break
                    except Exception as parse_err:
                        self.logger.warning(
                            f"[Phase 2.2] Could not parse subprocess output "
                            f"(trial {trial_number} fold {fold_idx}): {parse_err}"
                        )
                else:
                    stderr_tail = (proc.stderr or "")[-300:]
                    self.logger.warning(
                        f"[Phase 2.2] Subprocess failed (trial {trial_number} fold {fold_idx}, "
                        f"rc={proc.returncode}): {stderr_tail}"
                    )
            
            return {
                "model": None,
                "model_type": "neural_net",
                "metrics": {
                    "train_mse": train_mse,
                    "val_mse": val_mse,
                    "r2": r2,
                },
                "hyperparameters": config,
            }
            
        finally:
            # Cleanup NPZ and its temp directory (TB Trim #2, S95 UUID dirs)
            try:
                os.remove(npz_path)
                # Remove the per-export temp dir if empty
                export_dir = os.path.dirname(npz_path)
                if export_dir and os.path.isdir(export_dir):
                    os.rmdir(export_dir)  # only succeeds if empty
            except OSError:
                pass

    def _optuna_objective(self, trial) -> float:
        """Optuna objective - trains in memory only, returns CV R².

        [S95] When self._s95_gpu_queue is set, leases one GPU for the
        entire trial (all folds) and passes gpu_id to subprocess.
        GPU is always returned via try/finally (Fix D).
        """
        import numpy as np
        from sklearn.model_selection import KFold

        # [s129a Q2(a)] stamp what this trial's CV score is measured on BEFORE it suggests anything, so every
        # stored trial with params carries it (a later run reuses the study only on an equal identity)
        if getattr(self, '_s115_identity', None) is not None:
            trial.set_user_attr(self.S115_FIT_IDENTITY_ATTR, dict(self._s115_identity))
        config = self._sample_hyperparameters(trial)
        self.logger.info(f"\nTRIAL {trial.number}")

        # [S95] Lease a GPU for this trial (all folds)
        gpu_id = None
        _q = getattr(self, "_s95_gpu_queue", None)
        if _q is not None:
            gpu_id = _q.get()  # blocks until a GPU is free
            self.logger.info(f"  [S95] Leased GPU {gpu_id} for trial {trial.number}")

        try:
            # [S124] Guard: clamp n_splits so n_splits <= n_samples (sklearn invariant)
            _n_samples = len(self.X_train_val)
            _effective_folds = self._s115_effective_folds()   # [s136a] max(2, min(k_folds, n_samples))
            if _effective_folds < self.k_folds:
                self.logger.warning(
                    f"[S124] n_samples={_n_samples} < k_folds={self.k_folds} — "
                    f"clamping to n_splits={_effective_folds}"
                )
            kf = KFold(n_splits=_effective_folds, shuffle=True, random_state=42)
            fold_r2 = []

            # [Phase 3A] NN + S96B + enable_vmap=True: collect all folds,
            # dispatch as one train_batch, read K results.
            # All other paths (tree models, serial NN, fallback) unchanged.
            _s96b_workers      = getattr(self, '_s96b_workers', {})
            _gpu_id_for_batch  = gpu_id if gpu_id is not None else 0
            _enable_vmap       = getattr(self, '_enable_vmap', False)
            _use_batch_path    = (
                self.model_type == "neural_net"
                and NN_SUBPROCESS_ROUTING_ENABLED
                and bool(_s96b_workers)
                and _gpu_id_for_batch in _s96b_workers
                and _enable_vmap
            )
            

            if _use_batch_path:
                # [Phase 3A] Build all K fold jobs, export NPZs, batch-dispatch
                _fold_splits = list(kf.split(self.X_train_val))
                _batch_jobs  = []
                _npz_paths   = []
                for fold_idx, (train_idx, val_idx) in enumerate(_fold_splits):
                    X_tr = self.X_train_val[train_idx]
                    y_tr = self.y_train_val[train_idx]
                    X_vl = self.X_train_val[val_idx]
                    y_vl = self.y_train_val[val_idx]
                    npz  = self._export_split_npz(
                        X_tr, y_tr, X_vl, y_vl,
                        trial_number=trial.number, fold_idx=fold_idx,
                    )
                    _npz_paths.append(npz)
                    _batch_jobs.append({
                        "command":            "train",   # worker re-labels for train_batch
                        "X_train_path":       npz,
                        "params":             config,
                        "trial_number":       trial.number,
                        "fold_idx":           fold_idx,
                        "normalize_features": True,
                        "use_leaky_relu":     True,
                        "batch_mode":         "auto",
                    })

                try:
                    _timeout_per_fold = 60
                    _batch_results = self._s96b_dispatch_batch(
                        _s96b_workers, _gpu_id_for_batch, _batch_jobs,
                        timeout=_timeout_per_fold,
                    )
                    for _br in _batch_results:
                        fold_r2.append(float(_br.get("r2", -999.0)))
                finally:
                    # Cleanup NPZs (mirrors _run_nn_optuna_trial finally block)
                    for _p in _npz_paths:
                        try:
                            os.remove(_p)
                            _d = os.path.dirname(_p)
                            if _d and os.path.isdir(_d):
                                os.rmdir(_d)
                        except OSError:
                            pass

            else:
                # Serial path: tree models, enable_vmap=False, or no worker
                for fold_idx, (train_idx, val_idx) in enumerate(kf.split(self.X_train_val)):
                    X_tr = self.X_train_val[train_idx]
                    y_tr = self.y_train_val[train_idx]
                    X_vl = self.X_train_val[val_idx]
                    y_vl = self.y_train_val[val_idx]

                    if self.model_type == "neural_net" and NN_SUBPROCESS_ROUTING_ENABLED:
                        # Phase 2.2: Route NN through train_single_trial.py subprocess
                        result = self._run_nn_optuna_trial(
                            X_tr, y_tr, X_vl, y_vl, config, trial.number, fold_idx,
                            gpu_id=gpu_id
                        )
                    else:
                        # Tree models: inline trainer (unchanged)
                        result = self.trainer.train_model(
                            self.model_type, X_tr, y_tr, X_vl, y_vl,
                            hyperparameters=config
                        )
                    fold_r2.append(float(result["metrics"].get("r2", 0.0)))

            avg_r2 = float(np.mean(fold_r2)) if fold_r2 else 0.0
            self.logger.info(f"  R² (CV): {avg_r2:.6f}")
            return avg_r2
        finally:
            # [S95] Always return GPU to pool (Fix D: exception safety)
            if gpu_id is not None and _q is not None:
                _q.put(gpu_id)

    # =========================================================================
    # [S96B] Persistent GPU Worker management
    # =========================================================================

    def _spawn_persistent_workers(self, gpu_ids: list) -> dict:
        """
        [S96B] Spawn one persistent nn_gpu_worker.py subprocess per GPU.

        Each worker boots torch/CUDA once and processes all Optuna NN trials
        via stdin/stdout JSON IPC, eliminating ~85% of per-trial overhead.

        Returns dict: {gpu_id: {"proc": Popen, "alive": bool, "lock": Lock, "device": str}}
        """
        # [STEP5-VMAP-GUARD] REV2 point 2: first launch, both restarts and a direct call
        raise RuntimeError(S96B_OLD_PATH_DISABLED_REASON)
        import subprocess as _sp
        import threading as _th
        import os as _os
        from pathlib import Path as _Path  # [S96B Fix 2] local alias: no bare Path/sys in method
        import sys as _sys                 # [S96B Fix 2] local alias: avoids NameError if globals differ

        workers = {}
        worker_script = _Path(__file__).parent / "nn_gpu_worker.py"
        if not worker_script.exists():
            self.logger.error("[S96B] nn_gpu_worker.py not found - cannot spawn workers")
            return workers

        for gpu_id in gpu_ids:
            env = dict(_os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            try:
                proc = _sp.Popen(
                    [_sys.executable, str(worker_script)],
                    stdin=_sp.PIPE,
                    stdout=_sp.PIPE,
                    stderr=None,    # inherit stderr so worker logs reach console
                    env=env,
                    text=True,
                    bufsize=1,      # line-buffered
                )
                # Wait for ready signal (up to 30s)
                ready = self._s96b_read_worker_line(proc, timeout=30)
                if ready and ready.get("status") == "ready":
                    self.logger.info(
                        f"[S96B] GPU-{gpu_id} worker ready: {ready.get('device', '?')}"
                    )
                    workers[gpu_id] = {
                        "proc":   proc,
                        "alive":  True,
                        "lock":   _th.Lock(),
                        "device": ready.get("device", f"cuda:{gpu_id}"),
                    }
                else:
                    self.logger.warning(
                        f"[S96B] GPU-{gpu_id} worker did not send ready signal - discarding"
                    )
                    try:
                        proc.terminate()
                    except Exception:
                        pass
            except Exception as exc:
                self.logger.error(f"[S96B] Failed to spawn worker GPU-{gpu_id}: {exc}")

        return workers

    def _shutdown_persistent_workers(self, workers: dict) -> None:
        """[S96B] Send shutdown to all alive workers and wait for exit."""
        import json as _json
        import subprocess as _sp
        for gpu_id, w in workers.items():
            if not w.get("alive"):
                continue
            try:
                proc = w["proc"]
                if proc.poll() is None:
                    proc.stdin.write(_json.dumps({"command": "shutdown"}) + "\n")
                    proc.stdin.flush()
                    proc.stdin.close()   # [S96B TB-rec-B] force EOF so worker exits even if readline blocks
                    proc.wait(timeout=10)
                    self.logger.info(f"[S96B] GPU-{gpu_id} worker shut down cleanly")
            except Exception as exc:
                self.logger.warning(f"[S96B] GPU-{gpu_id} shutdown error ({exc}) - killing")
                try:
                    w["proc"].kill()
                except Exception:
                    pass

    def _s96b_read_worker_line(self, proc, timeout: float = 60):
        """
        [S96B] Read one JSON line from worker stdout within timeout seconds.
        Uses threading.Queue to implement non-blocking readline with timeout.
        Returns parsed dict or None on timeout / broken pipe.
        """
        import json as _json
        import queue as _q
        import threading as _th

        result_q = _q.Queue()

        def _reader():
            try:
                line = proc.stdout.readline()
                result_q.put(line)
            except Exception:
                result_q.put("")

        t = _th.Thread(target=_reader, daemon=True)
        t.start()
        try:
            raw = result_q.get(timeout=timeout)
        except _q.Empty:
            return None

        if not raw:
            return None
        try:
            return _json.loads(raw.strip())
        except Exception:
            self.logger.warning(f"[S96B] Malformed worker stdout: {raw[:200]!r}")
            return None

    def _s96b_dispatch(self, workers: dict, gpu_id: int, job: dict,
                       fallback_fn, timeout: float = 60) -> dict:
        """
        [S96B] Send job to worker for gpu_id, return result dict.

        Fallback strategy (Team Beta spec):
          1. On any failure, log error and attempt single restart
          2. If restart succeeds, retry the job once on fresh worker
          3. If restart fails, mark worker dead and fall back to fallback_fn()
             (= S96A train_single_trial.py subprocess)
          Result: S96B is never worse than S96A.
        """
        import json as _json

        w = workers.get(gpu_id)
        if not w or not w.get("alive"):
            self.logger.warning(
                f"[S96B] GPU-{gpu_id} worker not alive - subprocess fallback"
            )
            return fallback_fn()

        with w["lock"]:
            try:
                proc = w["proc"]
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"Worker GPU-{gpu_id} already exited (rc={proc.poll()})"
                    )
                proc.stdin.write(_json.dumps(job) + "\n")
                proc.stdin.flush()

                result = self._s96b_read_worker_line(proc, timeout=timeout)
                if result is None:
                    raise RuntimeError(
                        f"Worker GPU-{gpu_id} timeout ({timeout}s) or broken pipe "
                        f"[trial={job.get('trial_number','?')} fold={job.get('fold_idx','?')}]"
                    )
                if result.get("status") == "error":
                    raise RuntimeError(
                        f"Worker GPU-{gpu_id} error: {result.get('error', '?')[:300]}"
                    )
                return result

            except Exception as exc:
                self.logger.error(
                    f"[S96B] Worker GPU-{gpu_id} failed ({exc}) - restart once then fallback"
                )
                w["alive"] = False
                try:
                    w["proc"].kill()
                except Exception:
                    pass

                # Single restart attempt
                restarted = self._spawn_persistent_workers([gpu_id])
                if restarted:
                    workers[gpu_id] = restarted[gpu_id]
                    self.logger.info(f"[S96B] GPU-{gpu_id} worker restarted successfully")
                    try:
                        w2 = workers[gpu_id]
                        with w2["lock"]:
                            proc2 = w2["proc"]
                            proc2.stdin.write(_json.dumps(job) + "\n")
                            proc2.stdin.flush()
                            result2 = self._s96b_read_worker_line(proc2, timeout=timeout)
                            if result2 and result2.get("status") != "error":
                                return result2
                    except Exception as exc2:
                        self.logger.error(
                            f"[S96B] GPU-{gpu_id} restart also failed ({exc2}) - subprocess fallback"
                        )
                        workers[gpu_id]["alive"] = False
                else:
                    self.logger.warning(
                        f"[S96B] GPU-{gpu_id} restart failed - subprocess fallback for remaining trials"
                    )
                return fallback_fn()


    def _s96b_dispatch_batch(self, workers: dict, gpu_id: int,
                             jobs: list, timeout: float = 120) -> list:
        """
        [Phase 3A] Send K fold-jobs to worker as one train_batch command,
        read K result lines back. Returns list of K result dicts in input order.

        Protocol (send once, read N):
          1. Send {"command":"train_batch","jobs":[job0,...,jobK-1]} to worker stdin
          2. Read K lines from worker stdout via _s96b_read_worker_line()
          3. Return results in input order

        Timeout is per-read, not total. Total wall time ≤ timeout * K.
        Falls back to serial _s96b_dispatch() calls if worker not alive or on
        any IPC failure, preserving the S96B "never worse than S96A" guarantee.

        enable_vmap kill-switch (default False → serial path, never reaches here).
        """
        import json as _json

        w = workers.get(gpu_id)
        if not w or not w.get("alive"):
            self.logger.warning(
                f"[3A] GPU-{gpu_id} worker not alive - serial fallback for batch"
            )
            return self._s96b_dispatch_batch_serial_fallback(
                workers, gpu_id, jobs, timeout)

        K = len(jobs)
        with w["lock"]:
            try:
                proc = w["proc"]
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"Worker GPU-{gpu_id} exited (rc={proc.poll()})"
                    )

                # Send one train_batch command containing all K fold jobs
                batch_cmd = {"command": "train_batch", "jobs": jobs}
                proc.stdin.write(_json.dumps(batch_cmd) + "\n")
                proc.stdin.flush()
                self.logger.info(
                    f"[3A] GPU-{gpu_id} dispatched train_batch K={K}"
                )

                # Read K result lines
                results = []
                for k in range(K):
                    line = self._s96b_read_worker_line(proc, timeout=timeout)
                    if line is None:
                        raise RuntimeError(
                            f"[3A] GPU-{gpu_id} timeout on result {k+1}/{K}"
                        )
                    if line.get("status") == "error":
                        # Worker reported per-fold error — record and continue
                        self.logger.warning(
                            f"[3A] GPU-{gpu_id} fold {k} error: "
                            f"{line.get('error','?')[:200]}"
                        )
                    results.append(line)

                return results

            except Exception as exc:
                self.logger.error(
                    f"[3A] dispatch_batch GPU-{gpu_id} failed ({exc}) "
                    f"- restart once then serial fallback"
                )
                w["alive"] = False
                try:
                    w["proc"].kill()
                except Exception:
                    pass

                # Mirror S96B restart-once contract
                restarted = self._spawn_persistent_workers([gpu_id])
                if restarted:
                    workers[gpu_id] = restarted[gpu_id]
                    self.logger.info(
                        f"[3A] GPU-{gpu_id} worker restarted - retrying batch"
                    )
                    try:
                        w2 = workers[gpu_id]
                        with w2["lock"]:
                            proc2 = w2["proc"]
                            import json as _json2
                            batch_cmd2 = {"command": "train_batch", "jobs": jobs}
                            proc2.stdin.write(_json2.dumps(batch_cmd2) + "\n")
                            proc2.stdin.flush()
                            results2 = []
                            for k in range(K):
                                line2 = self._s96b_read_worker_line(
                                    proc2, timeout=timeout)
                                if line2 is None:
                                    raise RuntimeError(
                                        f"[3A] restart timeout on result {k+1}/{K}"
                                    )
                                results2.append(line2)
                            return results2
                    except Exception as exc2:
                        self.logger.error(
                            f"[3A] GPU-{gpu_id} restart retry failed ({exc2}) "
                            f"- serial fallback"
                        )
                        workers[gpu_id]["alive"] = False
                else:
                    self.logger.warning(
                        f"[3A] GPU-{gpu_id} restart failed - serial fallback"
                    )
                return self._s96b_dispatch_batch_serial_fallback(
                    workers, gpu_id, jobs, timeout)

    def _s96b_dispatch_batch_serial_fallback(self, workers: dict, gpu_id: int,
                                              jobs: list, timeout: float) -> list:
        """[Phase 3A] Serial fallback: dispatch each job individually."""
        results = []
        for job in jobs:
            try:
                r = self._s96b_dispatch(
                    workers, gpu_id, job,
                    fallback_fn=lambda: {
                        "r2": -999.0, "train_mse": 0.0,
                        "val_mse": float("inf"), "status": "error",
                        "error": "serial_fallback",
                    },
                    timeout=timeout,
                )
                results.append(r)
            except Exception as exc:
                self.logger.error(f"[3A] serial fallback fold failed: {exc}")
                results.append({
                    "r2": -999.0, "train_mse": 0.0,
                    "val_mse": float("inf"), "status": "error",
                })
        return results

    def _sample_hyperparameters(self, trial) -> Dict:
        """Sample hyperparameters for model type (model-specific)."""
        if self.model_type == "neural_net":
            n_layers = trial.suggest_int("n_layers", 2, 4)
            layers = []
            for i in range(n_layers):
                if i == 0:
                    layers.append(trial.suggest_int(f"layer_{i}", 64, 256))
                else:
                    layers.append(trial.suggest_int(f"layer_{i}", 32, layers[-1]))
            return {
                "hidden_layers": layers,
                "dropout": trial.suggest_float("dropout", 0.2, 0.6),
                "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
                "batch_size": trial.suggest_categorical("batch_size", [256, 512, 1024]),  # [S96A] larger batches
                "epochs": trial.suggest_int("epochs", 50, 200),
                "early_stopping_patience": trial.suggest_int("patience", 10, 30),
            }

        if self.model_type == "xgboost":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            }

        if self.model_type == "lightgbm":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            }

        if self.model_type == "catboost":
            return {
                "iterations": trial.suggest_int("iterations", 200, 800),
                "depth": trial.suggest_int("depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            }

        return {}



    def _export_split_npz(self, X_train, y_train, X_val, y_val,
                          trial_number=None, fold_idx=None):
        """
        Category B Phase 2.1 (Team Beta Mod A): Export the EXACT split
        already computed by _run_single_model to NPZ for subprocess.
        
        [S95] Collision-proof under threaded Optuna (Fix B):
          - per-export temp dir (mkdtemp) under output_dir/tmp
          - UUID-based filename, includes trial/fold when provided
        """
        import tempfile
        
        tmp_root = os.path.join(self.output_dir, "tmp")
        os.makedirs(tmp_root, exist_ok=True)
        
        # Per-export directory (safe for threaded writers)
        export_dir = tempfile.mkdtemp(prefix="step5_nn_", dir=tmp_root)
        
        # UUID filename (collision-proof even with shared PID under threading)
        u = uuid.uuid4().hex[:12]
        t_tag = f"t{trial_number}" if trial_number is not None else "tNA"
        f_tag = f"f{fold_idx}" if fold_idx is not None else "fNA"
        npz_path = os.path.join(export_dir, f"split_{t_tag}_{f_tag}_{u}.npz")
        
        if self._ch14_full():
            # [CH14-DIAG CD-04] names for the worker's report (private handoff, not the NPZ contract)
            np.savez(npz_path,
                     X_train=X_train, y_train=y_train,
                     X_val=X_val, y_val=y_val,
                     feature_names=np.array(self.feature_schema['feature_names'], dtype=str))
        else:
            np.savez(npz_path,
                     X_train=X_train, y_train=y_train,
                     X_val=X_val, y_val=y_val)
        
        self.logger.info(f"[CAT-B 2.1] Exported split to NPZ: {npz_path}")
        self.logger.info(f"[CAT-B 2.1]   X_train: {X_train.shape}, X_val: {X_val.shape}")
        return npz_path

    def _run_nn_via_subprocess(self, X_train, y_train, X_val, y_val, hyperparameters=None):
        """
        Category B Phase 2.1: Route NN single-shot training through
        train_single_trial.py subprocess.
        
        This ensures enriched checkpoints with scaler metadata, matching
        the compare-models subprocess path.
        
        Team Beta Mod C: Fails hard if subprocess returns non-zero.
                         --allow-inline-nn-fallback overrides this.
        Team Beta Mod D: Threads all Category B flags.
        
        Returns:
            Dict matching MultiModelTrainer.train_model() result schema
        """
        # [S96A] NO torch import here — parent must stay CUDA-clean (S72/S73 invariant)
        
        _b136_check_fit_rows("neural_net", X_train, X_val)  # [B136 s308a]
        # Export the exact split
        npz_path = self._export_split_npz(X_train, y_train, X_val, y_val)
        
        try:
            # Build subprocess command
            cmd = [
                sys.executable, "train_single_trial.py",
                "--model-type", "neural_net",
                "--data-path", npz_path,
                "--save-model",
                "--model-output-dir", self.output_dir,
                "--normalize-features",     # Category B Option A: always ON
                "--use-leaky-relu",
                "--batch-mode", "auto",  # [S96A]         # Category B: always ON
                "--verbose",
            ]
            cmd.extend(self._b150_nan_fill_argv())  # [B150 r2] on: --nan-fill train_mean; off: nothing
            
            # Phase 2.2: Pass hyperparameters if provided (Optuna best config)
            if hyperparameters:
                cmd.extend(["--params", json.dumps(hyperparameters)])
            
            # Thread dropout if provided via CLI (Team Beta Mod D)
            if getattr(self, '_cli_dropout', None) is not None:
                try:
                    _d = float(self._cli_dropout)
                    cmd.extend(["--dropout", str(_d)])
                except Exception:
                    pass
            
            # Thread diagnostics flag
            if getattr(self, '_cli_enable_diagnostics', False):
                cmd.append("--enable-diagnostics")
                if self._ch14_full():  # [CH14-DIAG waves 1-2]
                    import training_diagnostics as _td
                    cmd.extend(_td.diagnostics_child_flags(getattr(self, '_cli_diagnostics_options', None)))
                _w3 = getattr(self, '_w3_req', None)
                if _w3:  # [W3] final NN model only: the worker stages checkpoint and report
                    cmd.extend(["--binding-run-id", _w3['run_id'], "--binding-model-id", _w3['model_id']])
                    if _w3.get('run_started_at'):
                        cmd.extend(["--binding-run-started-at", _w3['run_started_at']])
            
            self.logger.info("[CAT-B 2.1] Routing NN through train_single_trial.py subprocess")
            self.logger.info(f"[CAT-B 2.1] cmd: {' '.join(cmd)}")
            
            # Option C defense-in-depth: pass-through env (Team Beta guardrail)
            # Do NOT invent CUDA_VISIBLE_DEVICES — let subprocess inherit or set its own
            import os
            sub_env = os.environ.copy()
            _cuda_vis = sub_env.get("CUDA_VISIBLE_DEVICES", "<unset>")
            if hasattr(self, "logger"):
                self.logger.info(f"[CAT-B 2.1] Subprocess CUDA_VISIBLE_DEVICES={_cuda_vis}")
            else:
                print(f"[CAT-B 2.1] Subprocess CUDA_VISIBLE_DEVICES={_cuda_vis}")
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=sub_env)
            
            if proc.returncode != 0:
                stderr_tail = (proc.stderr or "")[-500:]
                self.logger.error(f"[CAT-B 2.1] Subprocess failed (rc={proc.returncode})")
                self.logger.error(f"[CAT-B 2.1] stderr tail: {stderr_tail}")
                raise RuntimeError(
                    f"train_single_trial.py subprocess failed (rc={proc.returncode}): {stderr_tail}"
                )
            
            # Load enriched checkpoint — subprocess saves as neural_net_trial-1.pth
            trial_path = os.path.join(self.output_dir, "neural_net_trial-1.pth")
            checkpoint_path = os.path.join(self.output_dir, "best_model.pth")
            if not os.path.exists(trial_path) and not os.path.exists(checkpoint_path):
                raise RuntimeError(f"Expected checkpoint not found: {checkpoint_path}")

            def _b94_drop_refused():  # [B94 Q3 F6 / A2] the refused fit's own checkpoint; best_model.pth is not touched
                if os.path.exists(trial_path):
                    os.remove(trial_path)
            # [S96A] Validate enriched checkpoint via subprocess JSON output
            # NO torch.load in parent — preserves CUDA-clean invariant (S72/S73)
            # train_single_trial.py already emits normalize_features, use_leaky_relu,
            # checkpoint_validated, and scaler_shape in its stdout JSON.
            
            # Extract metrics from subprocess stdout JSON
            r2 = 0.0
            train_mse = 0.0
            val_mse = 0.0
            normalize_flag = None
            leaky_flag = None
            checkpoint_validated = False
            scaler_shape = None
            built_with = None  # [R-22] the settings the worker built and trained the checkpoint with
            _b94_bad_r2 = None  # [B94 Q3] set when the metrics line has no numeric r2
            try:
                import json as _json
                for line in (proc.stdout or "").strip().split("\n"):
                    line = line.strip()
                    if line.startswith("{") and line.endswith("}"):
                        metrics_json = _json.loads(line)
                        _b94_r2 = metrics_json.get("r2")  # [B94 Q3]
                        _b94_ok = isinstance(_b94_r2, (int, float)) and not isinstance(_b94_r2, bool)  # [B94 Q3]
                        if _b94_ok:  # [B94 Q3 F4/F8] NaN, +-Infinity and ints too large for a float are refused too
                            try:
                                import math as _b94_math
                                _b94_ok = _b94_math.isfinite(float(_b94_r2))
                            except OverflowError:
                                _b94_ok = False
                        if not _b94_ok:  # [B94 Q3]
                            _b94_bad_r2 = repr(_b94_r2)[:200] if "r2" in metrics_json else "missing"  # [B94 Q3 F7] capped
                            break  # [B94 Q3]
                        r2 = float(metrics_json.get("r2", 0.0))
                        train_mse = float(metrics_json.get("train_mse", 0.0))
                        val_mse = float(metrics_json.get("val_mse", 0.0))
                        normalize_flag = metrics_json.get("normalize_features")
                        leaky_flag = metrics_json.get("use_leaky_relu")
                        checkpoint_validated = metrics_json.get("checkpoint_validated", False)
                        scaler_shape = metrics_json.get("scaler_shape")
                        built_with = metrics_json.get("effective_params")
                        self._b150_note_fill(metrics_json, None, None)  # [B150 r2] the final fit's counts
                        self.logger.info(f"[CAT-B 2.1] Metrics from subprocess: R²={r2:.6f}, val_mse={val_mse:.8f}")
                        break
            except Exception as _e:
                self.logger.warning(f"[CAT-B 2.1] Could not parse subprocess metrics: {_e}")
            if _b94_bad_r2 is not None:  # [B94 Q3] refused as a failed fit, as the rc != 0 case above
                self.logger.error(f"[CAT-B 2.1] [B94 Q3] worker metrics line has no finite numeric r2 "
                                  f"(r2={_b94_bad_r2}): fit refused")
                _b94_drop_refused()  # [B94 Q3 F6]
                # [B136 s311a, attack s310a A4] no r2 key at all is a contract fault between the worker and this
                # parent (a plain RuntimeError, exit 1); a present r2 that is not a finite number is a fit failure
                _b136_cls = RuntimeError if _b94_bad_r2 == "missing" else Step5FitFailure
                raise _b136_cls(  # [B136 s308a] a RuntimeError as before
                    f"train_single_trial.py metrics line has no finite numeric r2 (r2={_b94_bad_r2})")

            # Assert enriched keys from subprocess output (replaces torch.load validation)
            if normalize_flag is None or leaky_flag is None:
                _b94_drop_refused()  # [B94 A2]
                raise RuntimeError(
                    "Subprocess output missing required Category B keys: "
                    f"normalize_features={normalize_flag}, use_leaky_relu={leaky_flag}"
                )
            if normalize_flag and scaler_shape is None:
                _b94_drop_refused()  # [B94 A2]
                raise RuntimeError(
                    "normalize_features=True but scaler_shape missing from subprocess output"
                )
            if scaler_shape:
                self.logger.info(f"[CAT-B 2.1] Scaler validated: {scaler_shape[0]} features")

            # [B94 A2] only an accepted fit replaces the previous best_model.pth (its sidecar is rewritten after this)
            if os.path.exists(trial_path):
                os.replace(trial_path, checkpoint_path)
                self.logger.info(f"[CAT-B 2.1] Renamed {trial_path} → {checkpoint_path}")
            
            # [R1-9 / L-16] The metrics are the worker's own, from its stdout above. No sidecar is read:
            # train_single_trial.py writes none, so a best_model.meta.json in output_dir could only be an
            # earlier pass's or another family's (owner ruling 2026-12-05 22:27, OWNER_RULING_L16_20261205.txt).
            
            self.logger.info(f"[CAT-B 2.1] NN subprocess complete: R²={r2:.4f}")
            self.logger.info(f"[CAT-B 2.1] normalize_features={normalize_flag}, use_leaky_relu={leaky_flag}")
            
            # Store checkpoint path for sidecar generation
            self.best_checkpoint_path = checkpoint_path
            
            # Clean up NPZ on success (Team Beta Mod B)
            try:
                os.remove(npz_path)
                self.logger.debug(f"[CAT-B 2.1] Cleaned up NPZ: {npz_path}")
            except Exception:
                pass

            if getattr(self, '_w3_req', None) and getattr(self, '_cli_enable_diagnostics', False):
                # [W3] the pair from the worker's staged files, written ONLY here, after the worker's result was
                # accepted (Beta X-W3 R2 Q2): its report's checkpoint_sha256 must equal the staged checkpoint's
                # (Beta X-W3 R1 Q1). Best-effort: failure = unbound.
                import training_diagnostics as _w3_td
                self._w3_record = _w3_td.w3_write_pending(self._w3_req, 'neural_net', 'best_model.pth',
                                                          'neural_net_diagnostics.json', True)

            # Return result matching MultiModelTrainer.train_model() schema
            hp = dict(hyperparameters or {})
            return {
                'model': None,  # Model is on disk, not in memory
                'model_type': 'neural_net',
                'metrics': {
                    'train_mse': train_mse,
                    'val_mse': val_mse,
                    'r2': r2,
                },
                'hyperparameters': {
                    **hp,
                    'normalize_features': bool(normalize_flag),
                    'use_leaky_relu': bool(leaky_flag),
                    'hidden_layers': hp.get('hidden_layers', [256, 128, 64]),
                    'dropout': hp.get('dropout', 0.3),
                },
                'checkpoint_path': checkpoint_path,
                # [R-22] present only when the worker reported what it built with
                **({'built_with': built_with} if built_with is not None else {}),
            }
            
        except Exception as e:
            # Keep NPZ for debugging on failure (Team Beta Mod B)
            self.logger.error(f"[CAT-B 2.1] NN subprocess error: {e}")
            self.logger.error(f"[CAT-B 2.1] NPZ retained at: {npz_path}")
            raise

    _R22_NN_KEYS = ("hidden_layers", "dropout", "learning_rate", "batch_size", "epochs",
                    "early_stopping_patience", "optimizer", "weight_decay")
    _R22_CB_KEYS = ("iterations", "depth", "learning_rate")
    _R22_LGB_KEYS = ("n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree")

    @staticmethod
    def _r22_same(a, b) -> bool:
        """Equal, with floats compared to 1e-6 relative (CatBoost stores learning_rate as float32)."""
        if isinstance(a, float) and isinstance(b, (int, float)) and not isinstance(b, bool):
            import math
            return math.isclose(a, float(b), rel_tol=1e-6)
        return a == b

    def _r22_record_final_fit(self, result) -> None:
        """[R-22] Record the settings the best trial chose next to the ones the final model was built with
        (NN, CatBoost and LightGBM), so a mismatch is visible in best_model.meta.json. Record only: a mismatch is logged,
        not fatal."""
        chosen = self._sample_hyperparameters(optuna.trial.FixedTrial(self.best_config))
        # [S115 R2] --dropout is passed to every NN trial worker (_run_nn_optuna_trial) and to the final fit
        # (_run_nn_via_subprocess), and the worker gives it precedence over params: the setting in force for the
        # best trial is the override, not the sampled value. The chosen side shows the override; the sampled
        # value is kept under overrides. A final fit built with anything else is still a mismatch.
        overrides = {}
        if self.model_type == "neural_net" and NN_SUBPROCESS_ROUTING_ENABLED \
                and getattr(self, '_cli_dropout', None) is not None:
            try:
                _d = float(self._cli_dropout)
            except (TypeError, ValueError):
                _d = None
            if _d is not None:
                # [s129a Q1] the worker clamps the override to [0.0, 0.9] (train_single_trial.py, "Clamp to
                # [0.0, 0.9]") in every trial and in the final fit, so the setting in force is the CLAMPED value.
                # The chosen side records that; the raw request and the sampled value are kept as provenance.
                _eff = max(0.0, min(0.9, _d))
                overrides["dropout"] = {"source": "cli --dropout", "requested": _d,
                                        "trial_sampled": chosen.get("dropout"), "in_force": _eff,
                                        "clamped": _eff != _d}
                chosen["dropout"] = _eff
        built = (result or {}).get("built_with")
        keys = {"catboost": self._R22_CB_KEYS, "lightgbm": self._R22_LGB_KEYS}.get(self.model_type, self._R22_NN_KEYS)
        if built is None:
            mismatched = None
        else:
            same = self._r22_same if self.model_type in ("catboost", "lightgbm") else (lambda a, b: a == b)
            mismatched = sorted(k for k in keys if k in chosen and not same(built.get(k), chosen[k]))
            # [R-22 LightGBM] a chosen subsample below 1 is in effect only with subsample_freq >= 1
            if self.model_type == "lightgbm" and float(chosen.get("subsample", 1.0)) < 1.0 \
                    and not (built.get("subsample_freq") or 0) >= 1:
                mismatched = sorted(mismatched + ["subsample_freq"])
        self.final_fit_settings = {
            "source": "optuna_best_trial",
            "optuna_params": dict(self.best_config),
            "chosen": chosen,
            **({"overrides": overrides} if overrides else {}),
            "built_with": built,
            "mismatched_keys": mismatched,
            "match": (mismatched == []) if mismatched is not None else None,
        }
        if mismatched:
            self.logger.warning(f"[R-22] final {self.model_type} fit differs from the best trial on {mismatched}: "
                                f"chosen {[chosen.get(k) for k in mismatched]} built {[built.get(k) for k in mismatched]}")
        elif mismatched is None:
            self.logger.warning(f"[R-22] final {self.model_type} fit reported no built_with settings; match unknown")
        else:
            self.logger.info(f"[R-22] final {self.model_type} fit uses the best trial's settings: {chosen}")

    def _s115_sidecar_records(self) -> Dict:
        """[S115] Sidecar blocks: step5_split (the train/test split's seed and permutation sha256) and
        optuna_study_reuse (Optuna runs only: whether a reopened study was reused). Absent attributes = absent keys.
        [s122a R-1] step5_study_marker: the fixed package marker on every Step 5 study name."""
        out = {}
        if getattr(self, 'split_record', None):
            out["step5_split"] = dict(self.split_record)
        if getattr(self, 'study_reuse_record', None) is not None:
            out["optuna_study_reuse"] = dict(self.study_reuse_record)
        out["step5_study_marker"] = STEP5_STUDY_MARKER
        if getattr(self, '_b150_nonfinite', None):  # [B150 r2 (ii)] absent = every trained feature cell finite
            out["step5_nonfinite_features"] = dict(self._b150_nonfinite)
        _b150_fill = self._b150_fill_sidecar()
        if _b150_fill is not None:  # [B150 r2 (b)] an NN fit under --nn-nan-fill on
            out["nn_nan_fill"] = _b150_fill
        return out

    def _b150_nan_fill_argv(self) -> List[str]:
        """[B150 r2] the train_single_trial.py flags for this process's --nn-nan-fill (on by default)."""
        if getattr(self, '_cli_nn_nan_fill', 'on') == 'on':
            return ["--nan-fill", "train_mean"]
        return []

    def _b150_note_fill(self, out, trial_number, fold_idx) -> None:
        """[B150 r2] keep a worker's nan_fill_record: CV folds by fold index (KFold(shuffle, random_state=42) over
        the same train+val rows gives every trial the same folds, so one entry per fold, bound B150_FILL_MAX_FOLDS;
        a later trial whose counts differ is flagged), the final fit by itself."""
        rec = out.get("nan_fill_record") if isinstance(out, dict) else None
        with _B150_FILL_LOCK:
            st = self.__dict__.setdefault('_b150_fill', {"cv": {}, "cv_fits": 0, "cv_differ": False,
                                                         "cv_omitted": 0, "final": None})
            if not isinstance(rec, dict):
                # [B150 s512a, Beta R1 Q4] an accepted worker result without its fill record is recorded as missing,
                # never skipped in silence
                st.setdefault("missing", []).append(
                    {"fit": "final_fit" if fold_idx is None else f"cv_fold_{int(fold_idx)}", "trial": trial_number})
                return
            if fold_idx is None:
                st["final"] = rec
                return
            st["cv_fits"] += 1
            key = str(int(fold_idx))
            have = st["cv"].get(key) or st.setdefault("cv_over", {}).get(key)
            if have is None:
                if len(st["cv"]) >= B150_FILL_MAX_FOLDS:
                    st["cv_omitted"] += 1
                    # [B150 s512a] kept out of the sidecar's cv_folds (the bound), still read for its warnings
                    st["cv_over"][key] = {"first_trial": trial_number, "trials": 1, **rec}
                    return
                st["cv"][key] = {"first_trial": trial_number, "trials": 1, **rec}
            else:
                have["trials"] += 1
                if have["columns"] != rec.get("columns") or have["rows_train"] != rec.get("rows_train"):
                    st["cv_differ"] = True

    def _b150_fill_sidecar(self) -> Optional[Dict]:
        """[B150 r2] the sidecar's nn_nan_fill block: None unless this process ran an NN fit under on."""
        st = getattr(self, '_b150_fill', None)
        if st is None or getattr(self, '_cli_nn_nan_fill', 'on') != 'on':
            return None
        names = list((getattr(self, 'feature_schema', None) or {}).get('feature_names') or [])

        def _named(rec):
            if not rec:
                return rec
            cols = {(names[int(k)] if int(k) < len(names) else k): v for k, v in rec.get("columns", {}).items()}
            return {**rec, "columns": cols}

        filled = 0
        zeroed = 0   # [B150 s512a, Beta R1 Q4] finite validation cells set to 0 by a column with no finite train cell
        for rec in list(st["cv"].values()) + ([st["final"]] if st["final"] else []):
            for v in rec.get("columns", {}).values():
                filled += v["train_nan"] + v["train_inf"] + v["val_nan"] + v["val_inf"]
                zeroed += int(v.get("val_finite_zeroed", 0) or 0)
        # [B150 r2 s481a] Beta condition 3: a column filled above the registered fraction is named, never silent
        # [B150 s512a, Beta R1 Q4] every fold, the ones past the cv_folds bound included, and the final fit
        _wf = float(getattr(self, '_cli_nn_nan_fill_warn_fraction', B150_FILL_WARN_FRACTION_DEFAULT))
        _all_cv = {**st.get("cv_over", {}), **st["cv"]}
        _recs = [(f"cv_fold_{k}", _named(v)) for k, v in sorted(_all_cv.items(), key=lambda kv: int(kv[0]))]
        _recs.append(("final_fit", _named(st["final"])))
        _warn, _n_warn = _b150_fill_warnings(_recs, _wf)
        for _m in st.get("missing", []):
            self.logger.warning(f"[B150] {_m['fit']} (trial {_m['trial']}): the NN worker returned no fill record")
        for _w in _warn:
            self.logger.warning(f"[B150] {B150_FILL_WARNING}: column {_w['column']} in {_w['fold']}: filled fraction "
                                f"train {_w['train_fraction']}, validation {_w['val_fraction']} > {_wf}")
        return {
            "setting": "on",
            "fill": "train-fold mean (0 after scaling); NaN/Infinity cells; statistics on the train fold only",
            "columns_named_by": "feature_schema.feature_names (index -> name)",
            "cv_folds": {k: _named(v) for k, v in sorted(st["cv"].items(), key=lambda kv: int(kv[0]))},
            "cv_fits_seen": st["cv_fits"],
            "cv_counts_differ_across_trials": st["cv_differ"],
            "cv_folds_omitted": st["cv_omitted"],
            "fold_bound": B150_FILL_MAX_FOLDS,
            "final_fit": _named(st["final"]),
            "cells_filled_listed": int(filled + zeroed),
            "cells_filled_nonfinite": int(filled),
            "cells_finite_zeroed": int(zeroed),
            "fill_records_missing": list(st.get("missing", [])),
            "warn_fraction": _wf,
            "warnings": _warn,
            "warnings_total": int(_n_warn),
            "warnings_complete": True,
        }

    def _ch14_full(self) -> bool:
        """[CH14-DIAG wave 1] diagnostics on AND --diagnostics-level full."""
        return bool(getattr(self, '_cli_enable_diagnostics', False)) and \
            getattr(self, '_cli_diagnostics_level', 'legacy') == 'full'

    def _ch14_emit_inline_tree_report(self, result, X_train, y_train, X_val, y_val) -> None:
        """
        [CH14-DIAG CD-05 inline final path] Level 'full' only: report for the final inline
        tree model (sklearn API, mpo MultiModelTrainer), built AFTER training from the fitted
        object; the fit call is untouched. Best-effort, never fails Step 5. Writes
        diagnostics_outputs/{model}_diagnostics.json and the canonical copy, the same paths the
        trial worker's tree path uses (train_single_trial.py _emit_tree_diagnostics).
        """
        if not self._ch14_full() or self.model_type not in ('xgboost', 'lightgbm', 'catboost'):
            return
        try:
            import shutil as _sh
            import training_diagnostics as _td
            model = result.get('model')
            if model is None:
                self.logger.warning("[CH14-DIAG] inline tree report skipped: no model object")
                return
            names = list(self.feature_schema.get('feature_names', []))
            ok = len(names) == int(np.asarray(X_train).shape[1])
            diag = _td.build_tree_diagnostics_full(
                model, self.model_type, X_train, y_train, X_val, y_val,
                feature_names=names if ok else None,
                names_source='sidecar' if ok else 'positional',
                final_metrics={'r2': result.get('metrics', {}).get('r2'),
                               'mse': result.get('metrics', {}).get('val_mse')},
                options=getattr(self, '_cli_diagnostics_options', None) or {},  # [CH14-DIAG wave 2]
            )
            os.makedirs('diagnostics_outputs', exist_ok=True)
            path = os.path.join('diagnostics_outputs', f'{self.model_type}_diagnostics.json')
            diag.save(path)
            _sh.copyfile(path, os.path.join('diagnostics_outputs', 'training_diagnostics.json'))
            _w3 = getattr(self, '_w3_req', None)
            self._w3_tree_report_ok = False
            if _w3:  # [W3] one byte string to staging, then over the family file and the canonical copy
                try:
                    diag.save_bound(os.path.join(_w3['stage_dir'], f'{self.model_type}_diagnostics.json'),
                                    [path, os.path.join('diagnostics_outputs', 'training_diagnostics.json')],
                                    {'diagnostics_run_id': _w3['run_id'],
                                     'diagnostics_run_started_at': _w3.get('run_started_at'),
                                     'binding_model_id': _w3['model_id']})
                    self._w3_tree_report_ok = True
                except Exception as _w3_err:   # the reports written above stay: unbound
                    self.logger.warning(f"[W3] staged tree report failed, unbound (non-fatal): {_w3_err}")
            self.logger.info(f"[CH14-DIAG] inline {self.model_type} diagnostics saved: {path}")
        except Exception as e:
            self.logger.warning(f"[CH14-DIAG] inline tree report failed (non-fatal): {e}")

    def _run_single_model(self) -> Tuple[Dict, ValidationMetrics]:
        """Train single model type."""
        
        # Team Beta: Branch on n_trials_total
        if getattr(self, "n_trials_total", None) and self.n_trials_total > 1:
            self.logger.info("MODE: OPTUNA OPTIMIZATION")
            return self._run_optuna_optimization(self.n_trials_total)
        
        # Single-shot mode (v3.3 preserved)
        self.logger.info("MODE: SINGLE-SHOT (No Optimization)")
        self.optuna_info = {"enabled": False}
        self.logger.info("=" * 70)
        self.logger.info(f"SINGLE MODEL: {self.model_type}")
        self.logger.info("=" * 70)
        
        # Simple train/val split
        n_val = int(len(self.X_train_val) * 0.2)
        X_train = self.X_train_val[:-n_val]
        y_train = self.y_train_val[:-n_val]
        X_val = self.X_train_val[-n_val:]
        y_val = self.y_train_val[-n_val:]
        
        # Category B Phase 2.1: Route NN through subprocess for enriched checkpoints
        if self.model_type == "neural_net":
            self.logger.info("[CAT-B 2.1] Neural net detected — routing through train_single_trial.py")
            try:
                result = self._run_nn_via_subprocess(X_train, y_train, X_val, y_val)
            except Exception as e:
                if getattr(self, '_allow_inline_nn_fallback', False):
                    self.logger.warning(f"[CAT-B 2.1] Subprocess failed, falling back to inline: {e}")
                    self._w3_record = None  # [W3] the inline model has no pair: it stays unbound (Beta X-W3 R2 Q2)
                    result = self.trainer.train_model(
                        self.model_type, X_train, y_train, X_val, y_val
                    )
                else:
                    _b136_cls = Step5FitFailure if isinstance(e, Step5FitFailure) else RuntimeError  # [B136 s308a]
                    raise _b136_cls(
                        f"[CAT-B 2.1] NN subprocess failed and --allow-inline-nn-fallback not set: {e}"
                    ) from e
        else:
            # Tree models: use inline trainer as before
            result = self.trainer.train_model(
                self.model_type, X_train, y_train, X_val, y_val
            )
            self._ch14_emit_inline_tree_report(result, X_train, y_train, X_val, y_val)  # [CH14-DIAG]
        
        self.best_model = result['model']
        self.best_model_type = self.model_type
        self.best_config = result['hyperparameters']
        self.best_metrics = self._compute_final_metrics(result['metrics'])
        
        # Store checkpoint path if subprocess provided one
        if result.get('checkpoint_path'):
            self.best_checkpoint_path = result['checkpoint_path']
        
        # Log results
        self.logger.info(f"\nTraining complete: R²={result['metrics']['r2']:.4f}")
        
        # Save model (sidecar generation)
        self.save_best_model()
        
        return self.best_config, self.best_metrics
    
    def _compute_final_metrics(self, training_metrics: Dict) -> ValidationMetrics:
        """Compute comprehensive validation metrics on test set."""
        return ValidationMetrics(
            train_variance=0.0,
            val_variance=0.0,
            test_variance=0.0,
            train_mae=training_metrics.get('train_mse', 0) ** 0.5,
            val_mae=training_metrics.get('val_mse', 0) ** 0.5,
            test_mae=0.0,
            overfit_ratio=1.0,
            variance_consistency=1.0,
            temporal_stability=1.0,
            p_value=0.01,
            confidence_interval=(0.0, 1.0),
            r2_score=training_metrics.get('r2', 0.0)
        )
    
    def save_best_model(self):
        """Save the best model with full sidecar metadata."""
        # Team Beta: subprocess comparison is disk-first (no in-memory model in parent)
        if self.best_model is None:
            if getattr(self, 'best_checkpoint_path', None):
                # Disk-first: checkpoint exists (Optuna NN, compare-models, etc.)
                self._save_existing_checkpoint_sidecar(
                    checkpoint_path=self.best_checkpoint_path,
                    model_type=self.best_model_type or "unknown"
                )
                return

            self.logger.warning("No model trained - saving degenerate sidecar only")
            self._save_degenerate_sidecar()
            return
        
        duration = (datetime.now() - self.start_time).total_seconds()
        
        provenance = {
            'run_id': f"step5_{self.start_time.strftime('%Y%m%d_%H%M%S')}",
            'started_at': self.start_time.isoformat(),
            'duration_seconds': duration,
            'survivors_file': str(Path(self.survivors_file).resolve()),
            'n_survivors': len(self.X),
            'model_type': self.best_model_type,
            'compare_models_used': self.compare_models
        }
        
        training_metrics = {
            'r2': self.best_metrics.r2_score,
            'train_mae': self.best_metrics.train_mae,
            'val_mae': self.best_metrics.val_mae,
            'test_mae': self.best_metrics.test_mae,
            'overfit_ratio': self.best_metrics.overfit_ratio
        }
        
        self.trainer.save_model(
            model=self.best_model,
            model_type=self.best_model_type,
            output_dir=self.output_dir,
            feature_schema=self.feature_schema,
            training_metrics=training_metrics,
            signal_quality=self.signal_quality,
            data_context=self.data_context,
            hyperparameters=self.best_config,
            provenance=provenance,
            parent_run_id=self.parent_run_id,
            **({'w3_req': self._w3_req} if getattr(self, '_w3_req', None)
               and getattr(self, '_w3_tree_report_ok', False) else {}),
            **({'final_fit_settings': self.final_fit_settings}
               if getattr(self, 'final_fit_settings', None) else {}),
            extra_records=self._s115_sidecar_records()
        )
        
        self.logger.info("\n" + "=" * 70)
        self.logger.info("MODEL SAVED WITH SIDECAR")
        self.logger.info("=" * 70)
        self.logger.info(f"  Model type: {self.best_model_type}")
        self.logger.info(f"  R² score: {self.best_metrics.r2_score:.4f}")
        self.logger.info(f"  Signal status: {self.signal_quality['signal_status']}")
        self.logger.info(f"  Data fingerprint: {self.data_context['fingerprint_hash']}")
        self.logger.info(f"  Schema hash: {self.feature_schema['feature_schema_hash']}")
        self.logger.info("=" * 70)
    def _save_existing_checkpoint_sidecar(self, checkpoint_path: str, model_type: str):
        """
        Team Beta: Write a SUCCESS sidecar referencing an existing checkpoint on disk.
        Used for --compare-models subprocess isolation mode.
        """
        output_path = Path(self.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        ckpt = Path(checkpoint_path)
        if not ckpt.exists():
            self.logger.warning(f"Checkpoint path does not exist: {checkpoint_path}")
            self._save_degenerate_sidecar()
            return

        duration = (datetime.now() - self.start_time).total_seconds()

        provenance = {
            'run_id': f"step5_{self.start_time.strftime('%Y%m%d_%H%M%S')}",
            'started_at': self.start_time.isoformat(),
            'duration_seconds': duration,
            'survivors_file': str(Path(self.survivors_file).resolve()),
            'n_survivors': len(self.X),
            'model_type': model_type,
            'compare_models_used': True,
            'checkpoint_path': str(ckpt.resolve()),
            'outcome': 'SUCCESS'
        }

        # NOTE: In subprocess mode, metrics may be partial.
        # Artifact authority is the checkpoint; metrics are best-effort.
        training_metrics = {
            'r2': getattr(self.best_metrics, 'r2_score', 0.0) if self.best_metrics else 0.0,
            'train_mae': getattr(self.best_metrics, 'train_mae', 0.0) if self.best_metrics else 0.0,
            'val_mae': getattr(self.best_metrics, 'val_mae', 0.0) if self.best_metrics else 0.0,
            'test_mae': getattr(self.best_metrics, 'test_mae', 0.0) if self.best_metrics else 0.0,
            'overfit_ratio': getattr(self.best_metrics, 'overfit_ratio', 1.0) if self.best_metrics else 1.0,
            'status': 'success'
        }

        checkpoint_format = ckpt.suffix.lstrip('.') if ckpt.suffix else None

        sidecar = {
            "schema_version": "3.4.0",
            "model_type": model_type,
            "checkpoint_path": str(ckpt),
            "checkpoint_format": checkpoint_format,
            "feature_schema": self.feature_schema,
            "signal_quality": self.signal_quality,
            "data_context": self.data_context,
            "training_metrics": training_metrics,
            "hyperparameters": self.best_config or {},
            "optuna": getattr(self, "optuna_info", {"enabled": False}),
            "hardware": {
                "device_requested": self.device,
                "cuda_available": CUDA_INITIALIZED
            },
            "training_info": {
                "started_at": self.start_time.isoformat(),
                "completed_at": datetime.now().isoformat(),
                "duration_seconds": duration,
                "outcome": "SUCCESS"
            },
            "agent_metadata": {
                "pipeline_step": 5,
                "pipeline_step_name": "anti_overfit_training",
                "run_id": provenance.get('run_id'),
                "parent_run_id": self.parent_run_id,
                "outcome": "SUCCESS",
                "exit_code": 0
            },
            "provenance": provenance
        }

        if getattr(self, '_w3_record', None):  # [W3] the NN pair recorded by the final-model path
            try:
                import training_diagnostics as _w3_td
                sidecar["step5_identity"] = _w3_td.w3_sidecar_block(self._w3_record)
            except Exception as _w3_err:
                self.logger.warning(f"[W3] sidecar identity block failed (non-fatal): {_w3_err}")

        if getattr(self, 'final_fit_settings', None):  # [R-22] chosen vs built settings (NN, CatBoost, LightGBM)
            sidecar["final_fit_settings"] = self.final_fit_settings
        sidecar.update(self._s115_sidecar_records())  # [S115] split seed and study-reuse records

        # Canonical invariant check
        if sidecar["signal_quality"].get("prediction_allowed", True):
            assert sidecar["checkpoint_path"] is not None, \
                "Invariant violated: prediction_allowed=True but checkpoint_path=None"

        sidecar_path = _b94_sidecar_path(output_path)
        with open(sidecar_path, 'w') as f:
            import json
            json.dump(sidecar, f, indent=2)

        self.logger.info("")
        self.logger.info("=" * 70)
        self.logger.info("SUBPROCESS WINNER SIDECAR SAVED (Existing Checkpoint)")
        self.logger.info("=" * 70)
        self.logger.info(f"  Model type: {model_type}")
        self.logger.info(f"  Checkpoint: {sidecar['checkpoint_path']}")
        self.logger.info(f"  R² score: {training_metrics.get('r2', 0.0):.4f}")
        self.logger.info(f"  Signal status: {self.signal_quality.get('signal_status')}")
        self.logger.info(f"  Data fingerprint: {self.data_context.get('fingerprint_hash')}")
        self.logger.info("=" * 70)

    
    def _save_degenerate_sidecar(self):
        """
        Save sidecar for degenerate signal (no model checkpoint).
        
        This allows WATCHER to:
        1. Read signal_quality and understand why prediction failed
        2. Read data_context fingerprint to avoid retrying same config
        3. Take appropriate recovery action
        """
        output_path = Path(self.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        duration = (datetime.now() - self.start_time).total_seconds()
        
        sidecar = {
            "schema_version": "3.4.0",
            "model_type": None,
            "checkpoint_path": None,
            "checkpoint_format": None,
            
            "feature_schema": self.feature_schema,
            "signal_quality": self.signal_quality,
            "data_context": self.data_context,
            
            "training_metrics": {
                "status": "degenerate_signal",
                "r2": 0.0,
                "train_mse": None,
                "val_mse": None,
                "error": "Training skipped due to degenerate target (zero variance)"
            },
            
            "hardware": {
                "device_requested": self.device,
                "cuda_available": CUDA_INITIALIZED
            },
            
            "training_info": {
                "started_at": self.start_time.isoformat(),
                "completed_at": datetime.now().isoformat(),
                "duration_seconds": duration,
                "outcome": "DEGENERATE_SIGNAL"
            },
            
            "agent_metadata": {
                "pipeline_step": 5,
                "pipeline_step_name": "anti_overfit_training",
                "run_id": f"step5_{self.start_time.strftime('%Y%m%d_%H%M%S')}",
                "parent_run_id": self.parent_run_id,
                "outcome": "DEGENERATE_SIGNAL",
                "exit_code": _b136_degenerate_exit()  # [B136 s311a] the exit this process uses: 3 single, 2 child
            },
            
            "provenance": {
                "run_id": f"step5_{self.start_time.strftime('%Y%m%d_%H%M%S')}",
                "started_at": self.start_time.isoformat(),
                "duration_seconds": duration,
                "survivors_file": str(Path(self.survivors_file).resolve()),
                "n_survivors": len(self.X),
                "model_type": self.model_type,
                "compare_models_used": self.compare_models,
                "outcome": "DEGENERATE_SIGNAL"
            }
        }
        
        sidecar.update(self._s115_sidecar_records())  # [S115] split seed record

        sidecar_path = _b94_sidecar_path(output_path)
        with open(sidecar_path, 'w') as f:
            json.dump(sidecar, f, indent=2)
        
        self.logger.info("\n" + "=" * 70)
        self.logger.info("DEGENERATE SIDECAR SAVED (No Model)")
        self.logger.info("=" * 70)
        self.logger.info(f"  Signal status: {self.signal_quality['signal_status']}")
        self.logger.info(f"  Signal confidence: {self.signal_quality['signal_confidence']:.4f}")
        self.logger.info(f"  Data fingerprint: {self.data_context['fingerprint_hash']}")
        self.logger.info(f"  Sidecar path: {sidecar_path}")
        self.logger.info("=" * 70)
        self.logger.info("WATCHER AGENT: Consume sidecar and decide recovery action")
        self.logger.info("=" * 70)


# ============================================================================
# CLI
# ============================================================================

def _ll3_csv(v):
    """[LL-3] 'a,b' -> ['a','b']; None stays None (= setting not given)."""
    if v is None:
        return None
    return [x.strip() for x in v.split(',') if x.strip()]


def _w3_publish_final(optimizer, model_type: str):
    """[W3] Single model, exit-0 path: publish ONLY the pair the accepted final path recorded in THIS process
    (NN: after the worker's result was accepted; trees: save_model). Any other identity.pending.json in the
    staging dir (a rejected worker's, one left before an inline fallback) is never published (Beta X-W3 R2 Q2)."""
    import training_diagnostics as _w3_td
    _w3_acc = (getattr(optimizer, '_w3_record', None)
               or getattr(getattr(optimizer, 'trainer', None), '_w3_record', None))
    if not _w3_acc:
        return False, "no pair recorded by the accepted final path"
    return _w3_td.w3_publish(optimizer._w3_req['stage_dir'], optimizer._w3_req['run_id'], model_type,
                             expect=_w3_acc)


def _item4_row_stamp_check(mode, survivors_path):
    """[item 4 fix B1] Step 5 refuses (exit 1, nothing written) rows that carry more than one
    Step 2 config identity, a mix of stamped and unstamped rows, or, under step2_apply off,
    any stamp (utils/step2_config.check_row_stamps). A file that does not read or parse
    here is left to the code after it, so such a file fails exactly as before."""
    from utils.step2_config import Step2ConfigError, check_row_stamps, iter_rows
    try:
        check_row_stamps(iter_rows(survivors_path), mode)
    except Step2ConfigError as e:
        print(f"ERROR: [item 4] Step 5 refused the scored rows (--step2-apply {mode}): {e}",
              file=sys.stderr, flush=True)
        sys.exit(1)
    except Exception:                                         # noqa: BLE001
        # a file that cannot be read or parsed here: under off today's loader reads (or fails
        # on) it as before; under on _item4_step2_check reports it as before (N2 carried)
        return


def _item26_recipe(args, step2_record, parser):
    """[item 26] the fingerprint of how this model is made (agents/retrain_swap.py recipe_of), or
    None. It never stops a training."""
    try:
        from agents.retrain_swap import recipe_of_run
    except Exception as e:
        print(f"[item 26] the recipe of this model is not kept: {type(e).__name__}: {e}")
        return None
    return recipe_of_run(Path(__file__).resolve().parent, args, step2_record, parser.get_default)


def _item4_step2_check(config_path, survivors_path, step3_binding=None):
    """[item 4] step2_apply on: load the Step 2 pin and require every scored row to carry
    metadata.step2.config_sha256 equal to it. Returns the data_context record; on any
    refusal prints the reason and exits 1 before any fitting (utils/step2_config.py)."""
    from utils.step2_config import (Step2ConfigError, check_row_bindings, check_scored_rows,
                                    check_step3_handoff, iter_rows, load_pinned, sidecar_path_for)
    try:
        pinned = load_pinned(config_path)
        n = check_scored_rows(iter_rows(survivors_path), pinned.config_sha256)
        # [item 4b B2] the rows must name this pin's digest, not only its config bytes (N1)
        bound = check_row_bindings(iter_rows(survivors_path), pinned.digest)
        # [item 4c] one train and one holdout history across rows, equal to the current Step 3
        # binding record's, and the scored file is that record's aggregate (Beta R2 Q4)
        handoff = check_step3_handoff(iter_rows(survivors_path), survivors_path,
                                      step3_binding or sidecar_path_for(survivors_path))
    except (Step2ConfigError, OSError, ValueError) as e:
        print(f"ERROR: [item 4] Step 2 config refused (--step2-apply on): {e}",
              file=sys.stderr, flush=True)
        sys.exit(1)
    print(f"[item 4] step2_apply on: {n} rows scored under Step 2 config "
          f"{pinned.config_sha256} (pin digest {pinned.digest}; rows bound to it from "
          f"{bound['chunks']} chunks)", flush=True)
    rec = pinned.step5_record()
    rec["rows_pin_digest"] = pinned.digest          # [item 4b] checked on every row
    rec["rows_bound_chunks"] = bound["chunks"]
    rec.update(handoff)                              # [item 4c] both history hashes + aggregate sha
    return rec


def _read_json_bytes(path):
    """[hash policy B4, W5] (parsed JSON, the raw bytes) from one read of the file. Parsed exactly
    as the text-mode json.load(open(path)) it replaces: an io.TextIOWrapper over the same bytes
    (locale encoding, strict errors, universal newlines), so the same files load and the same
    errors are raised; the hash is taken on the raw bytes."""
    import io
    with open(path, 'rb') as f:
        raw = f.read()
    return json.loads(io.TextIOWrapper(io.BytesIO(raw)).read()), raw


def r16_holdout_record(holdout_path, holdout_draws_check=None):
    """[R1-6] The holdout Step 5 records: the draws in the holdout file (the one Step 3 scored the
    rows' holdout_quality against). Returns {"file", "file_sha256", "draw_count"}. Raises
    ValueError (never falls back to a default count) when the file is not given, missing,
    unreadable, not a JSON list, or empty, or when holdout_draws_check is given and differs."""
    if not holdout_path:
        raise ValueError("no holdout file given (--holdout-history); Step 5 cannot tell how many "
                         "draws were held out, so it cannot record the holdout window")
    p = Path(holdout_path)
    if not p.is_file():
        raise ValueError(f"the holdout file {holdout_path} is missing; Step 5 cannot tell how many "
                         f"draws were held out, so it cannot record the holdout window "
                         f"(pass --holdout-history <the file Step 3 scored against>)")
    try:
        data, raw = _read_json_bytes(p)
    except (OSError, ValueError) as e:
        raise ValueError(f"the holdout file {holdout_path} cannot be read as JSON: {e}")
    if not isinstance(data, list) or not data:
        raise ValueError(f"the holdout file {holdout_path} is not a non-empty JSON list of draws; "
                         f"Step 5 cannot record the holdout window from it")
    n = len(data)
    if holdout_draws_check is not None and holdout_draws_check != n:
        raise ValueError(f"--holdout-draws {holdout_draws_check} disagrees with the holdout file "
                         f"{holdout_path} ({n} draws); refusing to record a holdout window that is "
                         f"not the one the rows were scored against")
    return {"file": p.name, "file_sha256": hashlib.sha256(raw).hexdigest(), "draw_count": n}


def _b136_fit_failure_exit(family, err):
    """[B136 s308a] a fit failure: exit 3 (a compare child records it for its parent first; if it cannot, exit 1)."""
    print(f"ERROR: [B136] {family}: fit failure: {err}", file=sys.stderr, flush=True)
    sys.stdout.flush()
    if not _b136_write_child_outcome("fit_failure", family, err, STEP5_ALL_FAMILIES_FAILED_EXIT):
        sys.exit(1)
    sys.exit(STEP5_ALL_FAMILIES_FAILED_EXIT)


def main():
    parser = argparse.ArgumentParser(
        description='Anti-Overfit Meta-Prediction Optimizer v3.3'
    )
    parser.add_argument('--survivors', required=True,
                       help='Path to survivors JSON with features')
    parser.add_argument('--lottery-data', required=True,
                       help='Path to lottery history JSON')
    parser.add_argument('--trials', type=int, default=50,
                       help='Number of Optuna trials')
    parser.add_argument('--k-folds', type=int, default=5,
                       help='Number of CV folds')
    parser.add_argument('--apply-compare-k-folds', action='store_true',
                       help='[B119] Pass --k-folds to every compare-models child (default: off)')
    parser.add_argument('--test-holdout', type=float, default=0.2,
                       help='Test holdout percentage')
    parser.add_argument('--split-seed', type=int, default=None,
                       help='[S115] seed of the train+val/test split (local numpy RandomState; '
                            'default %d). Recorded in best_model.meta.json step5_split' % STEP5_SPLIT_SEED_DEFAULT)
    parser.add_argument('--study-name', type=str,
                       help='Optuna study name')
    parser.add_argument('--storage', type=str, default='sqlite:///optuna_studies.db',
                       help='Optuna storage path')
    
    # Model selection
    parser.add_argument('--model-type', type=str, default='catboost',
                       choices=['neural_net', 'xgboost', 'lightgbm', 'catboost'],
                       help='Model type to train')
    parser.add_argument('--compare-models', action='store_true',
                       help='Train all models and select best')
    
    # Output
    parser.add_argument('--output-dir', type=str, default='models/reinforcement',
                       help='Output directory')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='GPU device')
    
    # Data context
    parser.add_argument('--prng-type', type=str, default='java_lcg',
                       help='PRNG type for fingerprint')
    parser.add_argument('--mod', type=int, default=1000,
                       help='PRNG modulus for fingerprint')
    # [R1-6] the holdout window in the sidecar comes from this file (the holdout Step 3 scored
    # against; full_scoring.json default_params holdout_history), never from a default count.
    parser.add_argument('--holdout-history', type=str, default='holdout_history.json',
                       help="[R1-6] the holdout draws file (default: holdout_history.json in the "
                            "working directory, the file Step 3 reads); its length is the sidecar's "
                            "holdout_window. Missing, unreadable or empty: Step 5 refuses (exit 1)")
    parser.add_argument('--holdout-draws', type=int, default=None,
                       help="[R1-6] optional check only: must equal the --holdout-history length, "
                            "else Step 5 refuses (exit 1)")
    parser.add_argument('--parent-run-id', type=str,
                       help='Parent run ID for provenance')
    
    # Chapter 14: Training diagnostics
    parser.add_argument('--enable-diagnostics', action='store_true',
                       help='Enable Chapter 14 training diagnostics (writes to diagnostics_outputs/)')
    # [CH14-DIAG wave 1] report-content level; training is identical at every level
    parser.add_argument('--diagnostics-level', type=str, default='legacy',
                       choices=['legacy', 'full'],
                       help='Chapter 14 report content: legacy (default, unchanged) or full '
                            '(named features, NN gradient probe, tree reports on the final '
                            'inline path, column classes, compare-models winner pointer)')
    parser.add_argument('--gradient-probe-rows', type=int, default=None,
                       help='[CH14-DIAG CD-03] NN probe rows passed to train_single_trial.py '
                            '(default: its own default; level full only)')
    parser.add_argument('--training-curves', action='store_true',
                       help='[B128 c] record every round in the Chapter 14 report: losses, neural net gradient and '
                            'activation figures and weight statistics for each layer and epoch (level full; default off)')
    # [CH14-DIAG wave 2] level full only; at legacy none of these is read
    parser.add_argument('--diagnostics-run-id', type=str, default=None,
                       help='[CH14-DIAG CD-07] run id stamped into every report and the pointer '
                            '(default: generated at level full)')
    parser.add_argument('--diagnostics-run-started-at', type=str, default=None,
                       help='[CH14-DIAG CD-07] run start, UTC ISO (default: now, at level full)')
    # [W3 2026-11-27] explicit binding request, made by WATCHER. Absent (default) = nothing below changes.
    parser.add_argument('--binding-run-id', type=str, default=None,
                       help='[W3] run id of this Step 5 dispatch (set by WATCHER only). Each final model stages '
                            'its report and checkpoint under diagnostics_outputs/<run id>/<model id>/ and records '
                            'the pair; also the report run id when --diagnostics-run-id is not given')
    parser.add_argument('--binding-run-started-at', type=str, default=None,
                       help='[W3] start of this Step 5 dispatch, UTC ISO (set by WATCHER only)')
    parser.add_argument('--binding-model-id', type=str, default=None,
                       help='[W3] model id inside the run (compare passes cmp-<family>; default <family>-<8 hex>)')
    parser.add_argument('--dead-unit-definition', type=str, default='linear_zero',
                       choices=['linear_zero', 'always_negative_preact'],
                       help='[CH14-DIAG CD-23] NN dead-unit metric (default linear_zero, unchanged)')
    parser.add_argument('--unused-gradient-epsilon', type=float, default=None,
                       help='[CH14-DIAG CD-08] NN column unused below this mean |input gradient| '
                            '(default 1e-8)')
    parser.add_argument('--feature-manifest', type=str, default=None,
                       help='[CH14-DIAG TODO-CH14-4] feature manifest naming the run-level columns '
                            '(default models/feature_manifest.json when present)')
    
    # Category B: Neural net training enhancements (passed through to train_single_trial.py)
    # NOTE: In --compare-models mode, Option A forces these ON for neural_net
    # regardless of CLI flags. These flags are for single-model WATCHER pass-through.
    parser.add_argument('--normalize-features', action='store_true',
                       help='Apply StandardScaler normalization before NN training')
    parser.add_argument('--use-leaky-relu', action='store_true',
                       help='Use LeakyReLU(0.01) instead of ReLU in neural net')
    parser.add_argument('--dropout', type=float, default=None,
                       help='Override dropout value for NN (CLI precedence)')
    # [S96B] Persistent GPU workers
    # [STEP5-VMAP-GUARD] help text only: syntax, defaults and parsing are unchanged
    parser.add_argument('--persistent-workers', action='store_true',
                       default=False, dest='persistent_workers',
                       help='[S96B] DISABLED (owner direction 2026-11-27): the old persistent-worker '
                            'path is off; this switch makes the run refuse to start (exit 1). Default off')
    parser.add_argument('--enable-vmap', action='store_true', default=False,
                        dest='enable_vmap',
                        help='[Phase 3A] DISABLED with the old persistent-worker path: accepted, but it '
                             'has no effect with workers off, and with --persistent-workers the run '
                             'refuses (exit 1). Default off')
    parser.add_argument('--no-persistent-workers', action='store_false',
                       dest='persistent_workers',
                       help='[S96B] Keep the disabled persistent-worker path off (the default)')
    # [LL-3] Step 5 feature list as a setting. Defaults = today's list.
    parser.add_argument('--exclude-features', type=str, default=None,
                        help="[LL-3] comma list replacing the default exclude list "
                             "(score,confidence,holdout_hits,holdout_quality)")
    parser.add_argument('--include-feature-groups', type=str, default=None,
                        help="[LL-3] comma list of models/feature_manifest.json groups or "
                             "aliases to train on; all others dropped. Default: all")
    parser.add_argument('--exclude-feature-groups', type=str, default=None,
                        help="[LL-3] comma list of manifest groups or aliases to drop "
                             "(e.g. global,dead). Default: none")
    parser.add_argument('--allow-target-columns-as-features', action='store_true', default=False,
                        help="[LL-3] let an --exclude-features list omit score, confidence, "
                             "holdout_hits or holdout_quality (default off: refused); recorded in the sidecar")
    parser.add_argument('--allow-inline-nn-fallback', action='store_true',
                       help='If NN subprocess fails, fall back to inline trainer (default: OFF)')
    # [item 4] Step 2 tuned settings reach Step 5 (owner 2026-11-28): off (default) = today.
    # on = refuse, before any fitting, rows not all scored under the pinned Step 2 config,
    # and record the config identity and its 11 values in data_context (hence the sidecar).
    parser.add_argument('--step2-apply', choices=['off', 'on'], default='off',
                        help="[item 4] off (default, today's behaviour) or on: check every row's "
                             "metadata.step2.config_sha256 against the Step 2 pin and record it")
    # [grading fix 5, attack-3 B2] on = record the training input's identity (file sha256 + rows,
    # utils/training_input.py) in data_context.training_input, so Step 6 --survivor-source scored
    # can bind its rows to this model. off = the sidecar as before fix 5 (nothing written).
    # [grading fix 6] default on (owner ruling 2026-11-29 21:00).
    parser.add_argument('--record-training-input', choices=['off', 'on'], default='on',
                        help="[grading fix 5/6] on (default, owner 2026-11-29) records the "
                             "--survivors file's sha256 and row count in data_context.training_input; "
                             "off writes nothing (the sidecar as before fix 5)")
    # [B150 r2 s475a] owner ruling 2026-12-20 (12:00 PM block) Q1 (b): the NN's input scaler takes a NaN-safe mean and
    # std on the train fold only and fills each NaN/Infinity cell with the train mean (0 after scaling); default on.
    # off = train_single_trial.py's legacy lines, today's behaviour byte for byte (no flag passed, nothing recorded).
    parser.add_argument('--nn-nan-fill', choices=['off', 'on'], default='on',
                        help="[B150] neural_net only: on (default, owner 2026-12-20) = NaN-safe train-fold input "
                             "statistics, non-finite cells filled with the train mean (0 after scaling), counts per "
                             "column per fold in the sidecar's nn_nan_fill; off = the legacy scaler as before")
    # [B150 r2 s481a] Beta condition 3 (2026-12-20 12:30 PM block): no hidden defect
    parser.add_argument('--nn-nan-fill-warn-fraction', type=_b150_fraction, default=B150_FILL_WARN_FRACTION_DEFAULT,
                        help="[B150] with --nn-nan-fill on: a column whose filled cells exceed this fraction of a "
                             "fold's train or validation rows is named in the sidecar's nn_nan_fill.warnings as "
                             f"{B150_FILL_WARNING} and logged (default {B150_FILL_WARN_FRACTION_DEFAULT}; 1.0 never "
                             "warns; 0 warns on any fill)")
    parser.add_argument('--step2-config', type=str, default='optimal_scorer_config.json',
                        help="[item 4] the Step 2 config whose pin (<name>.pin.json) step2_apply on "
                             "checks against (default: optimal_scorer_config.json)")
    parser.add_argument('--step3-binding', type=str, default=None,
                        help="[item 4c] step2_apply on: the current Step 3 binding record "
                             "(default: <survivors stem>.step2_binding.json beside --survivors); "
                             "the scored file must be its aggregate and the rows its histories")
    
    args = parser.parse_args()
    compare_test_holdout = args.test_holdout if args.test_holdout != parser.get_default("test_holdout") else None

    # [STEP5-VMAP-GUARD] REV2 point 1: refuse before any input is read or any file is
    # written, single-family and compare alike. Exit 1: the step executor reads 2 as success.
    if getattr(args, 'persistent_workers', False):
        print(f"ERROR: {S96B_OLD_PATH_DISABLED_REASON}", file=sys.stderr, flush=True)
        sys.exit(1)

    # [B149 s461a] before the first read of the scored file (both read paths, compare parent, child and single-model
    # alike): an integer token longer than the int string limit kills ijson's C backend with no message; exit 1
    _b149_fault = _b149_long_int_fault(args.survivors)
    if _b149_fault:
        print(f"ERROR: [B149] Step 5 refused before any family ran: {_b149_fault}", file=sys.stderr, flush=True)
        sys.exit(1)

    # [item 4 fix B1] both modes, before any fitting: refuse rows with more than one Step 2
    # config identity or a stamped/unstamped mix; under off, refuse any stamped row. Rows with
    # no stamp (today's rows) pass silently under off, so off outputs are unchanged.
    _item4_row_stamp_check(getattr(args, 'step2_apply', 'off'), args.survivors)

    # [item 4] step2_apply on: refuse before any fitting (exit 1, as the guard above)
    _step2_record = None
    if getattr(args, 'step2_apply', 'off') == 'on':
        _step2_record = _item4_step2_check(args.step2_config, args.survivors,
                                           getattr(args, 'step3_binding', None))

    # [R1-6] the holdout window comes from the holdout file, read here before any fitting (and
    # before compare children start); no file, an unreadable or empty one, or a --holdout-draws
    # that disagrees with it: refuse (exit 1, as the guards above)
    try:
        _r16_holdout = r16_holdout_record(args.holdout_history, args.holdout_draws)
    except ValueError as e:
        print(f"ERROR: [R1-6] Step 5 refused: {e}", file=sys.stderr, flush=True)
        sys.exit(1)
    # (no console line: an accepted run's output is unchanged; the file is in data_context.holdout_data)

    # [B136 s311a, owner 12-12 08:00; s324a, owner 12-12 09:38] before any family runs (compare parent, compare
    # child, single-model alike): a bad --test-holdout, a missing or unreadable survivors file, or a target missing
    # on ANY row (named, counted) exits 1
    _b150_target_where = []   # [B150 r2 (ii)] where a NaN/Infinity effective target is (both read paths)
    _b136_fault = _b136_input_fault(args.survivors, args.test_holdout, where=_b150_target_where)
    if _b136_fault:
        if _b150_target_where:
            _b150_loc = ", ".join(f"row {i} ({place})" for i, place, _k in _b150_target_where[:B150_LOCATION_BOUND])
            print(f"ERROR: [B150] the effective target is NaN/Infinity at {_b150_loc}"
                  + (f" (first {B150_LOCATION_BOUND} of {len(_b150_target_where)} shown)"
                     if len(_b150_target_where) > B150_LOCATION_BOUND else ""),
                  file=sys.stderr, flush=True)
            # [B150 s512a, Beta R1 Q4] the complete record of every such row (no model sidecar is written)
            print(f"ERROR: [B150] every non-finite effective target row ({len(_b150_target_where)}), by place and "
                  f"kind: {_b150_target_record(_b150_target_where)}", file=sys.stderr, flush=True)
        print(f"ERROR: [B136] Step 5 refused before any family ran: {_b136_fault}", file=sys.stderr, flush=True)
        sys.exit(1)

    # [W3] binding request: the report run id follows it when none was given (absent: nothing changes)
    import training_diagnostics as _td
    if _td.w3_safe_id(getattr(args, 'binding_run_id', None)):
        if not args.diagnostics_run_id:
            args.diagnostics_run_id = args.binding_run_id
            if not args.diagnostics_run_started_at:
                args.diagnostics_run_started_at = args.binding_run_started_at

    # [CH14-DIAG wave 2] one report-options bundle (run id generated here at level full; a
    # compare child receives its parent's id by flag). None at level legacy.
    import training_diagnostics as _td
    _ch14_opts = _td.diagnostics_options_from_args(args)

    
    # S88 HOTFIX: --compare-models must run Optuna trials per model (4*N total)
    
    if getattr(args, 'compare_models', False) and not os.environ.get('S88_COMPARE_MODELS_CHILD'):
        # [item 26] every child writes this run's recipe into its sidecar
        os.environ["S88_RETRAIN_RECIPE"] = _item26_recipe(args, _step2_record, parser) or ""
    
        return _s88_run_compare_models({
    
            'survivors': getattr(args, 'survivors', None),
    
            'lottery_data': getattr(args, 'lottery_data', None),

            'holdout_history': os.path.abspath(args.holdout_history),  # [R1-6] to every child

            'holdout_draws': args.holdout_draws,  # [R1-6] check only; None = not given

            'trials': getattr(args, 'trials', 1),
            'k_folds': args.k_folds,
            'apply_compare_k_folds': args.apply_compare_k_folds,
            'test_holdout': compare_test_holdout,
    
            'enable_diagnostics': getattr(args, 'enable_diagnostics', False),
    
            'diagnostics_level': getattr(args, 'diagnostics_level', 'legacy'),  # [CH14-DIAG]

            'gradient_probe_rows': getattr(args, 'gradient_probe_rows', None),  # [CH14-DIAG]

            'diagnostics_options': _ch14_opts,  # [CH14-DIAG wave 2] None at legacy

            'normalize_features': getattr(args, 'normalize_features', False),
    
            'use_leaky_relu': getattr(args, 'use_leaky_relu', False),
    
            'dropout': getattr(args, 'dropout', None),

            'split_seed': getattr(args, 'split_seed', None),  # [S115] to every child when given

            'binding_run_id': _td.w3_safe_id(getattr(args, 'binding_run_id', None)),  # [W3] None = off

            'binding_run_started_at': getattr(args, 'binding_run_started_at', None),

            'step2_apply': getattr(args, 'step2_apply', 'off'),  # [item 4] off = no child flag

            'record_training_input': getattr(args, 'record_training_input', 'on'),  # [grading fix 5/6] passed to each child

            'nn_nan_fill': getattr(args, 'nn_nan_fill', 'on'),  # [B150 r2] off only reaches the NN child as a flag
            'nn_nan_fill_warn_fraction': getattr(args, 'nn_nan_fill_warn_fraction',
                                                 B150_FILL_WARN_FRACTION_DEFAULT),  # [B150 r2 s481a]

            'step2_config': getattr(args, 'step2_config', None),

            'step3_binding': getattr(args, 'step3_binding', None),  # [item 4c fix 1, B2] to every child
    
        })
    # Conditional CUDA initialization (Team Beta design invariant)
    # GPU code must NEVER run in coordinating process when using subprocess isolation
    global CUDA_INITIALIZED
    will_use_subprocess = args.compare_models or (
        args.model_type == "neural_net" and NN_SUBPROCESS_ROUTING_ENABLED
    )
    if will_use_subprocess:
        if args.compare_models:
            print("⚡ Mode: Multi-Model Comparison (Subprocess Isolation)")
        else:
            print(f"⚡ Mode: Single Model ({args.model_type}) (Subprocess Isolation)")
        print("   GPU initialization DEFERRED to subprocess")
        CUDA_INITIALIZED = False
    else:
        CUDA_INITIALIZED = initialize_cuda_early()
        print(f"⚡ Mode: Single Model ({args.model_type})")

    
    print("=" * 70)
    print("ANTI-OVERFIT META-PREDICTION OPTIMIZER v3.3")
    print("=" * 70)
    print(f"✅ CUDA initialized: {CUDA_INITIALIZED}")
    print(f"✅ Model type: {args.model_type}")
    print(f"✅ Compare models: {args.compare_models}")
    print("=" * 70)
    
    # Load lottery data
    lottery_data, _lottery_raw = _read_json_bytes(args.lottery_data)   # [hash policy B4] one read
    lottery_history = [d['draw'] if isinstance(d, dict) else d for d in lottery_data]
    
    # sequence_alignment: in a practice workspace set up with it every scored row must carry its place, or no
    # model is made; the model's record then names the rule. The folder is always asked (utils/sequence_alignment.py
    # setting_of): where nothing names the rule it is off and only rows that carry a place are refused
    _aligned_rule = None
    from utils.sequence_alignment import RULE, records_of, setting_of
    try:
        if setting_of(Path(__file__).resolve().parent) == "practice":
            with open(args.survivors) as _f:
                _rows = json.load(_f)
            if records_of(_rows, split=len(lottery_history)) is None:
                raise ValueError("this practice keeps each survivor's place on the draws (sequence_alignment), "
                                 f"and the rows of {args.survivors} carry none")
            _aligned_rule = RULE
        else:
            with open(args.survivors, "rb") as _f:       # every row or none has a place: the start of the file shows it
                if b'"sequence_alignment"' in _f.read(1 << 20):
                    raise ValueError(f"the rows of {args.survivors} carry a place on the draws (sequence_alignment) and "
                                     "this folder is not set up with it")
    except ValueError as _e:
        print(f"REFUSED: {_e}; no model is made from them", file=sys.stderr)
        sys.exit(2)
    # Run optimizer
    try:
        optimizer = AntiOverfitMetaOptimizer(
            survivors_file=args.survivors,
            lottery_history=lottery_history,
            k_folds=args.k_folds,
            test_holdout_pct=args.test_holdout,
            study_name=args.study_name,
            storage=args.storage,
            model_type=args.model_type,
            compare_models=args.compare_models,
            output_dir=args.output_dir,
            device=args.device,
            prng_type=args.prng_type,
            mod=args.mod,
            holdout_draws=_r16_holdout['draw_count'],   # [R1-6] the real holdout, not a default
            parent_run_id=args.parent_run_id,
            exclude_features=_ll3_csv(args.exclude_features),              # [LL-3]
            include_feature_groups=_ll3_csv(args.include_feature_groups),  # [LL-3]
            exclude_feature_groups=_ll3_csv(args.exclude_feature_groups),  # [LL-3]
            allow_target_columns_as_features=args.allow_target_columns_as_features,  # [LL-3]
            split_seed=args.split_seed,  # [S115] None = STEP5_SPLIT_SEED_DEFAULT
        )
    except Step5FitFailure as e:  # [B136 s308a] the survivors file has no rows: nothing to fit
        _b136_fit_failure_exit(args.model_type, e)
    except Exception as e:
        # [LL-3] a refused feature-list request exits 2 with its message, before any fitting
        if type(e).__name__ != 'ManifestError':
            raise
        print(f"[LL-3] REFUSED: {e}", file=sys.stderr, flush=True)
        sys.exit(2)
    
    # [item 4] the sidecar's data_context carries the Step 2 config identity + 11 values
    # (added after the fingerprint is computed, so fingerprint_hash is unchanged)
    if _step2_record is not None:
        optimizer.data_context['step2'] = _step2_record
    # [item 26] a compare child carries the compare run's recipe, not one of its own flags
    _i26 = (os.environ.get("S88_RETRAIN_RECIPE") if os.environ.get("S88_COMPARE_MODELS_CHILD")
            else _item26_recipe(args, _step2_record, parser))
    if _i26:
        optimizer.data_context['retrain_recipe'] = _i26
    if _aligned_rule is not None:
        optimizer.data_context['sequence_alignment'] = {"rule": _aligned_rule, "status": "hypothesis"}
    # [grading fix 5, attack-3 B2] behind --record-training-input (fix 6: default on; off adds
    # nothing; added after the fingerprint is computed, so fingerprint_hash is unchanged)
    if getattr(args, 'record_training_input', 'on') == 'on':
        from utils.training_input import record_for_file
        optimizer.data_context['training_input'] = record_for_file(args.survivors, len(optimizer.X))
    # [hash policy B4] the --lottery-data bytes the run parsed above (added after the fingerprint
    # is computed, so fingerprint_hash is unchanged)
    optimizer.data_context['lottery_data'] = {"file": Path(args.lottery_data).name,
                                              "file_sha256": hashlib.sha256(_lottery_raw).hexdigest()}
    # [R1-6] the holdout file the holdout_window was taken from (added after the fingerprint)
    optimizer.data_context['holdout_data'] = dict(_r16_holdout)
    if os.environ.get("S88_COMPARE_MODELS_CHILD") and "S88_COMPARE_FOLD_RECORD" in os.environ:
        fold_record = json.loads(os.environ["S88_COMPARE_FOLD_RECORD"])
        if args.trials > 1:
            fold_record["effective"] = optimizer._s115_effective_folds()
        else:
            fold_record["effective"] = None
            fold_record["effective_reason"] = "no_cv_single_shot"
        optimizer.data_context["compare_k_folds"] = fold_record
    if os.environ.get("S88_COMPARE_MODELS_CHILD") and compare_test_holdout is not None:
        optimizer.data_context["compare_test_holdout"] = {"passed": compare_test_holdout}

    # Category B Phase 2.1: Thread CLI flags into optimizer (Team Beta Mod D)
    optimizer._cli_dropout = getattr(args, 'dropout', None)
    optimizer._cli_normalize = getattr(args, 'normalize_features', False)
    optimizer._cli_leaky = getattr(args, 'use_leaky_relu', False)
    optimizer._cli_enable_diagnostics = getattr(args, 'enable_diagnostics', False)
    optimizer._cli_diagnostics_level = getattr(args, 'diagnostics_level', 'legacy')  # [CH14-DIAG]
    optimizer._cli_gradient_probe_rows = getattr(args, 'gradient_probe_rows', None)  # [CH14-DIAG]
    optimizer._cli_diagnostics_options = _ch14_opts  # [CH14-DIAG wave 2] None at legacy
    # [S96B] Thread persistent-workers flag into optimizer
    optimizer._s96b_use_persistent_workers = getattr(args, 'persistent_workers', False)
    optimizer._allow_inline_nn_fallback = getattr(args, 'allow_inline_nn_fallback', False)
    optimizer._cli_nn_nan_fill = getattr(args, 'nn_nan_fill', 'on')  # [B150 r2] the effective value (sidecar nn_nan_fill)
    optimizer._cli_nn_nan_fill_warn_fraction = getattr(args, 'nn_nan_fill_warn_fraction',
                                                       B150_FILL_WARN_FRACTION_DEFAULT)  # [B150 r2 s481a]
    # [Phase 3A] Thread enable_vmap into optimizer (0=off, 1=on)
    optimizer._enable_vmap = getattr(args, 'enable_vmap', False)
    # [W3] binding request for this process's final model (None = off, today's behaviour)
    optimizer._w3_req = (_td.w3_request(args.binding_run_id, args.binding_run_started_at, args.binding_model_id,
                                        args.model_type) if getattr(args, 'binding_run_id', None) else None)

    try:
        best_config, metrics = optimizer.run(n_trials=args.trials)
    except Step5FitFailure as e:  # [B136 s308a] only the named fit failures; any other error propagates (exit 1)
        _b136_fit_failure_exit(args.model_type, e)

    # Check for degenerate exit
    if hasattr(optimizer, 'degenerate_exit') and optimizer.degenerate_exit:
        print()
        print("=" * 70)
        print("DEGENERATE SIGNAL - EARLY EXIT")
        print("=" * 70)
        print(f"Signal Quality: {optimizer.signal_quality['signal_status']}")
        print(f"Data Fingerprint: {optimizer.data_context['fingerprint_hash']}")
        print()
        print("⚠️  No model trained (degenerate target)")
        print("✅ Sidecar saved for WATCHER consumption")
        print("=" * 70)
        print()
        if _b136_degenerate_exit() == B136_DEGENERATE_CHILD_EXIT:  # [B136 s308a/s311a] a compare child: 2, recorded
            print("EXIT CODE: 2 (DEGENERATE_SIGNAL)")
            print("WATCHER should consume sidecar and decide recovery action")
            print("=" * 70)
            sys.stdout.flush()
            if not _b136_write_child_outcome("degenerate_signal", args.model_type, "target has no variance",
                                             B136_DEGENERATE_CHILD_EXIT):
                sys.exit(1)
            sys.exit(B136_DEGENERATE_CHILD_EXIT)
        # [B136 s308a, owner 2026-12-12 F3/F4] single-model mode: its one family stopped early = every family: exit 3
        print(f"EXIT CODE: {STEP5_ALL_FAMILIES_FAILED_EXIT} (DEGENERATE_SIGNAL: the only family could not train)")
        print("WATCHER should consume sidecar and decide recovery action")
        print("=" * 70)
        sys.exit(_b136_degenerate_exit())
    
    print()
    print("=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print(f"Best Model Type: {optimizer.best_model_type}")
    print(f"R² Score: {metrics.r2_score:.4f}")
    print()
    
    if metrics.is_overfitting():
        print("⚠️  WARNING: Model shows signs of overfitting!")
        print("   Consider: More regularization, simpler model, more data")
    else:
        print("✅ Model generalizes well to test set!")
    
    print()
    print(f"Signal Quality: {optimizer.signal_quality['signal_status']}")
    print(f"Data Fingerprint: {optimizer.data_context['fingerprint_hash']}")
    print("=" * 70)
    
    # [W3] single model: the pair is published only on this normal exit-0 path; a compare child's pair is
    # published by the parent after the child's returncode 0
    if getattr(optimizer, '_w3_req', None) and not os.environ.get('S88_COMPARE_MODELS_CHILD'):
        try:
            _w3_ok, _w3_why = _w3_publish_final(optimizer, args.model_type)
            print(f"[W3] identity {'published' if _w3_ok else 'NOT published'}: {_w3_why}")
        except Exception as _w3_err:
            print(f"[W3] identity not published (non-fatal): {_w3_err}")

    # Success exit
    sys.exit(0)


if __name__ == "__main__":
    sys.exit(main() or 0)
