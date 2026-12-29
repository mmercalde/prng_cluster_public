#!/usr/bin/env python3
"""
Real Bayesian Optimization for Window Parameter Search
Uses Optuna (Tree-Parzen Estimator) and scikit-learn (Gaussian Processes)
"""

import json
import numpy as np
from typing import Callable, Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from typing import TYPE_CHECKING
import random
import os as _storage_os

# [STEP1-SEARCH stage 1, owner decision 2026-11-14 — path fix ONLY]
# The Optuna storage base is the checkout this file runs from, not the literal
# /home/michael/distributed_prng_analysis. Computed ONCE at import, so a later
# chdir (the suites run the study body from a scratch cwd) cannot move it, and a
# relative __file__ (PYTHONPATH=.) is resolved against the import-time cwd.
# From the main tree the storage URL is byte-identical to the former literal:
#   "sqlite:///" + "/home/michael/distributed_prng_analysis" + "/optuna_studies/..."
# Proven by tests/test_step1_bayes_storage_path.py.
_OPTUNA_STORAGE_BASE = _storage_os.path.dirname(_storage_os.path.abspath(__file__))

# Type checking import (no runtime circular dependency)
if TYPE_CHECKING:
    from window_optimizer import SearchBounds

# Runtime import function for when we actually need the classes
def _get_search_bounds():
    from window_optimizer import SearchBounds, load_search_bounds_from_config
    return SearchBounds, load_search_bounds_from_config


# [S121] TRSE context loader — passive, never raises
def _load_trse_context(context_file: str = 'trse_context.json') -> Optional[dict]:
    """
    Load trse_context.json if present. Returns None silently if absent or invalid.
    Step 1 runs normally with full default bounds when context is absent.

    [Step 0 repair 2026-11-28, F2] A thin call to the one shared loader
    (trse_context_io.load_accepted_context): same order, same messages, and it also
    refuses a context whose identity does not name the run's frozen dataset.
    """
    try:
        from trse_context_io import load_accepted_context
    except Exception as e:
        print(f"[TRSE] Could not load context: {e} — running with default bounds")
        return None
    return load_accepted_context(context_file)

# Try importing Optuna (preferred)
try:
    import optuna
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    print("⚠️  Optuna not available - install with: pip install optuna")

# Try importing sklearn for Gaussian Processes (fallback)
try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, RBF
    SKLEARN_GP_AVAILABLE = True
except ImportError:
    SKLEARN_GP_AVAILABLE = False
    print("⚠️  scikit-learn GP not available")


# === INCREMENTAL OUTPUT IMPORTS (Patch 2026-01-18) ===
from datetime import datetime as _patch_datetime
from pathlib import Path as _patch_Path
import json as _patch_json
# === END INCREMENTAL IMPORTS ===


# ============================================================================
# [RISK-3 2026-12-07, attack s126c RISK 3] AUTOMATIC STUDY-SELECTION IDENTITY
# ============================================================================
# The unnamed `--resume-study` auto-pick may only resume a study whose RECORDED
# identity — dataset identity, PRNG type, seed range — matches this run's. A
# study that recorded none is refused and named. WATCHER is unaffected (it
# forces a fresh study when no name is given and never reaches the loop).

_STUDY_IDENTITY_ATTR = "step1_study_identity"
_STUDY_IDENTITY_KEYS = ("dataset_identity", "prng_base",
                        "seed_start", "seed_end_exclusive")
# [Q3 s132a, Beta X-STEP1-RESUME R1 Q3] the recorded identity describes the run
# that CREATED the study. A NAMED resume whose identity differs (an ordinary
# chunk continuation over the next seed range, or another dataset / PRNG) appends
# trials the recorded identity does not describe, so it marks the study with this
# attribute, and the automatic pick refuses a marked study by name from then on.
# The explicit --study-name route stays open.
_STUDY_IDENTITY_MIXED_ATTR = "step1_study_identity_mixed"
# [Q5 s132a, Beta X-STEP1-RESUME R1 Q5] the B107 forced flush is a checkpoint
# ATTEMPT (the D6 failure contract is non-fatal). These record, before Optuna
# marks the trial COMPLETE, whether the attempt made the trial's records durable.
# [Q5 s134b, Beta X-STEP1-RESUME R2 Q5] Attribution is PER TRIAL. The accumulator's
# pending count covers every record not in a validated checkpoint, from any trial;
# a trial is charged only with the records IT supplied: the pending count minus what
# this process has already charged to earlier listed trials (a successful flush is
# all-or-nothing over the cumulative state, so it resets every charge to zero). A
# trial that adds no records, or prunes before adding any, is never listed.
# Trial attrs: this trial's own pending records at the end of the objective, plus
# the accumulator-wide count under its own name. Study attr: {"trial", "process",
# "pending_records", "state"} entries; an entry is removed only by a later successful
# flush in the SAME process (the checkpoint is cumulative, so it then holds them).
# An entry is the state AT THE LAST RECORDED CHECK, not proof of loss: a process can
# stop after a later flush succeeded and before it could update the study.
_CKPT_DURABLE_ATTR = "step1_checkpoint_durable"
_CKPT_PENDING_ATTR = "step1_checkpoint_pending_records"
_CKPT_ACC_PENDING_ATTR = "step1_checkpoint_accumulator_pending_records"
_CKPT_UNDURABLE_STUDY_ATTR = "step1_checkpoint_undurable_trials"


def _record_checkpoint_durability(study, trial, accumulator, *, at_objective_end):
    """Record the checkpoint durability of the records `trial` supplied to
    `accumulator` (and, at the end of the objective, on the still-RUNNING trial).
    Returns this trial's own pending count. Read-only on the accumulator.

    Called at the end of the objective (RUNNING trial) and from the trial-end
    callback (FrozenTrial, final state: COMPLETE or PRUNED). An entry left by another
    process (one that stopped with the records in memory) stays, so every later
    resume names it."""
    import os as _os_ckd
    from window_optimizer_integration_final import _flush_pending_count
    _acc_pending = int(_flush_pending_count(accumulator))
    _token = f"{_os_ckd.getpid()}:{id(accumulator)}"
    _listed = [e for e in ((study.user_attrs or {}).get(_CKPT_UNDURABLE_STUDY_ATTR) or [])
               if isinstance(e, dict)]
    if _acc_pending == 0:
        # a successful flush (or nothing ever pending): this process's charges are void
        _new = [e for e in _listed if e.get("process") != _token]
        _own = 0
    else:
        _others = [e for e in _listed
                   if not (e.get("process") == _token and e.get("trial") == trial.number)]
        _charged = sum(int(e.get("pending_records") or 0) for e in _others
                       if e.get("process") == _token)
        _own = max(0, _acc_pending - _charged)
        _new = list(_others)
        if _own > 0:
            _state = getattr(getattr(trial, "state", None), "name", None) or "RUNNING"
            _new.append({"trial": trial.number, "process": _token,
                         "pending_records": _own, "state": _state})
            _new.sort(key=lambda e: (str(e.get("process")), e.get("trial") or 0))
    if at_objective_end:
        trial.set_user_attr(_CKPT_PENDING_ATTR, int(_own))
        trial.set_user_attr(_CKPT_DURABLE_ATTR, _own == 0)
        trial.set_user_attr(_CKPT_ACC_PENDING_ATTR, int(_acc_pending))
    if _new != _listed:
        study.set_user_attr(_CKPT_UNDURABLE_STUDY_ATTR, _new)
    if _acc_pending > 0:
        import sys as _sys_ckd
        print(f"[S172-D6.2-CHECKPOINT] WARNING: after trial {trial.number} "
              f"{_acc_pending:,} record(s) are NOT in a validated checkpoint (the forced "
              f"flush failed or could not run); {_own:,} of them were supplied by trial "
              f"{trial.number}. They are only in memory until a later flush succeeds. "
              f"Trials with pending records: "
              f"{sorted(e.get('trial') for e in _new)}", file=_sys_ckd.stderr)
    return _own
# Field types are checked as well as values: `False == 0` and `1000.0 == 1000`
# are True in Python, and neither is a recorded seed bound.
_STUDY_IDENTITY_TYPES = {"dataset_identity": str, "prng_base": str,
                         "seed_start": int, "seed_end_exclusive": int}


class Step1AutopickRefusal(RuntimeError):
    """The automatic study selection was refused: no candidate's recorded
    identity matches this run. Nothing was resumed or created."""


class CheckpointStudyBindingRefusal(Step1AutopickRefusal):
    """The selected study did not record this checkpoint's Step 1 run."""


# The attribute the integration layer sets on the inner search object.
_STUDY_IDENTITY_SEAM = "_step1_study_identity"


def _resolve_study_identity(search_obj, study_identity):
    """[RISK-2 s129b, attack s128b RISK 2] The identity the two sampler wrappers
    forward to `run_optimization`: an explicit argument wins; otherwise the value
    the integration layer set on the inner search object
    (`window_optimizer_integration_final.optimize_window`, from the run's frozen
    D6.2 run context). Without this hop no production caller supplied an identity,
    so no fresh study recorded one and every unnamed auto-resume was refused."""
    if study_identity is not None:
        return study_identity
    return getattr(search_obj, _STUDY_IDENTITY_SEAM, None)


def _identity_field_ok(key, value):
    """True when `value` has the type the identity field `key` records (a bool
    is never an int here)."""
    _t = _STUDY_IDENTITY_TYPES[key]
    return isinstance(value, _t) and not isinstance(value, bool)


def _autopick_identity_conflict(study, run_identity):
    """None = the candidate's recorded identity matches this run (resume is
    allowed); otherwise a one-line reason to refuse it, naming what is missing
    or different. [Q3 s132a] A study marked mixed by a named resume is refused,
    and field types are checked as well as values."""
    _mixed = (study.user_attrs or {}).get(_STUDY_IDENTITY_MIXED_ATTR)
    if _mixed:
        return (f"it is marked {_STUDY_IDENTITY_MIXED_ATTR} (a named resume appended "
                f"trials under another identity: {_mixed!r}); its recorded identity "
                f"no longer describes its history. Resume it by --study-name if intended")
    return _identity_value_conflict(study, run_identity)


def _identity_value_conflict(study, run_identity):
    """The recorded-identity comparison alone (no mixed-marker check)."""
    recorded = (study.user_attrs or {}).get(_STUDY_IDENTITY_ATTR)
    if not isinstance(recorded, dict) or not recorded:
        return (f"the study recorded no {_STUDY_IDENTITY_ATTR} "
                f"(dataset / PRNG / seed range); refusing rather than guessing")
    if not isinstance(run_identity, dict) or not run_identity:
        return (f"the study records a {_STUDY_IDENTITY_ATTR} but this run "
                f"carries none to compare; refusing rather than guessing")
    for _key in _STUDY_IDENTITY_KEYS:
        _rec = recorded.get(_key)
        if _rec is None:
            return (f"its {_STUDY_IDENTITY_ATTR} records no {_key}; "
                    f"refusing rather than guessing")
        _run = run_identity.get(_key)
        if not _identity_field_ok(_key, _rec):
            return (f"its {_STUDY_IDENTITY_ATTR}.{_key}={_rec!r} is not a "
                    f"{_STUDY_IDENTITY_TYPES[_key].__name__}; refusing rather than guessing")
        if not _identity_field_ok(_key, _run):
            return (f"this run's {_key}={_run!r} is not a "
                    f"{_STUDY_IDENTITY_TYPES[_key].__name__}; refusing rather than guessing")
        if _rec != _run:
            return (f"its {_STUDY_IDENTITY_ATTR}.{_key}={_rec!r} != this run's "
                    f"{_run!r}")
    return None


# ============================================================================
# DATA STRUCTURES (copied from window_optimizer.py)
# ============================================================================

@dataclass
class WindowConfig:
    """Complete window and skip configuration"""
    window_size: int
    offset: int
    sessions: List[str]
    skip_min: int
    skip_max: int
    forward_threshold: float = 0.72
    reverse_threshold: float = 0.81
    
    def __hash__(self):
        return hash((self.window_size, self.offset, tuple(self.sessions), 
                    self.skip_min, self.skip_max, self.forward_threshold, self.reverse_threshold))
    
    def description(self) -> str:
        sess = '+'.join(self.sessions)
        return f"W{self.window_size}_O{self.offset}_{sess}_S{self.skip_min}-{self.skip_max}_FT{self.forward_threshold}_RT{self.reverse_threshold}"
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    def to_vector(self) -> np.ndarray:
        """Convert to numerical vector for optimization"""
        session_encoding = {
            ('midday', 'evening'): 0,
            ('midday',): 1,
            ('evening',): 2
        }
        sess_tuple = tuple(sorted(self.sessions))
        return np.array([
            self.window_size,
            self.offset,
            session_encoding.get(sess_tuple, 0),
            self.skip_min,
            self.skip_max
        ], dtype=float)



# SearchBounds imported from window_optimizer.py (single source of truth)

@dataclass
class OptimizationResult:
    """Result from testing a window configuration"""
    config: WindowConfig
    forward_count: int
    reverse_count: int
    bidirectional_count: int
    iteration: int = 0
    
    def to_dict(self) -> Dict:
        return {
            'config': self.config.to_dict(),
            'forward_count': self.forward_count,
            'reverse_count': self.reverse_count,
            'bidirectional_count': self.bidirectional_count,
            'iteration': self.iteration
        }


class ResultScorer:
    """Score optimization results (higher is better)"""
    
    def __init__(self, strategy='bidirectional'):
        self.strategy = strategy
    
    def score(self, result: OptimizationResult) -> float:
        """Score a result (higher is better)"""
        if self.strategy == 'bidirectional':
            # Primary: bidirectional survivors
            return result.bidirectional_count if result.bidirectional_count > 0 else -1000
        elif self.strategy == 'balanced':
            # Balance between forward, reverse, and bidirectional
            return (result.forward_count * 0.3 + 
                   result.reverse_count * 0.3 + 
                   result.bidirectional_count * 0.4) if result.bidirectional_count > 0 else -1000
        elif self.strategy == 'conservative':
            # Prefer configurations with consistent forward/reverse
            if result.forward_count == 0 or result.reverse_count == 0:
                return -1000
            ratio = min(result.forward_count, result.reverse_count) / max(result.forward_count, result.reverse_count)
            return result.bidirectional_count * ratio if result.bidirectional_count > 0 else -1000
        else:
            return result.bidirectional_count if result.bidirectional_count > 0 else -1000


# ============================================================================
# [B123] WHAT optimal_window_config.json SAYS ABOUT THE PUBLISHED GENERATION
#
# Owner 2026-12-09 08:46 and 2026-12-10 07:47: the file lists EVERY trial that contributed
# survivors to the published generation, each with its own run's settings; the top-level window
# fields describe the newest of them; the latest attempted trial has its own field.
# The generation on disk is the authority: which trials contributed is read from its rows and
# its provenance chain, never from the study's best trial.
# ============================================================================

# Trial user attribute written by optimize_window before the trial's sieve. The rows carry a
# per-process ordinal (1-based) in `trial_number`, not Optuna's number, and no thresholds,
# sessions or seed range; this attribute is the join between the two.
STEP1_RUN_RECORD_ATTR = "step1_run_record"
# One settings file per generation, beside (never inside) the immutable generation directories.
# Its sha256 is recorded at write time in a second directory and checked at every read.
PUBLISHED_TRIALS_DIRNAME = "step1_published_trials"
PUBLISHED_TRIALS_SHA_DIRNAME = "step1_published_trials_sha256"
PUBLISHED_TRIALS_SCHEMA = "tfm.step1_published_trials.v1"
_B123_WINDOW_KEYS = ("window_size", "offset", "skip_min", "skip_max")
_B123_RUN_KEYS = ("seed_start", "seed_count", "test_both_modes")
_B123_CONFIG_KEYS = _B123_WINDOW_KEYS + ("sessions", "forward_threshold", "reverse_threshold")
_B123_COUNT_KEYS = ("forward_count", "reverse_count", "bidirectional_count")
# The only fields a settings file or a study may supply: what the rows do not carry, the sha256 of
# the study file they were read from, and the counts the trial's sealed run record holds (used only
# where the rows lost a skip mode, see _b123_counts).
# Row counts, window, seed range, skip modes and generation ids always come from the generation.
_B123_SETTING_KEYS = ("trial_number", "study_name", "score", "sessions", "forward_threshold",
                      "reverse_threshold", "trial_started_at",
                      "settings_study_file_sha256", "execution_counts")
_B123_FILE_KEYS = {"schema", "generation_id", "artifact_sha256", "sidecar_sha256", "trials",
                   "unavailable", "run_record_failures", "lookup_study_files_sha256",
                   "own_study_files_sha256"}
# [B123 s313a, L-B] Study user attribute: the lowest Optuna number from which every trial of the
# study that runs a sieve stores a run record. Written by the first trial of every run, before
# any record (Step1ChunkState.before_trial). A trial at or above it with no run record is a trial
# whose record was lost: it may be the trial of rows that a checkpoint lookup is asked about, so
# while one is there no checkpoint lookup is proven (owner, 2026-12-12 08:25).
STEP1_RUN_RECORDS_FROM_ATTR = "step1_run_records_from_trial"
# [B123 s313a, Beta R2 Finding 2] the SQLite files whose bytes can decide what a study holds
_B123_STUDY_SIDECARS = ("-journal", "-wal", "-shm")
# [B123 s326a, L-H] Which RUN wrote the rows of one row number of a checkpoint. A run is one Step 1
# process; its identity (`run_identity`, a random 128-bit hex string made when the process starts)
# is sealed into every run record it stores. Before a trial's sieve the run writes one binding file
# per row number into the checkpoint folder, beside the checkpoint members, so the binding travels
# with the rows: a checkpoint put back from a copy brings back the bindings of the rows it holds. A
# trial is the one of a group of rows only when its sealed record names the checkpoint id, the row
# number AND the run identity that the checkpoint's binding names. A study file that is removed, or
# put back from an older copy, cannot supply that trial; the settings then read "unavailable" (owner
# 2026-12-12 08:25 and 09:59: "never another run's trial").
STEP1_ROW_RUNS_DIRNAME = "step1_b123_row_runs"
_B123_BINDING_SCHEMA = "tfm.step1_row_run_binding.v1"
_B123_BINDING_KEYS = {"schema", "checkpoint_run_id", "record_trial_number", "run_identity",
                      "study_name", "record_sha256"}


# Why a settings file was not used when there is none at all: neither the file nor a record of its
# sha256. The settings are then "unavailable": a reader knows no checkpoint run id, and the studies
# are never searched for a trial that resembles the rows (owner, 2026-12-11 12:11: "drop the study
# lookup"). Damage is never replaced by a guess either (owner, 2026-12-10 23:55).
_B123_NO_SETTINGS_FILE = "no settings file"


def b123_print(text) -> None:
    """Print a B123 message. What a message says about the settings file or a run record is also
    in the settings file or optimal_window_config.json, so a print that fails (a closed pipe, text
    that stdout cannot encode) is dropped: it never stops a run."""
    try:
        print(text)
    except Exception:
        pass


def b123_error_text(exc) -> str:
    """"Type: message" of an error, also of one whose message cannot be turned into text."""
    try:
        return f"{type(exc).__name__}: {exc}"
    except Exception:
        return f"{type(exc).__name__}: (its message cannot be turned into text)"


def b123_is_threshold(v) -> bool:
    """A match rate the sieve can have run at; NaN fails both comparisons."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1


def _b123_is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _b123_offset_seconds() -> int:
    """This process's UTC offset now. Optuna stores local times without a zone."""
    return int(_patch_datetime.now().astimezone().utcoffset().total_seconds())


def _b123_utc_now() -> str:
    from datetime import timezone
    return _patch_datetime.now(timezone.utc).isoformat()


def _b123_sealed(record) -> Dict[str, Any]:
    """`record` with the sha256 of everything else in it, so that damage to any one value shows."""
    import hashlib
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    return {**body, "record_sha256": hashlib.sha256(
        _patch_json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()}


def _b123_seal_fits(record) -> bool:
    return (isinstance(record, dict)
            and record.get("record_sha256") == _b123_sealed(record)["record_sha256"])


def _b123_possible(settings) -> Dict[str, Any]:
    """`settings` without a threshold that the sieve cannot have run at."""
    return {k: v for k, v in settings.items()
            if not k.endswith("_threshold") or b123_is_threshold(v)}


def b123_new_run_identity() -> str:
    """[B123 s326a, L-H] A new run identity: 128 random bits as 32 hex digits, one per Step 1 run."""
    import uuid
    return uuid.uuid4().hex


def _b123_is_run_identity(v) -> bool:
    return isinstance(v, str) and len(v) == 32 and set(v) <= set("0123456789abcdef")


def step1_row_run_binding(*, checkpoint_run_id, record_trial_number, run_identity,
                          study_name) -> Dict[str, Any]:
    """[B123 s326a, L-H] The sealed binding of one row number of a checkpoint to the run that
    writes its rows. Raises on a value that could not be read back as one."""
    if not (isinstance(checkpoint_run_id, str) and checkpoint_run_id
            and _b123_is_int(record_trial_number) and record_trial_number >= 1
            and _b123_is_run_identity(run_identity) and isinstance(study_name, str)
            and study_name):
        raise ValueError("no checkpoint run id, row number, run identity or study name to bind")
    return _b123_sealed({"schema": _B123_BINDING_SCHEMA, "checkpoint_run_id": checkpoint_run_id,
                         "record_trial_number": int(record_trial_number),
                         "run_identity": run_identity, "study_name": study_name})


def write_row_run_binding(checkpoint_dir, binding) -> None:
    """[B123 s326a, L-H] Store `binding` in the checkpoint folder, replacing the one of the same
    row number (a run that reuses a row number after a lost flush writes those rows now). Written
    whole: temporary file, fsync, rename, fsync of the folder. Raises when that fails.

    [B123 d4, row B166; Gemini X-B123-D3 R1 finding 5; s384a, ported by s409a] The temporary
    file is this writer's own: `.<row>.json.<pid>.<random>.tmp` in the same folder, created
    O_EXCL (never an existing file, never another writer's), fsynced, then os.replace'd over
    `<row>.json`. Two writers at one row number therefore never share a temporary file: each
    installs a whole file, the last rename wins, and no damaged or interleaved JSON is ever
    renamed in. The name does not end in `.json`, so `read_row_run_bindings` never reads a
    temporary file. On any failure the temporary file is removed."""
    from utils import run_finalizer as rf
    if not checkpoint_dir:
        raise ValueError("no checkpoint folder is known")
    # [B123 d4, s414a P1] a folder taken under the lock is written only by a process that still
    # holds it; else the process ends here, non-zero, having written nothing
    from utils.checkpoint_folder_lock import folder_requires_lock, stop_unless_held
    if folder_requires_lock(checkpoint_dir):
        stop_unless_held(checkpoint_dir, where="row binding")
    folder = _patch_Path(checkpoint_dir) / STEP1_ROW_RUNS_DIRNAME
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{binding['record_trial_number']}.json"
    data = _patch_json.dumps(binding, sort_keys=True).encode("utf-8")
    tmp = folder / (f".{target.name}.{_storage_os.getpid()}."
                    f"{_storage_os.urandom(8).hex()}.tmp")
    fd = _storage_os.open(str(tmp), _storage_os.O_WRONLY | _storage_os.O_CREAT
                          | _storage_os.O_EXCL | getattr(_storage_os, "O_CLOEXEC", 0), 0o644)
    try:
        try:
            view = memoryview(data)
            while view:
                view = view[_storage_os.write(fd, view):]
            _storage_os.fsync(fd)
        finally:
            _storage_os.close(fd)
        _storage_os.replace(str(tmp), str(target))
    except BaseException:
        try:
            _storage_os.unlink(str(tmp))
        except OSError:
            pass
        raise
    rf._fsync_dir(folder)


def read_row_run_bindings(checkpoint_dir, checkpoint_run_id) -> Dict[int, Any]:
    """[B123 s326a, L-H] {row number: the binding's run identity, or why there is no usable one}
    for every binding file in the checkpoint folder. Never raises; a row number without a file is
    absent. A file that does not match its own sha256, names another checkpoint or another row
    number than its name, or has missing or unknown fields is damage: its rows read unavailable."""
    out = {}
    try:
        folder = _patch_Path(checkpoint_dir) / STEP1_ROW_RUNS_DIRNAME
        if not checkpoint_dir or not folder.is_dir():
            return out
        files = sorted(folder.glob("*.json"))
    except Exception:
        return out
    for path in files:
        try:
            n = int(path.stem) if path.stem.isdigit() and path.stem == str(int(path.stem)) else None
        except ValueError:
            n = None
        if n is None:
            continue                        # not a binding's name; no row number can ask for it
        try:
            b = _patch_json.loads(path.read_bytes())
            if not (isinstance(b, dict) and set(b) == _B123_BINDING_KEYS and _b123_seal_fits(b)):
                raise ValueError("it does not match its own sha256 or has missing or unknown fields")
            if b["schema"] != _B123_BINDING_SCHEMA or not _b123_is_run_identity(b["run_identity"]):
                raise ValueError("its schema or run identity is not usable")
            if (b["checkpoint_run_id"], b["record_trial_number"]) != (checkpoint_run_id, n):
                raise ValueError("it names another checkpoint or another row number")
            out[n] = b["run_identity"]
        except Exception as exc:
            out[n] = f"the checkpoint's record of the run that wrote these rows is damaged " \
                     f"({b123_error_text(exc)})"
    return out


def step1_run_record(config, *, record_trial_number, seed_start, seed_count, test_both_modes,
                     forward_threshold, reverse_threshold, checkpoint_run_id,
                     run_identity) -> Dict[str, Any]:
    """The STEP1_RUN_RECORD_ATTR value before the sieve: the row ordinal, the checkpoint its rows
    go to, and the identity of the run (s326a, L-H): the three together name one trial. A resumed
    checkpoint keeps its id and continues its ordinals, but a row number can be written again after
    a lost flush; the run identity tells the two apart. Then this run's settings, what executed."""
    if not _b123_is_run_identity(run_identity):
        raise ValueError("no usable run identity")
    return _b123_sealed({
        "record_trial_number": int(record_trial_number),
        "checkpoint_run_id": checkpoint_run_id,
        "run_identity": run_identity,
        "seed_start": int(seed_start), "seed_count": int(seed_count),
        "test_both_modes": bool(test_both_modes),
        # the offset may change during a trial: one is kept at its start, one at its end
        "started_at_utc": _b123_utc_now(), "utc_offset_seconds": _b123_offset_seconds(),
        "config": {**{k: int(getattr(config, k)) for k in _B123_WINDOW_KEYS},
                   "sessions": list(config.sessions),
                   "forward_threshold": float(forward_threshold),
                   "reverse_threshold": float(reverse_threshold)},
    })


def step1_mode_counts(rows, record_trial_number) -> Dict[str, Dict[str, int]]:
    """{skip mode: survivor counts} of one trial, from the accumulator rows it appended, as the
    generation stores them (float32). Stored in the trial's run record as `mode_counts`: the
    study's own `result_dict` holds one total over both modes, and a generation keeps one row
    per seed, so one mode of a published trial can have no rows left to add up."""
    out = {}
    for r in rows:
        if r["trial_number"] == record_trial_number and r["skip_mode"] not in out:
            out[r["skip_mode"]] = {k: int(np.float32(r[k])) for k in _B123_COUNT_KEYS}
    return out


def step1_result_counts(result) -> Optional[Dict[str, int]]:
    """The trial's own forward, reverse and bidirectional totals, as its route returned them (a
    TestResult or a dict); None when one of them is not an integer. Forward and reverse are the
    constant-skip ones (TestResult), so they are the only copy when constant skip left no row."""
    get = result.get if isinstance(result, dict) else (lambda k: getattr(result, k, None))
    out = {k: get(k) for k in _B123_COUNT_KEYS}
    return out if all(_b123_is_int(v) and v >= 0 for v in out.values()) else None


def step1_run_record_finished(record, rows, result=None) -> Dict[str, Any]:
    """The STEP1_RUN_RECORD_ATTR value after the sieve: `record` with the counts its rows carry and
    the trial's own totals (`result_counts`, s285a point 2): the sealed copy that a published count
    is read from when a skip mode left no row."""
    return _b123_sealed({
        **record, "mode_counts": step1_mode_counts(rows, record["record_trial_number"]),
        "result_counts": step1_result_counts(result),
        "finished_at_utc": _b123_utc_now(),
        "finished_utc_offset_seconds": _b123_offset_seconds()})


def _b123_trial_settings(trial) -> Dict[str, Any]:
    """One trial's own settings and counts; a key is absent when it was not recorded, when its
    threshold is impossible, and (settings) when the trial has a run record that is damaged: the
    result's copy is then not put in its place. Never raises."""
    def part(d, key):
        return d[key] if isinstance(d.get(key), dict) else {}
    attrs = trial.user_attrs or {}
    rec, res = part(attrs, STEP1_RUN_RECORD_ATTR), _b123_result(trial)
    if STEP1_RUN_RECORD_ATTR in attrs and not _b123_seal_fits(rec):
        rec, cfg = {}, {}
    else:
        cfg = part(rec, "config") or part(res, "config")
    out = {k: rec[k] for k in _B123_RUN_KEYS if k in rec}
    out.update({k: cfg[k] for k in _B123_CONFIG_KEYS if k in cfg})
    out.update({k: res[k] for k in _B123_COUNT_KEYS if _b123_is_int(res.get(k))})
    return _b123_possible(out)


def latest_trial_record(trial) -> Dict[str, Any]:
    """The `latest_trial` field: the latest ATTEMPTED trial, whether or not it was published."""
    return {"trial_number": trial.number, "state": trial.state.name, "score": trial.value,
            "params": _b123_possible(trial.params or {}), **_b123_trial_settings(trial)}


def _b123_load_generation(generation_dir, expected_sidecar_sha256, keys=None):
    """(sidecar, arrays `keys`, default all) of one generation; both files checked by sha256 first."""
    import hashlib
    import io
    from utils import run_finalizer as rf
    sidecar, _raw, sidecar_sha = rf._read_sidecar(generation_dir)
    if sidecar_sha != expected_sidecar_sha256:
        raise rf.PriorGenerationError(
            f"{generation_dir.name}: {rf.SIDECAR_NAME} hashes to {sidecar_sha}, "
            f"expected {expected_sidecar_sha256}")
    raw = (generation_dir / rf.CANONICAL_NPZ_NAME).read_bytes()
    npz_sha = hashlib.sha256(raw).hexdigest()
    if npz_sha != sidecar["artifact_sha256"]:
        raise rf.PriorGenerationError(
            f"{generation_dir.name}: {rf.CANONICAL_NPZ_NAME} hashes to {npz_sha}, its sidecar "
            f"records {sidecar['artifact_sha256']}")
    with np.load(io.BytesIO(raw)) as z:
        arrays = {k: z[k] for k in keys or ("seeds", "score", "trial_number", "skip_mode",
                                            *_B123_WINDOW_KEYS, *_B123_COUNT_KEYS)}
    return sidecar, arrays


def _b123_row_groups(output_root="."):
    """(sidecar, sidecar_sha256, groups) of the CURRENT generation, or None if none is published.

    One group per contributing trial, newest first. A row belongs to the oldest generation of
    the chain that already held it: L3 keeps a prior row unless the new score is strictly
    greater, so a row was inherited exactly when the parent holds its seed with its score."""
    import os
    from utils import run_finalizer as rf
    from utils.prng_encoding import encode_skip_mode
    root = _patch_Path(output_root) / rf.ACCUMULATOR_DIRNAME
    if not os.path.lexists(root / rf.CURRENT_POINTER_NAME):
        return None
    gdir = rf._validate_current_pointer(root)
    tip_sha = rf._parse_generation_dir_name(gdir.name)[1]
    tip, rows = _b123_load_generation(gdir, tip_sha)
    mode_names = {int(encode_skip_mode(m)): m for m in ("constant", "variable")}
    keys = ("trial_number",) + _B123_WINDOW_KEYS
    groups, pending = [], np.arange(rows["seeds"].shape[0])
    sidecar, sidecar_sha, age = tip, tip_sha, 0
    while pending.size:
        parent = sidecar["parent_generation_id"]
        if parent is None:
            inherited = np.zeros(pending.size, dtype=bool)
        else:
            p_sha = sidecar["parent_sidecar_sha256"]
            p_sidecar, p_rows = _b123_load_generation(
                root / rf.GENERATIONS_DIRNAME / f"{parent}--{p_sha}", p_sha)
            seeds = rows["seeds"][pending]
            if p_rows["seeds"].size:
                pos = np.minimum(np.searchsorted(p_rows["seeds"], seeds),
                                 p_rows["seeds"].size - 1)
                inherited = ((p_rows["seeds"][pos] == seeds)
                             & (p_rows["score"][pos] == rows["score"][pending]))
            else:
                inherited = np.zeros(pending.size, dtype=bool)
        own = pending[~inherited]
        if own.size:
            table = np.stack([rows[k][own] for k in keys], axis=1)
            uniq, inverse = np.unique(table, axis=0, return_inverse=True)
            inverse = np.asarray(inverse).reshape(-1)
            for i, values in enumerate(uniq):
                mine = own[inverse == i]
                modes = {}
                for m in np.unique(rows["skip_mode"][mine]):
                    of_mode = mine[rows["skip_mode"][mine] == m]
                    modes[mode_names[int(m)]] = {
                        "rows": int(of_mode.size),
                        **{k: int(rows[k][of_mode[0]]) for k in _B123_COUNT_KEYS}}
                groups.append({"age": age, "sidecar": sidecar, "sidecar_sha256": sidecar_sha,
                               "row_trial_number": int(values[0]),
                               "window": {k: int(v) for k, v in zip(_B123_WINDOW_KEYS, values[1:])},
                               "rows": int(mine.size), "modes": modes})
        pending = pending[inherited]
        if pending.size:
            sidecar, sidecar_sha, age = p_sidecar, p_sha, age + 1
    return tip, tip_sha, groups


def step1_generation_row_floor(output_root="."):
    """[s935a B1] The highest row number (`trial_number`) among the rows of the generation that
    is current in `output_root`; 0 when none is published. Step 1's finalizer merges a run into
    that generation, so a run that numbers its rows above this keeps every row number of the
    cumulative generation unique, whatever started the run. A current generation whose rows
    cannot be read raises PriorGenerationError: the finalizer would refuse it at the end too."""
    import os
    from utils import run_finalizer as rf
    root = _patch_Path(output_root) / rf.ACCUMULATOR_DIRNAME
    try:
        try:
            os.lstat(root / rf.CURRENT_POINTER_NAME)
        except FileNotFoundError: # only a name that is truly missing is "no generation yet"
            return 0
        gdir = rf._validate_current_pointer(root)
        rows = _b123_load_generation(gdir, rf._parse_generation_dir_name(gdir.name)[1],
                                     keys=("trial_number",))[1]
        return int(rows["trial_number"].max()) if rows["trial_number"].size else 0
    except Exception as e:
        raise rf.PriorGenerationError(
            f"the row numbers of the current generation in {root} cannot be read ({e}); Step 1 "
            f"stops before its first trial rather than number its rows from 1 again") from e


def _b123_settings_paths(output_root, generation_id):
    """(settings file, the file that records its sha256) of one generation."""
    from utils import run_finalizer as rf
    acc = _patch_Path(output_root) / rf.ACCUMULATOR_DIRNAME
    return (acc / PUBLISHED_TRIALS_DIRNAME / f"{generation_id}.json",
            acc / PUBLISHED_TRIALS_SHA_DIRNAME / f"{generation_id}.json.sha256")


def _b123_stamp(record, key):
    """An aware UTC time of a run record; raises when it is absent or has no zone."""
    at = _patch_datetime.fromisoformat(record[key])
    if at.utcoffset() is None:
        raise ValueError(f"{key} has no time zone")
    return at


def _b123_utc(record, offset_key, naive_local):
    """A naive local datetime of Optuna as an aware UTC one, by the offset the process that ran the
    trial recorded, never by the reader's own time zone."""
    from datetime import timedelta, timezone
    offset = record[offset_key]
    if not _b123_is_int(offset) or not -12 * 3600 <= offset <= 14 * 3600:
        raise ValueError(f"{offset_key} is not a UTC offset")
    return (naive_local - timedelta(seconds=offset)).replace(tzinfo=timezone.utc)


def _b123_times(trial):
    """(earliest start, latest end) of a trial with a run record, in UTC. The end is None while the
    trial is unfinished or when its times are not in order (a clock was set back). Each event is
    read both from the record's own UTC time and from Optuna's local time with the offset recorded
    at that event; an unusable time or offset raises."""
    from datetime import timedelta
    r = trial.user_attrs[STEP1_RUN_RECORD_ATTR]
    started = _b123_stamp(r, "started_at_utc")
    local = ([_b123_utc(r, "utc_offset_seconds", trial.datetime_start)]
             if trial.datetime_start else [])
    start = min([started, *local])
    if r.get("mode_counts") is None or not trial.datetime_complete:
        return start, None
    finished = _b123_stamp(r, "finished_at_utc")
    complete = _b123_utc(r, "finished_utc_offset_seconds", trial.datetime_complete)
    in_order = started <= finished <= complete + timedelta(seconds=1)
    return start, max(finished, complete) if in_order else None


def _b123_result(trial) -> Dict[str, Any]:
    """The trial's `result_dict`, which every version stores; {} when it is absent or no dict."""
    res = (trial.user_attrs or {}).get("result_dict")
    return res if isinstance(res, dict) else {}


def _b123_outside_window(trial) -> Dict[str, int]:
    """The trial's window as stored outside its run record: in its parameters and in its result.
    Raises when the facts stored there contradict each other; they then prove nothing."""
    res = (trial.user_attrs or {}).get("result_dict")
    if trial.state.name in ("PRUNED", "WAITING") and res is not None:
        raise ValueError(f"the trial is {trial.state.name} but has a result")
    cfg = {} if res is None else res["config"]
    out = {}
    for k in _B123_WINDOW_KEYS:
        seen = [src[k] for src in (trial.params or {}, cfg) if k in src]
        if not all(_b123_is_int(v) for v in seen) or len(set(seen)) > 1:
            raise ValueError(f"the trial's parameters and result disagree about {k}")
        out.update({k: v for v in seen})
    return out


def _b123_seed_range(study_attrs):
    """(start, end) of every trial of a study that recorded one seed range; None when it recorded
    none, or is marked as holding several. Raises when a range is there but is unusable."""
    attrs = study_attrs or {}
    if _STUDY_IDENTITY_ATTR not in attrs or attrs.get(_STUDY_IDENTITY_MIXED_ATTR):
        return None
    ident = attrs[_STUDY_IDENTITY_ATTR]
    out = (ident.get("seed_start"), ident.get("seed_end_exclusive")) if isinstance(
        ident, dict) else (None,)
    if not all(_b123_is_int(v) for v in out):
        raise ValueError("the study's seed range is unusable")
    return out


def _b123_expected_score(trial, res):
    """What the trial's score must be, from its second copy. A screen objective stores its value
    beside the result (`step1_screen`, window_optimizer.ScreenScorer); without that the objective
    is the default one, and the score is the survivor count (BidirectionalCountScorer)."""
    attrs = trial.user_attrs or {}
    return attrs["step1_screen"]["value"] if "step1_screen" in attrs else res["bidirectional_count"]


def b123_mark_study(study, first_number) -> int:
    """[B123 s313a, L-B] Make sure `study` says from which trial on its trials store run records
    (STEP1_RUN_RECORDS_FROM_ATTR), before the first record of this run. The value is the lowest of
    the one already there, `first_number` and every trial still running or waiting (a trial of
    this run may have started first). Raises when the value there is damaged or cannot be stored:
    a run that cannot mark its study runs no sieve (a lost record must never pass unseen)."""
    import optuna as _op
    have = (study.user_attrs or {}).get(STEP1_RUN_RECORDS_FROM_ATTR)
    if have is not None and not (_b123_is_int(have) and have >= 0):
        raise RuntimeError(f"[B123] study {study.study_name} has a damaged "
                           f"{STEP1_RUN_RECORDS_FROM_ATTR} ({have!r:.80}); no sieve was started")
    open_ = [t.number for t in study.get_trials(
        deepcopy=False, states=(_op.trial.TrialState.RUNNING, _op.trial.TrialState.WAITING))]
    want = min([int(first_number), *open_, *([have] if have is not None else [])])
    if want != have:
        study.set_user_attr(STEP1_RUN_RECORDS_FROM_ATTR, want)
    return want


def _b123_record_intact(r) -> None:
    """Raises unless run record `r` matches its own sha256 AND every field of its own is well formed.
    Nothing outside the record is read. A record that fails is damaged, and whom it names is not
    believed either (owner, 2026-12-10 23:55; s285a after attack s246a 2c)."""
    def counts_ok(c):
        return (isinstance(c, dict) and set(c) == set(_B123_COUNT_KEYS)
                and all(_b123_is_int(v) and v >= 0 for v in c.values()))
    if not _b123_seal_fits(r):
        raise ValueError("it does not match its own sha256")
    try:
        cfg, modes = r["config"], r.get("mode_counts")
        ok = (all(_b123_is_int(r[k]) for k in ("record_trial_number", "seed_start", "seed_count"))
              and isinstance(r["checkpoint_run_id"], str) and r["checkpoint_run_id"] != ""
              and _b123_is_run_identity(r.get("run_identity"))        # s326a, L-H
              and isinstance(r["test_both_modes"], bool) and isinstance(cfg, dict)
              and all(_b123_is_int(cfg[k]) for k in _B123_WINDOW_KEYS)
              and isinstance(cfg["sessions"], list) and cfg["sessions"]
              and all(isinstance(s, str) for s in cfg["sessions"])
              and all(b123_is_threshold(cfg[k]) for k in ("forward_threshold", "reverse_threshold"))
              and (modes is None or isinstance(modes, dict) and set(modes) <= {"constant", "variable"}
                   and all(counts_ok(c) for c in modes.values()))
              and (r.get("result_counts") is None or counts_ok(r["result_counts"]))
              and (modes is None) == ("finished_at_utc" not in r))
        if ok:
            _b123_stamp(r, "started_at_utc")
            _b123_utc(r, "utc_offset_seconds", _patch_datetime(2000, 1, 1))
            if modes is not None:
                _b123_stamp(r, "finished_at_utc")
                _b123_utc(r, "finished_utc_offset_seconds", _patch_datetime(2000, 1, 1))
    except Exception as exc:
        raise ValueError(f"it is damaged inside ({b123_error_text(exc)})") from None
    if not ok:
        raise ValueError("it is damaged inside (a field of its own is missing or malformed)")


def _b123_whole_record(trial, study_attrs) -> Dict[str, Any]:
    """The trial's run record, when it is whole and every other stored fact about the trial agrees
    with it. Raises otherwise: a damaged record is evidence of nothing, not even against its own
    trial (owner, 2026-12-10 23:55)."""
    from datetime import timedelta

    def need(ok, what):
        if not ok:
            raise ValueError(what)
    r = trial.user_attrs[STEP1_RUN_RECORD_ATTR]
    _b123_record_intact(r)                  # its own fields; below: against what is stored beside it
    cfg, counts = r["config"], r.get("mode_counts")
    _b123_times(trial)
    # and against what is stored beside it. Optuna starts a trial just before the record is made and
    # ends it after the record is finished; 1 s: a clock is corrected in small steps. The record
    # itself may show that the clock was set back during the trial: that is no damage.
    second = timedelta(seconds=1)
    need(trial.datetime_start, "the trial's start is lost")
    gap = _b123_stamp(r, "started_at_utc") - _b123_utc(r, "utc_offset_seconds", trial.datetime_start)
    need(-second <= gap <= timedelta(hours=1), "its start is not the trial's")
    need(trial.datetime_complete or trial.state.name != "COMPLETE", "the trial's end is lost")
    if counts is not None and trial.datetime_complete:
        need(_b123_utc(r, "finished_utc_offset_seconds", trial.datetime_complete)
             >= _b123_stamp(r, "finished_at_utc") - second, "the trial ends before its record does")
    need({*_B123_WINDOW_KEYS, "session_idx", "forward_threshold", "reverse_threshold"}
         <= set(trial.params or {}), "a parameter of the trial is lost")
    need(all(cfg[k] == v for k, v in _b123_outside_window(trial).items()),
         "its window is not the trial's")
    need(_b123_seed_range(study_attrs) in (
        None, (r["seed_start"], r["seed_start"] + r["seed_count"])), "its seed range is not the study's")
    for k in ("forward_threshold", "reverse_threshold"):        # the objective rounds the parameter
        need(cfg[k] == round(trial.params[k], 2),
             f"its {k} is not the trial's parameter")
    res, state = _b123_result(trial), trial.state.name
    need(res or state != "COMPLETE", "the trial's result is lost")
    if res:
        need(all(cfg[k] == res["config"][k] for k in _B123_CONFIG_KEYS),
             "its settings are not the trial's result's")
        need(all(_b123_is_int(res[k]) for k in _B123_COUNT_KEYS), "unusable counts in the result")
        need(state == "COMPLETE", f"the trial is {state} but has a result")
        need(_b123_is_int(res["iteration"]) and res["iteration"] == trial.number,
             "its trial number is not the result's")
    if counts is not None:
        need(state not in ("PRUNED", "WAITING"), f"the trial is {state} but has survivor counts")
        totals = r.get("result_counts")                         # the trial's own, sealed
        need(not res or totals == {k: res[k] for k in _B123_COUNT_KEYS},
             "the trial's totals are not the trial's result's")
        if res:                                                 # 1e-6: float32 counts
            total = sum(c["bidirectional_count"] for c in counts.values())
            need(abs(res["bidirectional_count"] - total) <= 1e-6 * total
                 and all(counts["constant"][k] == int(np.float32(res[k]))
                         for k in ("forward_count", "reverse_count") if "constant" in counts),
                 "survivor counts are not the trial's result's")
    need(not res or trial.value is not None and trial.value == _b123_expected_score(trial, res),
         "its score is not the one its objective gives")
    return r


def _b123_fits(group, r) -> Optional[bool]:
    """Does this whole run record describe the group's rows? It must have the rows' ordinal, window
    and seed range, and for every skip mode with rows left the same survivor counts. None = cannot
    tell: the rest fits, but the trial ended before its counts were stored. That can be after its
    rows reached the checkpoint. (A trial that finished without survivors stored {}.)"""
    sc = group["sidecar"]
    if ((r["record_trial_number"], r["seed_start"], r["seed_count"])
            != (group["row_trial_number"], sc["seed_start"], sc["seed_count"])
            or any(r["config"][k] != v for k, v in group["window"].items())):
        return False
    if r.get("mode_counts") is None:
        return None
    return all(r["mode_counts"].get(m) == {k: v[k] for k in _B123_COUNT_KEYS}
               for m, v in group["modes"].items())


def _b123_judge(group, trial, study_attrs, made, checkpoint_run_id, run_identity):
    """(kind, why) for one trial of one study, or None when it is not the trial named by
    `checkpoint_run_id`, the group's row number and `run_identity` (the run that the checkpoint
    says wrote these rows; s326a, L-H).

    Identity only (owner, 2026-12-11 12:11: "drop the study lookup"). A trial is the one only when
    its run record matches its own sha256 and names this checkpoint run id, this row number and
    this run identity. A record of another run under the same id and row number is not the one
    (owner, 2026-12-12 09:59: "never another run's trial").
    No window, seed range, count, score or time is used to pick or to rule out a trial.
    "hit": that record is also whole, agrees with everything else stored about the trial, fits the
    rows, and the trial had finished when the generation was made. "doubt": the record names these
    rows but one of those checks fails, or a record does not match its own sha256, so which trial
    it names cannot be read (owner, 2026-12-10 23:55: never guess past damage). A trial without a
    run record names no checkpoint and is not the one."""
    attrs = trial.user_attrs or {}
    if STEP1_RUN_RECORD_ATTR not in attrs:
        return None
    r = attrs[STEP1_RUN_RECORD_ATTR]
    try:
        _b123_record_intact(r)
    except ValueError as exc:
        return "doubt", f"its run record cannot be read: {exc}, so the rows it names are not known"
    if not _b123_is_run_identity(run_identity):
        raise ValueError("no run identity to look for")
    if (r.get("checkpoint_run_id"), r.get("record_trial_number")) != (
            checkpoint_run_id, group["row_trial_number"]):
        return None
    if r.get("run_identity") != run_identity:
        # s326a: another run's trial under the same id and row number is never taken, and while
        # it is there the id matches more than one run (owner 2026-12-12 08:25): no trial is taken
        return "doubt", (f"its run record names these rows but run {r.get('run_identity')}, not "
                         f"run {run_identity} that the checkpoint binds them to: the checkpoint "
                         f"id and row number match more than one run")
    try:
        _b123_whole_record(trial, study_attrs)
        fits, (_start, end) = _b123_fits(group, r), _b123_times(trial)
    except Exception as exc:
        return "doubt", f"its run record names these rows but is not whole ({b123_error_text(exc)})"
    if fits and end is not None and end <= made:
        return "hit", None
    return "doubt", "its run record names these rows but " + (
        "describes other rows" if fits is False else "has no stored survivor counts"
        if fits is None else "the trial had not finished when the generation was made")


def _b123_settings_of(trial, study_name, study_file_sha256) -> Dict[str, Any]:
    """The _B123_SETTING_KEYS of one study trial whose run record is whole. The counts are the ones
    the record sealed (`result_counts`), never a lone copy from elsewhere; None when it holds none."""
    rec = trial.user_attrs[STEP1_RUN_RECORD_ATTR]
    cfg = rec["config"]
    return {"trial_number": trial.number, "study_name": study_name, "score": trial.value,
            **{k: cfg[k] for k in ("sessions", "forward_threshold", "reverse_threshold")},
            # the record's own time, which its sha256 covers; Optuna's is only compared with it
            "trial_started_at": _b123_stamp(rec, "started_at_utc").isoformat(),
            "settings_study_file_sha256": study_file_sha256,
            "execution_counts": (dict(rec["result_counts"]) if trial.state.name == "COMPLETE"
                                 and isinstance(rec.get("result_counts"), dict) else None)}


def read_study_snapshot(db, want=lambda con: True):
    """(sha256, study attributes, trials, side files) of one study file, all from the same bytes;
    trials is None when `want(sqlite connection)` is false. The file itself is never opened as a
    database: its bytes and those of every SQLite side file there (journal, WAL, shared memory)
    are copied, and the copy is read. sha256 is the base file's; side files is {suffix: sha256} of
    each side file copied (s313a, Beta R2 Finding 2: a WAL can decide what the copy holds). A file
    that changes while it is copied is copied again, three times at most."""
    import hashlib
    import sqlite3
    import tempfile
    from contextlib import closing
    db = _patch_Path(db)
    for _ in range(3):
        parts = {"": db.read_bytes()}
        for suffix in _B123_STUDY_SIDECARS:
            part = db.with_name(db.name + suffix)
            if part.exists():
                parts[suffix] = part.read_bytes()
        def same(suffix):           # a side file that came or went is a change too
            part = db.with_name(db.name + suffix)
            return (part.read_bytes() if part.exists() else None) == parts.get(suffix)
        if db.read_bytes() == parts[""] and all(same(k) for k in _B123_STUDY_SIDECARS):
            break
    else:
        raise RuntimeError("the study file kept changing while it was read")
    sha = hashlib.sha256(parts[""]).hexdigest()
    sides = {k: hashlib.sha256(v).hexdigest() for k, v in parts.items() if k}
    with tempfile.TemporaryDirectory(prefix="step1_study_") as tmp:
        copy = _patch_Path(tmp) / db.name
        for suffix, data in parts.items():
            copy.with_name(copy.name + suffix).write_bytes(data)
        with closing(sqlite3.connect(copy)) as con:
            if not want(con):
                return sha, None, None, sides
        storage = optuna.storages.RDBStorage(f"sqlite:///{copy}")
        try:
            study = optuna.load_study(study_name=db.stem, storage=storage)
            return sha, study.user_attrs, study.trials, sides
        finally:
            storage.remove_session()
            storage.engine.dispose()


B123_TWO_RUNS_BOUND_ROW = "two runs bound this row number"
# s363a (owner 2026-12-14 08:13, L-J): the opening of a refusal made only by a damaged own record
B123_OWN_RECORD_UNREADABLE = "this run's own run record cannot be read"
# s370a (owner 2026-12-14 12:50, F1 fix (b)): the opening of a refusal made because the writer's
# lookup read a run record that does not match its own sha256 while a study was unreadable
B123_LOOKUP_RECORD_UNREADABLE = "a run record the lookup read cannot be read"
# s375a (owner 2026-12-14 14:53, A2 option (a)): the opening of a refusal made because the
# writer's lookup found a trial whose run record is lost (never stored, or deleted) while a study
# was unreadable
B123_LOOKUP_RECORD_LOST = "a run record the lookup looked for is lost"


def _b123_own_clash(mine, group, checkpoint_run_id, run_identity) -> Optional[str]:
    """s359a (owner 2026-12-12 16:24 item 2; attack s332a S1 option (a)). The reason to refuse the
    group's rows with NO retry, or None. `mine` are this process's own trials with a run record.
    Refused when one of them has a record that names this checkpoint id and the rows' row number
    but a run identity other than `run_identity`, the one the checkpoint's binding names: two runs
    bound this row number, and a retry by the binding's identity could later take the other run's
    trial (owner 2026-12-12 09:59: "never another run's trial"). Also refused when an own record
    does not match its own sha256 or is ill formed: which rows and which run it names cannot be
    read, so it cannot be shown not to be such a record (owner 2026-12-10 23:55: never guess past
    damage).
    s363a (owner 2026-12-14 08:13, L-J): a readable clash is named first; a refusal for a damaged
    own record alone opens with B123_OWN_RECORD_UNREADABLE, not with "two runs bound"."""
    damaged = None
    for t in mine:
        r = t.user_attrs[STEP1_RUN_RECORD_ATTR]
        try:
            _b123_record_intact(r)
        except Exception as exc:
            damaged = damaged or (
                f"{B123_OWN_RECORD_UNREADABLE}: the run record of this run's trial {t.number} "
                f"cannot be read ({b123_error_text(exc)}), so the rows and the run it names are "
                f"not known and a reader could not be kept from another run's trial; no look-up "
                f"is left to a reader")
            continue
        if ((r["checkpoint_run_id"], r["record_trial_number"])
                == (checkpoint_run_id, group["row_trial_number"])
                and r["run_identity"] != run_identity):
            return (f"{B123_TWO_RUNS_BOUND_ROW}: this run's trial {t.number} (run "
                    f"{r['run_identity']}) names checkpoint {checkpoint_run_id!r} and row number "
                    f"{group['row_trial_number']}, but the checkpoint binds them to run "
                    f"{run_identity}; no look-up is left to a reader")
    return damaged


def _b123_other_run_record(studies, group, checkpoint_run_id, run_identity) -> Optional[str]:
    """s363a (owner 2026-12-14 08:13, F1; attack s362a): a trial in the studies the writer's lookup
    read whose intact run record names `checkpoint_run_id` and the group's row number under a run
    identity other than `run_identity` (the binding's). Named as "study trial N (run R)", or None.
    Such a record is the lookup's doubt "match more than one run" (_b123_judge); while it exists a
    retry by the binding's identity could later take the other run's trial."""
    for name, _sha, _attrs, trials in studies.studies or ():
        for t in trials:
            r = (t.user_attrs or {}).get(STEP1_RUN_RECORD_ATTR)
            if r is None:
                continue
            try:
                _b123_record_intact(r)
            except Exception:
                continue
            if ((r.get("checkpoint_run_id"), r.get("record_trial_number"))
                    == (checkpoint_run_id, group["row_trial_number"])
                    and r.get("run_identity") != run_identity):
                return f"{name} trial {t.number} (run {r.get('run_identity')})"
    return None


def _b123_damaged_lookup_record(studies) -> Optional[str]:
    """s370a (owner 2026-12-14 12:50, F1 fix (b); re-attack s369a R1): the first trial in the
    studies the writer's lookup read whose run record fails its own seal (_b123_record_intact),
    whoever it seems to name, as "study trial N (why)", or None. Which checkpoint id, row number and
    run such a record names cannot be believed, so it cannot be shown not to be another run's
    record of these rows; while one is there no retry is sealed (owner rule 2026-08-06, by
    construction: it does not depend on the damaged record's fields surviving the damage)."""
    for name, _sha, _attrs, trials in studies.studies or ():
        for t in trials:
            attrs = t.user_attrs or {}
            if STEP1_RUN_RECORD_ATTR not in attrs:
                continue
            try:
                _b123_record_intact(attrs[STEP1_RUN_RECORD_ATTR])
            except Exception as exc:
                return f"{name} trial {t.number} ({b123_error_text(exc)})"
    return None


def _b123_lost_lookup_record(studies) -> Optional[str]:
    """s375a (owner 2026-12-14 14:53, A2 option (a); re-attack s373a A2): the first trial in the
    studies the writer's lookup read whose run record is lost, as the lookup itself names it
    (_B123Studies._lost_records: "study trial N: it has no run record, ..."), or None. The lookup's
    lost-record doubt is not tied to any rows (it reads no checkpoint id or row number, there being
    no record to read them from), so any lost record blocks the retry: it may be another run's
    record of these rows, and that run may be long dead, so the d4 lock would not close it."""
    for name, _sha, attrs, trials in studies.studies or ():
        lost = studies._lost_records(name, attrs, trials)
        if lost:
            return lost[0]
    return None


def _b123_own_lost_trials(trials, run_trial_numbers, record_failures,
                          record_failure_trial_numbers):
    """s379a (owner 2026-12-14, R3 option (a); re-attack s376a R3): the Optuna numbers of the
    writing run's own trials that have no run record and are not accounted for by a failed store.
    `record_failures` is keyed by row ordinal, the trials by Optuna number; the two differ (a
    resumed checkpoint continues its ordinals, a resumed study its numbers), so a failure accounts
    for a trial only through `record_failure_trial_numbers` (ordinal -> Optuna number, kept where
    the store failed). A failure whose number is not known accounts for none: every own trial
    without a record then counts as lost. A trial that is only waiting never ran a sieve."""
    numbers = {int(n) for n in run_trial_numbers}
    known = dict(record_failure_trial_numbers or {})
    failed = {known[o] for o in (record_failures or {}) if o in known}
    return sorted(t.number for t in trials
                  if t.number in numbers and STEP1_RUN_RECORD_ATTR not in (t.user_attrs or {})
                  and t.state.name != "WAITING" and t.number not in failed)


def write_published_trials_record(artifact, trials, run_trial_numbers, *, study_name,
                                  study_file_sha256=None, own_study_sidecars_sha256=None,
                                  checkpoint_run_id=None, checkpoint_dir=None,
                                  record_failures=None, output_root=".", study_attrs=None,
                                  record_failure_trial_numbers=None):
    """Write the settings file of the trials whose rows first appear in `artifact`'s generation.

    `trials` are the study's trials, `study_attrs` its attributes, `run_trial_numbers` the Optuna numbers this process ran. A
    group of rows that none of those found comes from a resumed checkpoint, whose trial may be in
    any study: it is the one whose run record names `checkpoint_run_id` and the rows' ordinal. Rows
    without exactly one proven trial are listed under `unavailable` with the reason, and so are the
    rows of a trial whose run record could not be stored (`record_failures`: ordinal -> reason,
    `record_failure_trial_numbers`: ordinal -> its Optuna number; s379a): a
    reader must not look again for what the writer, who knew more, could not prove. The exception
    is a study that could not be read just now: `retry_checkpoint_run_id` lets a reader look
    again, by that checkpoint only.
    s326a (L-H): a trial is the rows' own only when its record also names the run identity that
    the checkpoint's binding of that row number names (`checkpoint_dir`, read_row_run_bindings);
    rows without a usable binding are unavailable, and a retry names the run identity too
    (`retry_run_identity`), so that a reader applies the same rule.
    Both the file and the record of its sha256 are written whole: temporary file, fsync, rename.
    Returns the path."""
    import hashlib
    from utils import run_finalizer as rf
    found = _b123_row_groups(output_root)
    if found is None or found[0]["generation_id"] != artifact.generation_id:
        raise RuntimeError(f"generation {artifact.generation_id} is not the current one")
    failures = dict(record_failures or {})
    mine = [t for t in trials if t.number in set(run_trial_numbers)
            and STEP1_RUN_RECORD_ATTR in (t.user_attrs or {})]
    row_runs = read_row_run_bindings(checkpoint_dir, checkpoint_run_id)

    def ran_here(group, trial, run_identity):
        """s313a (L-B), s326a (L-H): by identity first. The record must name this run's checkpoint
        id, the rows' row number and the run the checkpoint binds them to; only then do the rows'
        window, seed range and counts have to fit."""
        try:
            r = _b123_whole_record(trial, study_attrs)
            return ((r["checkpoint_run_id"], r["record_trial_number"], r["run_identity"])
                    == (checkpoint_run_id, group["row_trial_number"], run_identity)
                    and _b123_fits(group, r) is True)
        except Exception:               # the lookup below names the damaged record
            return False
    groups = [g for g in found[2] if g["age"] == 0]
    # s313a (L-B): this run's own trials without a record are accounted for by record_failures,
    # and their row numbers are this run's; they are not the trial of a resumed checkpoint's rows.
    # s379a (R3 option (a)): only those that record_failures accounts for; an own trial whose
    # record is simply gone (stored, then deleted) counts as lost, as another run's would (A2)
    own_lost = _b123_own_lost_trials(trials, run_trial_numbers, failures,
                                     record_failure_trial_numbers)
    studies, entries, refused = _B123Studies(own=(
        study_name, set(run_trial_numbers) - set(own_lost))), [], []
    for g in groups:
        settings, why, retry = None, failures.get(g["row_trial_number"]), None
        run = row_runs.get(g["row_trial_number"])
        if why is None and checkpoint_run_id is not None and not _b123_is_run_identity(run):
            why = run if isinstance(run, str) else (
                f"the checkpoint holds no record of the run that wrote the rows of row number "
                f"{g['row_trial_number']}, so no trial is proven to be theirs")
        if why is None:
            match = [t for t in mine if ran_here(g, t, run)]
            if len(match) == 1:
                settings = _b123_settings_of(match[0], study_name, study_file_sha256)
            elif match:
                why = f"{len(match)} trials of this run name these rows"
            elif checkpoint_run_id is None:
                why = "no trial of this run fits, and no checkpoint run id is known"
            elif (clash := _b123_own_clash(mine, g, checkpoint_run_id, run)) is not None:
                # s359a (owner 2026-12-12 16:24 item 2): refused with NO retry, so that a reader
                # can never look up the other run's identity later (attack s332a S1)
                why = clash
            else:
                settings, why = studies.settings(g, checkpoint_run_id, run)
                retry = checkpoint_run_id if studies.unreadable else None
                if retry is not None and (
                        other := _b123_other_run_record(studies, g, checkpoint_run_id, run)):
                    # s363a (owner 2026-12-14 08:13, F1): the lookup read a record of another
                    # run under this id and row number; a retry by the binding's identity could
                    # later take that run's trial, so no retry is sealed
                    retry, why = None, (
                        f"{B123_TWO_RUNS_BOUND_ROW}: {other} names checkpoint "
                        f"{checkpoint_run_id!r} and row number {g['row_trial_number']}, but the "
                        f"checkpoint binds them to run {run}; no look-up is left to a reader; {why}")
                elif retry is not None and (
                        damaged := _b123_damaged_lookup_record(studies)):
                    # s370a (owner 2026-12-14 12:50, F1 fix (b)): any "cannot be read" doubt in
                    # the lookup blocks the retry: a damaged record may be another run's record of
                    # these rows, and a retry by the binding's identity could later take that
                    # run's trial once the record and the unreadable study are gone
                    retry, why = None, (
                        f"{B123_LOOKUP_RECORD_UNREADABLE}: {damaged}, so the checkpoint id, row "
                        f"number and run it names are not known and it cannot be shown not to be "
                        f"another run's record of these rows; no look-up is left to a reader; {why}")
                elif retry is not None and own_lost:
                    # s379a (owner 2026-12-14, R3 option (a)): this run's own trial has no run
                    # record and no failed store accounts for it: its record is lost, as in A2
                    retry, why = None, (
                        f"{B123_LOOKUP_RECORD_LOST}: this run's own {study_name} trial "
                        f"{own_lost[0]} has no run record and no failed store accounts for it, so "
                        f"its record was lost after it was stored; which checkpoint id, row number "
                        f"and run it named is not known, so it cannot be shown not to be another "
                        f"run's record of these rows; no look-up is left to a reader; {why}")
                elif retry is not None and (lost := _b123_lost_lookup_record(studies)):
                    # s375a (owner 2026-12-14 14:53, A2 option (a)): a lost record blocks the
                    # retry like a damaged one; it is not tied to these rows, so any lost record
                    retry, why = None, (
                        f"{B123_LOOKUP_RECORD_LOST}: {lost}; which checkpoint id, row number and "
                        f"run its record named is not known, so it cannot be shown not to be "
                        f"another run's record of these rows; no look-up is left to a reader; {why}")
        row = {"row_trial_number": g["row_trial_number"], **g["window"]}
        if settings is not None:
            entries.append({**row, **settings})
        else:
            refused.append({**row, "reason": why, "retry_checkpoint_run_id": retry,
                            "retry_run_identity": run if retry is not None else None})
    data = _patch_json.dumps({
        "schema": PUBLISHED_TRIALS_SCHEMA, "generation_id": artifact.generation_id,
        "artifact_sha256": artifact.artifact_sha256, "sidecar_sha256": artifact.sidecar_sha256,
        "trials": entries, "unavailable": refused,
        # every trial of this run whose record could not be stored, also one without rows here
        "run_record_failures": {str(k): v for k, v in sorted(failures.items())},
        # every study file read to prove that a match is the only one, with every SQLite side
        # file copied beside it (s313a, Beta R2 Finding 2); null = no lookup
        "lookup_study_files_sha256": studies.sha256,
        # the run's own study file and its copied side files, read for this run's trials
        "own_study_files_sha256": (None if study_file_sha256 is None else {
            f"{study_name}.db": study_file_sha256,
            **{f"{study_name}.db{k}": v for k, v in sorted((own_study_sidecars_sha256 or {}).items())}}),
        }, indent=2).encode("utf-8")
    path, sha_path = _b123_settings_paths(output_root, artifact.generation_id)
    sha_line = f"{hashlib.sha256(data).hexdigest()}  {path.name}\n".encode("ascii")
    # [B123 d4, s557a; s552b GAP-3] the self-check right before the pair is written: the caller's
    # check (WOIF) comes before the study snapshot read above. No run folder: no check.
    from utils.checkpoint_folder_lock import guard_run_write as _d4_guard_p
    _d4_guard_p("published-trial settings file")
    for target, payload in ((path, data), (sha_path, sha_line)):
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        rf._write_and_fsync_bytes(tmp, payload)
        tmp.rename(target)
        rf._fsync_dir(target.parent)
    return path


def _b123_checked_settings(entry) -> Dict[str, Any]:
    """The _B123_SETTING_KEYS of one settings-file entry; raises when one is absent, ill-typed or
    impossible."""
    ok = {
        "trial_number": lambda v: _b123_is_int(v) and v >= 0,
        "study_name": lambda v: isinstance(v, str) and v,
        "score": lambda v: v is None or _b123_is_int(v) or (isinstance(v, float) and np.isfinite(v)),
        "sessions": lambda v: isinstance(v, list) and v and all(isinstance(x, str) for x in v),
        "forward_threshold": b123_is_threshold, "reverse_threshold": b123_is_threshold,
        "trial_started_at": lambda v: _b123_stamp(entry, "trial_started_at"),
        "settings_study_file_sha256": lambda v: v is None or (
            isinstance(v, str) and len(v) == 64 and set(v) <= set("0123456789abcdef")),
        "execution_counts": lambda v: v is None or (
            isinstance(v, dict) and set(v) == set(_B123_COUNT_KEYS)
            and all(_b123_is_int(x) and x >= 0 for x in v.values())),
    }
    bad = [k for k in _B123_SETTING_KEYS if k not in entry or not ok[k](entry[k])]
    if bad:
        raise ValueError(f"settings file entry has no usable {', '.join(bad)}")
    return {k: entry[k] for k in _B123_SETTING_KEYS}


def _b123_is_there(path) -> bool:
    """False only when nothing has this name. A folder that is a link to nowhere counts as there,
    and one that is a file raises: both are damage, not absence."""
    try:
        path.lstat()
    except FileNotFoundError:
        return path.parent.is_symlink() and not path.parent.exists()
    return True


def _b123_settings_from_file(output_root, group):
    """(settings, sha256, None); (None, sha256, its `unavailable` entry) when the file says that the
    settings of these rows could not be proven; (None, None, why the file was not used), which is
    _B123_NO_SETTINGS_FILE only when there is neither a file nor a record of its sha256. A digest
    without its file: the file is lost. A file without a digest (the writer was killed between its
    two writes) is not proven intact. Never raises."""
    import hashlib
    sc = group["sidecar"]
    path, sha_path = _b123_settings_paths(output_root, sc["generation_id"])
    try:
        if not _b123_is_there(path):
            if not _b123_is_there(sha_path):
                return None, None, _B123_NO_SETTINGS_FILE
            raise ValueError("the file is gone, but the record of its sha256 is still there")
        if not path.is_file():
            raise ValueError("settings file is not a regular file")
        raw = path.read_bytes()
        if not sha_path.is_file():
            raise ValueError("no sha256 was recorded for the settings file")
        recorded, actual = sha_path.read_text().split()[:1], hashlib.sha256(raw).hexdigest()
        if recorded != [actual]:
            raise ValueError(f"settings file has sha256 {actual}, recorded at write time: "
                             f"{recorded[0] if recorded else 'nothing'}")
        rec = _patch_json.loads(raw)
        if rec["schema"] != PUBLISHED_TRIALS_SCHEMA:
            raise ValueError(f"settings file has schema {rec['schema']!r}")
        if ((rec["generation_id"], rec["artifact_sha256"], rec["sidecar_sha256"])
                != (sc["generation_id"], sc["artifact_sha256"], group["sidecar_sha256"])):
            raise ValueError("settings file is for another generation")
        want = {"row_trial_number": group["row_trial_number"], **group["window"]}
        refused = [r for r in rec["unavailable"] if all(r[k] == v for k, v in want.items())]
        hits = [r for r in rec["trials"] if all(r[k] == v for k, v in want.items())] + refused
        if len(hits) != 1:
            raise ValueError("settings file has no entry for these rows" if not hits
                             else f"settings file has {len(hits)} entries for these rows")
        settings = None if refused else _b123_checked_settings(hits[0])
        if set(rec) != _B123_FILE_KEYS or set(hits[0]) != {*want, *(
                ("reason", "retry_checkpoint_run_id", "retry_run_identity") if refused
                else _B123_SETTING_KEYS)}:
            raise ValueError("settings file has missing or unknown fields")
        if refused:
            retry = refused[0]["retry_checkpoint_run_id"]
            if not (isinstance(refused[0]["reason"], str)
                    and isinstance(retry, (str, type(None)))
                    and (_b123_is_run_identity(refused[0]["retry_run_identity"])
                         if retry is not None else refused[0]["retry_run_identity"] is None)):
                raise ValueError("settings file has a malformed unavailable entry")
            return None, actual, refused[0]
        if str(group["row_trial_number"]) in rec["run_record_failures"]:
            raise ValueError("settings file has settings for a trial whose run record it calls lost")
        return settings, actual, None
    except Exception as exc:        # a side file never fails a run (attack s187b, break 1)
        return None, None, b123_error_text(exc)


class _B123Studies:
    """The studies on disk, read once and only when the rows of a known checkpoint run id must be
    found: by the writer, for rows that a resumed checkpoint brought in, and by a reader that the
    settings file asks to look again (`retry_checkpoint_run_id`). Never without that id.

    `unreadable` names the studies that could not be read: while there is one, no match is
    proven. `sha256` has the digest of every study file read, and of every SQLite side file copied
    with it, by file name (None: no lookup). `own` = (study name, Optuna numbers) of the trials the
    writing run itself ran: their row numbers are its own, so they are not looked at as the trial
    of a resumed checkpoint's rows (s313a)."""

    def __init__(self, own=None):
        self.studies, self.unreadable, self.sha256 = None, [], None
        self.own = own or (None, set())

    @staticmethod
    def _wanted(con):
        """Only a study with a run record, or one that says its trials store run records
        (STEP1_RUN_RECORDS_FROM_ATTR; s313a, L-B), can hold the trial that a checkpoint run id
        names, or the trial of those rows whose record was lost."""
        return (con.execute("SELECT 1 FROM trial_user_attributes WHERE key = ? LIMIT 1",
                            (STEP1_RUN_RECORD_ATTR,)).fetchone() is not None
                or con.execute("SELECT 1 FROM study_user_attributes WHERE key = ? LIMIT 1",
                               (STEP1_RUN_RECORDS_FROM_ATTR,)).fetchone() is not None)

    def _load(self):
        self.studies, self.sha256 = [], {}
        for db in sorted((_patch_Path(_OPTUNA_STORAGE_BASE) / "optuna_studies").glob("*.db")):
            try:
                sha, attrs, trials, sides = read_study_snapshot(db, self._wanted)
                self.sha256[db.name] = sha
                self.sha256.update({db.name + k: v for k, v in sorted(sides.items())})
                if trials is not None:
                    self.studies.append((db.stem, sha, attrs, trials))
            except Exception as exc:
                self.unreadable.append(f"{db.name} unreadable ({type(exc).__name__})")

    def _lost_records(self, name, attrs, trials):
        """s313a (L-B): the trials of one study whose run record is not there although the study
        says its trials store one. Each may be the trial of the rows asked about: its record would
        name them or not, and it is gone (owner, 2026-12-12 08:25: "when the run's own record is
        missing ... the settings read unavailable"). A study with run records that does not say
        from when, or says it in a damaged way, is taken to have stored them from its first trial.
        A trial that is only waiting never ran a sieve."""
        start = (attrs or {}).get(STEP1_RUN_RECORDS_FROM_ATTR)
        if not (_b123_is_int(start) and start >= 0):
            start = 0
        own_name, own_numbers = self.own
        return [f"{name} trial {t.number}: it has no run record, but its study stores one for "
                f"every trial from {start} on, so it may be the trial of these rows whose record "
                f"was lost" for t in trials
                if t.number >= start and STEP1_RUN_RECORD_ATTR not in (t.user_attrs or {})
                and t.state.name != "WAITING"
                and not (name == own_name and t.number in own_numbers)]

    def settings(self, group, checkpoint_run_id, run_identity):
        """(settings, None), or (None, why not). Never raises. s326a (L-H): the trial must also be
        of `run_identity`, the run the checkpoint binds the rows to; without one nothing is looked up.

        Used only when exactly one trial of all studies is a hit (_b123_judge), none is a doubt,
        no trial has lost its run record (s313a, L-B) and every study could be read. Two hits are
        not chosen between; a hit beside an unreadable study, a doubt or a lost record is
        unproven: a trial is never taken from another run by its row number alone."""
        try:
            if not (isinstance(checkpoint_run_id, str) and checkpoint_run_id):
                raise ValueError("no checkpoint run id")
            if not _b123_is_run_identity(run_identity):
                raise ValueError("no run identity of the rows")
            if self.studies is None:
                self._load()
            made = _patch_datetime.fromisoformat(
                group["sidecar"]["created_at"].replace("Z", "+00:00"))
            hits, doubts = [], []
            for name, sha, attrs, trials in self.studies:
                for t in trials:
                    kind, why = (_b123_judge(group, t, attrs, made, checkpoint_run_id,
                                             run_identity) or (None, None))
                    if kind == "hit":
                        hits.append((t, name, sha))
                    elif kind:
                        doubts.append(f"{name} trial {t.number}: {why}")
                doubts += self._lost_records(name, attrs, trials)
            if len(hits) == 1 and not self.unreadable and not doubts:
                return _b123_checked_settings(_b123_settings_of(*hits[0])), None
            why = (f"whole run records naming checkpoint {checkpoint_run_id}, row number "
                   f"{group['row_trial_number']} and run {run_identity} in the studies on disk: "
                   f"{len(hits)}")
            return None, "; ".join([why, *doubts, *self.unreadable])
        except Exception as exc:
            return None, f"studies not usable ({b123_error_text(exc)})"


def _b123_counts(group, trial_counts) -> Dict[str, Any]:
    """What the trial that found the group's rows counted when it ran: bidirectional is the sum
    over its skip modes, forward/reverse are the constant-skip ones, as in TestResult.

    A row holds the counts of its own skip mode. A generation keeps one row per seed, so a mode can
    have no row left: its counts are then unknown from the rows, and may be zero or not. Only then
    the proven trial's own totals are used; without them the field is null."""
    modes = group["modes"]
    lost = [m for m in group["sidecar"]["skip_modes_executed"] if m not in modes]
    total = sum(v["bidirectional_count"] for v in modes.values())
    out = {k: modes["constant"][k] if "constant" in modes else None
           for k in ("forward_count", "reverse_count")}
    out["bidirectional_count"] = None if lost else total
    source, reason = "published_rows", None
    if None in out.values():
        if trial_counts and trial_counts["bidirectional_count"] >= total * (1 - 1e-6):
            out.update({k: trial_counts[k] for k, v in out.items() if v is None})
            source = "trial_record"
        else:
            source = "unavailable"
            reason = (f"no published row of skip mode {', '.join(lost)} is left to read its counts "
                      f"from, and the trial's own totals are not available")
    return {**out, "counts_source": source, "counts_unavailable_reason": reason}


def _b123_newest_first(aged_entries):
    """What "newest" means in `published_trials`: LAST PUBLISHED (owner, 2026-12-10 08:57: a run
    is not on the record until it is published). `aged_entries` are (age, entry), age 0 = current
    generation. Within one generation the higher row ordinal is the later trial: a resumed
    checkpoint continues the ordinals it recovered. The ordinal comes from the rows. The Optuna
    number is never used: it means nothing across studies and comes from a side file."""
    return [e for _age, e in sorted(
        aged_entries, key=lambda e: (e[0], -e[1]["row_trial_number"]))]


def describe_published_generation(output_root=".") -> Dict[str, Any]:
    """The published-generation fields of optimal_window_config.json, read from disk.

    `published_trials` is newest first and empty when nothing is published or the published
    generation holds no survivors. `settings_source` says where an entry's _B123_SETTING_KEYS
    come from: "settings_file" (its sha256 checked), "study" (only when the file says that a study
    could not be read when it was written, and names the checkpoint run id to look for again; the
    trial is then found by that id and its row number alone, `settings_file_problem` says so) or
    "unavailable" (the keys are null and `settings_unavailable_reason` says why). With no settings
    file and no record of its sha256 the entry is "unavailable": a reader knows no checkpoint run
    id, and the studies are not searched (owner, 2026-12-11 12:11). A settings file that is lost or
    cannot be proven intact is "unavailable" too. `settings_study_file_sha256` is the digest of the
    study file the settings were read from, now or by the writer of the settings file.
    `settings_record_sha256` is the digest of the settings file the entry used, also when that
    file asked for the look-up again; `settings_lookup_study_files_sha256` maps every study file
    (and SQLite side file) read in that look-up to its digest, null when nothing was looked up
    (s313a, Beta R2 Finding 2). A trial is never taken from another run by its row number: a
    look-up is unproven while any study holds a trial whose run record was lost (s313a, L-B).
    s326a (L-H): the look-up takes only the trial whose sealed record names the run identity that
    the writer's checkpoint bound the rows to (`retry_run_identity`); a removed study, or one put
    back from an older copy, cannot supply it, and another run's record under the same checkpoint
    id and row number makes the look-up unproven.
    `rows_in_published_generation` and `rows_by_skip_mode` count the rows that are left;
    `forward_count`, `reverse_count` and `bidirectional_count` are what the trial counted when it
    ran (_b123_counts; see `counts_source`). Everything else comes from the generation. Only a
    damaged generation raises, never a settings file or a study."""
    found = _b123_row_groups(output_root)
    if found is None:
        return {"published_generation_id": None, "published_artifact_sha256": None,
                "published_sidecar_sha256": None, "published_trials": []}
    tip, tip_sha, groups = found
    studies, out = _B123Studies(), []
    for g in groups:
        sc = g["sidecar"]
        settings, file_sha, problem = _b123_settings_from_file(output_root, g)
        source, reason, looked_up = "settings_file", None, None
        if settings is None and file_sha is not None:       # the writer could not prove them
            refusal, problem = problem, None
            reason, retry = refusal["reason"], refusal["retry_checkpoint_run_id"]
            if retry is not None:
                # s326a (L-H): the same rule as the writer: the trial of the run that the writer's
                # checkpoint bound the rows to, never another run's under the same id and row number
                settings, why = studies.settings(g, retry, refusal["retry_run_identity"])
                # s313a (Beta R2 Finding 2): every study file read to prove the match the only
                # one, and the digest of the settings file that asked for the look-up, are kept
                looked_up = dict(studies.sha256) if studies.sha256 is not None else None
                if settings is None:
                    reason += f"; looked up again: {why}"
                else:
                    source, reason = "study", None
                    problem = f"written while a study was unreadable: {refusal['reason']}"
        elif settings is None and problem != _B123_NO_SETTINGS_FILE:    # damaged: no guess
            reason = f"the settings file is damaged: {problem}"
        elif settings is None:                              # nothing to go by: no look-alike
            reason = ("there is no settings file and no record of its sha256, and no checkpoint "
                      "run id is known: the studies are not searched")
        if settings is None:
            settings, source = dict.fromkeys(_B123_SETTING_KEYS), "unavailable"
        trial_counts = settings.pop("execution_counts")
        out.append((g["age"], {
            **settings, "row_trial_number": g["row_trial_number"],
            "run_id": sc["run_id"],     # [B161] the run that published this generation
            "generation_id": sc["generation_id"], "generation_created_at": sc["created_at"],
            "generation_artifact_sha256": sc["artifact_sha256"],
            "rows_in_published_generation": g["rows"],
            "rows_by_skip_mode": {m: v["rows"] for m, v in g["modes"].items()},
            "seed_start": sc["seed_start"], "seed_count": sc["seed_count"],
            "test_both_modes": len(sc["skip_modes_executed"]) > 1,
            **g["window"],
            **_b123_counts(g, trial_counts),
            "settings_source": source, "settings_record_sha256": file_sha,
            "settings_lookup_study_files_sha256": looked_up,
            "settings_file_problem": problem,
            "settings_unavailable_reason": reason,
        }))
    return {"published_generation_id": tip["generation_id"],
            "published_artifact_sha256": tip["artifact_sha256"],
            "published_sidecar_sha256": tip_sha, "published_trials": _b123_newest_first(out)}


def published_window_fields(published: Dict[str, Any]) -> Dict[str, Any]:
    """Top-level window fields of the newest contributing trial; {} when none contributed."""
    if not published["published_trials"]:
        return {}
    newest = published["published_trials"][0]
    return {**{k: newest[k] for k in _B123_WINDOW_KEYS + ("sessions",) + _B123_COUNT_KEYS},
            "seed_count": newest["seed_count"], "test_both_modes": newest["test_both_modes"],
            "optimization_score": newest["score"]}


def _b123_provisional_fields() -> Dict[str, Any]:
    """What the study body's provisional writes add: the generation on disk when the study
    starts. The study itself publishes nothing, so nothing here can name one of its trials."""
    try:
        published = describe_published_generation()
    except Exception as exc:        # the finalizer refuses a bad prior; this file only says so
        return {"window_fields_describe": "best_trial_of_study_not_published",
                "this_run_contributed_survivors": False,
                "published_generation_error": b123_error_text(exc)}
    fields = published_window_fields(published)
    if fields:
        newest = published["published_trials"][0]
        fields.update({k: newest[k] for k in ("forward_threshold", "reverse_threshold")})
    return {**fields, **published, "this_run_contributed_survivors": False,
            "window_fields_describe": ("newest_published_trial" if fields
                                       else "best_trial_of_study_not_published")}


# ============================================================================
# INCREMENTAL OUTPUT CALLBACK (Patch 2026-01-18)
# ============================================================================

def create_incremental_save_callback(
    output_config_path: str = "optimal_window_config.json",
    output_survivors_path: str = "bidirectional_survivors.json",
    total_trials: int = 50,
    trial_history_context: dict = None,  # [S140b]
    survivor_accumulator: dict = None,   # [S149] per-trial NPZ checkpoint
    sampler_record: dict = None,         # [STEP1 SAMPLER] fix pass 2, Beta R1 Q3
    baseline_trial_numbers=None,         # [Q1 s132a] finished trials before this run
):
    """
    Optuna callback that saves best-so-far results after each trial.
    Ensures crash recovery and WATCHER visibility.
    [S140b] Writes per-trial data to step1_trial_history when context provided.

    [Q1 s132a, Beta X-STEP1-RESUME R1 Q1] `completed_trials` and `total_trials`
    share ONE scope: this run. `total_trials` is this run's budget of NEW trial
    attempts (s120a option i); `completed_trials` counts the COMPLETE trials this
    run produced and `attempted_trials` every finished trial it produced (a
    PRUNED attempt uses a slot without completing). The study-wide figures are
    labelled separately: `study_completed_trials` (cumulative COMPLETE) and
    `study_finished_trials_before_run`. `baseline_trial_numbers` is the set of
    trial numbers already FINISHED when this run started; None = a fresh study
    (every finished trial is this run's)."""
    _baseline = frozenset(baseline_trial_numbers or ())
    _published_fields = _b123_provisional_fields()   # [B123] read once: no trial changes it

    def save_best_so_far(study, trial):
        # [B123 d4, s414a P1] the trial-end writes (optimal_window_config.json, the forced flush,
        # bidirectional_survivors.json, the trial history) happen only while the run still holds
        # its checkpoint folder; else the process ends here, non-zero (no run folder: no check)
        from utils.checkpoint_folder_lock import guard_run_write as _d4_guard
        _d4_guard("trial-end optimal_window_config.json")
        _run_finished = [t for t in study.trials
                         if t.number not in _baseline and t.state.is_finished()]
        completed = sum(1 for t in _run_finished if t.state.name == "COMPLETE")
        
        progress = {
            "status": "in_progress",
            "trial_count_scope": "this_run",
            "completed_trials": completed,
            "attempted_trials": len(_run_finished),
            "total_trials": total_trials,
            "study_completed_trials": sum(
                1 for t in study.trials if t.state.name == "COMPLETE"),
            "study_finished_trials_before_run": len(_baseline),
            "last_updated": _patch_datetime.now().isoformat(),
            "last_trial_number": trial.number,
            "last_trial_value": trial.value,
            "latest_trial": latest_trial_record(trial),   # [B123]
        }
        
        # [S145-R1] Guard against ValueError when all trials are pruned
        # Optuna raises ValueError (not returns None) when no completed trials exist
        try:
            _best_trial_exists = study.best_trial is not None
        except ValueError:
            _best_trial_exists = False
        if _best_trial_exists:
            best_params = study.best_params or {}
            best_config = {
                **progress,
                "best_trial_number": study.best_trial.number,
                "best_value": study.best_value,
                "best_bidirectional_count": int(study.best_value) if study.best_value and study.best_value > 0 else 0,
                "best_params": best_params,
                "window_size": best_params.get("window_size"),
                "offset": best_params.get("offset"),
                "skip_min": best_params.get("skip_min"),
                "skip_max": best_params.get("skip_max"),
                "forward_threshold": best_params.get("forward_threshold"),
                "reverse_threshold": best_params.get("reverse_threshold"),
                **_published_fields,   # [B123] the generation on disk wins over the study's best
            }
            # [STEP1 SAMPLER] fix pass 2 (Beta R1 Q3): under the random control every
            # provisional write carries the verified sampler record; None (default) adds nothing
            if sampler_record is not None:
                best_config["step1_sampler"] = sampler_record
            
            # Atomic write
            temp_path = _patch_Path(output_config_path).with_suffix(".tmp")
            with open(temp_path, "w") as f:
                _patch_json.dump(best_config, f, indent=2)
            temp_path.rename(output_config_path)
            
            print(f"[SAVE] Trial {trial.number}: config saved (best={study.best_value:.0f} @ trial {study.best_trial.number})")

            # [B39 2026-12-06] The [S149] per-trial NPZ write that stood here is removed. It wrote
            # bidirectional_survivors_all.npz and bidirectional_survivors_binary.npz into the process cwd. Since
            # D3.5 those two names are compatibility symlinks owned by the finalizer (utils/run_finalizer.py
            # _bootstrap_root_aliases): the write replaced the aliases with regular files and the finalizer
            # stopped Step 1 with PublicationError (TODO B39; run06r2_20261206). Gemini X-B39-S149 R1 (owner
            # 2026-12-06 16:20, 16:37 'proceed'). The records reach the finalizer through
            # _checkpoint_finalizer_input at the end of Step 1.
            #
            # [B107 2026-12-07] Crash protection for the tail the threshold-gated D6 flush leaves in memory
            # (fewer than PRNG_FLUSH_EVERY new records): the trial-end callback FORCES the same flush path again,
            # a second ATTEMPT after the objective's own (TODO B107; Q5 s132a: durable only after a successful
            # validated write, recorded by _record_checkpoint_durability). The flush is non-fatal by contract
            # — on any failure every record stays in memory for the finalizer — and with nothing pending it
            # writes nothing. The import is lazy because this module is itself imported by the integration; the
            # callback runs long after every module has loaded, so no import cycle exists.
            if survivor_accumulator is not None:
                from window_optimizer_integration_final import _flush_npz_incremental
                _flush_npz_incremental(survivor_accumulator,
                                       label=f"trial-end-{trial.number}", force=True)
                # [Q5 s132a] a retry that succeeds here empties the study's undurable list
                _record_checkpoint_durability(study, trial, survivor_accumulator,
                                              at_objective_end=False)
            
            # Save survivors if this trial stored them and is the new best
            if trial.number == study.best_trial.number:
                survivors = trial.user_attrs.get("bidirectional_survivors")
                if survivors and len(survivors) > 0:
                    _d4_guard("trial-end bidirectional_survivors.json")   # [s414a P1]
                    temp_surv = _patch_Path(output_survivors_path).with_suffix(".tmp")
                    with open(temp_surv, "w") as f:
                        _patch_json.dump(survivors, f)
                    temp_surv.rename(output_survivors_path)
                    print(f"[SAVE] Trial {trial.number}: {len(survivors)} survivors saved")
        else:
            progress.update(_published_fields)   # [B123]
            progress["note"] = "No successful trials yet"
            if sampler_record is not None:      # [STEP1 SAMPLER] fix pass 2, Beta R1 Q3
                progress["step1_sampler"] = sampler_record
            temp_path = _patch_Path(output_config_path).with_suffix(".tmp")
            with open(temp_path, "w") as f:
                _patch_json.dump(progress, f, indent=2)
            temp_path.rename(output_config_path)

        # [S140b] per-trial history write
        # [S142] Skip when n_parallel>1 — _worker_obj owns writes with correct session strings.
        # If we write here too, INSERT OR IGNORE silently blocks the NP2 write (same PK, NULL session).
        if trial_history_context and not trial_history_context.get('n_parallel_gt1'):
            # [s414a P1] outside the try below: its `except Exception` must not decide this
            _d4_guard("trial-end trial history (prng_analysis.db)")
            try:
                from database_system import DistributedPRNGDatabase as _DBTH
                _db_th = _DBTH()
                _params = trial.params if trial.params else {}
                _score  = trial.value if trial.value is not None else 0.0
                _pruned = trial.state.name == 'PRUNED'
                # [S166-ACCUM] Use count attr — full list may not be stored at scale
                _bidi   = trial.user_attrs.get('bidirectional_count',
                          len(trial.user_attrs.get('bidirectional_survivors', [])))
                _db_th.write_step1_trial(
                    run_id=trial_history_context.get('run_id','unknown'),
                    study_name=trial_history_context.get('study_name','unknown'),
                    trial_number=trial.number,
                    prng_type=trial_history_context.get('prng_type','java_lcg'),
                    seed_range_start=trial_history_context.get('seed_start',0),
                    seed_range_end=trial_history_context.get('seed_end',0),
                    params=_params,
                    trial_score=_score,
                    forward_survivors=trial.user_attrs.get('forward_count',0),
                    reverse_survivors=trial.user_attrs.get('reverse_count',0),
                    bidirectional_survivors=_bidi,
                    pruned=_pruned)
            except Exception as _e_th:
                print(f"   [TRIAL_HISTORY] write failed (non-fatal): {_e_th}")
    
    return save_best_so_far


def finalize_incremental_output(study, output_config_path: str = "optimal_window_config.json",
                                expected_sampler_record: dict = None):
    """Mark output as complete after study.optimize() finishes.

    [STEP1 SAMPLER] fix pass 2 (Beta R1 Q3), fix pass 3 (attack s92x #9): with
    expected_sampler_record (the random control, called by run_bayesian_optimization (hop 2) only
    after the validated final config was written) the file is marked complete only if it carries
    exactly that record; otherwise Step1SamplerError and the file is left as it was (not
    complete). None (every default call) behaves as before."""
    config_path = _patch_Path(output_config_path)
    if not config_path.exists():
        return
    
    with open(config_path, "r") as f:
        config = _patch_json.load(f)
    if expected_sampler_record is not None:
        from utils.step1_sampler import check_provisional_file as _s1s_check_prov
        _s1s_check_prov(config, expected_sampler_record, output_config_path)
    
    config["status"] = "complete"
    config["completed_at"] = _patch_datetime.now().isoformat()
    
    if expected_sampler_record is None:
        with open(config_path, "w") as f:
            _patch_json.dump(config, f, indent=2)
    else:
        # [STEP1 SAMPLER] fix pass 5 (Beta X-RANDOM-SCREEN R2 Finding 1): the random control
        # marks the provisional file complete by an atomic replace: a temp file in the same
        # folder, fsync, os.replace. A failed write leaves the earlier valid in_progress file
        # and no temp file. The default branch above is unchanged.
        _s1s_atomic_json(config_path, config)
    
    print(f"[SAVE] Finalized {output_config_path} (status=complete)")


def _s1s_atomic_json(config_path, config):
    """Write `config` as JSON to `config_path` atomically (temp file in the same folder, fsync,
    os.replace), keeping the existing file's permission bits. On any failure the temp file is
    removed and the original file is untouched. Used only by the random control's finalize."""
    import tempfile as _tf
    import stat as _st
    _dir = str(config_path.parent) or "."
    fd, tmp = _tf.mkstemp(prefix=config_path.name + ".", suffix=".s1s.tmp", dir=_dir)
    try:
        with _storage_os.fdopen(fd, "w") as f:
            _patch_json.dump(config, f, indent=2)
            f.flush()
            _storage_os.fsync(f.fileno())
        try:
            _storage_os.chmod(tmp, _st.S_IMODE(_storage_os.stat(config_path).st_mode))
        except FileNotFoundError:
            pass
        _storage_os.replace(tmp, config_path)
    except BaseException:
        try:
            _storage_os.unlink(tmp)
        except OSError:
            pass
        raise


# ============================================================================
# OPTUNA-BASED BAYESIAN OPTIMIZATION (PREFERRED)
# ============================================================================

class OptunaBayesianSearch:
    """Optuna-driven window search.

    [S184 bounded Phase 6 §4 — SAMPLER-NEUTRAL CORE]
    ------------------------------------------------
    This class used to construct a `TPESampler` in the middle of its own search
    body, so "run an Optuna study over this search space" and "use TPE" were the
    same statement and could not be separated. Team Beta's direction for the
    RandomSampler control arm was explicit: do NOT route every sampler through a
    permanently *Bayesian*-named entrypoint, because a RandomSampler run that
    reports itself as `strategy: optuna_bayesian` is a mislabelled record, not a
    control.

    So the study body now lives in `run_optimization(..., sampler,
    sampler_metadata)`, which is sampler-agnostic and names nothing after TPE.
    `search()` is a thin TPE entrypoint over it, unchanged in signature and
    behaviour; `OptunaRandomSearch.search()` is the equally thin RandomSampler
    entrypoint. EVERYTHING ELSE — search space, objective wrapper, warm start,
    pruning, storage, incremental save, telemetry, result shape — is shared by
    construction, which is what makes the two arms comparable at all.

    This also closes the two defects that made the old `--strategy random` path
    unusable as a control (skill 2.9): `RandomSearch.search` cannot accept the
    kwargs `WindowOptimizer.optimize` forwards (signature mismatch), and
    `GridSearch`/`EvolutionarySearch` have vacuous `return {}` bodies. Neither of
    those classes is touched or deleted here — per tfm-project-facts §0.4 they
    stay gated — but the control arm no longer needs them: it is an Optuna study
    with a different sampler, not a different code path.

    NOT APPROVED, and deliberately not built: autonomous sampler selection.
    Sampler choice is reserved authority (brief §4). Nothing here reads
    `strategy_recommendation.json` or an advisor override; the sampler is chosen
    by the operator at the entrypoint and recorded in `sampler_metadata`.
    """

    def __init__(self, n_startup_trials=5, seed=None,
                 enable_pruning=False, n_parallel=1):  # S115 R3
        """
        Args:
            n_startup_trials: Number of random trials before using TPE
            seed: Random seed for reproducibility
            enable_pruning: If True enable forward_count==0 pruning (S115 M2)
            n_parallel: Number of parallel partitions (S115 M1)
        """
        self.enable_pruning = enable_pruning
        self.n_parallel = n_parallel
        if not OPTUNA_AVAILABLE:
            raise ImportError("Optuna not available. Install with: pip install optuna")

        self.n_startup_trials = n_startup_trials
        self.seed = seed
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    # -----------------------------------------------------------------
    # Thin TPE entrypoint — signature and behaviour unchanged
    # -----------------------------------------------------------------
    def search(self,
               objective_function: Callable,
               bounds: 'SearchBounds',
               max_iterations: int,
               scorer: ResultScorer,
               resume_study: bool = False,
               study_name: str = '',
               trse_context_file: str = 'trse_context.json',
               trial_history_context: dict = None,
               study_identity: dict = None) -> Dict:  # S121, [S140b], [RISK-2 s129b]
        """Run the Optuna study with the TPE sampler.

        S119: multivariate=True — models param correlations jointly
        (window_size <-> skip_max etc.). Safe: the search space is static
        (skip_max lower bound always = 10), Optuna 4.4.0 tested.
        """
        import warnings as _warnings
        with _warnings.catch_warnings():
            _warnings.filterwarnings('ignore', message='.*multivariate.*')
            sampler = TPESampler(
                n_startup_trials=self.n_startup_trials,
                seed=self.seed,
                multivariate=True   # S119
            )
        return self.run_optimization(
            objective_function, bounds, max_iterations, scorer,
            sampler=sampler,
            sampler_metadata=describe_sampler(
                sampler, strategy='optuna_bayesian',
                seed=self.seed, n_startup_trials=self.n_startup_trials,
                multivariate=True),
            resume_study=resume_study, study_name=study_name,
            trse_context_file=trse_context_file,
            trial_history_context=trial_history_context,
            study_identity=_resolve_study_identity(self, study_identity))

    # -----------------------------------------------------------------
    # The sampler-neutral study body
    # -----------------------------------------------------------------
    def run_optimization(self,
                         objective_function: Callable,
                         bounds: 'SearchBounds',
                         max_iterations: int,
                         scorer: ResultScorer,
                         *,
                         sampler,
                         sampler_metadata: Dict,
                         resume_study: bool = False,
                         study_name: str = '',
                         trse_context_file: str = 'trse_context.json',
                         trial_history_context: dict = None,
                         study_identity: dict = None) -> Dict:
        """
        Run an Optuna study over the window search space with a CALLER-SUPPLIED
        sampler. Nothing in this body names, assumes or prefers a sampler class.

        Args:
            objective_function: takes a WindowConfig, returns an OptimizationResult
            bounds: search space boundaries
            max_iterations: the number of NEW trials this run adds to the study
                (s120a option i, owner ruling 2026-12-07): a fresh study runs this
                many, a resumed study with k COMPLETE trials runs this many more
                (total k + max_iterations)
            scorer: converts a result into the scalar Optuna maximises
            sampler: any `optuna.samplers.BaseSampler`. REQUIRED and keyword-only
                — there is deliberately no default, so a caller cannot get TPE
                by omission and then report the run as something else.
            sampler_metadata: the record that travels into the result dict as
                `sampler` and `strategy`. Build it with `describe_sampler()`.
                REQUIRED for the same reason: an unlabelled run is not a control.

        Returns:
            Dictionary with best config, all results, the Optuna study summary
            and the sampler record.
        """
        # [STEP1 SAMPLER] the label must describe the sampler object; refused here, before
        # any storage lookup or study creation. A correct label (every existing caller) passes.
        from utils.step1_sampler import check_sampler_label as _s1s_check_label
        _s1s_check_label(sampler, sampler_metadata)
        # [s120a option i] max_iterations is the number of NEW trials this run adds. A run
        # that would add none sweeps nothing and (measured in M1,
        # docs/CLAUDE_CODE_REPORT_STEP1_SEARCH_RECORD_STAGE1.md) would still publish and
        # certify the interval. The S8 preflight in the integration child refuses the same
        # case before dispatch; this is the body's own wall for direct callers.
        # [RISK-6 2026-12-07, attack s126c RISK 6] a non-integer count is REFUSED, never
        # truncated: `int(1.9) <= 0` passes while Optuna's n_trials=1.9 runs 2 trials.
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
            raise ValueError(
                f"--trials is {max_iterations!r}, not an integer trial count; truncating "
                f"it would silently change how many trials this run adds. Refused before "
                f"any study or objective.")
        if max_iterations <= 0:
            raise ValueError(
                f"--trials is {max_iterations!r}: this run would add no trial to the study, "
                f"sweeps nothing, and must not publish or certify (M1). Refused before any "
                f"study or objective.")
        _strategy_label = sampler_metadata.get('strategy', 'optuna')
        print(f"\n{'='*80}")
        print(f"🎯 OPTUNA WINDOW OPTIMIZATION")
        print(f"   Sampler: {sampler_metadata.get('sampler_class')} "
              f"(optuna {sampler_metadata.get('optuna_version')})")
        print(f"   Strategy label: {_strategy_label}")
        print(f"   Sampler seed: {sampler_metadata.get('sampler_seed')}")
        print(f"   Total trials: {max_iterations}")
        print(f"{'='*80}\n")

        # Storage for all results
        all_results = []
        best_result = None
        best_score = float('-inf')
        
        # ── [S172 D6.2 BOUNDED REPAIR §1.3] THE OPTUNA NUMBER IS NOT THE ────
        # ── RECORD ORDINAL, AND IS NEVER COMPARED AGAINST ITS FLOOR ─────────
        # `f7583bc` forwarded a value named `_resume_trial_floor` here and
        # compared `trial.number` against it in two places. That comparison was
        # WRONG BY CONSTRUCTION and rejected every normal resume: the floor is
        # the recovered maximum RECORD ORDINAL, which is 1-based
        # (`trial_counter['count']`, window_optimizer_integration_final.py:2623
        # → :2646), while `trial.number` is Optuna's 0-based study number. After
        # k completed trials Optuna has used 0…k−1, the persisted ordinals are
        # 1…k, the next legitimate Optuna number is k and the floor is k — so
        # `k <= k` raised on every resume.
        #
        # The floor's ONLY legitimate consumer is the persisted record counter,
        # and it lives in the integration layer. Nothing in this file reads it,
        # and no comparison of `trial.number` against any floor exists here.
        #
        # What DOES arrive on the S149/S152 attribute seam is a single boolean:
        # whether a checkpoint resume is in force. It is consumed exactly once,
        # by the loaded-study wall below (§1.3.5), and it is never arithmetic.
        _require_loaded_study = bool(
            getattr(self, '_d6_2_require_loaded_study', False))

        def optuna_objective(trial):
            """Optuna objective function"""
            # Sample parameters from search space
            window_size = trial.suggest_int('window_size',
                                           bounds.min_window_size,
                                           bounds.max_window_size)
            # [WINDOW-ANCHOR BRIEF II] `_window_anchor_domain` is set (by optimize_window)
            # ONLY when derived_anchor_domain is on; off, the two original calls run unchanged.
            _anchor_domain = getattr(self, '_window_anchor_domain', None)
            if _anchor_domain is None:
                offset = trial.suggest_int('offset',
                                          bounds.min_offset,
                                          bounds.max_offset)
                session_idx = trial.suggest_int('session_idx', *bounds.session_indices())  # [s935a B2]
            else:
                # On: the anchor's range depends on the window size and the session filter,
                # so both are drawn first. `offset` keeps its legacy name (= window_anchor,
                # as canonical array 4 does). A pinned (enqueued) value is a fixed param and
                # Optuna would only WARN when it is out of range, so every choice, sampled or
                # pinned, is validated by the one route before WindowConfig exists.
                session_idx = trial.suggest_int('session_idx', *bounds.session_indices())  # [s935a B2]
                _ad_sessions = bounds.offered_session(session_idx)
                _anchor_domain.check_window_size(window_size, _ad_sessions)
                _ad_lo, _ad_hi = _anchor_domain.effective_range(window_size, _ad_sessions)
                offset = trial.suggest_int('offset', _ad_lo, _ad_hi)
                _anchor_domain.check_window_choice(window_size, offset, _ad_sessions)
                trial.set_user_attr('window_anchor_domain',
                                    _anchor_domain.trial_record(window_size, _ad_sessions))
            # [SKIP-DELIVERY SWITCH] A switched, fresh, one-trial, fully pinned run carries
            # `skip_delivery_exact_pin` (set ONLY then, by the Step 1 child): its one trial is
            # the enqueued pin, consumed EXACTLY through single-point distributions, so no
            # sampled skip distribution is built (a legal pin such as [251, 255] would make
            # `suggest_int('skip_max', 251, 250)` raise before the objective; Beta
            # X-MINER-SKIP-SWITCH-2 R2 Q4). Absent key: the original two calls, unchanged.
            _exact_pin = (trial_history_context or {}).get('skip_delivery_exact_pin')
            if _exact_pin is not None:
                if trial.number != 0:
                    raise RuntimeError(
                        f"[SKIP-DELIVERY] skip_delivery_exact_pin is for the single enqueued "
                        f"trial 0 only; trial {trial.number} would be pinned without sampling")
                skip_min = trial.suggest_int('skip_min', int(_exact_pin[0]), int(_exact_pin[0]))
                skip_max = trial.suggest_int('skip_max', int(_exact_pin[1]), int(_exact_pin[1]))
            else:
                skip_min = trial.suggest_int('skip_min',
                                            bounds.min_skip_min,
                                            bounds.max_skip_min)
                skip_max = trial.suggest_int('skip_max',
                                            max(skip_min, bounds.min_skip_max),
bounds.max_skip_max)

            # Suggest thresholds (Optuna optimizes these!)
            forward_threshold = trial.suggest_float('forward_threshold',
                                                   bounds.min_forward_threshold,
                                                   bounds.max_forward_threshold)
            reverse_threshold = trial.suggest_float('reverse_threshold',
                                                   bounds.min_reverse_threshold,
                                                   bounds.max_reverse_threshold)
            
            # Create configuration
            config = WindowConfig(
                window_size=window_size,
                offset=offset,
                sessions=bounds.offered_session(session_idx),   # [s935a B2]
                skip_min=skip_min,
                skip_max=skip_max,
                forward_threshold=round(forward_threshold, 2),
                reverse_threshold=round(reverse_threshold, 2)
            )
            
            # Evaluate configuration — S115 M2: pass trial for pruning hook
            result = objective_function(config, optuna_trial=trial)
            result.iteration = trial.number
            # [Q5 s132a] the objective's forced flush has run (B107); record, BEFORE
            # Optuna marks this trial COMPLETE, whether it made the records durable
            _ckd_acc = getattr(self, '_survivor_accumulator', None)
            if _ckd_acc is not None:
                _record_checkpoint_durability(trial.study, trial, _ckd_acc,
                                              at_objective_end=True)
            
            # Store result
            all_results.append(result)
            score = scorer.score(result)
            
            # [S166-ACCUM] Store count always. Store full list only when small enough
            # for bidirectional_survivors.json output contract (line ~296 reads it back).
            _bidi_list = getattr(result, 'bidirectional_survivors', [])
            _bidi_count = len(_bidi_list) if isinstance(_bidi_list, list) else getattr(result, 'bidirectional_count', 0)
            trial.set_user_attr("bidirectional_count", _bidi_count)
            if _bidi_count <= 100_000:  # only store full list when manageable
                trial.set_user_attr("bidirectional_survivors", _bidi_list)
            else:
                trial.set_user_attr("bidirectional_survivors", [])  # empty — NPZ has full data
            trial.set_user_attr("result_dict", result.to_dict())
            # [STEP1 CHEAP SCREEN] present only when a screen objective scored this trial
            if getattr(result, 'screen_record', None) is not None:
                trial.set_user_attr("step1_screen", result.screen_record)
            
            # Track best
            nonlocal best_result, best_score
            if score > best_score:
                best_score = score
                best_result = result
                print(f"✨ NEW BEST [Trial {trial.number + 1}]: {config.description()}")
                print(f"   Score: {score:.2f} (Bidirectional: {result.bidirectional_count})")
                print(f"   Forward: {result.forward_count}, Reverse: {result.reverse_count}\n")
            else:
                print(f"   Trial {trial.number + 1}: {config.description()} → Score: {score:.2f}")
            
            return score
        
        # [S121] TRSE Step 0 — Load regime context and narrow search bounds if available
        # Passive: if context absent or confidence low, bounds unchanged.
        # Rule A only: window ceiling narrowed when regime_type=short_persistence
        #              AND regime_type_confidence >= 0.70 (TB guardrail).
        # Rules B (skip) and C (offset) are logged only — not applied.
        # Shuffle test (S121) confirmed density_proxy measures digit bias, not
        # temporal correlation, so skip/offset advisory fields are unreliable
        # as hard bounds constraints.
        # [ITEM 6 LANE C, Step 0 switch b] the ceiling as it is just before Rule A; read
        # only when --rule-a-cap off (utils/rule_a_cap.py), after the unchanged block below.
        # It is read here ONLY when the switch is set, so a default run reads exactly what
        # base 883f39d reads (fix s28a: G-R3-Q2-AUTOSELECT passes a bare bounds object).
        _rule_a_pre_max = (bounds.max_window_size
                           if getattr(self, '_rule_a_cap', None) is not None else None)
        trse_ctx = _load_trse_context(trse_context_file)
        if trse_ctx:
            _regime_type  = trse_ctx.get('regime_type', 'unknown')
            _type_conf    = trse_ctx.get('regime_type_confidence', 0.0)
            _regime_stable = trse_ctx.get('regime_stable', False)
            _rec_ws       = trse_ctx.get('recommended_window_size', None)
            _w3_w8_ratio  = trse_ctx.get('w3_w8_ratio', None)

            print(f"\n[TRSE] Context loaded — regime={trse_ctx.get('current_regime')} "
                  f"stable={_regime_stable} type={_regime_type} "
                  f"type_conf={_type_conf:.3f} w3_w8_ratio={_w3_w8_ratio}")

            # Rule A — window ceiling from regime_type (TB approved, S121)
            if (_regime_type == 'short_persistence'
                    and _type_conf >= 0.70
                    and _regime_stable):
                old_max = bounds.max_window_size
                new_max = max(bounds.min_window_size + 1,
                              min(32, bounds.max_window_size))
                bounds.max_window_size = new_max  # SearchBounds is a dataclass, not namedtuple
                print(f"[TRSE] Rule A ACTIVE: short_persistence "
                      f"(conf={_type_conf:.3f}) → "
                      f"window_size ceiling {old_max} → {new_max}")
            else:
                print(f"[TRSE] Rule A SKIPPED: type={_regime_type} "
                      f"conf={_type_conf:.3f} stable={_regime_stable} "
                      f"(requires short_persistence + conf>=0.70 + stable)")

            # Rule B — skip bounds advisory (logged only, disabled per TB S121)
            _skip_prof = trse_ctx.get('skip_entropy_profile', {})
            if _skip_prof.get('consistent_with_known_skip'):
                print(f"[TRSE] Rule B (skip): consistent with [5,56] — "
                      f"LOGGED ONLY (disabled: shuffle test refuted temporal correlation)")

            # Rule C — offset advisory (logged only, disabled per TB S121)
            _off = trse_ctx.get('dominant_offset_lag', {})
            if _off.get('confident'):
                print(f"[TRSE] Rule C (offset): dominant_lag={_off.get('dominant_lag')} — "
                      f"LOGGED ONLY (disabled: FFT on digit-bias signal is fragile)")
        else:
            print("[TRSE] No context found — running Step 1 with default bounds")

        # [ITEM 6 LANE C, Step 0 switch b] `_rule_a_cap` is set on this object (by
        # optimize_window, through BayesianOptimization.search) ONLY when the switch is
        # off, so a default run never enters here and its bounds and output are unchanged.
        if getattr(self, '_rule_a_cap', None) is not None:
            from utils.rule_a_cap import (validate_rule_a_cap as _rac_validate,
                                          lift_rule_a_cap as _rac_lift, RULE_A_CAP_OFF)
            if _rac_validate(self._rule_a_cap, where="run_optimization") == RULE_A_CAP_OFF:
                self._rule_a_cap_record = _rac_lift(bounds, _rule_a_pre_max, "[TRSE]")

        # [S184] The sampler arrives as an argument. It is NOT constructed here —
        # that is the whole point of `run_optimization`. See `search()` for the
        # TPE construction (multivariate=True, S119) and `OptunaRandomSearch`
        # for the RandomSampler control arm.

        # Create persistent storage for the study
        import time
        import os as _os

        # --- Resume logic (S114/S116 patch, upgraded S115 R4) ---
        # resume_study=True: find most recent incomplete DB and continue
        # resume_study=False (default): always create fresh study
        # S115 R4: n_parallel>1 uses JournalFileBackend (no SQLite write-lock contention)
        _resume = False
        _resumed_completed = 0
        _fresh_study_name = f"window_opt_{int(time.time())}"
        _fresh_storage_path = f"sqlite:///{_OPTUNA_STORAGE_BASE}/optuna_studies/{_fresh_study_name}.db"
        _history = trial_history_context or {}
        _history_run_id = _history.get("run_id")
        from utils.step1_run_identity import is_step1_run_id, legacy_checkpoint_step1_run_id
        _history_attr = (f"step1_history:{_history_run_id}"
                         if is_step1_run_id(_history_run_id) else None)

        if resume_study:
            from utils.step1_sampler import (resume_identity_conflict as _s1s_resume_conflict,
                                             Step1SamplerError as _S1SamResumeErr, driver_error as _s1s_error)
            from window_optimizer_integration_final import (                 # [s956a]
                _session_options_conflict as _s1n_conflict, Step1SearchPreflightError as _S1PreErr)

            def _unread(_what, _why, _did="read"): # [Beta R2 Q2] only a confirmed absence is "not found"
                return _S1PreErr(
                    f"resume refused before any trial: {_what} could not be {_did} ({_s1s_error(_why)}). "
                    f"No study was opened in its place and nothing was appended to it; start again when it can be read")
            # specific study_name takes priority over auto-select
            if study_name:
                _candidate_dbs = [f"optuna_studies/{study_name}.db"]
                print(f"   🔄 Requested study: {study_name}")
            else:
                try:
                    _names = _os.listdir("optuna_studies")  # [Beta R3 Q1] read once: glob answers [] for a failed read
                except FileNotFoundError:
                    _names = []
                except OSError as _e:
                    raise _unread("the folder optuna_studies", _e) from _e
                _candidate_dbs = sorted(
                    [f"optuna_studies/{_n}" for _n in _names if _n.startswith("window_opt_") and _n.endswith(".db")],
                    key=_os.path.getmtime,
                    reverse=True
                )
            _resume_found = False
            _autopick_refusals = []
            _checkpoint_binding_refused = False
            for _candidate_db in _candidate_dbs:
                try:
                    _os.stat(_candidate_db)
                except FileNotFoundError:
                    print(f"   ⚠️  Study DB not found: {_candidate_db}")
                    continue
                except OSError as _e:
                    raise _unread(f"study file {_candidate_db}", _e, "checked") from _e
                _candidate_name = _os.path.splitext(_os.path.basename(_candidate_db))[0]
                _candidate_storage = f"sqlite:///{_OPTUNA_STORAGE_BASE}/{_candidate_db}"
                # [B123 d4, s550a; Beta R5 Q5] the self-check before each candidate study file is
                # opened: opening one can write it (Optuna creates its schema in an empty file), so
                # a run that lost its checkpoint folder's lock opens no candidate. Outside the
                # `try` below. No run folder: no check.
                from utils.checkpoint_folder_lock import guard_run_write as _d4_guard_c
                _d4_guard_c("Optuna resume candidate open")
                _candidate_study = None # a KeyError after the load is not "no study of this name"
                try:
                    _candidate_study = optuna.load_study(
                        study_name=_candidate_name,
                        storage=_candidate_storage
                    )
                    if (_history.get("resume_step1_run") and
                            _candidate_study.user_attrs.get(_history_attr) is not True):
                        _line = (f"study {_candidate_name!r} has no binding to "
                                 f"checkpoint run {_history_run_id!r}")
                        print(f"   ⛔ {_line}")
                        _autopick_refusals.append(_line)
                        _checkpoint_binding_refused = True
                        continue
                    # [STEP1 SAMPLER] fix pass 2 (Beta R1 Q1), fix pass 3 (attack s92x #2): a
                    # study carrying a sampler identity (a random screen study) is never resumed,
                    # by any sampler or seed. Named: refused before any trial. Automatic
                    # selection: skipped. A study with no identity resumes under the default
                    # label exactly as before (utils/step1_sampler.resume_identity_conflict).
                    _s1s_conflict = _s1s_resume_conflict(_candidate_study.user_attrs,
                                                         sampler_metadata)
                    if _s1s_conflict and study_name:
                        raise _S1SamResumeErr(
                            f"resume of study {_candidate_name!r} refused before any trial: "
                            f"{_s1s_conflict}. Nothing was appended")
                    if _s1s_conflict:
                        print(f"   📊 Study {_candidate_name}: random screen study (never resumed) — skipping")
                        continue
                    # [s956a, Beta R1 Q1/Q4] session sets: before the resume record, mixed mark, first ask
                    _s1n_why = _s1n_conflict(_candidate_study, getattr(bounds, "session_index_range", None))
                    if getattr(self, '_step1_screen_study_tag', None) is not None:
                        # [s95f SCREEN RESUME CHECK] Beta X-DISCOVERY-BOUNDARY R1 Q4: a study
                        # tagged for another screen run (objective, settings, dataset, boundary
                        # file) or holding untagged count trials is checked HERE, before the
                        # sampler is built on it and before Optuna asks it for a trial. Named:
                        # refused below, after the loop (nothing is appended). Automatic
                        # selection: skipped. screen_study_check still runs on the first trial.
                        from utils.step1_screen import screen_resume_conflict as _s1o_conflict
                        _s1o_why = _s1o_conflict(_candidate_study, self._step1_screen_study_tag)
                        if _s1o_why and study_name:
                            self._step1_screen_resume_refusal = (
                                f"resume of study {_candidate_name!r} refused before any trial: "
                                f"{_s1o_why}. Nothing was appended")
                            break
                        if _s1o_why:
                            print(f"   📊 Study {_candidate_name}: other screen run ({_s1o_why}) — skipping")
                            continue
                    # [s95f end]
                    # [SKIP-DELIVERY SWITCH] AUTOMATIC selection never picks a switched-on
                    # study (its user attribute is set on its first trial). A switched run
                    # cannot reach automatic selection at all (it is refused in the Step 1
                    # child), so this only keeps a baseline run off the switched arm's
                    # studies; a named study is unaffected (Beta X-MINER-SKIP-SWITCH R3 Q2).
                    if not study_name and (_candidate_study.user_attrs or {}).get(
                            "constant_skip_delivery"):
                        print(f"   📊 Study {_candidate_name}: switched-on arm — skipping")
                        continue
                    _candidate_completed = len([
                        t for t in _candidate_study.trials
                        if t.state.name == "COMPLETE"
                    ])
                    # [s120a option i] max_iterations is the number of NEW trials this run
                    # adds, so a study with any COMPLETE trial is resumable no matter how
                    # many it holds — the old `_candidate_completed < max_iterations` cap
                    # (the per-run budget) is gone with the old meaning.
                    if _candidate_completed > 0:
                        if _s1n_why and study_name:    # [s966a] a study with no COMPLETE trial is skipped, as on main
                            raise _S1PreErr(f"resume of study {_candidate_name!r} refused before any "
                                            f"trial: {_s1n_why}. Nothing was appended")
                        # [RISK-3 2026-12-07, attack s126c RISK 3] the AUTOMATIC pick is
                        # refused unless the study's RECORDED identity (dataset, PRNG,
                        # seed range) matches this run's — otherwise the auto-pick can
                        # resume a study made for another dataset, PRNG or seed range.
                        # A study that recorded none is refused and NAMED. Named resumes
                        # (--study-name) are the operator's explicit choice and are not
                        # checked here. WATCHER is unaffected: it forces a fresh study
                        # when no name is given and never reaches this loop.
                        if not study_name:
                            _ident_why = _autopick_identity_conflict(
                                _candidate_study, study_identity)
                            if _ident_why:
                                _line = (f"refusing to auto-resume study "
                                         f"{_candidate_name!r}: {_ident_why}")
                                print(f"   ⛔ {_line}")
                                _autopick_refusals.append(_line)
                                continue
                            if _s1n_why:     # [s956a] after the identity check, which is unchanged
                                print(f"   📊 Study {_candidate_name}: other session sets ({_s1n_why}) — skipping")
                                continue
                        _resume = True
                        _resumed_completed = _candidate_completed
                        study_name = _candidate_name
                        storage_path = _candidate_storage
                        print(f"   🔄 RESUMING study: {_candidate_name}")
                        print(f"   🔄 Completed: {_candidate_completed} trials")
                        # [Q1 s132a] attempts, not completions: a pruned or failed
                        # attempt uses a slot without adding a COMPLETE trial
                        print(f"   🔄 This run adds: up to {max_iterations} new trial attempt(s)")
                        print(f"   🔄 Projected COMPLETE after: at most "
                              f"{_candidate_completed + max_iterations} "
                              f"(only if every attempt completes)")
                        _resume_found = True
                        break
                    else:
                        print(f"   📊 Study {_candidate_name}: {_candidate_completed} trials — skipping")
                except (_S1SamResumeErr, _S1PreErr):
                    raise
                except KeyError as _e: # the store was read and holds no study of this name
                    if _candidate_study is not None:
                        raise _unread(f"study {_candidate_name!r}", _e) from _e
                    print(f"   ⚠️  Could not load {_candidate_name} ({_e})")
                except Exception as _e:
                    raise _unread(f"study {_candidate_name!r}", _e) from _e
            if getattr(self, '_step1_screen_study_tag', None) is not None and \
                    getattr(self, '_step1_screen_resume_refusal', None) is not None:
                # [s95f SCREEN RESUME CHECK] raised outside the per-candidate try, whose broad
                # except would otherwise turn it into "could not load"
                from utils.step1_screen import Step1ScreenError as _S1ScrResumeErr
                _s1o_msg = self._step1_screen_resume_refusal
                self._step1_screen_resume_refusal = None
                raise _S1ScrResumeErr(_s1o_msg)
            # [s95f end]
            # [RISK-3 2026-12-07] a candidate with completed trials was examined
            # but refused on identity: refuse the WHOLE automatic pick, in one
            # clear line, instead of silently falling back to a fresh study the
            # operator did not ask for (attack s126c RISK 3). With no candidate
            # at all the fresh fallback below is unchanged.
            if not _resume_found and _autopick_refusals:
                if _checkpoint_binding_refused:
                    raise CheckpointStudyBindingRefusal(
                        "checkpoint study selection refused — " + "; ".join(_autopick_refusals))
                raise Step1AutopickRefusal(
                    "automatic study selection refused — no study's recorded "
                    "identity matches this run: " + "; ".join(_autopick_refusals))
            if not _resume_found:
                print(f"   📊 No resumable study found — starting fresh")

        # ── [S172 D6.2 BOUNDED REPAIR §1.3.5] THE RESUMED STUDY MUST EXIST ───
        # `optuna.create_study(..., load_if_exists=_resume)` below CREATES a
        # fresh study when the named one does not exist. A checkpoint resume
        # that silently became a fresh study would restart the persisted record
        # ordinal against a RECOVERED checkpoint — the replay-key collision on
        # `(seed, trial_number, skip_mode)` this whole area exists to prevent.
        #
        # `_resume` is set ONLY after `optuna.load_study(...)` returned a study
        # carrying completed trials, so it is positive evidence that the study
        # existed and was loaded — not an inference from the request. The
        # rejection sits ABOVE study creation and therefore before the first
        # objective can execute, before any dispatch and before any candidate
        # is admitted.
        if _require_loaded_study and not _resume:
            raise RuntimeError(
                f"[S172 D6.2] a checkpoint resume is in force "
                f"(--resume-checkpoint) but NO existing Optuna study was "
                f"loaded (resume_study={resume_study}, "
                f"study_name={study_name!r}). `load_if_exists` would create a "
                f"FRESH study here, and a fresh study is not the study the "
                f"recovered checkpoint was taken from: the persisted record "
                f"ordinal would restart against recovered records and collide "
                f"on the replay key (seed, trial_number, skip_mode). No study "
                f"is created, no objective is executed and no candidate is "
                f"admitted.")

        _persist_resume = _history.get("persist_checkpoint_resume")
        if _persist_resume is not None:
            from utils.checkpoint_folder_lock import guard_run_write as _d4_guard_r
            _d4_guard_r("checkpoint resume record")          # [B123 d4, s414a P1]
            _persist_resume()

        if not _resume:
            # S125: always SQLite (JournalFileBackend removed -- n_parallel parallelism
            # now owned by multiprocessing dispatcher in integration layer; n_jobs=1 here)
            study_name = _fresh_study_name
            storage_path = _fresh_storage_path

        # S115 M2: ThresholdPruner as secondary safety net
        _pruner = optuna.pruners.ThresholdPruner(lower=1.0) if self.enable_pruning else optuna.pruners.NopPruner()

        # [B123 d4, s414a P1] the run's study is written only while the run holds its checkpoint
        # folder: checked before the study is created or loaded, and its storage is guarded for
        # every later write (ask, tell, user attributes, run records, enqueue)
        from utils.checkpoint_folder_lock import (guard_run_write as _d4_guard_s,
                                                  guard_optuna_storage as _d4_guard_storage)
        _d4_guard_s("Optuna create_study")
        study = optuna.create_study(
            study_name=study_name,
            storage=storage_path,
            direction='maximize',
            sampler=sampler,
            pruner=_pruner,
            load_if_exists=_resume
        )
        _d4_guard_storage(study)
        # [B123 s359a, owner 2026-12-12 13:57 item 3 / 16:24 item 3] the body's own wall for
        # direct callers: the four skip bounds the sampler draws from, 0..2^31-2 (s363a F3), by THE one
        # check (window_optimizer.SearchBounds.check_skip_bounds), before any trial is enqueued
        # or run. (Placed after the study is chosen so that the study-selection gates, which stop
        # at create_study, are unchanged; the CLI and optimize_window preflights refuse before
        # any study.)
        _get_search_bounds()[0].check_skip_bounds(bounds, "run_optimization bounds")
        print(f"   📊 Optuna study: optuna_studies/{study_name}.db")
        # [STEP1 SAMPLER] fix pass 2 (Beta R1 Q1): a fresh study under the random control
        # records its sampler identity (label, class, seed) before its first trial and before
        # any warm-start enqueue. The default label records nothing.
        from utils.step1_sampler import (record_study_identity as _s1s_record_identity,
                                         provisional_record_for as _s1s_provisional)
        if not _resume:
            _s1s_record_identity(study, sampler_metadata)
            # [RISK-3 2026-12-07] a fresh study records THIS run's identity when
            # the caller supplies it, so a later automatic resume can verify the
            # dataset / PRNG / seed range match before adopting the study.
            if study_identity is not None:
                study.set_user_attr(_STUDY_IDENTITY_ATTR, dict(study_identity))
        else:
            # [Q3 s132a, Beta X-STEP1-RESUME R1 Q3] a resume (in practice a NAMED one:
            # an automatic pick only resumes a matching identity) that appends trials
            # under an identity the study's record does not describe marks the study
            # mixed, before any trial, so a later unnamed run cannot adopt the mixed
            # history as a match. Only a study that recorded an identity is marked; one
            # that recorded none is already refused by the automatic pick.
            _recorded_ident = (study.user_attrs or {}).get(_STUDY_IDENTITY_ATTR)
            if (isinstance(_recorded_ident, dict) and _recorded_ident
                    and not (study.user_attrs or {}).get(_STUDY_IDENTITY_MIXED_ATTR)):
                _mix_why = _identity_value_conflict(study, study_identity)
                if _mix_why:
                    study.set_user_attr(_STUDY_IDENTITY_MIXED_ATTR, {
                        "reason": _mix_why,
                        "run_identity": (dict(study_identity)
                                         if isinstance(study_identity, dict) else None),
                        "study_trials_at_mark": len(study.trials),
                    })
                    print(f"   ⚠️  Study {study_name}: marked {_STUDY_IDENTITY_MIXED_ATTR} "
                          f"({_mix_why}); automatic selection will refuse it from now on")
        _s1s_prov_record = _s1s_provisional(sampler_metadata)

        # The wall above is checked against the DISCOVERY bookkeeping; this one
        # is checked against the OBJECT that was actually constructed, so a
        # future change to `load_if_exists` cannot make the resume silently
        # fresh without one of the two reding. Still before the first objective.
        if _require_loaded_study and len(study.trials) == 0:
            raise RuntimeError(
                f"[S172 D6.2] a checkpoint resume is in force but the study "
                f"actually constructed ({study_name!r}) carries NO trials — it "
                f"was created here, not loaded. A fresh study is not the study "
                f"the recovered checkpoint was taken from. No objective has "
                f"executed and no candidate has been admitted.")
        # [Q5 s132a, Beta X-STEP1-RESUME R1 Q5] COMPLETE is not proof that a trial's
        # records reached the checkpoint: a trial whose forced flush failed (ENOSPC, no
        # run context) and whose process then died is COMPLETE with records that were
        # only in memory. A resume — checkpoint or plain — names those trials loudly,
        # as PENDING AT THE LAST RECORDED CHECK, not as lost (Q5 s134b, Beta R2 Q5: a
        # process can stop after a later successful flush and before the study update;
        # only recovery evidence establishes loss). It does not refuse: the D6 failure contract stays non-fatal (owner); whether
        # a checkpoint resume should refuse over them is an owner question.
        if _resume:
            _ckd_pending = sorted(
                e.get("trial") for e in
                ((study.user_attrs or {}).get(_CKPT_UNDURABLE_STUDY_ATTR) or [])
                if isinstance(e, dict))
            if _ckd_pending:
                import sys as _sys_ckd2
                print(f"[S172-D6.2-CHECKPOINT] WARNING: resumed study {study_name!r} lists "
                      f"trial(s) {_ckd_pending} with records that were PENDING (not yet in a "
                      f"validated checkpoint) at the last recorded check "
                      f"(step1_checkpoint_undurable_trials). The earlier process may have "
                      f"written them in a later flush before it stopped; this record does "
                      f"not establish that they are missing from a recovered checkpoint. "
                      f"Verify against the recovered checkpoint before relying on them.", file=_sys_ckd2.stderr)
                self._step1_undurable_trials_at_resume = _ckd_pending

        self._trial_history_context = trial_history_context  # [S140b]
        if _history.get("legacy_checkpoint_uri"):
            _history["run_id"] = legacy_checkpoint_step1_run_id(
                _history["legacy_checkpoint_uri"], study_name)
            _history["study_name"] = study_name
        elif _history_attr:
            # Register the run before executing trials. A checkpoint resume can
            # reopen only the study that recorded this same run.
            if not _history.get("resume_step1_run"):
                study.set_user_attr(_history_attr, True)
            _history["study_name"] = study_name

        # [S144] Warm-start: enqueue from trial_history_context ONLY.
        # No hardcoded fallback -- CA-specific W8_O43 removed.
        # New/different datasets get no warm-start and Optuna explores freely.
        if not _resume:
            if trial_history_context:
                _ww=trial_history_context.get('warm_start_window')
                _wo=trial_history_context.get('warm_start_offset')
                _wsk=trial_history_context.get('warm_start_skip_min')
                _wsx=trial_history_context.get('warm_start_skip_max')
                _wf=trial_history_context.get('warm_start_fwd_thresh')
                _wr=trial_history_context.get('warm_start_rev_thresh')
                _wsi=trial_history_context.get('warm_start_session_idx', 0)  # [S166] default 0
                if all(v is not None for v in [_ww,_wo,_wsk,_wsx,_wf,_wr]):
                    _ws_params={'window_size':int(_ww),'offset':int(_wo),
                               'skip_min':int(_wsk),'skip_max':int(_wsx),
                               'forward_threshold':float(_wf),'reverse_threshold':float(_wr),
                               'session_idx':int(_wsi)}  # [S166] required by objective function
                    _ws_source=f'step1_trial_history (W{_ww}_O{_wo})'
                    study.enqueue_trial(_ws_params)
                    print(f"   🌡️  Warm-start: enqueued {_ws_source} as trial 0")  # [S144]
                else:
                    print("   ℹ️  Warm-start skipped: trial_history_context incomplete -- Optuna explores freely")
            else:
                print("   ℹ️  Warm-start skipped: no trial_history_context -- Optuna explores freely")
        else:
            print("   ✅ Resume mode: skipping warm-start (already in DB)")

        # [S172 D6.2 BOUNDED REPAIR §1.3.4] The addendum §4 pre-flight scan over
        # nonterminal (WAITING/RUNNING) trials USED TO SIT HERE. It is retired
        # with the per-trial check: both compared Optuna's 0-based `trial.number`
        # against a 1-based record-ordinal floor, a relationship that does not
        # exist. An enqueued warm-start trial is not a replay-key hazard — the
        # replay key carries the PERSISTED RECORD ORDINAL, which continues from
        # the recovered maximum in the integration layer and cannot re-enter the
        # recovered namespace no matter what number Optuna hands out.

        # Trials to run: max_iterations NEW trials, fresh or resumed (s120a option i,
        # owner ruling 2026-12-07). A resumed study with _resumed_completed COMPLETE
        # trials runs max_iterations more (total _resumed_completed + max_iterations);
        # the old `max_iterations - _resumed_completed` remainder made a met budget run
        # zero objective calls (M1) and capped the study at the per-run budget forever.
        # S125: n_parallel>1 dispatched externally; this path always n_jobs=1
        _trials_to_run = max_iterations
        
        # Run optimization with incremental save callback
        # [S140b] trial_history_context flows from optimize_window
        _th_context = self._trial_history_context if hasattr(self, '_trial_history_context') else None
        _survivor_acc = getattr(self, '_survivor_accumulator', None)  # [S149] per-trial checkpoint
        # [Q1 s132a] the progress record counts THIS run's trials against THIS run's
        # budget: the trials already finished before optimize() are the baseline.
        # Enqueued warm-start trials (WAITING) are not finished, so they count as
        # this run's when they execute.
        _baseline_trial_numbers = frozenset(
            t.number for t in study.trials if t.state.is_finished())
        _incremental_callback = create_incremental_save_callback(
            output_config_path="optimal_window_config.json",
            output_survivors_path="bidirectional_survivors.json",
            total_trials=max_iterations,
            baseline_trial_numbers=_baseline_trial_numbers,
            trial_history_context=_th_context,
            survivor_accumulator=_survivor_acc,  # [S149]
            # [STEP1 SAMPLER] fix pass 2 (Beta R1 Q3): passed ONLY under the random control
            **({'sampler_record': _s1s_prov_record} if _s1s_prov_record is not None else {}),
        )
        # S115 R1: prune telemetry callback
        def _prune_telemetry(study, trial):
            _nt = len(study.trials)
            if _nt > 0 and _nt % 10 == 0:
                _np = sum(1 for t in study.trials if t.state.name=='PRUNED')
                _nc = sum(1 for t in study.trials if t.state.name=='COMPLETE')
                print(f"   📊 Prune telemetry ({_nt} trials): complete={_nc}  pruned={_np}  rate={_np/_nt*100:.0f}%")

        study.optimize(optuna_objective, n_trials=_trials_to_run,
                       callbacks=[_incremental_callback, _prune_telemetry],
                       n_jobs=1)  # S125: always 1 -- parallelism via multiprocessing.Process
        _d4_guard_s("end of study.optimize")       # [B123 d4, s414a P1] before the final writes

        _nt = len(study.trials); _np = sum(1 for t in study.trials if t.state.name=='PRUNED')
        _nc = sum(1 for t in study.trials if t.state.name=='COMPLETE')
        if _nt > 0:
            print(f"\nPRUNING SUMMARY\n  Total: {_nt}  Pruned: {_np} ({_np/_nt*100:.1f}%)  Complete: {_nc}")
        
        # Finalize output (mark status=complete)
        if _s1s_prov_record is None:
            finalize_incremental_output(study, "optimal_window_config.json")
        else:
            # [STEP1 SAMPLER] fix pass 2 (Beta R1 Q3), fix pass 3 (attack s92x #9): under the
            # random control the file stays in_progress here; run_bayesian_optimization (hop 2)
            # marks it complete only after the validated final config is written
            # (finalize_incremental_output, expected_sampler_record)
            print("[SAVE] optimal_window_config.json left in_progress until the final config "
                  "is written")
        
        # Print summary
        print(f"\n{'='*80}")
        print(f"🏆 OPTIMIZATION COMPLETE")
        print(f"   Best score: {best_score:.2f}")
        # [S145-R1] Guard: best_result is None when all trials pruned
        if best_result is not None:
            print(f"   Best config: {best_result.config.description()}")
            print(f"   Bidirectional survivors: {best_result.bidirectional_count}")
            print(f"   📊 Optuna-optimized thresholds:")
            print(f"      Forward threshold: {best_result.config.forward_threshold}")
            print(f"      Reverse threshold: {best_result.config.reverse_threshold}")
        else:
            print(f"   ⚠️  All trials pruned — no survivors found in this seed range")
            print(f"   Try wider thresholds, smaller window sizes, or a different seed range")
        print(f"{'='*80}\n")

        # [B123] the latest attempted trial; enqueued trials that never ran do not count
        _finished = [t for t in study.trials if t.state.is_finished()]
        _latest_trial = latest_trial_record(_finished[-1]) if _finished else None

        # [S145-R1] Guard: return safely when all trials pruned
        if best_result is None:
            return {
                # [S184] the ACTUAL sampler's label, never a hardcoded
                # 'optuna_bayesian' — a RandomSampler run that self-reports as
                # Bayesian is exactly the mislabelling Beta ruled out.
                'strategy': _strategy_label,
                'sampler': dict(sampler_metadata),
                'best_config': {},
                'best_result': {'bidirectional_count': 0, 'forward_count': 0, 'reverse_count': 0},
                'best_score': best_score,
                'latest_trial': _latest_trial,
                'all_results': [],
                'iterations': len(all_results),
                'all_pruned': True
            }

        # [S145-R1] Guard: study.best_trial raises ValueError when all pruned
        try:
            _best_trial_num = study.best_trial.number
            _best_value = study.best_value
            _best_params = study.best_params
        except ValueError:
            _best_trial_num = -1
            _best_value = 0
            _best_params = {}

        return {
            # [S184] see the all-pruned branch above — the label follows the
            # sampler that actually chose the points.
            'strategy': _strategy_label,
            'sampler': dict(sampler_metadata),
            'best_config': best_result.config.to_dict(),
            'best_result': best_result.to_dict(),
            'best_score': best_score,
            'latest_trial': _latest_trial,
            'all_results': [r.to_dict() for r in all_results],
            'iterations': len(all_results),
            'optuna_study': {
                'study_name': study_name,
                'best_trial': _best_trial_num,
                'best_value': _best_value,
                'best_params': _best_params
            }
        }


# ============================================================================
# [S184 bounded Phase 6 §4] SAMPLER METADATA + THE RandomSampler CONTROL ARM
# ============================================================================

def describe_sampler(sampler, *, strategy: str, seed=None, **extra) -> Dict:
    """The binding record for a sampler arm.

    Brief §4: "The comparison must bind: sampler class and Optuna version ·
    sampler seed · trial budget · warm-start mode · objective definition ·
    effective search-space digest · effective skip semantics · repository commit
    and tree state · dataset/input-manifest digest · study identity."

    This function owns the first two legs and the strategy label. The remaining
    legs are run-scoped rather than sampler-scoped, so the comparison harness
    (`tests/phase6/sampler_control_arm.py`) binds them alongside this record
    rather than duplicating them here — a sampler object cannot know the dataset
    digest and should not pretend to.

    `sampler_seed` is recorded as passed rather than read back off the sampler:
    Optuna keeps the seed inside a private RNG, so reading it back would either
    fail or report a derived value. What matters for reproducibility is the
    value the operator supplied, and that is what is stored.
    """
    rec = {
        'strategy': strategy,
        'sampler_class': type(sampler).__name__,
        'sampler_module': type(sampler).__module__,
        'optuna_version': getattr(optuna, '__version__', None) if OPTUNA_AVAILABLE else None,
        'sampler_seed': seed,
    }
    rec.update(extra)
    return rec


class OptunaRandomSearch(OptunaBayesianSearch):
    """The OPERATOR-SELECTED RandomSampler control arm (brief §4).

    An Optuna study over the SAME search space, objective, warm-start rule,
    pruner, storage and result shape as the TPE arm — differing in exactly one
    variable, the sampler. That single-variable property is what makes it a
    control; the pre-existing `window_optimizer.RandomSearch` is not a control,
    because it samples with Python's `random` module outside Optuna entirely and
    shares none of the above.

    It subclasses the TPE entrypoint only to reuse the shared `run_optimization`
    body — it overrides `search()` completely and never calls TPESampler.
    `n_startup_trials` is inherited but MEANINGLESS here (RandomSampler has no
    startup phase); it is recorded in the metadata as `None` rather than carried
    over, so the record cannot imply a warm-up that did not happen.

    AUTONOMOUS SELECTION IS NOT APPROVED. Beta reserved sampler choice; this
    class exists to be chosen deliberately by an operator, and nothing in the
    codebase selects it on its own.
    """

    def search(self,
               objective_function: Callable,
               bounds: 'SearchBounds',
               max_iterations: int,
               scorer: ResultScorer,
               resume_study: bool = False,
               study_name: str = '',
               trse_context_file: str = 'trse_context.json',
               trial_history_context: dict = None,
               study_identity: dict = None) -> Dict:   # [RISK-2 s129b]
        from optuna.samplers import RandomSampler
        sampler = RandomSampler(seed=self.seed)
        return self.run_optimization(
            objective_function, bounds, max_iterations, scorer,
            sampler=sampler,
            sampler_metadata=describe_sampler(
                sampler, strategy='optuna_random_control',
                seed=self.seed, n_startup_trials=None, multivariate=None),
            resume_study=resume_study, study_name=study_name,
            trse_context_file=trse_context_file,
            trial_history_context=trial_history_context,
            study_identity=_resolve_study_identity(self, study_identity))


# Operator-selected sampler arms. Deliberately NOT wired to any advisor,
# WATCHER policy or strategy_recommendation.json — see the class docstrings.
SAMPLER_ENTRYPOINTS = {
    'optuna_bayesian': OptunaBayesianSearch,
    'optuna_random_control': OptunaRandomSearch,
}


# ============================================================================
# SKLEARN GAUSSIAN PROCESS OPTIMIZATION (FALLBACK)
# ============================================================================

class GaussianProcessBayesianSearch:
    """Bayesian optimization using sklearn Gaussian Processes"""
    
    def __init__(self, n_initial_points=5, acquisition='ucb', seed=None):
        """
        Args:
            n_initial_points: Number of random points before using GP
            acquisition: 'ucb', 'ei', or 'pi'
            seed: Random seed
        """
        if not SKLEARN_GP_AVAILABLE:
            raise ImportError("scikit-learn not available")
        
        self.n_initial_points = n_initial_points
        self.acquisition = acquisition
        self.seed = seed
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
    
    def _config_to_vector(self, config: WindowConfig, bounds: 'SearchBounds') -> np.ndarray:
        """Convert config to normalized vector [0, 1]"""
        session_idx = bounds.session_options.index(config.sessions)
        return np.array([
            (config.window_size - bounds.min_window_size) / (bounds.max_window_size - bounds.min_window_size),
            (config.offset - bounds.min_offset) / (bounds.max_offset - bounds.min_offset),
            session_idx / max(1, len(bounds.session_options) - 1),
            (config.skip_min - bounds.min_skip_min) / max(1, bounds.max_skip_min - bounds.min_skip_min),
            (config.skip_max - bounds.min_skip_max) / max(1, bounds.max_skip_max - bounds.min_skip_max)
        ])
    
    def _vector_to_config(self, vec: np.ndarray, bounds: 'SearchBounds') -> WindowConfig:
        """Convert normalized vector to config"""
        window_size = int(np.clip(
            vec[0] * (bounds.max_window_size - bounds.min_window_size) + bounds.min_window_size,
            bounds.min_window_size,
            bounds.max_window_size
        ))
        offset = int(np.clip(
            vec[1] * (bounds.max_offset - bounds.min_offset) + bounds.min_offset,
            bounds.min_offset,
            bounds.max_offset
        ))
        session_idx = int(np.clip(
            vec[2] * len(bounds.session_options),
            *bounds.session_indices()   # [s935a B2] the offered sets only
        ))
        skip_min = int(np.clip(
            vec[3] * (bounds.max_skip_min - bounds.min_skip_min) + bounds.min_skip_min,
            bounds.min_skip_min,
            bounds.max_skip_min
        ))
        skip_max = int(np.clip(
            vec[4] * (bounds.max_skip_max - bounds.min_skip_max) + bounds.min_skip_max,
            bounds.min_skip_max,
            bounds.max_skip_max
        ))
        
        # Ensure skip_max >= skip_min
        skip_max = max(skip_max, skip_min)
        
        return WindowConfig(
            window_size=window_size,
            offset=offset,
            sessions=bounds.session_options[session_idx],
            skip_min=skip_min,
            skip_max=skip_max,
            forward_threshold=bounds.default_forward_threshold,
            reverse_threshold=bounds.default_reverse_threshold
        )
    
    def _acquisition_function(self, gp, X_train, y_train, X_new, kappa=2.0):
        """Upper Confidence Bound acquisition function"""
        mu, sigma = gp.predict(X_new.reshape(1, -1), return_std=True)
        if self.acquisition == 'ucb':
            return mu + kappa * sigma
        elif self.acquisition == 'ei':
            # Expected Improvement
            best = np.max(y_train)
            z = (mu - best) / (sigma + 1e-9)
            from scipy.stats import norm
            return (mu - best) * norm.cdf(z) + sigma * norm.pdf(z)
        else:  # pi - probability of improvement
            from scipy.stats import norm
            best = np.max(y_train)
            z = (mu - best) / (sigma + 1e-9)
            return norm.cdf(z)
    
    def search(self,
               objective_function: Callable,
               bounds: 'SearchBounds',
               max_iterations: int,
               scorer: ResultScorer) -> Dict:
        """Run Gaussian Process Bayesian optimization"""
        
        print(f"\n{'='*80}")
        print(f"🎯 BAYESIAN OPTIMIZATION (Gaussian Process)")
        print(f"   Initial random points: {self.n_initial_points}")
        print(f"   Acquisition: {self.acquisition}")
        print(f"{'='*80}\n")
        
        all_results = []
        best_result = None
        best_score = float('-inf')
        
        X_train = []
        y_train = []
        
        # Phase 1: Random initialization
        for i in range(min(self.n_initial_points, max_iterations)):
            # Random config
            config = WindowConfig(
                window_size=random.randint(bounds.min_window_size, bounds.max_window_size),
                offset=random.randint(bounds.min_offset, bounds.max_offset),
                sessions=random.choice(bounds.session_options[  # [s935a B2] offered sets only
                    bounds.session_indices()[0]:bounds.session_indices()[1] + 1]),
                skip_min=random.randint(bounds.min_skip_min, bounds.max_skip_min),
                skip_max=random.randint(bounds.min_skip_max, bounds.max_skip_max),
                forward_threshold=round(random.uniform(bounds.min_forward_threshold, bounds.max_forward_threshold), 2),
                reverse_threshold=round(random.uniform(bounds.min_reverse_threshold, bounds.max_reverse_threshold), 2)
            )
            config.skip_max = max(config.skip_max, config.skip_min)
            
            result = objective_function(config)
            result.iteration = i
            score = scorer.score(result)
            
            all_results.append(result)
            X_train.append(self._config_to_vector(config, bounds))
            y_train.append(score)
            
            if score > best_score:
                best_score = score
                best_result = result
                print(f"✨ NEW BEST [Init {i + 1}]: {config.description()}")
                print(f"   Score: {score:.2f} (Bidirectional: {result.bidirectional_count})\n")
            else:
                print(f"   Init {i + 1}: {config.description()} → Score: {score:.2f}")
        
        # Phase 2: GP-guided search
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        
        kernel = Matern(nu=2.5)
        gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10)
        
        for i in range(self.n_initial_points, max_iterations):
            # Fit GP to current data
            gp.fit(X_train, y_train)
            
            # Find best point via acquisition function
            n_candidates = 1000
            X_candidates = np.random.rand(n_candidates, 5)
            
            acquisition_values = []
            for x in X_candidates:
                acq = self._acquisition_function(gp, X_train, y_train, x)
                acquisition_values.append(acq[0] if hasattr(acq, '__len__') else acq)
            
            best_idx = np.argmax(acquisition_values)
            x_next = X_candidates[best_idx]
            
            # Convert to config
            config = self._vector_to_config(x_next, bounds)
            
            # Evaluate
            result = objective_function(config)
            result.iteration = i
            score = scorer.score(result)
            
            all_results.append(result)
            X_train = np.vstack([X_train, x_next])
            y_train = np.append(y_train, score)
            
            if score > best_score:
                best_score = score
                best_result = result
                print(f"✨ NEW BEST [GP {i + 1}]: {config.description()}")
                print(f"   Score: {score:.2f} (Bidirectional: {result.bidirectional_count})\n")
            else:
                print(f"   GP {i + 1}: {config.description()} → Score: {score:.2f}")
        
        print(f"\n{'='*80}")
        print(f"🏆 OPTIMIZATION COMPLETE")
        print(f"   Best score: {best_score:.2f}")
        print(f"   Best config: {best_result.config.description()}")
        print(f"{'='*80}\n")
        
        return {
            'strategy': 'gaussian_process_bayesian',
            'best_config': best_result.config.to_dict(),
            'best_result': best_result.to_dict(),
            'best_score': best_score,
            'all_results': [r.to_dict() for r in all_results],
            'iterations': len(all_results)
        }


# ============================================================================
# CONVENIENCE FUNCTION
# ============================================================================

def create_bayesian_optimizer(method='auto', **kwargs):
    """
    Create appropriate Bayesian optimizer
    
    Args:
        method: 'auto', 'optuna', or 'sklearn'
        **kwargs: Additional arguments for the optimizer
        
    Returns:
        Bayesian optimizer instance
    """
    if method == 'auto':
        if OPTUNA_AVAILABLE:
            return OptunaBayesianSearch(**kwargs)
        elif SKLEARN_GP_AVAILABLE:
            return GaussianProcessBayesianSearch(**kwargs)
        else:
            raise ImportError("Neither Optuna nor scikit-learn available for Bayesian optimization")
    elif method == 'optuna':
        return OptunaBayesianSearch(**kwargs)
    elif method == 'sklearn':
        return GaussianProcessBayesianSearch(**kwargs)
    else:
        raise ValueError(f"Unknown method: {method}")


if __name__ == "__main__":
    print("🎯 Bayesian Optimization Module")
    print(f"   Optuna available: {OPTUNA_AVAILABLE}")
    print(f"   sklearn GP available: {SKLEARN_GP_AVAILABLE}")
    
    if OPTUNA_AVAILABLE:
        print("\n✅ Recommended: Use Optuna-based Bayesian optimization")
    elif SKLEARN_GP_AVAILABLE:
        print("\n✅ Available: sklearn Gaussian Process optimization")
    else:
        print("\n❌ Install Optuna: pip install optuna")
