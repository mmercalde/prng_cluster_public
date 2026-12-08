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

    def save_best_so_far(study, trial):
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
                    temp_surv = _patch_Path(output_survivors_path).with_suffix(".tmp")
                    with open(temp_surv, "w") as f:
                        _patch_json.dump(survivors, f)
                    temp_surv.rename(output_survivors_path)
                    print(f"[SAVE] Trial {trial.number}: {len(survivors)} survivors saved")
        else:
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
                session_idx = trial.suggest_int('session_idx',
                                               0,
                                               len(bounds.session_options) - 1)
            else:
                # On: the anchor's range depends on the window size and the session filter,
                # so both are drawn first. `offset` keeps its legacy name (= window_anchor,
                # as canonical array 4 does). A pinned (enqueued) value is a fixed param and
                # Optuna would only WARN when it is out of range, so every choice, sampled or
                # pinned, is validated by the one route before WindowConfig exists.
                session_idx = trial.suggest_int('session_idx',
                                               0,
                                               len(bounds.session_options) - 1)
                _ad_sessions = bounds.session_options[session_idx]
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
                sessions=bounds.session_options[session_idx],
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
        import glob as _glob
        import os as _os

        # --- Resume logic (S114/S116 patch, upgraded S115 R4) ---
        # resume_study=True: find most recent incomplete DB and continue
        # resume_study=False (default): always create fresh study
        # S115 R4: n_parallel>1 uses JournalFileBackend (no SQLite write-lock contention)
        _resume = False
        _resumed_completed = 0
        _fresh_study_name = f"window_opt_{int(time.time())}"
        _fresh_storage_path = f"sqlite:///{_OPTUNA_STORAGE_BASE}/optuna_studies/{_fresh_study_name}.db"

        if resume_study:
            from utils.step1_sampler import (resume_identity_conflict as _s1s_resume_conflict,
                                             Step1SamplerError as _S1SamResumeErr)
            # specific study_name takes priority over auto-select
            if study_name:
                _candidate_dbs = [f"optuna_studies/{study_name}.db"]
                print(f"   🔄 Requested study: {study_name}")
            else:
                _candidate_dbs = sorted(
                    _glob.glob("optuna_studies/window_opt_*.db"),
                    key=_os.path.getmtime,
                    reverse=True
                )
            _resume_found = False
            _autopick_refusals = []
            for _candidate_db in _candidate_dbs:
                if not _os.path.exists(_candidate_db):
                    print(f"   ⚠️  Study DB not found: {_candidate_db}")
                    continue
                _candidate_name = _os.path.splitext(_os.path.basename(_candidate_db))[0]
                _candidate_storage = f"sqlite:///{_OPTUNA_STORAGE_BASE}/{_candidate_db}"
                try:
                    _candidate_study = optuna.load_study(
                        study_name=_candidate_name,
                        storage=_candidate_storage
                    )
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
                except _S1SamResumeErr:
                    raise
                except Exception as _e:
                    print(f"   ⚠️  Could not load {_candidate_name} ({_e})")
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

        if not _resume:
            # S125: always SQLite (JournalFileBackend removed -- n_parallel parallelism
            # now owned by multiprocessing dispatcher in integration layer; n_jobs=1 here)
            study_name = _fresh_study_name
            storage_path = _fresh_storage_path

        # S115 M2: ThresholdPruner as secondary safety net
        _pruner = optuna.pruners.ThresholdPruner(lower=1.0) if self.enable_pruning else optuna.pruners.NopPruner()

        study = optuna.create_study(
            study_name=study_name,
            storage=storage_path,
            direction='maximize',
            sampler=sampler,
            pruner=_pruner,
            load_if_exists=_resume
        )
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
            0,
            len(bounds.session_options) - 1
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
                sessions=random.choice(bounds.session_options),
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
