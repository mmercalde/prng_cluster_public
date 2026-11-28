#!/usr/bin/env python3
"""
Inner Episode Trainer for Selfplay
===================================

Trains tree models (LightGBM, XGBoost, CatBoost) and, when selected, the Step 5
neural net for selfplay inner episodes.
Returns PROXY metrics for Optuna optimization - NOT ground truth hit rate.

Devices (owner direction 2026-11-23 08:19, "The first choice is GPU"; anything on CPU
runs multi-core). Lead decision D3 (2026-11-27, Beta X-SELFPLAY-NN R1 Q4):
  * The neural net, when named, asks for the card first ('cuda:0' in every profile). The
    caller's CUDA_VISIBLE_DEVICES is never overwritten: 'cuda:N' is the N-th device of the
    caller's allowed set, and an empty or 'none'/'-1' mask means no card. With no CUDA device
    visible to the child, the NN trains on the processor with torch threads = n_jobs, and the
    requested device, actual device, reason and thread count are recorded. A card that was
    selected and then fails (warm-up or training) is reported as a failure, never a silent
    fallback. torch is imported and CUDA discovered only inside the child.
  * Trees keep today's in-process processor path by default ('cpu' profile). The 'gpu' profile
    (XGBoost, CatBoost on the card, each fold in a subprocess) is opt-in only.
The neural net ALWAYS trains in a subprocess (selfplay_fold_worker.py), through
train_single_trial.train_neural_net, the Step 5 code path with its S121 y-normalisation, with
scale_guard='value_constant' passed explicitly (D2), then passes the fail-closed NN-VERIFY (D4).

Per CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:
- Selfplay optimizes proxy rewards (R², stability, etc)
- Selfplay NEVER sees ground-truth outcomes
- Output is hypothesis (learned_policy_candidate.json), NOT decision

Author: Team Alpha
Version: 1.1.0
Date: 2026-01-29

Changelog:
- v1.2.0: selfplay-NN lane 1 (2026-11-27, from origin/selfplay-nn 1338194, lead decisions D1-D7):
          neural_net builder through the Step 5 trainer in a subprocess; guard narrowed to
          random_forest; D3 device rule; D4 NN-VERIFY; D6 run-scoped fold folders; n_jobs cap
          kept as a setting, OFF by default (D7). LL-12 fit_predict_neural_net / X_score seam
          NOT carried (lane 3, item 6). Tree CPU path unchanged.
- v1.1.0: S83 Phase 8A -- episode diagnostics (eval_set + side-channel pattern)
- v1.0.3: Cap train_val_gap at 5.0 to prevent numerical instability with near-zero MSE
- v1.0.2: Fixed nested features loading for survivors_with_scores.json format
- v1.0.1: Team Beta improvements (R² floor, NaN guard, OMP_NUM_THREADS safety)
- v1.0.0: Initial implementation
"""

import numpy as np
import json
import os
import sys
import shutil
import subprocess
import time
import logging
import hashlib
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Any
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# ML Libraries
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Chapter 14 Phase 8A: Training Diagnostics (best-effort, non-fatal)  # S83_PHASE8A_DIAG
try:
    from training_diagnostics import TrainingDiagnostics
    DIAGNOSTICS_AVAILABLE = True
except ImportError:
    DIAGNOSTICS_AVAILABLE = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('inner_episode_trainer')


# =============================================================================
# Data Classes
# =============================================================================

def cores_present() -> int:
    """CPU cores this process may run on (affinity-aware), at least 1."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def cap_n_jobs(requested: int) -> int:
    """Cap a thread count at the cores present (owner direction 2026-11-23 08:19).

    Used only when the setting n_jobs_cap is True (lead decision D7: default OFF, so the
    tracked n_jobs 22 behaves as on main 33f21ea).

    The tracked configs/selfplay_config.json asks for 22 threads; VM101 has 8. A request
    above the cores present is cut to the cores present, never raised. Values < 1 are an
    error (the selfplay orchestrator resolves its own -1 'auto' before calling this).
    """
    requested = int(requested)
    if requested < 1:
        raise ValueError(f"n_jobs must be >= 1 after auto-resolution, got {requested}")
    return min(requested, cores_present())


# Device profiles (declared, owner direction 2026-11-23 08:19). Values are the device
# each model family uses unless TrainerConfig.model_devices overrides it.
#   'cpu': trees on CPU, multi-core (n_jobs threads), in-process as on 33f21ea. Default.
#          neural_net asks for the card first even here (D3); no card visible -> processor.
#   'gpu': opt-in. xgboost, catboost on CUDA too (each fold in a subprocess);
#          lightgbm on CPU, as Step 5 forces it (meta_prediction_optimizer_anti_overfit.py:265-266).
# TODO-E2E-NN-6: the 'gpu' profile ran once on a 300-row synthetic fixture (2026-11-23, owner go 08:29); not yet on run-H-sized data.
DEVICE_PROFILES: Dict[str, Dict[str, str]] = {
    'cpu': {'lightgbm': 'cpu', 'xgboost': 'cpu', 'catboost': 'cpu', 'neural_net': 'cuda:0'},
    'gpu': {'lightgbm': 'cpu', 'xgboost': 'cuda:0', 'catboost': 'cuda:0', 'neural_net': 'cuda:0'},
}
GPU_FALLBACK_MODES = ('fail', 'cpu')

# Neural-net options passed to train_single_trial.train_neural_net. Defaults mirror what
# Step 5 forces for the NN: normalize_features and use_leaky_relu ON
# (meta_prediction_optimizer_anti_overfit.py:240-246). `params` empty means
# train_single_trial's own defaults (hidden [256,128,64], dropout 0.3, lr 0.001,
# epochs 100, patience 15, batch 128, adam; train_single_trial.py:522-601).
# `seed` None means TrainerConfig.random_state.
NN_OPTION_DEFAULTS: Dict[str, Any] = {
    'params': {},
    'normalize_features': True,
    'use_leaky_relu': True,
    'dropout': None,
    'batch_mode': 'auto',
    'seed': None,
    # NN input scale guard (utils/nn_feature_scaler.py). D2: selfplay passes 'value_constant'
    # EXPLICITLY (an omitted guard in train_single_trial means legacy_zero_std). None here also
    # resolves to 'value_constant'; 'legacy_zero_std' = the old == 0 rule, for comparison runs.
    'scale_guard': 'value_constant',
    'near_constant_rel_spread': None,   # value_constant only; None = OFF
}


@dataclass
class TrainerConfig:
    """Configuration for inner episode training."""

    # Model selection. Default stays trees only (owner has not yet approved an NN episode).
    # neural_net is selectable: the earlier poor NN result ("500,000x worse MSE") was
    # measured before S121 added y-normalisation (docs/SESSION_CHANGELOG_20260307_S121.md:20-42,
    # commit 6e5f76c). The NN runs through train_single_trial.train_neural_net, which
    # carries that fix. random_forest stays forbidden.
    model_types: List[str] = field(default_factory=lambda: ['lightgbm', 'xgboost', 'catboost'])

    # Training parameters
    n_estimators: int = 100
    k_folds: int = 3  # Reduced for selfplay speed

    # Thread allocation (per worker). Capped at the cores present only when n_jobs_cap (D7, off).
    n_jobs: int = 3  # Default for rigs (i5-9400/8400 have 6 cores, 2 workers)

    # Validation
    test_size: float = 0.2
    random_state: int = 42

    # Timeout (seconds)
    timeout: float = 60.0

    # -- Devices and subprocess models (v1.2.0) --------------------------------
    device_profile: str = 'cpu'                 # key of DEVICE_PROFILES
    model_devices: Dict[str, str] = field(default_factory=dict)  # per-model override
    gpu_fallback: str = 'fail'                  # 'fail' (default) | 'cpu' (Step 5 style, recorded)
    nn_options: Dict[str, Any] = field(default_factory=dict)     # merged over NN_OPTION_DEFAULTS
    # D6 fold storage: folds go in <fold_work_root>/<run_storage_id>/folds/<model>_<episode_tag>_f<k>/.
    # fold_work_root None -> <code_root>/data/selfplay_runs (the orchestrator passes it resolved
    # against SelfplayConfig.project_root). run_storage_id None -> one id generated per process.
    # subprocess_work_dir, when set, is the exact absolute folds folder (overrides both).
    fold_work_root: Optional[str] = None
    run_storage_id: Optional[str] = None
    episode_tag: str = 'e000'
    subprocess_work_dir: Optional[str] = None
    subprocess_timeout_s: float = 900.0         # per fold
    keep_subprocess_artifacts: bool = False     # keep fold npz/checkpoint/logs after success
    keep_failed_fold_data: bool = False         # F7: keep fold_data.npz of a FAILED NN fold (logs always kept)
    code_root: Optional[str] = None             # None -> directory of this file
    python_executable: Optional[str] = None     # None -> sys.executable
    n_jobs_requested: Optional[int] = None      # set by __post_init__ (record of the request)
    n_jobs_cap: bool = False                    # D7: cap n_jobs at the cores present; OFF by default
    # CatBoost on GPU reserves gpu_ram_part of the card's memory up front (its default 0.95
    # took 11.2 GB of the 12 GB RTX 3080 Ti in the 2026-11-23 fixture check). 0.2 keeps it
    # near 2.4 GB on VM101 (owner limit for fixture checks: 3 GB). Ignored on CPU.
    catboost_gpu_ram_part: float = 0.2
    # Number of features kept in ProxyMetrics.top_features (mean importance over folds).
    # Default 5 = the value hard-coded before v1.2.0 (unchanged output).
    top_features_n: int = 5

    def __post_init__(self):
        if self.n_jobs_requested is None:
            self.n_jobs_requested = self.n_jobs
        if self.n_jobs_cap:
            self.n_jobs = cap_n_jobs(self.n_jobs)
        if self.device_profile not in DEVICE_PROFILES:
            raise ValueError(f"device_profile must be one of {sorted(DEVICE_PROFILES)}, "
                             f"got {self.device_profile!r}")
        if self.gpu_fallback not in GPU_FALLBACK_MODES:
            raise ValueError(f"gpu_fallback must be one of {GPU_FALLBACK_MODES}, "
                             f"got {self.gpu_fallback!r}")
        if not (0.0 < float(self.catboost_gpu_ram_part) <= 0.95):
            raise ValueError(f"catboost_gpu_ram_part must be in (0, 0.95], got {self.catboost_gpu_ram_part!r}")
        if int(self.top_features_n) < 1:
            raise ValueError(f"top_features_n must be >= 1, got {self.top_features_n!r}")
        # F4: each id is ONE safe path part, so a fold folder can never leave <fold_work_root>.
        if self.run_storage_id is not None:
            check_safe_path_part('run_storage_id', self.run_storage_id)
        check_safe_path_part('episode_tag', self.episode_tag)
        unknown = set(self.nn_options) - set(NN_OPTION_DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown nn_options keys: {sorted(unknown)}; "
                             f"allowed {sorted(NN_OPTION_DEFAULTS)}")

    def to_dict(self) -> Dict:
        return asdict(self)


_SAFE_PATH_PART = r'[A-Za-z0-9._-]+'


def check_safe_path_part(name: str, value: Any) -> str:
    """F4: value must be one safe path part: ^[A-Za-z0-9._-]+$, not '.' or '..'.

    Same character class as training_diagnostics.w3_safe_id, without its length cap (the
    generated storage id is ~30 characters). ValueError otherwise.
    """
    import re
    if (not isinstance(value, str) or not re.fullmatch(_SAFE_PATH_PART, value)
            or value in ('.', '..') or os.sep in value or '/' in value or '..' in value):
        raise ValueError(f"{name} must be one safe path part (^[A-Za-z0-9._-]+$, no '..', "
                         f"not '.'), got {value!r}")
    return value


def _validate_device_string(device: str) -> str:
    if device == 'cpu':
        return device
    if device.startswith('cuda:') and device[5:].isdigit():
        return device
    raise ValueError(f"Device must be 'cpu' or 'cuda:<N>', got {device!r}")


def resolve_model_device(config: 'TrainerConfig', model_type: str) -> str:
    """Device a model family trains on: explicit override, else the profile. Fail-closed."""
    profile = DEVICE_PROFILES[config.device_profile]
    device = config.model_devices.get(model_type, profile.get(model_type, 'cpu'))
    device = _validate_device_string(device)
    if model_type == 'lightgbm' and device != 'cpu':
        raise ValueError("lightgbm runs on CPU only in selfplay (Step 5 forces LightGBM CPU, "
                         "meta_prediction_optimizer_anti_overfit.py:265-266)")
    return device


def resolve_nn_options(config: 'TrainerConfig') -> Dict[str, Any]:
    opts = dict(NN_OPTION_DEFAULTS)
    opts.update(config.nn_options)
    opts['params'] = dict(opts.get('params') or {})
    if opts['seed'] is None:
        opts['seed'] = int(config.random_state)
    from utils.nn_feature_scaler import (validate_scale_guard, validate_near_constant,
                                         SCALE_GUARD_SELFPLAY)
    # D2: selfplay always REQUESTS a guard; None -> value_constant (never the legacy default).
    opts['scale_guard'] = validate_scale_guard(opts['scale_guard'] or SCALE_GUARD_SELFPLAY)
    if opts['batch_mode'] not in ('auto', 'mini', 'full'):
        raise ValueError(f"nn_options batch_mode must be auto|mini|full, got {opts['batch_mode']!r}")
    opts['near_constant_rel_spread'] = validate_near_constant(opts['near_constant_rel_spread'])
    if opts['scale_guard'] == 'legacy_zero_std' and opts['near_constant_rel_spread'] is not None:
        raise ValueError("near_constant_rel_spread applies to scale_guard='value_constant' only")
    return opts


@dataclass
class ProxyMetrics:
    """
    Proxy metrics for selfplay optimization.
    
    CRITICAL: These are PROXY rewards, NOT ground-truth hit rate.
    Per contract, selfplay learns from these signals, not real outcomes.
    
    NOTE on train_val_gap:
    When targets are highly predictable (MSE near machine precision),
    the ratio val_mse/train_mse can explode (e.g., 45x) even when both
    errors are essentially zero. This is numerical instability, not
    real overfitting. The gap is capped at 5.0 to prevent this.
    """
    
    # Core metrics
    val_r2: float = 0.0           # Validation R² (generalization signal)
    val_mae: float = 0.0          # Validation MAE
    val_mse: float = 0.0          # Validation MSE
    
    # Stability metrics
    fold_std: float = 0.0         # Std dev across K folds (lower = more stable)
    train_val_gap: float = 0.0    # Overfit ratio (closer to 1.0 = better)
    
    # Consistency metrics
    prediction_std: float = 0.0   # Std of predictions (spread)
    prediction_range: float = 0.0 # Max - min prediction
    
    # Training info
    model_type: str = ''
    training_time_ms: float = 0.0
    n_samples: int = 0
    n_features: int = 0
    
    # Feature importance (top 5)
    top_features: List[Tuple[str, float]] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        result = asdict(self)
        # Convert tuples to list for JSON serialization
        result['top_features'] = [(k, float(v)) for k, v in self.top_features]
        return result
    
    @property
    def fitness(self) -> float:
        """
        Combined fitness score for Optuna optimization.
        Higher is better.
        
        Balances:
        - Generalization (R²)
        - Stability (low fold_std)
        - No overfitting (train_val_gap close to 1.0)
        """
        # R² is primary signal (0 to 1, higher better)
        # Floor of 0.05 forces minimal explanatory signal before stability can help
        r2_component = max(0, self.val_r2 - 0.05)
        
        # Stability penalty (0 to 1, lower fold_std better)
        stability_penalty = min(1.0, self.fold_std * 10)
        
        # Overfit penalty (1.0 is perfect, >1.5 is bad)
        overfit_penalty = max(0, (self.train_val_gap - 1.0) * 0.5)
        
        # Combined fitness
        fitness = r2_component - 0.2 * stability_penalty - 0.3 * overfit_penalty
        
        return fitness


@dataclass 
class TrainingResult:
    """Result from training a single model."""
    
    success: bool
    model_type: str
    metrics: Optional[ProxyMetrics] = None
    error: Optional[str] = None
    diagnostics: Optional[Dict[str, Any]] = None  # S83_PHASE8A_DIAG
    # v1.2.0: per-fold subprocess records (device, y_mean/y_std, scaler, cross-checks).
    # None for in-process CPU trees, so their to_dict() output is unchanged.
    model_details: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict:
        d = {
            'success': self.success,
            'model_type': self.model_type,
            'metrics': self.metrics.to_dict() if self.metrics else None,
            'error': self.error,
            'diagnostics': self.diagnostics,  # S83_PHASE8A_DIAG
        }
        if self.model_details is not None:
            d['model_details'] = self.model_details
        return d


# =============================================================================
# Model Builders
# =============================================================================

def build_lightgbm(config: TrainerConfig) -> lgb.LGBMRegressor:
    """Build LightGBM regressor for CPU training."""
    return lgb.LGBMRegressor(
        n_estimators=config.n_estimators,
        n_jobs=config.n_jobs,
        device='cpu',  # NEVER 'gpu' on rigs (8-11x slower)
        verbose=-1,
        random_state=config.random_state,
        # Fast defaults for selfplay
        max_bin=63,
        num_leaves=31,
        learning_rate=0.1,
    )


def build_xgboost(config: TrainerConfig, device: str = 'cpu') -> xgb.XGBRegressor:
    """Build XGBoost regressor (CPU; CUDA when called inside a GPU fold subprocess)."""
    gpu_kwargs = {}
    if device != 'cpu':
        # Step 5 style (train_single_trial.py:301-303): hist + cuda:0. The subprocess
        # sees exactly one GPU through CUDA_VISIBLE_DEVICES, so in-process it is cuda:0.
        gpu_kwargs = {'device': device}
    return xgb.XGBRegressor(
        n_estimators=config.n_estimators,
        n_jobs=config.n_jobs,
        tree_method='hist',  # CPU optimized
        verbosity=0,
        random_state=config.random_state,
        # Fast defaults for selfplay
        max_depth=6,
        learning_rate=0.1,
        **gpu_kwargs,
    )


def build_catboost(config: TrainerConfig, device: str = 'cpu') -> CatBoostRegressor:
    """Build CatBoost regressor (CPU; GPU when called inside a GPU fold subprocess)."""
    gpu_kwargs = {}
    if device != 'cpu':
        # Step 5 style (train_single_trial.py:392-393): task_type GPU, devices '0'.
        gpu_kwargs = {'task_type': 'GPU', 'devices': device.split(':', 1)[1],
                      'gpu_ram_part': float(config.catboost_gpu_ram_part)}
    return CatBoostRegressor(
        iterations=config.n_estimators,
        thread_count=config.n_jobs,
        verbose=0,
        random_seed=config.random_state,
        # Fast defaults for selfplay
        depth=6,
        learning_rate=0.1,
        **gpu_kwargs,
    )


def build_neural_net(config: TrainerConfig, device: str = 'cpu') -> Dict[str, Any]:
    """Neural-net 'builder' for selfplay: returns the subprocess training spec.

    The network itself is built and trained inside selfplay_fold_worker.py by
    train_single_trial.train_neural_net (the Step 5 code path: input scaler on the
    training fold :482-495, S121 y-normalisation :497-510, inverse :687-690). Nothing of
    that code is copied here; the parent process never imports torch.
    """
    return {'model_type': 'neural_net', 'device': device, 'nn_options': resolve_nn_options(config)}


MODEL_BUILDERS = {
    'lightgbm': build_lightgbm,
    'xgboost': build_xgboost,
    'catboost': build_catboost,
    'neural_net': build_neural_net,
}

# Models that never train in the parent process.
SUBPROCESS_ONLY_MODELS = frozenset({'neural_net'})
# Still forbidden in selfplay inner episodes (unchanged).
FORBIDDEN_MODEL_TYPES = frozenset({'random_forest'})


# =============================================================================
# Training Functions
# =============================================================================

# S83 Phase 8A: Module-level diagnostics side-channel  # S83_PHASE8A_DIAG
# Fold diagnostics appended here by train_single_fold(), read by train().
# Cleared before each train_model_kfold() call.
_FOLD_DIAGNOSTICS_COLLECTOR: List[Dict] = []
# v1.2.0: per-fold records from subprocess folds, same side-channel pattern.
# Cleared before each train_model_kfold() call.
_SUBPROCESS_FOLD_RECORDS: List[Dict] = []


def train_single_fold(
    model_type: str,
    config: TrainerConfig,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: Optional[List[str]] = None,
    enable_diagnostics: bool = False,  # S83_PHASE8A_DIAG
) -> Tuple[float, float, float, float, np.ndarray, Optional[np.ndarray]]:
    """
    Train single fold and return metrics.

    Return signature UNCHANGED. If enable_diagnostics=True, fold diagnostics
    are appended to _FOLD_DIAGNOSTICS_COLLECTOR (side-channel, best-effort).

    v1.2.0 dispatch: CPU trees train here, in-process, exactly as before. The neural
    net, and any tree whose declared device is not 'cpu', trains in a fresh subprocess
    (GPU isolation invariant).

    Returns:
        (train_mse, val_mse, val_mae, val_r2, predictions, feature_importance)
    """
    if not MODEL_BUILDERS.get(model_type):
        raise ValueError(f"Unknown model type: {model_type}")
    device = resolve_model_device(config, model_type)
    if model_type in SUBPROCESS_ONLY_MODELS or device != 'cpu':
        return _train_fold_subprocess(
            model_type, device, config, X_train, y_train, X_val, y_val,
            feature_names, enable_diagnostics,
        )
    return _train_single_fold_inprocess(
        model_type, config, X_train, y_train, X_val, y_val, feature_names,
        enable_diagnostics=enable_diagnostics,
    )


def _train_single_fold_inprocess(
    model_type: str,
    config: TrainerConfig,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: Optional[List[str]] = None,
    enable_diagnostics: bool = False,  # S83_PHASE8A_DIAG
    device: str = 'cpu',
) -> Tuple[float, float, float, float, np.ndarray, Optional[np.ndarray]]:
    """The pre-v1.2.0 body of train_single_fold, for tree models.

    Runs in the parent for CPU trees, and inside selfplay_fold_worker.py for a tree on
    a GPU device (`device` is then the in-process device, e.g. 'cuda:0').
    """
    if model_type in SUBPROCESS_ONLY_MODELS:
        raise ValueError(f"{model_type} never trains in-process; use train_single_fold")
    # Build model
    builder = MODEL_BUILDERS.get(model_type)
    if not builder:
        raise ValueError(f"Unknown model type: {model_type}")

    model = builder(config) if device == 'cpu' else builder(config, device=device)
    
    # -- S83 Phase 8A: Train with eval_set for round data --------  # S83_PHASE8A_DIAG
    try:
        if model_type == 'lightgbm':
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                eval_names=['validation'],
            )
        elif model_type == 'xgboost':
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
        elif model_type == 'catboost':
            model.fit(
                X_train, y_train,
                eval_set=(X_val, y_val),
                verbose=False,
            )
        else:
            model.fit(X_train, y_train)
    except TypeError:
        # Fallback if eval_set not supported
        model.fit(X_train, y_train)
    # -- End eval_set wiring -------------------------------------
    
    # Predictions
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    
    # Metrics
    train_mse = mean_squared_error(y_train, train_pred)
    val_mse = mean_squared_error(y_val, val_pred)
    val_mae = mean_absolute_error(y_val, val_pred)
    val_r2 = r2_score(y_val, val_pred)
    
    # Feature importance
    importance = None
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    elif hasattr(model, 'get_feature_importance'):
        importance = model.get_feature_importance()
    
    # -- S83 Phase 8A: Capture fold diagnostics (side-channel) ---  # S83_PHASE8A_DIAG
    if enable_diagnostics and DIAGNOSTICS_AVAILABLE:
        try:
            diag = TrainingDiagnostics.create(model_type, feature_names=feature_names)
            diag.attach(model)
            
            # Feed eval results if available
            if model_type == 'lightgbm' and hasattr(model, 'evals_result_'):
                evals = model.evals_result_
                if 'validation' in evals:
                    metric_key = list(evals['validation'].keys())[0]
                    train_losses = evals.get('training', {}).get(metric_key, [])
                    for i, val_loss in enumerate(evals['validation'][metric_key]):
                        t_loss = train_losses[i] if i < len(train_losses) else val_loss
                        diag.on_round_end(i, float(t_loss), float(val_loss))
            
            elif model_type == 'xgboost' and hasattr(model, 'evals_result'):
                evals_fn = model.evals_result
                if callable(evals_fn):
                    evals = evals_fn()
                    val_key = 'validation_0'
                    if val_key in evals:
                        metric_key = list(evals[val_key].keys())[0]
                        for i, val_loss in enumerate(evals[val_key][metric_key]):
                            diag.on_round_end(i, float(val_loss), float(val_loss))
            
            elif model_type == 'catboost' and hasattr(model, 'get_evals_result'):
                evals = model.get_evals_result()
                if 'validation' in evals:
                    metric_key = list(evals['validation'].keys())[0]
                    learn_key = 'learn' if 'learn' in evals else None
                    for i, val_loss in enumerate(evals['validation'][metric_key]):
                        t_loss = evals[learn_key][metric_key][i] if learn_key else val_loss
                        diag.on_round_end(i, float(t_loss), float(val_loss))
            
            # Set feature importance
            if importance is not None and feature_names:
                imp_len = min(len(feature_names), len(importance))
                imp_dict = dict(zip(feature_names[:imp_len], [float(v) for v in importance[:imp_len]]))
                diag.set_feature_importance(imp_dict)
            
            # Set best iteration if available
            if hasattr(model, 'best_iteration_') and model.best_iteration_ is not None:
                diag.set_best_iteration(model.best_iteration_)
            elif hasattr(model, 'get_best_iteration'):
                try:
                    diag.set_best_iteration(model.get_best_iteration())
                except Exception:
                    pass
            
            diag.set_final_metrics({
                'train_mse': float(train_mse),
                'val_mse': float(val_mse),
                'val_mae': float(val_mae),
                'val_r2': float(val_r2),
            })
            
            _FOLD_DIAGNOSTICS_COLLECTOR.append(diag.get_report())
            diag.detach()
        except Exception as e:
            logger.debug(f"Fold diagnostics capture failed (non-fatal): {e}")
    # -- End diagnostics capture ---------------------------------
    
    return train_mse, val_mse, val_mae, val_r2, val_pred, importance


# =============================================================================
# Subprocess folds (v1.2.0): neural_net always, trees on a GPU device
# =============================================================================

WORKER_SCRIPT = 'selfplay_fold_worker.py'

# NN-VERIFY tolerances (D4).
# Aggregate metrics: the parent's (from the checkpoint's predictions, trainer-convention R2)
# against train_single_trial's own original-scale metrics.
NN_METRIC_RTOL = 1e-3
NN_METRIC_ATOL = 1e-6          # explicit absolute tolerance near zero (R2 near 0, tiny MSE)
NN_Y_STAT_RTOL = 1e-6
NN_Y_STD_GUARD = 1e-8          # train_single_trial.py replaces y_std below this with 1.0
# Per-row parity: checkpoint predictions (Step 6 readers) against the trainer's forward pass.
NN_ROW_RTOL = 1e-4
NN_ROW_ATOL_REL = 1e-5         # absolute tolerance = NN_ROW_ATOL_REL * max(1, y_std)
# R2 edge cases (D4), defined before any comparison:
#  * a fold whose validation target is constant (ss_tot == 0) has R2 = 0.0, train_single_trial's
#    own convention (train_single_trial.py, `if ss_tot > 0 else 0.0`); the parent uses the same
#    formula for the NN, so sklearn's 1.0 / NaN cases never enter the comparison;
#  * a fold with fewer than NN_MIN_FOLD_ROWS training or validation rows is refused for the NN
#    before any child is spawned (cause 'fold_too_small'); the trees are unaffected.
NN_MIN_FOLD_ROWS = 3

_PROCESS_RUN_STORAGE_ID: Optional[str] = None


class NNVerifyError(ValueError):
    """NN-VERIFY failed: the neural net is excluded from selection (D4)."""


class NNFoldTooSmallError(ValueError):
    """A fold is below NN_MIN_FOLD_ROWS rows for the neural net (D4 small-fold rule)."""


def r2_trainer_convention(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R2 exactly as train_single_trial.train_neural_net computes it (0.0 when ss_tot == 0)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0


def _code_root(config: TrainerConfig) -> Path:
    return Path(config.code_root).resolve() if config.code_root else Path(__file__).resolve().parent


def generate_run_storage_id() -> str:
    """One storage id per invocation: UTC timestamp, pid and a random suffix (D6)."""
    import secrets
    return f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}_{secrets.token_hex(3)}"


def _subprocess_work_base(config: TrainerConfig) -> Path:
    """Absolute folds folder for this run (D6). Never /tmp, never the code root itself."""
    global _PROCESS_RUN_STORAGE_ID
    if config.subprocess_work_dir:
        base = Path(config.subprocess_work_dir)
        if not base.is_absolute():
            base = _code_root(config) / base
        return base.resolve()
    root = Path(config.fold_work_root) if config.fold_work_root else Path('data') / 'selfplay_runs'
    if not root.is_absolute():
        root = _code_root(config) / root
    run_id = config.run_storage_id
    if not run_id:
        if _PROCESS_RUN_STORAGE_ID is None:
            _PROCESS_RUN_STORAGE_ID = generate_run_storage_id()
        run_id = _PROCESS_RUN_STORAGE_ID
    return (root / run_id / 'folds').resolve()


def make_fold_dir(base: Path, name: str, max_retries: int = 99) -> Path:
    """Exclusive creation of <base>/<name>; if it exists, <name>_r1 .. _r<max_retries> (D6).

    A folder is never reused or overwritten; after max_retries the fold fails closed.
    """
    base.mkdir(parents=True, exist_ok=True)
    for i in range(max_retries + 1):
        d = base / (name if i == 0 else f"{name}_r{i}")
        try:
            d.mkdir(parents=False, exist_ok=False)
            return d
        except FileExistsError:
            continue
    raise RuntimeError(f"fold folder {base / name} and {max_retries} retries all exist")


_WORKER_MODULE = None


def _worker_module():
    """selfplay_fold_worker.py beside THIS file, loaded by path (stdlib-only at module level),
    so the parent and the child parse CUDA_VISIBLE_DEVICES with the same function (F3)."""
    global _WORKER_MODULE
    if _WORKER_MODULE is None:
        import types
        path = Path(__file__).resolve().parent / WORKER_SCRIPT
        mod = types.ModuleType('_selfplay_fold_worker_for_mask')
        mod.__file__ = str(path)
        # compile + exec, not an import: no __pycache__ is written into the code root.
        exec(compile(path.read_text(), str(path), 'exec'), mod.__dict__)
        _WORKER_MODULE = mod
    return _WORKER_MODULE


def subprocess_env_for_device(device: str, n_jobs: int, base_env: Optional[Dict[str, str]] = None
                              ) -> Tuple[Dict[str, str], str]:
    """Environment and in-process device for a fold subprocess (D3, Beta R1 Q4, fix F3).

    The caller's CUDA_VISIBLE_DEVICES is the allowed set and is never overwritten or widened.
    The allowed set is read the way CUDA reads the mask (selfplay_fold_worker.
    cuda_mask_allowed_entries): entries with spaces stripped, cut at the first entry that is not
    a non-negative integer or a GPU-/MIG- id; so '-1,0' allows NO card.
      cpu     -> CUDA_VISIBLE_DEVICES='' (an empty subset of the allowed set), in-process 'cpu'.
      cuda:N  -> entry N of the allowed set, in-process 'cuda:0':
                 * caller mask unset          -> 'N' (every card is allowed);
                 * allowed set non-empty      -> its entry N (N out of range: ValueError);
                 * allowed set empty          -> the mask is left exactly as the caller set it;
                   the child then finds no CUDA device and trains on the processor, recorded.
    Pure: reads base_env (default os.environ), returns a new dict; nothing global changes.
    """
    cuda_mask_allowed_entries = _worker_module().cuda_mask_allowed_entries
    device = _validate_device_string(device)
    env = dict(os.environ if base_env is None else base_env)
    env['OMP_NUM_THREADS'] = str(n_jobs)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['TFM_SELFPLAY_FOLD_WORKER'] = '1'
    if device == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = ''
        return env, 'cpu'
    n = int(device.split(':', 1)[1])
    mask = env.get('CUDA_VISIBLE_DEVICES')
    allowed = cuda_mask_allowed_entries(mask)
    if allowed is None:
        env['CUDA_VISIBLE_DEVICES'] = str(n)
    elif not allowed:
        pass   # no card in the caller's set: keep it exactly; the child falls back to the processor
    else:
        if n >= len(allowed):
            raise ValueError(f"{device} requested but the caller's CUDA_VISIBLE_DEVICES={mask!r} "
                             f"allows only {len(allowed)} device(s) {allowed!r}")
        env['CUDA_VISIBLE_DEVICES'] = allowed[n]
    return env, 'cuda:0'


def _check_finite(name: str, arr: np.ndarray) -> None:
    if not np.isfinite(np.asarray(arr, dtype=np.float64)).all():
        raise ValueError(f"Non-finite values in {name}; refusing to train")


def _verify_nn_fold(y_train: np.ndarray, X_train: np.ndarray, tst: Dict[str, Any],
                    nn_opts: Dict[str, Any], parent_metrics: Dict[str, float],
                    worker_inputs: Optional[Dict[str, Any]] = None,
                    worker_checks: Optional[Dict[str, Any]] = None,
                    row_preds: Optional[Dict[str, np.ndarray]] = None,
                    X_val: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Fail-closed NN-VERIFY on one fold (D4). Raises NNVerifyError; returns the record.

    1. y-normalisation used the TRAINING fold: train_single_trial's y_mean/y_std AND the
       loaded wrapper's y_mean/y_std equal mean/std of y_train, with the small-std guard;
       y_mean finite, y_std positive and finite.
    2. Scaler (read through models.inference_bundle.load_nn_scaler): flag set when asked,
       arrays finite, shape (n_features,), clamp count == 0 (Step 6 refuses otherwise).
    3. Inputs: the float32 arrays sent to the model in training (train AND validation) hash
       equal to the arrays rebuilt from the checkpoint with Step 6's arithmetic.
    4. Predictions: finite, one per row, and per-row equal to the trainer's own forward pass.
    5. Aggregate metrics: the parent's (trainer-convention R2) equal train_single_trial's
       within rtol NN_METRIC_RTOL, atol NN_METRIC_ATOL.
    F2 (fix pass): the parent fits the scaler ITSELF on its own training fold, with the guard
    the fold used, and requires (a) the scaler stored in the checkpoint to equal it exactly
    after a float32 cast (cause scaler_mismatch) and (b) the trainer's train and val input
    hashes to equal hashes of the parent's own transform of its own fold arrays (cause
    input_hash_mismatch). A wrong-but-finite scaler (fit on train+val, shifted, or X never
    normalised) fails here, not only an inconsistent one.
    """
    wc = worker_checks or {}
    exp_mean = float(np.mean(y_train))
    exp_std_raw = float(np.std(y_train))
    exp_std = 1.0 if exp_std_raw < NN_Y_STD_GUARD else exp_std_raw
    for src, got_mean, got_std in (('train_single_trial', tst.get('y_mean'), tst.get('y_std')),
                                   ('loaded wrapper', (wc.get('wrapper_y') or {}).get('y_mean'),
                                    (wc.get('wrapper_y') or {}).get('y_std'))):
        if got_mean is None or got_std is None:
            raise NNVerifyError(f"NN-VERIFY: {src} has no y_mean/y_std (S121 fields missing)")
        if not (np.isfinite(got_mean) and np.isfinite(got_std) and got_std > 0):
            raise NNVerifyError(f"NN-VERIFY: {src} y_mean={got_mean!r} y_std={got_std!r} "
                                "not finite / not positive")
        if not (np.isclose(got_mean, exp_mean, rtol=NN_Y_STAT_RTOL, atol=1e-12)
                and np.isclose(got_std, exp_std, rtol=NN_Y_STAT_RTOL, atol=1e-12)):
            raise NNVerifyError(
                f"NN-VERIFY: {src} y-normalisation not on the training fold: mean={got_mean!r} "
                f"std={got_std!r}, training fold mean={exp_mean!r} std={exp_std!r}")
    n_features = int(X_train.shape[1])
    if bool(tst.get('normalize_features')) != bool(nn_opts['normalize_features']):
        raise NNVerifyError("NN-VERIFY: normalize_features recorded != requested")
    sc = wc.get('scaler_check') or {}
    if nn_opts['normalize_features']:
        if tst.get('scaler_shape') != [n_features]:
            raise NNVerifyError(f"NN-VERIFY: scaler_shape {tst.get('scaler_shape')} != [{n_features}]")
        if not sc.get('normalize_features'):
            raise NNVerifyError(f"NN-VERIFY: load_nn_scaler returned no scaler (reason {sc.get('reason')!r})")
        if sc.get('mean_shape') != [n_features] or sc.get('scale_shape') != [n_features]:
            raise NNVerifyError(f"NN-VERIFY: loaded scaler shapes {sc.get('mean_shape')}/"
                                f"{sc.get('scale_shape')} != [{n_features}]")
        if sc.get('finite') is not True:
            raise NNVerifyError("NN-VERIFY: loaded scaler arrays are not finite")
        if sc.get('n_clamped') != 0:
            raise NNVerifyError(f"NN-VERIFY: load_nn_scaler clamped {sc.get('n_clamped')} stored "
                                "scale value(s) below 1e-12 (Step 6 would refuse this net)")
        if tst.get('scale_guard') != nn_opts['scale_guard']:
            raise NNVerifyError(f"NN-VERIFY: scale_guard recorded {tst.get('scale_guard')!r} "
                                f"!= requested {nn_opts['scale_guard']!r}")
    parent_scaler = _verify_scaler_against_parent_fit(X_train, X_val, tst, nn_opts, row_preds or {})
    wi = worker_inputs or {}
    for part in ('train', 'val'):
        a, b = tst.get(f'{part}_input_sha256'), wi.get(f'{part}_input_sha256')
        if a is None or b is None or a != b:
            raise NNVerifyError(f"NN-VERIFY: {part} inputs sent to the model ({a}) differ from the "
                                f"inputs rebuilt from the checkpoint ({b})")
    rp = row_preds or {}
    row_check = {}
    atol_row = NN_ROW_ATOL_REL * max(1.0, exp_std)
    for part in ('train', 'val'):
        ck, tr = rp.get(f'{part}_pred'), rp.get(f'trainer_{part}_pred')
        if ck is None or tr is None:
            raise NNVerifyError(f"NN-VERIFY: {part} per-row predictions missing")
        if ck.shape != tr.shape:
            raise NNVerifyError(f"NN-VERIFY: {part} row counts differ {ck.shape} vs {tr.shape}")
        if not (np.isfinite(ck).all() and np.isfinite(tr).all()):
            raise NNVerifyError(f"NN-VERIFY: non-finite {part} predictions")
        if not np.allclose(ck, tr, rtol=NN_ROW_RTOL, atol=atol_row):
            raise NNVerifyError(f"NN-VERIFY: {part} per-row predictions from the checkpoint differ "
                                f"from the trainer's forward pass (max abs diff "
                                f"{float(np.max(np.abs(ck - tr)))!r})")
        row_check[f'{part}_max_abs_diff'] = float(np.max(np.abs(ck - tr))) if ck.size else 0.0
    mismatches = []
    for parent_key, tst_key in (('train_mse', 'train_mse'), ('val_mse', 'val_mse'),
                                ('val_mae', 'val_mae'), ('val_r2', 'r2')):
        a, b = parent_metrics[parent_key], tst.get(tst_key)
        if b is None or not np.isclose(a, b, rtol=NN_METRIC_RTOL, atol=NN_METRIC_ATOL):
            mismatches.append(f"{parent_key}: parent={a!r} train_single_trial={b!r}")
    if mismatches:
        raise NNVerifyError("NN-VERIFY: metrics from the checkpoint's predictions disagree with "
                            "train_single_trial's original-scale metrics: " + "; ".join(mismatches))
    x_std = np.asarray(X_train, dtype=np.float32).std(axis=0)
    return {
        'y_mean_training_fold': exp_mean,
        'y_std_training_fold': exp_std_raw,
        'y_std_guard_applied': exp_std_raw < NN_Y_STD_GUARD,
        'n_zero_scale_features': int((x_std == 0).sum()),
        'n_constant_by_value': int((np.ptp(np.asarray(X_train, dtype=np.float64), axis=0) == 0).sum()),
        'scale_guard': tst.get('scale_guard'),
        'train_inputs_identical_to_step6': True,
        'step6_clamp_fired': sc.get('n_clamped'),
        'row_parity': row_check,
        'metric_cross_check': 'pass',
        'parent_scaler_check': parent_scaler,
    }


def _verify_scaler_against_parent_fit(X_train: np.ndarray, X_val: Optional[np.ndarray],
                                      tst: Dict[str, Any], nn_opts: Dict[str, Any],
                                      rp: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """F2: refit the fold's scaler in the parent and check the stored scaler and input hashes."""
    from utils.nn_feature_scaler import fit_feature_scaler, transform, array_sha256
    if X_val is None:
        raise NNVerifyError("NN-VERIFY: parent validation fold missing; cannot rebuild the "
                            "inputs (cause input_hash_mismatch)")
    guard = nn_opts['scale_guard']
    got_mean, got_scale = rp.get('scaler_mean'), rp.get('scaler_scale')
    if nn_opts['normalize_features']:
        if guard == 'value_constant':
            exp_mean, exp_scale, _ = fit_feature_scaler(
                X_train, near_constant_rel_spread=nn_opts['near_constant_rel_spread'])
            exp_train = transform(X_train, exp_mean, exp_scale)
            exp_val = transform(X_val, exp_mean, exp_scale)
        else:
            # legacy_zero_std: train_single_trial's original Category B lines, same arithmetic.
            exp_mean = X_train.mean(axis=0).astype(np.float32)
            exp_scale = X_train.std(axis=0).astype(np.float32)
            exp_scale[exp_scale == 0] = 1.0
            exp_train = (X_train - exp_mean) / exp_scale
            exp_val = (X_val - exp_mean) / exp_scale
        if got_mean is None or got_scale is None:
            raise NNVerifyError("NN-VERIFY: the worker reported no stored scaler "
                                "(cause scaler_mismatch)")
        exp_mean32 = np.asarray(exp_mean, dtype=np.float32).reshape(-1)
        exp_scale32 = np.asarray(exp_scale, dtype=np.float32).reshape(-1)
        got_mean32 = np.asarray(got_mean, dtype=np.float32).reshape(-1)
        got_scale32 = np.asarray(got_scale, dtype=np.float32).reshape(-1)
        if not (np.array_equal(got_mean32, exp_mean32) and np.array_equal(got_scale32, exp_scale32)):
            diff_m = (float(np.max(np.abs(got_mean32 - exp_mean32)))
                      if got_mean32.shape == exp_mean32.shape else 'shape')
            diff_s = (float(np.max(np.abs(got_scale32 - exp_scale32)))
                      if got_scale32.shape == exp_scale32.shape else 'shape')
            raise NNVerifyError(
                f"NN-VERIFY: stored scaler differs from the scaler the parent fits on its own "
                f"training fold (guard {guard}); max abs diff mean {diff_m!r}, scale {diff_s!r} "
                "(cause scaler_mismatch)")
    else:
        if got_mean is not None or got_scale is not None:
            raise NNVerifyError("NN-VERIFY: normalize_features is off but the checkpoint stores a "
                                "scaler (cause scaler_mismatch)")
        exp_train, exp_val = X_train, X_val
    hashes = {'train': array_sha256(exp_train), 'val': array_sha256(exp_val)}
    for part, h in hashes.items():
        got = tst.get(f'{part}_input_sha256')
        if got != h:
            raise NNVerifyError(
                f"NN-VERIFY: trainer {part} input hash {got} != hash of the parent's own "
                f"transform of its own {part} fold {h} (cause input_hash_mismatch)")
    return {'guard': guard, 'normalize_features': bool(nn_opts['normalize_features']),
            'stored_scaler_equals_parent_fit': bool(nn_opts['normalize_features']),
            'parent_train_input_sha256': hashes['train'],
            'parent_val_input_sha256': hashes['val']}


def _train_fold_subprocess(
    model_type: str,
    device: str,
    config: TrainerConfig,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: Optional[List[str]],
    enable_diagnostics: bool,
) -> Tuple[float, float, float, float, np.ndarray, Optional[np.ndarray]]:
    """Train one fold in a fresh interpreter (selfplay_fold_worker.py). Fail-closed."""
    for name, arr in (('X_train', X_train), ('y_train', y_train), ('X_val', X_val), ('y_val', y_val)):
        _check_finite(name, arr)
    if model_type == 'neural_net' and (len(X_train) < NN_MIN_FOLD_ROWS or len(X_val) < NN_MIN_FOLD_ROWS):
        raise NNFoldTooSmallError(f"neural_net fold has {len(X_train)} train / {len(X_val)} val rows; "
                                  f"NN_MIN_FOLD_ROWS={NN_MIN_FOLD_ROWS} (cause fold_too_small)")
    code_root = _code_root(config)
    worker = code_root / WORKER_SCRIPT
    if not worker.is_file():
        raise FileNotFoundError(f"Fold worker not found: {worker}")
    fold_index = len(_SUBPROCESS_FOLD_RECORDS)
    base = _subprocess_work_base(config)
    fold_dir = make_fold_dir(base, f"{model_type}_{config.episode_tag}_f{fold_index}").resolve()
    try:
        return _run_fold_in_dir(model_type, device, config, X_train, y_train, X_val, y_val,
                                feature_names, enable_diagnostics, code_root, worker,
                                fold_index, fold_dir)
    except BaseException:
        # F7: a failed NN fold keeps result.json and the logs, but not its copy of the fold
        # data, unless keep_failed_fold_data is set.
        if model_type == 'neural_net' and not config.keep_failed_fold_data:
            try:
                (fold_dir / 'fold_data.npz').unlink()
            except FileNotFoundError:
                pass
        raise


def _run_fold_in_dir(model_type, device, config, X_train, y_train, X_val, y_val, feature_names,
                     enable_diagnostics, code_root, worker, fold_index, fold_dir):
    """Body of _train_fold_subprocess once the fold folder exists (split out for F7)."""
    np.savez(fold_dir / 'fold_data.npz', X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
    env, inproc_device = subprocess_env_for_device(device, config.n_jobs)
    # D6: the child's scratch, cache and temp directories live inside its fold folder.
    # F6: CUDA's kernel cache too (default ~/.nv/ComputeCache).
    for var, sub in (('TMPDIR', 'tmp'), ('XDG_CACHE_HOME', 'cache'), ('MPLCONFIGDIR', 'mpl'),
                     ('CUDA_CACHE_PATH', 'cuda_cache')):
        (fold_dir / sub).mkdir(exist_ok=True)
        env[var] = str(fold_dir / sub)
    nn_opts = resolve_nn_options(config) if model_type == 'neural_net' else None
    spec = {
        'model_type': model_type,
        'device_requested': device,
        'inproc_device': inproc_device,
        'gpu_fallback': config.gpu_fallback,
        'code_root': str(code_root),
        'data_path': str(fold_dir / 'fold_data.npz'),
        'out_dir': str(fold_dir),
        'n_jobs': int(config.n_jobs),
        'trainer_config': config.to_dict(),
        'feature_names': list(feature_names) if feature_names else None,
        # NN diagnostics would write diagnostics_outputs/training_diagnostics.json, the file
        # WATCHER's Step 5 health check reads; never enabled from selfplay (TODO-E2E-NN-8).
        'enable_diagnostics': bool(enable_diagnostics) and model_type != 'neural_net',
        'nn_options': nn_opts,
        'fold_index': fold_index,
        # F5: the caller's mask BEFORE the parent narrowed it, so the child can tell a named
        # card that cannot open (fail) from an unset mask with no card (processor, recorded).
        'caller_mask_set': os.environ.get('CUDA_VISIBLE_DEVICES') is not None,
        'caller_mask_allowed': _worker_module().cuda_mask_allowed_entries(
            os.environ.get('CUDA_VISIBLE_DEVICES')),
    }
    spec_path = fold_dir / 'spec.json'
    spec_path.write_text(json.dumps(spec, indent=2))
    python = config.python_executable or sys.executable
    t0 = time.time()
    with open(fold_dir / 'worker_stdout.log', 'w') as out, open(fold_dir / 'worker_stderr.log', 'w') as err:
        try:
            proc = subprocess.run([python, '-B', str(worker), '--spec', str(spec_path)],
                                  cwd=str(fold_dir), env=env, stdout=out, stderr=err,
                                  timeout=config.subprocess_timeout_s)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"{model_type} fold {fold_index} timed out after "
                               f"{config.subprocess_timeout_s}s; artifacts kept in {fold_dir}")
    wall_s = time.time() - t0
    result_path = fold_dir / 'result.json'
    if not result_path.is_file():
        tail = (fold_dir / 'worker_stderr.log').read_text()[-2000:]
        raise RuntimeError(f"{model_type} fold worker exit {proc.returncode} wrote no result; "
                           f"kept {fold_dir}; stderr tail:\n{tail}")
    result = json.loads(result_path.read_text())
    if proc.returncode != 0 or not result.get('success'):
        msg = str(result.get('error'))
        exc = NNVerifyError if 'NN-VERIFY' in msg else RuntimeError
        raise exc(f"{model_type} fold {fold_index} failed in worker "
                  f"(exit {proc.returncode}): {msg}; kept {fold_dir}")
    with np.load(fold_dir / 'preds.npz') as preds:
        arrays = {k: np.asarray(preds[k]) for k in preds.files}
    val_pred = arrays.get('val_pred')
    importance = arrays.get('importance')
    train_pred = arrays.get('train_pred')
    if val_pred is None or val_pred.shape != (len(X_val),):
        raise (NNVerifyError if model_type == 'neural_net' else ValueError)(
            f"{model_type} worker returned val predictions of shape "
            f"{None if val_pred is None else val_pred.shape}, expected ({len(X_val)},)")
    if not np.isfinite(val_pred).all():
        raise (NNVerifyError if model_type == 'neural_net' else ValueError)(
            f"Non-finite values in {model_type} val predictions")
    if model_type == 'neural_net':
        if train_pred is None or train_pred.shape != (len(X_train),):
            raise NNVerifyError("NN-VERIFY: neural_net worker returned no/wrong-shape train predictions")
        if not np.isfinite(train_pred).all():
            raise NNVerifyError("NN-VERIFY: non-finite neural_net train predictions")

    record = {
        'fold_index': fold_index,
        'model_type': model_type,
        'device_requested': device,
        'device_used': result.get('device_used'),
        'device_actual': result.get('device_actual'),
        'device_fallback_reason': result.get('device_fallback_reason'),
        'cuda_visible_devices': env.get('CUDA_VISIBLE_DEVICES'),
        'caller_cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'worker_pid': result.get('worker_pid'),
        'parent_pid': os.getpid(),
        'worker_peak_rss_kb': result.get('ru_maxrss_kb'),
        'worker_wall_s': round(wall_s, 3),
        'torch_threads': result.get('torch_threads'),
        'n_train': int(len(X_train)),
        'n_val': int(len(X_val)),
        'gpu_fallback_error': result.get('gpu_fallback_error'),
        'work_dir': str(fold_dir),
    }
    if model_type == 'neural_net':
        # Same metric functions as the tree path for MSE/MAE; R2 by the trainer's convention (D4).
        parent_metrics = {
            'train_mse': mean_squared_error(y_train, train_pred),
            'val_mse': mean_squared_error(y_val, val_pred),
            'val_mae': mean_absolute_error(y_val, val_pred),
            'val_r2': r2_trainer_convention(y_val, val_pred),
        }
        tst = result['train_single_trial']
        record['verification'] = _verify_nn_fold(
            y_train, X_train, tst, nn_opts, parent_metrics, result.get('worker_inputs'),
            worker_checks={'scaler_check': result.get('scaler_check'),
                           'wrapper_y': result.get('wrapper_y')},
            row_preds=arrays, X_val=X_val)
        record['val_target_constant'] = bool(np.ptp(np.asarray(y_val, dtype=np.float64)) == 0)
        # The fields train_single_trial records, kept whole (per-row predictions moved to npz).
        record['train_single_trial'] = tst
        record['nn_options'] = nn_opts
        record['effective'] = result.get('effective')
        record['parent_metrics'] = {k: float(v) for k, v in parent_metrics.items()}
        train_mse, val_mse, val_mae, val_r2 = (parent_metrics[k] for k in
                                               ('train_mse', 'val_mse', 'val_mae', 'val_r2'))
    else:
        m = result['metrics']
        train_mse, val_mse, val_mae, val_r2 = m['train_mse'], m['val_mse'], m['val_mae'], m['val_r2']
        for rep in result.get('diag_reports') or []:
            _FOLD_DIAGNOSTICS_COLLECTOR.append(rep)
    _SUBPROCESS_FOLD_RECORDS.append(record)
    if not config.keep_subprocess_artifacts:
        shutil.rmtree(fold_dir, ignore_errors=True)
        record['work_dir'] = None
    return train_mse, val_mse, val_mae, val_r2, val_pred, importance


def _remove_empty_folds_dir(config: TrainerConfig) -> None:
    """F7: after a successful run, drop <root>/<id>/folds/ when nothing is left in it."""
    if config.subprocess_work_dir:
        return   # the caller named the exact folder; leave it
    try:
        _subprocess_work_base(config).rmdir()   # only succeeds when empty
    except OSError:
        pass


NN_CAUSE_CODES = ('fold_too_small', 'scaler_mismatch', 'input_hash_mismatch',
                  'named_card_unavailable', 'nn_verify', 'training')


def nn_cause_code(e: BaseException, stage: str) -> str:
    """Short cause name of an NN fold failure: the '(cause <name>)' tag in the message when it
    names a known code, else the stage ('nn_verify', 'fold_too_small', 'training')."""
    import re
    m = re.search(r'\(cause ([a-z_]+)\)', str(e))
    if m and m.group(1) in NN_CAUSE_CODES:
        return m.group(1)
    return stage


def nn_device_fallback(r: Optional['TrainingResult']) -> bool:
    """True when any NN fold trained on the processor because no card was available (F5)."""
    if r is None:
        return False
    folds = (r.model_details or {}).get('folds') or []
    return any(f.get('model_type') == 'neural_net' and f.get('device_used') == 'cpu_fallback'
               for f in folds)


def nn_arm_status(model_types: List[str], all_results: Dict[str, 'TrainingResult']) -> Optional[Dict[str, Any]]:
    """Whether this episode's trees-plus-NN comparison is complete (D4).

    None when neural_net was not named (the trees-only default; no new field anywhere).
    When named and the NN failed (NN-VERIFY, training, device, small fold), the comparison is
    'incomplete', the cause is kept, and an all-tree winner can never count as an NN arm.
    """
    if 'neural_net' not in model_types:
        return None
    r = all_results.get('neural_net')
    ok = bool(r is not None and r.success and r.metrics is not None)
    cause = None
    if not ok:
        md = (r.model_details or {}) if r is not None else {}
        cause = (md.get('nn_failure') or {}).get('cause') or (r.error if r is not None else 'not run')
    nf = ((r.model_details or {}).get('nn_failure') or {}) if r is not None else {}
    return {
        'status': 'complete' if ok else 'incomplete',
        'cause_code': None if ok else (nf.get('cause_code') or ('not_run' if r is None else 'training')),
        'device_fallback': nn_device_fallback(r),
        'named': True,
        'verified': ok,
        'eligible_for_selection': ok,
        'trees_plus_nn_comparison': 'complete' if ok else 'incomplete',
        'failure_stage': None if ok else ((r.model_details or {}).get('nn_failure') or {}).get('stage')
                         if r is not None else 'not_run',
        'cause': cause,
    }


def train_model_kfold(
    model_type: str,
    X: np.ndarray,
    y: np.ndarray,
    config: TrainerConfig,
    feature_names: Optional[List[str]] = None,
    enable_diagnostics: bool = False,  # S83_PHASE8A_DIAG
) -> ProxyMetrics:
    """
    Train model with K-fold cross-validation.
    
    Returns proxy metrics for selfplay optimization.
    """
    import os
    # Prevent OpenMP thread explosion if users forget env vars
    os.environ.setdefault("OMP_NUM_THREADS", str(config.n_jobs))
    
    start_time = time.time()
    
    kf = KFold(n_splits=config.k_folds, shuffle=True, random_state=config.random_state)
    
    _FOLD_DIAGNOSTICS_COLLECTOR.clear()  # S83_PHASE8A_DIAG
    _SUBPROCESS_FOLD_RECORDS.clear()  # v1.2.0

    fold_metrics = {
        'train_mse': [],
        'val_mse': [],
        'val_mae': [],
        'val_r2': [],
    }
    all_predictions = []
    all_importance = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        train_mse, val_mse, val_mae, val_r2, predictions, importance = train_single_fold(
            model_type, config, X_train, y_train, X_val, y_val, feature_names,
            enable_diagnostics=enable_diagnostics,  # S83_PHASE8A_DIAG
        )
        
        fold_metrics['train_mse'].append(train_mse)
        fold_metrics['val_mse'].append(val_mse)
        fold_metrics['val_mae'].append(val_mae)
        fold_metrics['val_r2'].append(val_r2)
        all_predictions.extend(predictions)
        
        if importance is not None:
            all_importance.append(importance)
    
    # Guard against non-finite values (numerical poison prevention)
    if not np.isfinite(fold_metrics['val_r2']).all():
        raise ValueError("Non-finite R² detected in fold results - check for degenerate data")
    
    # Aggregate metrics
    training_time_ms = (time.time() - start_time) * 1000
    
    all_predictions = np.array(all_predictions)
    
    # Calculate mean importance
    top_features = []
    if all_importance and feature_names:
        mean_importance = np.mean(all_importance, axis=0)
        sorted_idx = np.argsort(mean_importance)[::-1][:int(config.top_features_n)]
        top_features = [(feature_names[i], float(mean_importance[i])) for i in sorted_idx]
    
    # Calculate train/val gap (overfit ratio)
    # Cap at 5.0 to prevent numerical instability when MSE is near machine precision
    # (e.g., XGBoost can achieve train_mse ≈ 0, making ratio explode)
    mean_train_mse = np.mean(fold_metrics['train_mse'])
    mean_val_mse = np.mean(fold_metrics['val_mse'])
    raw_gap = mean_val_mse / (mean_train_mse + 1e-15)
    train_val_gap = min(raw_gap, 5.0)  # Cap to prevent extreme penalties
    
    if raw_gap > 5.0:
        logger.warning(
            f"train_val_gap capped: {raw_gap:.2f} -> 5.0 "
            f"(near-zero MSE causes numerical instability)"
        )
    
    return ProxyMetrics(
        val_r2=float(np.mean(fold_metrics['val_r2'])),
        val_mae=float(np.mean(fold_metrics['val_mae'])),
        val_mse=float(mean_val_mse),
        fold_std=float(np.std(fold_metrics['val_r2'])),
        train_val_gap=float(train_val_gap),
        prediction_std=float(np.std(all_predictions)),
        prediction_range=float(np.max(all_predictions) - np.min(all_predictions)),
        model_type=model_type,
        training_time_ms=training_time_ms,
        n_samples=len(X),
        n_features=X.shape[1],
        top_features=top_features,
    )


# =============================================================================
# Inner Episode Trainer Class
# =============================================================================

class InnerEpisodeTrainer:
    """
    Trains tree models for selfplay inner episodes.
    
    CRITICAL CONTRACT REQUIREMENTS:
    - Uses PROXY rewards only (R², stability, etc)
    - NEVER sees ground-truth outcomes (hit rate)
    - Output is hypothesis, not decision
    - Devices per TrainerConfig.device_profile (default 'cpu'); any GPU work and every
      neural-net fold run in a subprocess, never in this process
    """
    
    def __init__(self, config: Optional[TrainerConfig] = None):
        """Initialize trainer with configuration."""
        self.config = config or TrainerConfig()
        self.logger = logging.getLogger('inner_episode_trainer')
        
        # Validate model types. neural_net is allowed since v1.2.0: the "500,000x worse"
        # result predates S121's y-normalisation (docs/SESSION_CHANGELOG_20260307_S121.md:20-42),
        # and the NN now trains through train_single_trial.train_neural_net, which has it.
        # random_forest stays forbidden, unchanged.
        forbidden = set(self.config.model_types) & FORBIDDEN_MODEL_TYPES
        if forbidden:
            raise ValueError(
                f"Forbidden model types for selfplay inner episodes: {forbidden}."
            )
        # Fail closed on an impossible device declaration before any training starts.
        self.device_map = {
            m: resolve_model_device(self.config, m)
            for m in self.config.model_types if m in MODEL_BUILDERS
        }
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
        model_type: Optional[str] = None,
        enable_diagnostics: bool = False,  # S83_PHASE8A_DIAG
    ) -> TrainingResult:
        """
        Train a single model and return proxy metrics.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target values (proxy labels, NOT hit rate)
            feature_names: Optional feature names for importance
            model_type: Model to train (default: first in config.model_types)
        
        Returns:
            TrainingResult with proxy metrics
        """
        model_type = model_type or self.config.model_types[0]
        
        if model_type not in MODEL_BUILDERS:
            return TrainingResult(
                success=False,
                model_type=model_type,
                error=f"Unknown model type: {model_type}"
            )
        
        try:
            metrics = train_model_kfold(
                model_type=model_type,
                X=X,
                y=y,
                config=self.config,
                feature_names=feature_names,
                enable_diagnostics=enable_diagnostics,  # S83_PHASE8A_DIAG
            )
            
            self.logger.info(
                f"Trained {model_type}: R²={metrics.val_r2:.4f}, "
                f"MAE={metrics.val_mae:.4f}, time={metrics.training_time_ms:.0f}ms"
            )
            
            # -- S83 Phase 8A: Collect diagnostics from side-channel --  # S83_PHASE8A_DIAG
            aggregated_diag = None
            if enable_diagnostics and _FOLD_DIAGNOSTICS_COLLECTOR:
                try:
                    fold_reports = list(_FOLD_DIAGNOSTICS_COLLECTOR)
                    severities = [
                        fd.get('diagnosis', {}).get('severity', 'absent')
                        for fd in fold_reports
                    ]
                    severity_rank = {'critical': 3, 'warning': 2, 'ok': 1, 'absent': 0}
                    worst_sev = max(severities, key=lambda s: severity_rank.get(s, 0))
                    
                    overfit_gaps = [
                        fd.get('training_summary', {}).get('overfit_gap')
                        for fd in fold_reports
                        if fd.get('training_summary', {}).get('overfit_gap') is not None
                    ]
                    
                    best_rounds = []
                    total_rounds = []
                    for fd in fold_reports:
                        ts = fd.get('training_summary', {})
                        bv = ts.get('best_val_round')
                        rc = ts.get('rounds_captured')
                        if bv is not None and rc:
                            best_rounds.append(bv)
                            total_rounds.append(rc)
                    
                    best_round_ratio = 0.0
                    if best_rounds and total_rounds:
                        best_round_ratio = float(np.mean([
                            b / max(t, 1) for b, t in zip(best_rounds, total_rounds)
                        ]))
                    
                    all_issues = []
                    for fd in fold_reports:
                        all_issues.extend(fd.get('diagnosis', {}).get('issues', []))
                    
                    aggregated_diag = {
                        'model_type': model_type,
                        'fold_count': len(fold_reports),
                        'severity': worst_sev,
                        'best_round_ratio': best_round_ratio,
                        'mean_overfit_gap': float(np.mean(overfit_gaps)) if overfit_gaps else None,
                        'issues': list(set(all_issues))[:10],
                        'fold_severities': severities,
                    }
                except Exception as e:
                    self.logger.debug(f"Diagnostics aggregation failed (non-fatal): {e}")
            # -- End diagnostics collection --------------------------
            
            model_details = None
            if _SUBPROCESS_FOLD_RECORDS:
                _remove_empty_folds_dir(self.config)   # F7
                model_details = {
                    'device': resolve_model_device(self.config, model_type),
                    'subprocess': True,
                    'folds': list(_SUBPROCESS_FOLD_RECORDS),
                }

            return TrainingResult(
                success=True,
                model_type=model_type,
                metrics=metrics,
                diagnostics=aggregated_diag,  # S83_PHASE8A_DIAG
                model_details=model_details,
            )
            
        except Exception as e:
            self.logger.error(f"Training failed for {model_type}: {e}")
            model_details = None
            if model_type == 'neural_net':
                # D4: keep the failure record; the NN is excluded from selection and the
                # episode's trees-plus-NN comparison is marked incomplete (nn_arm_status).
                if isinstance(e, NNVerifyError):
                    stage = 'nn_verify'
                elif isinstance(e, NNFoldTooSmallError):
                    stage = 'fold_too_small'
                else:
                    stage = 'training'
                model_details = {
                    'device': self.device_map.get(model_type),
                    'subprocess': True,
                    'nn_failure': {'stage': stage, 'cause': f"{type(e).__name__}: {e}",
                                   'cause_code': nn_cause_code(e, stage)},
                    'folds': list(_SUBPROCESS_FOLD_RECORDS),
                }
            return TrainingResult(
                success=False,
                model_type=model_type,
                error=str(e),
                model_details=model_details,
            )
    
    def train_all(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
        enable_diagnostics: bool = False,  # S83_PHASE8A_DIAG
    ) -> Dict[str, TrainingResult]:
        """
        Train all configured model types.
        
        Returns:
            Dict mapping model_type -> TrainingResult
        """
        results = {}
        
        for model_type in self.config.model_types:
            results[model_type] = self.train(X, y, feature_names, model_type, enable_diagnostics)  # S83_PHASE8A_DIAG
        
        return results
    
    def train_best(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
        enable_diagnostics: bool = False,  # S83_PHASE8A_DIAG
    ) -> Tuple[TrainingResult, Dict[str, TrainingResult]]:
        """
        Train all models and return the best one by fitness score.
        
        Returns:
            (best_result, all_results)
        """
        all_results = self.train_all(X, y, feature_names, enable_diagnostics)  # S83_PHASE8A_DIAG
        
        # Find best by fitness
        best_result = None
        best_fitness = float('-inf')
        
        for model_type, result in all_results.items():
            if result.success and result.metrics:
                fitness = result.metrics.fitness
                if fitness > best_fitness:
                    best_fitness = fitness
                    best_result = result
        
        if best_result:
            self.logger.info(
                f"Best model: {best_result.model_type} "
                f"(fitness={best_fitness:.4f})"
            )
        
        return best_result, all_results


# =============================================================================
# Utility Functions
# =============================================================================

def load_survivors_for_training(
    survivors_path: str,
    feature_columns: Optional[List[str]] = None,
    target_column: str = 'score'
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load survivors data for training.
    
    Handles two formats:
    1. Flat: features at top level
    2. Nested: features inside 'features' dict (survivors_with_scores.json)
    
    Args:
        survivors_path: Path to survivors JSON file
        feature_columns: List of feature columns to extract
        target_column: Column to use as target (MUST be proxy, not hit rate)
    
    Returns:
        (X, y, feature_names)
    """
    with open(survivors_path, 'r') as f:
        survivors = json.load(f)
    
    if not survivors:
        raise ValueError("No survivors loaded")
    
    # Get sample to detect format
    sample = survivors[0] if isinstance(survivors, list) else list(survivors.values())[0]
    
    # Check if features are nested
    nested_features = 'features' in sample and isinstance(sample['features'], dict)
    
    if nested_features:
        logger.info("Detected nested features format (survivors_with_scores.json)")
        feature_source = sample['features']
    else:
        logger.info("Detected flat features format")
        feature_source = sample
    
    # Auto-detect feature columns if not provided
    if not feature_columns:
        # Exclude known non-feature columns
        exclude_cols = {
            'seed', 'score', 'hit', 'hit_rate', 'holdout_hits', 
            'quality_score', 'features', 'metadata'
        }
        feature_columns = [
            k for k in feature_source.keys()
            if isinstance(feature_source[k], (int, float)) 
            and k not in exclude_cols
        ]
    
    logger.info(f"Using {len(feature_columns)} features")
    
    # Extract features and target
    X = []
    y = []
    skipped = 0
    
    items = survivors if isinstance(survivors, list) else survivors.values()
    for item in items:
        # Get features from nested or flat structure
        if nested_features:
            feat_dict = item.get('features', {})
        else:
            feat_dict = item
        
        # Get target - try multiple locations
        if target_column in item:
            target = float(item[target_column])
        elif nested_features and target_column in feat_dict:
            target = float(feat_dict[target_column])
        else:
            skipped += 1
            continue
        
        # Extract feature values
        features = []
        valid = True
        for col in feature_columns:
            val = feat_dict.get(col)
            if val is None or not isinstance(val, (int, float)):
                valid = False
                break
            features.append(float(val))
        
        if valid:
            X.append(features)
            y.append(target)
        else:
            skipped += 1
    
    if skipped > 0:
        logger.warning(f"Skipped {skipped} samples with missing features/target")
    
    X_arr = np.array(X, dtype=np.float32)
    y_arr = np.array(y, dtype=np.float32)
    
    # Validate target has variance
    if np.std(y_arr) < 1e-10:
        raise ValueError(
            f"Target '{target_column}' has no variance (all values equal). "
            f"Choose a different target column."
        )
    
    logger.info(f"Loaded {len(X_arr)} samples, target='{target_column}' (std={np.std(y_arr):.4f})")
    
    return X_arr, y_arr, feature_columns


def parse_model_types(text: str) -> List[str]:
    """'lightgbm,xgboost,neural_net' -> list; fail-closed on unknown or forbidden names."""
    names = [t.strip() for t in text.split(',') if t.strip()]
    if not names:
        raise ValueError("Empty model type list")
    bad = [n for n in names if n not in MODEL_BUILDERS]
    if bad:
        raise ValueError(f"Unknown model types {bad}; known {sorted(MODEL_BUILDERS)}")
    if set(names) & FORBIDDEN_MODEL_TYPES:
        raise ValueError(f"Forbidden model types: {sorted(set(names) & FORBIDDEN_MODEL_TYPES)}")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate model types in {names}")
    return names


def add_device_arguments(parser) -> None:
    """Device / subprocess CLI arguments shared by this CLI and selfplay_orchestrator.py.

    Every default is None, meaning 'keep the config value'.
    """
    parser.add_argument('--device-profile', choices=sorted(DEVICE_PROFILES), default=None,
                        help="cpu (default: trees on CPU; a named neural_net asks for the card first) | "
                             "gpu (opt-in): XGBoost, CatBoost also on CUDA in subprocesses, LightGBM on "
                             "CPU. GPU profile fixture-tested only (TODO-E2E-NN-6)")
    parser.add_argument('--model-device', action='append', default=None, metavar='MODEL=DEVICE',
                        help="Per-model device override, e.g. neural_net=cuda:0 (repeatable)")
    parser.add_argument('--gpu-fallback', choices=list(GPU_FALLBACK_MODES), default=None,
                        help="On a GPU failure: fail (default) or fall back to CPU, recorded")
    parser.add_argument('--nn-options', type=str, default=None,
                        help="JSON merged over NN_OPTION_DEFAULTS, e.g. "
                             "'{\"params\": {\"epochs\": 50}, \"seed\": 7}'")
    parser.add_argument('--subprocess-work-dir', type=str, default=None,
                        help="Exact folds folder (default <fold_work_root>/<run id>/folds)")
    parser.add_argument('--n-jobs-cap', action='store_true', default=None,
                        help="Cap n_jobs at the cores present (D7; default off)")
    parser.add_argument('--subprocess-timeout-s', type=float, default=None,
                        help="Per-fold subprocess timeout in seconds (default 900)")
    parser.add_argument('--catboost-gpu-ram-part', type=float, default=None,
                        help="Share of card memory CatBoost GPU reserves (default 0.2)")
    parser.add_argument('--top-features-n', type=int, default=None,
                        help="Features kept in top_features per model (default 5)")
    parser.add_argument('--keep-subprocess-artifacts', action='store_true', default=None,
                        help="Keep fold npz, checkpoint and worker logs after success")


def device_kwargs_from_args(args) -> Dict[str, Any]:
    """TrainerConfig keyword overrides from add_device_arguments() values (None = unset)."""
    kw: Dict[str, Any] = {}
    if getattr(args, 'device_profile', None) is not None:
        kw['device_profile'] = args.device_profile
    if getattr(args, 'model_device', None):
        md = {}
        for item in args.model_device:
            if '=' not in item:
                raise ValueError(f"--model-device expects MODEL=DEVICE, got {item!r}")
            m, d = item.split('=', 1)
            if m not in MODEL_BUILDERS:
                raise ValueError(f"--model-device: unknown model {m!r}")
            md[m] = _validate_device_string(d)
        kw['model_devices'] = md
    if getattr(args, 'gpu_fallback', None) is not None:
        kw['gpu_fallback'] = args.gpu_fallback
    if getattr(args, 'nn_options', None) is not None:
        opts = json.loads(args.nn_options)
        if not isinstance(opts, dict):
            raise ValueError("--nn-options must be a JSON object")
        kw['nn_options'] = opts
    if getattr(args, 'subprocess_work_dir', None) is not None:
        kw['subprocess_work_dir'] = args.subprocess_work_dir
    if getattr(args, 'n_jobs_cap', None):
        kw['n_jobs_cap'] = True
    if getattr(args, 'subprocess_timeout_s', None) is not None:
        kw['subprocess_timeout_s'] = args.subprocess_timeout_s
    if getattr(args, 'catboost_gpu_ram_part', None) is not None:
        kw['catboost_gpu_ram_part'] = args.catboost_gpu_ram_part
    if getattr(args, 'top_features_n', None) is not None:
        kw['top_features_n'] = args.top_features_n
    if getattr(args, 'keep_subprocess_artifacts', None):
        kw['keep_subprocess_artifacts'] = True
    return kw


def compute_feature_hash(feature_names: List[str]) -> str:
    """Compute hash of feature schema for validation."""
    schema_str = ','.join(sorted(feature_names))
    return hashlib.sha256(schema_str.encode()).hexdigest()[:16]


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    """CLI entry point for testing."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Inner Episode Trainer for Selfplay',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train LightGBM with default settings
  python3 inner_episode_trainer.py --survivors survivors.json --model lightgbm
  
  # Train all models and select best
  python3 inner_episode_trainer.py --survivors survivors.json --compare-all
  
  # Custom thread count (Zeus)
  python3 inner_episode_trainer.py --survivors survivors.json --n-jobs 8
        """
    )
    
    parser.add_argument(
        '--survivors', 
        type=str, 
        required=True,
        help='Path to survivors JSON file'
    )
    parser.add_argument(
        '--model', 
        type=str, 
        default='lightgbm',
        choices=['lightgbm', 'xgboost', 'catboost', 'neural_net'],
        help='Model type to train (default: lightgbm)'
    )
    parser.add_argument(
        '--compare-all',
        action='store_true',
        help='Train all models and select best'
    )
    parser.add_argument(
        '--model-types',
        type=str,
        default=None,
        help='Comma list for --compare-all (default: lightgbm,xgboost,catboost)'
    )
    add_device_arguments(parser)
    parser.add_argument(
        '--n-jobs', 
        type=int, 
        default=3,
        help='Number of threads per model (default: 3 for rigs)'
    )
    parser.add_argument(
        '--k-folds', 
        type=int, 
        default=3,
        help='K-fold splits (default: 3 for selfplay speed)'
    )
    parser.add_argument(
        '--n-estimators', 
        type=int, 
        default=100,
        help='Number of estimators/trees (default: 100)'
    )
    parser.add_argument(
        '--target', 
        type=str, 
        default='score',
        help='Target column (default: score - MUST be proxy, not hit rate)'
    )
    parser.add_argument(
        '--output', 
        type=str,
        help='Output path for results JSON'
    )
    
    args = parser.parse_args()
    
    # Load data
    print(f"\n{'='*60}")
    print("INNER EPISODE TRAINER")
    print(f"{'='*60}")
    print(f"Survivors: {args.survivors}")
    print(f"Model: {args.model}")
    print(f"Threads: {args.n_jobs}")
    print(f"K-Folds: {args.k_folds}")
    
    X, y, feature_names = load_survivors_for_training(
        args.survivors,
        target_column=args.target
    )
    
    print(f"Samples: {len(X)}")
    print(f"Features: {len(feature_names)}")
    print(f"Feature hash: {compute_feature_hash(feature_names)}")
    print(f"{'='*60}\n")
    
    # Configure trainer
    if args.compare_all:
        model_types = (parse_model_types(args.model_types) if args.model_types
                       else ['lightgbm', 'xgboost', 'catboost'])
    else:
        model_types = [args.model]
    config = TrainerConfig(
        model_types=model_types,
        n_estimators=args.n_estimators,
        k_folds=args.k_folds,
        n_jobs=args.n_jobs,
        **device_kwargs_from_args(args),
    )
    print(f"Threads used: {config.n_jobs} (requested {config.n_jobs_requested}, "
          f"cores present {cores_present()})")
    print(f"Device profile: {config.device_profile}")
    
    trainer = InnerEpisodeTrainer(config)
    
    # Train
    if args.compare_all:
        best_result, all_results = trainer.train_best(X, y, feature_names)
        
        print("\n" + "="*60)
        print("RESULTS")
        print("="*60)
        
        for model_type, result in all_results.items():
            if result.success and result.metrics:
                m = result.metrics
                print(f"\n{model_type}:")
                print(f"  R²: {m.val_r2:.4f}")
                print(f"  MAE: {m.val_mae:.6f}")
                print(f"  Fold Std: {m.fold_std:.4f}")
                print(f"  Fitness: {m.fitness:.4f}")
                print(f"  Time: {m.training_time_ms:.0f}ms")
            else:
                print(f"\n{model_type}: FAILED - {result.error}")
        
        if best_result:
            print(f"\n{'='*60}")
            print(f"BEST: {best_result.model_type} (fitness={best_result.metrics.fitness:.4f})")
            print(f"{'='*60}")
            
            # Save output
            if args.output:
                output = {
                    'best': best_result.to_dict(),
                    'all': {k: v.to_dict() for k, v in all_results.items()},
                    'config': config.to_dict(),
                }
                with open(args.output, 'w') as f:
                    json.dump(output, f, indent=2)
                print(f"\nResults saved to: {args.output}")
    
    else:
        result = trainer.train(X, y, feature_names, args.model)
        
        if result.success and result.metrics:
            m = result.metrics
            print(f"\n{'='*60}")
            print(f"RESULT: {result.model_type}")
            print(f"{'='*60}")
            print(f"R²: {m.val_r2:.4f}")
            print(f"MAE: {m.val_mae:.6f}")
            print(f"MSE: {m.val_mse:.6f}")
            print(f"Fold Std: {m.fold_std:.4f}")
            print(f"Overfit Ratio: {m.train_val_gap:.2f}")
            print(f"Fitness: {m.fitness:.4f}")
            print(f"Time: {m.training_time_ms:.0f}ms")
            
            if m.top_features:
                print(f"\nTop Features:")
                for name, importance in m.top_features:
                    print(f"  {name}: {importance:.4f}")
            
            # Save output
            if args.output:
                output = {
                    'result': result.to_dict(),
                    'config': config.to_dict(),
                }
                with open(args.output, 'w') as f:
                    json.dump(output, f, indent=2)
                print(f"\nResults saved to: {args.output}")
        else:
            print(f"\nTRAINING FAILED: {result.error}")
            return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
