"""
NN input scaler, shared by NN training and checked against Step 6 inference
===========================================================================

Why this exists (2026-11-23, run H selfplay arm TN, docs/drafts/e2e_v1/READY_SELFPLAY_RUNH_20261123.md §3):
train_single_trial.py guarded only `scale == 0` (legacy, `train_single_trial.py`
'legacy_zero_std' branch), while Step 6 clamps `scale < 1e-12` to 1.0
(prediction_generator.py:438-443). On run H nine one-value `global_*` columns had a
float-rounding std of 1.4e-15..2.1e-13: training divided by it (inputs up to 3.45e5),
Step 6 fed 0. NN-VERIFY caught the disagreement.

[2026-11-27, lead decision D2 = Beta X-SELFPLAY-NN R1 Q2 option A] The DEFAULT is now
'legacy_zero_std' (SCALE_GUARD_DEFAULT): an omitted guard leaves Step 5 and Step 6 exactly as on
main 33f21ea. 'value_constant' (SCALE_GUARD_SELFPLAY) is requested explicitly by the selfplay fold
worker. Step 6's clamp now lives in models/inference_bundle.py load_nn_scaler (scale < 1e-12).

Mode 'value_constant' (requested explicitly; SCALE_GUARD_SELFPLAY):
  * A column is CONSTANT when its training max equals its training min (by value; no
    epsilon). Its stored mean is that value (float32) and its stored scale exactly 1.0,
    so it maps to exactly 0 in training and, because Step 6 and the selfplay worker use
    the stored arrays, at inference too.
  * Optional NEAR-CONSTANT rule, default OFF (near_constant_rel_spread=None): a
    non-constant column with (max-min) <= t * max(|max|, |min|) gets scale 1.0 (mean =
    its float32 mean). The owner/ML may move t; record: docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md
    :3837 (S10).
  * Any remaining stored scale below STEP6_SCALE_CLAMP (prediction_generator.py:439) is
    set to 1.0 here and counted, so Step 6's clamp has nothing left to change.
  * transform() uses Step 6's arithmetic exactly: float32 X minus float32 mean, divided
    by float32 scale (prediction_generator.py:809, :818). Training inputs and Step 6
    inputs for the same rows are therefore identical arrays.

Mode 'legacy_zero_std': the pre-2026-11-23 rule, kept selectable for comparison runs;
train_single_trial.py runs its original lines verbatim in that mode (this module is not
used for it).

numpy only. Version 1.1.0 - 2026-11-27 (default legacy_zero_std, D2; was 1.0.0 2026-11-23 on origin/selfplay-nn)
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np

SCALE_GUARD_MODES = ('value_constant', 'legacy_zero_std')
SCALE_GUARD_DEFAULT = 'legacy_zero_std'    # D2: omitted guard = today's Step 5 behaviour
SCALE_GUARD_SELFPLAY = 'value_constant'    # passed explicitly by selfplay_fold_worker.py
NEAR_CONSTANT_REL_SPREAD_DEFAULT: Optional[float] = None   # OFF
STEP6_SCALE_CLAMP = 1e-12   # mirrors models/inference_bundle.py load_nn_scaler (not changed there)


def validate_scale_guard(mode: Optional[str]) -> str:
    mode = SCALE_GUARD_DEFAULT if mode is None else mode
    if mode not in SCALE_GUARD_MODES:
        raise ValueError(f"scale_guard must be one of {SCALE_GUARD_MODES}, got {mode!r}")
    return mode


def validate_near_constant(t: Optional[float]) -> Optional[float]:
    """None means the declared default (NEAR_CONSTANT_REL_SPREAD_DEFAULT, OFF)."""
    if t is None:
        t = NEAR_CONSTANT_REL_SPREAD_DEFAULT
    if t is None:
        return None
    t = float(t)
    if not (0.0 < t < 1.0):
        raise ValueError(f"near_constant_rel_spread must be in (0, 1) or None, got {t!r}")
    return t


def fit_feature_scaler(X_train, near_constant_rel_spread: Optional[float] = None
                       ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Fit on the TRAINING rows only. Returns (mean float32, scale float32, record)."""
    t = validate_near_constant(near_constant_rel_spread)
    X = np.asarray(X_train, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError(f"X_train must be a non-empty 2-D array, got shape {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("X_train has non-finite values")
    col_max = X.max(axis=0)
    col_min = X.min(axis=0)
    constant = col_max == col_min
    mean = X.mean(axis=0).astype(np.float32)
    scale = X.std(axis=0).astype(np.float32)
    mean[constant] = col_min[constant].astype(np.float32)
    scale[constant] = 1.0
    near = np.zeros_like(constant)
    if t is not None:
        mag = np.maximum(np.abs(col_max), np.abs(col_min))
        near = (~constant) & ((col_max - col_min) <= t * mag)
        scale[near] = 1.0
    tiny = (~constant) & (~near) & (scale < STEP6_SCALE_CLAMP)
    scale[tiny] = 1.0
    record = {
        'scale_guard': 'value_constant',
        'near_constant_rel_spread': t,
        'n_constant_columns': int(constant.sum()),
        'constant_columns': [int(i) for i in np.where(constant)[0]],
        'n_near_constant_columns': int(near.sum()),
        'near_constant_columns': [int(i) for i in np.where(near)[0]],
        'n_tiny_scale_nonconstant_columns': int(tiny.sum()),
        'tiny_scale_nonconstant_columns': [int(i) for i in np.where(tiny)[0]],
        'step6_clamp_would_fire': int((scale < STEP6_SCALE_CLAMP).sum()),
    }
    return mean, scale, record


def transform(X, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Step 6's arithmetic (prediction_generator.py:809, :818): float32 throughout."""
    X32 = np.asarray(X, dtype=np.float32)
    return (X32 - np.asarray(mean, dtype=np.float32)) / np.asarray(scale, dtype=np.float32)


def array_sha256(a: np.ndarray) -> str:
    import hashlib
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    return hashlib.sha256(a.tobytes()).hexdigest()
