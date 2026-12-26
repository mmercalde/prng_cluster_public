#!/usr/bin/env python3
"""
Isolated Single-Trial Trainer (train_single_trial.py)
=====================================================

Runs in fresh subprocess - NO GPU contamination between trials.
This solves the OpenCL/CUDA conflict when comparing models.

Uses existing model wrappers from models/wrappers/*.py
Maintains full backward compatibility with existing pipeline.

Usage (called by meta_prediction_optimizer_anti_overfit.py):
    python3 train_single_trial.py \
        --model-type lightgbm \
        --data-path /tmp/trial_data.npz \
        --params '{"n_estimators": 100, "learning_rate": 0.1}' \
        --fold-indices /tmp/fold_indices.json

Output:
    JSON to stdout with metrics for Optuna to capture.

Author: PRNG Analysis System
Date: December 2025
Version: 1.0.1 - WITH MODEL SAVING

CRITICAL: NO imports at module level except stdlib!
          This ensures clean GPU state when subprocess starts.
"""


# Chapter 14: Training diagnostics — LAZY import only (S96A Blocker A fix)
# CRITICAL: Do NOT import training_diagnostics at module level.
# It may transitively import torch/cuda, violating subprocess GPU isolation (S72/S73).
# Instead, use _lazy_import_diagnostics() at point of use.
DIAGNOSTICS_AVAILABLE = None  # tri-state: None=untested, True/False=result cached
_DIAG_CLASSES = (None, None, None)  # cached (TrainingDiagnostics, TreeDiagnostics, NNDiagnostics)

def _lazy_import_diagnostics():
    """Lazy-import training_diagnostics. Returns cached (TrainingDiagnostics, TreeDiagnostics, NNDiagnostics) or Nones."""
    global DIAGNOSTICS_AVAILABLE, _DIAG_CLASSES
    if DIAGNOSTICS_AVAILABLE is True:
        return _DIAG_CLASSES
    elif DIAGNOSTICS_AVAILABLE is False:
        return (None, None, None)
    else:
        try:
            from training_diagnostics import TrainingDiagnostics, TreeDiagnostics, NNDiagnostics
            DIAGNOSTICS_AVAILABLE = True
            _DIAG_CLASSES = (TrainingDiagnostics, TreeDiagnostics, NNDiagnostics)
            return _DIAG_CLASSES
        except ImportError:
            DIAGNOSTICS_AVAILABLE = False
            return (None, None, None)


# ==============================================================================
# STDLIB ONLY AT MODULE LEVEL - NO GPU LIBRARIES!
# ==============================================================================
import sys
import json
import argparse
import time
import os
from pathlib import Path
from datetime import datetime
import tempfile

# Version for tracking
__version__ = "1.1.0"  # Category B Phase 1: normalize + leaky_relu + dropout override

# Model file extensions
MODEL_EXTENSIONS = {
    'neural_net': '.pth',
    'xgboost': '.json',
    'lightgbm': '.txt',
    'catboost': '.cbm',
    'random_forest': '.joblib'
}


def setup_gpu_environment(model_type: str):
    """
    Setup GPU environment based on model type.
    Called BEFORE importing any ML libraries.
    """
    if model_type == 'lightgbm':
        # LightGBM uses OpenCL - no special setup needed
        pass
    else:
        # CUDA models - set device visibility if needed
        # This runs before torch/xgboost/catboost imports
        # [S95] Default to GPU 0 only. Dual-GPU leasing sets CVD explicitly.
        if 'CUDA_VISIBLE_DEVICES' not in os.environ:
            os.environ['CUDA_VISIBLE_DEVICES'] = '0'



# ------------------------------------------------------------------
# Chapter 14: Canonical diagnostics handoff for health check
# ------------------------------------------------------------------
def _write_canonical_diagnostics(src_path: str):
    """Write canonical diagnostics file for health check consumption."""
    try:
        import shutil, os
        os.makedirs("diagnostics_outputs", exist_ok=True)
        dst = "diagnostics_outputs/training_diagnostics.json"
        shutil.copyfile(src_path, dst)
    except Exception:
        pass  # best-effort, non-fatal


def _diag_full(diagnostics_options) -> bool:
    """[CH14-DIAG wave 1] True when --diagnostics-level full was requested."""
    return bool(diagnostics_options) and diagnostics_options.get('level') == 'full'


def _emit_tree_diagnostics_full(model, model_type, r2, mse, diagnostics_options, data, lgb_val_record=None):
    """[CH14-DIAG CD-04/CD-05/CD-13] Level 'full' tree report, built after training (fit untouched)."""
    import training_diagnostics as _td
    X_train, y_train, X_val, y_val = data
    diag = _td.build_tree_diagnostics_full(
        model, model_type, X_train, y_train, X_val, y_val,
        feature_names=diagnostics_options.get('feature_names'),
        names_source=diagnostics_options.get('names_source'),
        final_metrics={'r2': r2, 'mse': mse},
        lgb_val_record=lgb_val_record,
        options=diagnostics_options,  # [CH14-DIAG wave 2] run id, epsilon, feature manifest
    )
    os.makedirs('diagnostics_outputs', exist_ok=True)
    diag.save(f'diagnostics_outputs/{model_type}_diagnostics.json')
    _write_canonical_diagnostics(f'diagnostics_outputs/{model_type}_diagnostics.json')
    print(f"[DIAG] {model_type} diagnostics saved (level full)", file=sys.stderr)


def _emit_tree_diagnostics(model, model_type: str, r2: float, mse: float, enable_diagnostics: bool,
                           diagnostics_options: dict = None, data: tuple = None, lgb_val_record=None):
    """Chapter 14: Emit tree model diagnostics (best-effort, non-fatal)."""
    if not enable_diagnostics:
        return
    if _diag_full(diagnostics_options) and data is not None:
        try:
            _emit_tree_diagnostics_full(model, model_type, r2, mse, diagnostics_options, data, lgb_val_record)
        except Exception as e:
            print(f"[DIAG] {model_type} diagnostics (full) failed (non-fatal): {e}", file=sys.stderr)
        return
    TrainingDiagnostics, TreeDiagnostics, NNDiagnostics = _lazy_import_diagnostics()
    if TrainingDiagnostics is None:
        return
    try:
        import os
        os.makedirs('diagnostics_outputs', exist_ok=True)
        diag = TrainingDiagnostics.create(model_type)
        diag.attach(model)
        
        # Try to capture evals_result for models that support it
        if model_type == 'catboost' and hasattr(model, 'get_evals_result'):
            try:
                evals = model.get_evals_result()
                if evals:
                    keys = list(evals.keys())
                    learn_key = 'learn' if 'learn' in keys else keys[0]
                    val_key = 'validation' if 'validation' in keys else (keys[-1] if len(keys) > 1 else keys[0])
                    metric_keys = list(evals[learn_key].keys()) if evals.get(learn_key) else []
                    if metric_keys:
                        metric = metric_keys[0]
                        for i in range(len(evals.get(val_key, {}).get(metric, []))):
                            t = evals[learn_key][metric][i] if i < len(evals.get(learn_key, {}).get(metric, [])) else 0
                            v = evals[val_key][metric][i]
                            diag.on_round_end(i, t, v)
            except Exception:
                pass
        
        # Feature importance
        if hasattr(model, 'feature_importances_'):
            try:
                imp = model.feature_importances_
                importance = {f'f{i}': float(v) for i, v in enumerate(imp)}
                diag.set_feature_importance(importance)
            except Exception:
                pass
        
        diag.set_final_metrics({'r2': r2, 'mse': mse})
        diag.detach()
        diag.save(f'diagnostics_outputs/{model_type}_diagnostics.json')
        _write_canonical_diagnostics(f'diagnostics_outputs/{model_type}_diagnostics.json')
        print(f"[DIAG] {model_type} diagnostics saved", file=sys.stderr)
    except Exception as e:
        print(f"[DIAG] {model_type} diagnostics failed (non-fatal): {e}", file=sys.stderr)


def _emit_nn_diagnostics(model, r2: float, mse: float, enable_diagnostics: bool):
    """Chapter 14: Emit neural net diagnostics (best-effort, non-fatal)."""
    if not enable_diagnostics:
        return
    _, _, NNDiagnostics = _lazy_import_diagnostics()
    if NNDiagnostics is None:
        return
    try:
        import os
        os.makedirs('diagnostics_outputs', exist_ok=True)
        diag = NNDiagnostics()
        diag.set_final_metrics({'r2': r2, 'mse': mse})
        diag.save('diagnostics_outputs/neural_net_diagnostics.json')
        _write_canonical_diagnostics(f'diagnostics_outputs/neural_net_diagnostics.json')
        print(f"[DIAG] neural_net diagnostics saved", file=sys.stderr)
    except Exception as e:
        print(f"[DIAG] neural_net diagnostics failed (non-fatal): {e}", file=sys.stderr)


def train_lightgbm(X_train, y_train, X_val, y_val, params: dict, save_path: str = None, enable_diagnostics: bool = False,
                  diagnostics_options: dict = None) -> dict:
    """
    Train LightGBM model with GPU (OpenCL).
    
    Imports lightgbm HERE to ensure clean GPU state.
    """
    import lightgbm as lgb
    import numpy as np
    
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    # Default params with GPU
    lgb_params = {
        'objective': 'regression',
        'metric': 'mse',
        'verbosity': -1,
        'num_leaves': params.get('num_leaves', 31),
        'learning_rate': params.get('learning_rate', 0.05),
        'max_depth': params.get('max_depth', -1),
        'min_data_in_leaf': params.get('min_data_in_leaf', 20),
        'feature_fraction': params.get('feature_fraction', 0.8),
        'bagging_fraction': params.get('bagging_fraction', 0.8),
        'bagging_freq': params.get('bagging_freq', 5),
        'lambda_l1': params.get('lambda_l1', 0.0),
        'lambda_l2': params.get('lambda_l2', 0.0),
        # GPU settings (OpenCL)
        'device': 'gpu',
        'gpu_platform_id': 0,
        'gpu_device_id': 0,
    }
    
    n_estimators = params.get('n_estimators', 100)

    # [CH14-DIAG CD-05] level 'full': record the val curve (observer callback; the
    # native Booster is trimmed to best_iteration, so rounds after it exist only here).
    _lgb_evals = {}
    _lgb_extra_cb = [lgb.record_evaluation(_lgb_evals)] if (enable_diagnostics and _diag_full(diagnostics_options)) else []
    
    try:
        callbacks = [lgb.early_stopping(stopping_rounds=20, verbose=False)] + _lgb_extra_cb
        model = lgb.train(
            lgb_params,
            train_data,
            num_boost_round=n_estimators,
            valid_sets=[val_data],
            callbacks=callbacks
        )
        device_used = 'gpu'
    except Exception as e:
        # Fallback to CPU if GPU fails
        print(f"LightGBM GPU failed ({e}), falling back to CPU", file=sys.stderr)
        lgb_params['device'] = 'cpu'
        del lgb_params['gpu_platform_id']
        del lgb_params['gpu_device_id']
        model = lgb.train(
            lgb_params,
            train_data,
            num_boost_round=n_estimators,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)] + _lgb_extra_cb
        )
        device_used = 'cpu_fallback'
    _lgb_val_record = next(iter(_lgb_evals.get('valid_0', {}).values()), None) if _lgb_evals else None
    
    # Predictions
    train_preds = model.predict(X_train)
    val_preds = model.predict(X_val)
    
    # Metrics
    train_mse = float(np.mean((train_preds - y_train) ** 2))
    val_mse = float(np.mean((val_preds - y_val) ** 2))
    train_mae = float(np.mean(np.abs(train_preds - y_train)))
    val_mae = float(np.mean(np.abs(val_preds - y_val)))
    
    # R² score
    ss_res = np.sum((y_val - val_preds) ** 2)
    ss_tot = np.sum((y_val - np.mean(y_val)) ** 2)
    r2 = float(1 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
    
    # Save model if path provided
    checkpoint_path = None
    if save_path:
        model.save_model(save_path)
        checkpoint_path = save_path
    

    # Chapter 14: Emit diagnostics
    _emit_tree_diagnostics(model, 'lightgbm', r2, val_mse, enable_diagnostics,
                           diagnostics_options, (X_train, y_train, X_val, y_val),
                           lgb_val_record=_lgb_val_record)

    return {
        'model_type': 'lightgbm',
        'device': device_used,
        'train_mse': train_mse,
        'val_mse': val_mse,
        'train_mae': train_mae,
        'val_mae': val_mae,
        'r2': r2,
        'best_iteration': model.best_iteration if hasattr(model, 'best_iteration') else n_estimators,
        'checkpoint_path': checkpoint_path
    }


def train_xgboost(X_train, y_train, X_val, y_val, params: dict, save_path: str = None, enable_diagnostics: bool = False,
                  diagnostics_options: dict = None) -> dict:
    """
    Train XGBoost model with GPU (CUDA).
    
    Imports xgboost HERE to ensure clean GPU state.
    """
    import xgboost as xgb
    import numpy as np
    
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    
    # Default params with GPU
    xgb_params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'max_depth': params.get('max_depth', 6),
        'learning_rate': params.get('learning_rate', 0.1),
        'min_child_weight': params.get('min_child_weight', 1),
        'subsample': params.get('subsample', 0.8),
        'colsample_bytree': params.get('colsample_bytree', 0.8),
        'reg_alpha': params.get('reg_alpha', 0.0),
        'reg_lambda': params.get('reg_lambda', 1.0),
        'verbosity': 0,
        # GPU settings (CUDA)
        'tree_method': 'hist',
        'device': 'cuda:0',
    }
    
    n_estimators = params.get('n_estimators', 100)
    
    try:
        model = xgb.train(
            xgb_params,
            dtrain,
            num_boost_round=n_estimators,
            evals=[(dval, 'val')],
            early_stopping_rounds=20,
            verbose_eval=False
        )
        device_used = 'cuda:0'
    except Exception as e:
        # Fallback to CPU if GPU fails
        print(f"XGBoost GPU failed ({e}), falling back to CPU", file=sys.stderr)
        xgb_params['device'] = 'cpu'
        xgb_params['tree_method'] = 'hist'
        model = xgb.train(
            xgb_params,
            dtrain,
            num_boost_round=n_estimators,
            evals=[(dval, 'val')],
            early_stopping_rounds=20,
            verbose_eval=False
        )
        device_used = 'cpu_fallback'
    
    # Predictions
    train_preds = model.predict(dtrain)
    val_preds = model.predict(dval)
    
    # Metrics
    train_mse = float(np.mean((train_preds - y_train) ** 2))
    val_mse = float(np.mean((val_preds - y_val) ** 2))
    train_mae = float(np.mean(np.abs(train_preds - y_train)))
    val_mae = float(np.mean(np.abs(val_preds - y_val)))
    
    # R² score
    ss_res = np.sum((y_val - val_preds) ** 2)
    ss_tot = np.sum((y_val - np.mean(y_val)) ** 2)
    r2 = float(1 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
    
    # Save model if path provided
    checkpoint_path = None
    if save_path:
        model.save_model(save_path)
        checkpoint_path = save_path
    

    # Chapter 14: Emit diagnostics
    _emit_tree_diagnostics(model, 'xgboost', r2, val_mse, enable_diagnostics,
                           diagnostics_options, (X_train, y_train, X_val, y_val))

    return {
        'model_type': 'xgboost',
        'device': device_used,
        'train_mse': train_mse,
        'val_mse': val_mse,
        'train_mae': train_mae,
        'val_mae': val_mae,
        'r2': r2,
        'best_iteration': model.best_iteration if hasattr(model, 'best_iteration') else n_estimators,
        'checkpoint_path': checkpoint_path
    }


def train_catboost(X_train, y_train, X_val, y_val, params: dict, save_path: str = None, enable_diagnostics: bool = False,
                  diagnostics_options: dict = None) -> dict:
    """
    Train CatBoost model with GPU (CUDA).
    
    Imports catboost HERE to ensure clean GPU state.
    """
    from catboost import CatBoostRegressor
    import numpy as np
    
    try:
        model = CatBoostRegressor(
            iterations=params.get('n_estimators', 100),
            depth=params.get('max_depth', 6),
            learning_rate=params.get('learning_rate', 0.1),
            l2_leaf_reg=params.get('l2_leaf_reg', 3.0),
            random_strength=params.get('random_strength', 1.0),
            bagging_temperature=params.get('bagging_temperature', 1.0),
            border_count=params.get('border_count', 254),
            verbose=False,
            early_stopping_rounds=20,
            # GPU settings (CUDA) - single visible GPU via CUDA_VISIBLE_DEVICES
            task_type='GPU',
            devices='0',  # [S95] Defensive: subprocess sees one GPU
        )
        model.fit(X_train, y_train, eval_set=(X_val, y_val), verbose=False)
        device_used = 'cuda:0'  # [S95] Matches devices='0'
    except Exception as e:
        # Fallback to CPU if GPU fails
        print(f"CatBoost GPU failed ({e}), falling back to CPU", file=sys.stderr)
        model = CatBoostRegressor(
            iterations=params.get('n_estimators', 100),
            depth=params.get('max_depth', 6),
            learning_rate=params.get('learning_rate', 0.1),
            l2_leaf_reg=params.get('l2_leaf_reg', 3.0),
            verbose=False,
            early_stopping_rounds=20,
            task_type='CPU',
        )
        model.fit(X_train, y_train, eval_set=(X_val, y_val), verbose=False)
        device_used = 'cpu_fallback'
    
    # Predictions
    train_preds = model.predict(X_train)
    val_preds = model.predict(X_val)
    
    # Metrics
    train_mse = float(np.mean((train_preds - y_train) ** 2))
    val_mse = float(np.mean((val_preds - y_val) ** 2))
    train_mae = float(np.mean(np.abs(train_preds - y_train)))
    val_mae = float(np.mean(np.abs(val_preds - y_val)))
    
    # R² score
    ss_res = np.sum((y_val - val_preds) ** 2)
    ss_tot = np.sum((y_val - np.mean(y_val)) ** 2)
    r2 = float(1 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
    
    # Save model if path provided
    checkpoint_path = None
    if save_path:
        model.save_model(save_path)
        checkpoint_path = save_path
    

    # Chapter 14: Emit diagnostics
    _emit_tree_diagnostics(model, 'catboost', r2, val_mse, enable_diagnostics,
                           diagnostics_options, (X_train, y_train, X_val, y_val))

    return {
        'model_type': 'catboost',
        'device': device_used,
        'train_mse': train_mse,
        'val_mse': val_mse,
        'train_mae': train_mae,
        'val_mae': val_mae,
        'r2': r2,
        'best_iteration': model.best_iteration_ if hasattr(model, 'best_iteration_') else params.get('n_estimators', 100),
        'checkpoint_path': checkpoint_path
    }


def train_neural_net(X_train, y_train, X_val, y_val, params: dict, save_path: str = None,
                     enable_diagnostics: bool = False, normalize_features: bool = False,
                     use_leaky_relu: bool = False, dropout_override: float = None,
                     batch_mode: str = 'auto', diagnostics_options: dict = None,
                     binding: dict = None, scale_guard: str = None,
                     near_constant_rel_spread: float = None, nan_fill: str = None) -> dict:
    """
    Train PyTorch Neural Net with GPU (CUDA).
    
    Imports torch HERE to ensure clean GPU state.
    Uses architecture similar to existing SurvivorQualityNet.
    
    Category B enhancements (S92, Team Beta approved):
      - normalize_features: StandardScaler on X_train, applied to X_val
      - use_leaky_relu: LeakyReLU(0.01) instead of ReLU
      - dropout_override: CLI value takes precedence over params/Optuna
      - batch_mode: 'auto'|'mini'|'full' [S96A] controls DataLoader vs full-batch
      - scale_guard: [selfplay NN, 2026-11-27, lead decision D2 = Beta X-SELFPLAY-NN R1 Q2 option A]
        None (omitted) resolves to 'legacy_zero_std': the original Category B lines run and the return
        dict and checkpoint key set are exactly as before this change. 'value_constant' uses
        utils/nn_feature_scaler.py (constant-by-value columns stored as mean=value, scale=1.0, Step 6
        float32 arithmetic). Only when a guard is REQUESTED (not None) do the scale-guard record fields
        and the train/val input hashes appear in the return dict and checkpoint.
      - near_constant_rel_spread: value_constant mode only; None (default) = OFF.
      - nan_fill: [B150 r2 s475a, owner 2026-12-20 Q1 (b)] None (default) = the legacy lines, output exactly as
        before. 'train_mean' (Step 5 --nn-nan-fill on): legacy_zero_std branch with NaN-safe train-fold statistics
        and every non-finite input cell filled with the train mean (0 after scaling), utils/nn_nan_fill.py; the
        checkpoint carries nan_fill and nan_fill_zero_columns, the result carries nan_fill_record.
    """
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    import numpy as np
    
    # Device selection
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
        device_used = f'cuda:0 ({torch.cuda.get_device_name(0)})'
        # Warm up GPU
        _ = torch.zeros(1).to(device)
    else:
        device = torch.device('cpu')
        device_used = 'cpu'
    
    # ── Category B: Input normalization (StandardScaler) ──────────────
    # Team Beta Decision: store mean/scale arrays, NOT pickled sklearn
    scaler_mean = None
    scaler_scale = None
    # [selfplay NN, D2] guard requested only when the caller passed one; omitted = legacy, no new fields.
    _sg_requested = scale_guard is not None
    scaler_record = None
    if _sg_requested:
        from utils.nn_feature_scaler import (validate_scale_guard, validate_near_constant,
                                             fit_feature_scaler, transform as _scaler_transform)
        scale_guard = validate_scale_guard(scale_guard)
        near_constant_rel_spread = validate_near_constant(near_constant_rel_spread)
    else:
        if near_constant_rel_spread is not None:
            raise ValueError("near_constant_rel_spread needs scale_guard='value_constant'")
        scale_guard = 'legacy_zero_std'
    if nan_fill is not None:  # [B150 r2] Step 5's legacy branch only
        from utils.nn_nan_fill import NAN_FILL_POLICY as _nf_policy
        if nan_fill != _nf_policy:
            raise ValueError(f"nan_fill must be None or {_nf_policy!r}, not {nan_fill!r}")
        if scale_guard != 'legacy_zero_std':
            raise ValueError("nan_fill needs the legacy_zero_std scale guard (value_constant refuses non-finite X)")
    nan_fill_record = None
    nan_fill_zero_columns = None
    if normalize_features and scale_guard == 'value_constant':
        # Shared helper: constant by value, Step 6 arithmetic (utils/nn_feature_scaler.py).
        scaler_mean, scaler_scale, scaler_record = fit_feature_scaler(
            X_train, near_constant_rel_spread=near_constant_rel_spread)
        X_train = _scaler_transform(X_train, scaler_mean, scaler_scale)
        X_val = _scaler_transform(X_val, scaler_mean, scaler_scale)
        print(f"[CAT-B] Input normalization applied (value_constant): {X_train.shape[1]} features, "
              f"{scaler_record['n_constant_columns']} constant by value -> 0, "
              f"{scaler_record['n_near_constant_columns']} near-constant, "
              f"scale range [{scaler_scale.min():.4f}, {scaler_scale.max():.4f}]",
              file=sys.stderr)
    elif normalize_features and nan_fill is not None:
        # [B150 r2] legacy arithmetic on finite train columns; NaN-safe train-fold mean/std elsewhere; fill -> 0
        from utils import nn_nan_fill as _nf
        scaler_mean, scaler_scale, nan_fill_zero_columns = _nf.fit(X_train)   # train fold only
        X_train, _nf_tr = _nf.transform(X_train, scaler_mean, scaler_scale, nan_fill_zero_columns)
        X_val, _nf_vl = _nf.transform(X_val, scaler_mean, scaler_scale, nan_fill_zero_columns)
        nan_fill_record = _nf.fold_record(_nf_tr, _nf_vl, nan_fill_zero_columns, len(X_train), len(X_val))
        print(f"[CAT-B] Input normalization applied: {X_train.shape[1]} features, "
              f"scale range [{scaler_scale.min():.4f}, {scaler_scale.max():.4f}]",
              file=sys.stderr)
        if nan_fill_record['columns']:
            print(f"[B150] NN NaN fill (train-fold mean, 0 after scaling): columns {nan_fill_record['columns']}",
                  file=sys.stderr)
    elif normalize_features:
        # legacy_zero_std: original Category B lines, unchanged.
        scaler_mean = X_train.mean(axis=0).astype(np.float32)
        scaler_scale = X_train.std(axis=0).astype(np.float32)
        # Guard: replace zero scale with 1.0 (Team Beta safety requirement)
        scaler_scale[scaler_scale == 0] = 1.0
        X_train = (X_train - scaler_mean) / scaler_scale
        X_val = (X_val - scaler_mean) / scaler_scale
        print(f"[CAT-B] Input normalization applied: {X_train.shape[1]} features, "
              f"scale range [{scaler_scale.min():.4f}, {scaler_scale.max():.4f}]",
              file=sys.stderr)
    
    # ── [S121] Y-label normalization ─────────────────────────────────
    # Normalize targets to zero-mean unit-variance before training.
    # Without this, NN output scale diverges wildly (raw scores ~18914
    # instead of calibrated 0.0-1.0 range) because MSE loss with 54-85
    # training samples gives no implicit scale constraint.
    # y_mean/y_std saved to checkpoint → inverse-transform applied in
    # neural_net_wrapper.predict() for correct Step 6 confidence scores.
    y_mean = float(np.mean(y_train))
    y_std = float(np.std(y_train))
    if y_std < 1e-8:
        y_std = 1.0  # Guard: constant target (degenerate — train normally)
    y_train_norm = (y_train - y_mean) / y_std
    y_val_norm = (y_val - y_mean) / y_std
    print(f"[S121] Y normalization: mean={y_mean:.6f} std={y_std:.6f} "
          f"range=[{y_train_norm.min():.3f}, {y_train_norm.max():.3f}]",
          file=sys.stderr)

    # [selfplay NN, D2] Record exactly what the net is fed (float32, as FloatTensor makes it); requested guard only.
    train_input_sha256 = val_input_sha256 = None
    if _sg_requested:
        from utils.nn_feature_scaler import array_sha256 as _sg_sha
        train_input_sha256 = _sg_sha(X_train)
        val_input_sha256 = _sg_sha(X_val)

    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train_norm).to(device)  # (N,) normalized
    X_val_t = torch.FloatTensor(X_val).to(device)
    y_val_t = torch.FloatTensor(y_val_norm).to(device)      # (N,) normalized
    
    # Architecture from params (matches SurvivorQualityNet style)
    input_dim = X_train.shape[1]
    hidden_layers = params.get('hidden_layers', [256, 128, 64])
    
    # ── Category B: Dropout override precedence ──────────────────────
    # CLI --dropout takes precedence over params/Optuna suggestion
    if dropout_override is not None:
        dropout = max(0.0, min(0.9, dropout_override))  # Clamp to [0.0, 0.9]
        if dropout != dropout_override:
            print(f"[CAT-B] Dropout clamped: {dropout_override} -> {dropout}", file=sys.stderr)
        else:
            print(f"[CAT-B] Dropout override: {dropout} (CLI precedence)", file=sys.stderr)
    else:
        dropout = params.get('dropout', 0.3)
    
    # Build model dynamically
    # Import and use existing SurvivorQualityNet for compatibility
    from models.wrappers.neural_net_wrapper import SurvivorQualityNet
    
    # ── Category B: LeakyReLU toggle ─────────────────────────────────
    model = SurvivorQualityNet(
        input_size=input_dim,
        hidden_layers=hidden_layers,
        dropout=dropout,
        use_leaky_relu=use_leaky_relu,
    ).to(device)
    
    if use_leaky_relu:
        print(f"[CAT-B] Activation: LeakyReLU(0.01)", file=sys.stderr)
    
    # [S95] DataParallel removed: subprocess is pinned to one GPU via CUDA_VISIBLE_DEVICES
    # device_used already set correctly above based on CUDA availability
    
    # Training setup
    optimizer_name = params.get('optimizer', 'adam')
    lr = params.get('learning_rate', 0.001)
    
    if optimizer_name == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=params.get('weight_decay', 1e-5))
    elif optimizer_name == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=params.get('weight_decay', 1e-5))
    elif optimizer_name == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=params.get('weight_decay', 1e-5))
    else:
        optimizer = optim.Adam(model.parameters(), lr=lr)
    
    criterion = nn.MSELoss()

    # ── [S96A] Batch mode selection ──────────────────────────
    # auto: full-batch if data < 200MB, else mini-batch
    # mini: always use DataLoader (S95 behavior)
    # full: always use full-batch (no DataLoader)
    _S96A_THRESHOLD_BYTES = 200 * 1024 * 1024  # 200 MB
    _data_bytes = X_train_t.nelement() * X_train_t.element_size() + \
                  y_train_t.nelement() * y_train_t.element_size()

    if batch_mode == 'auto':
        _use_full_batch = (_data_bytes < _S96A_THRESHOLD_BYTES)
    elif batch_mode == 'full':
        _use_full_batch = True
    else:  # 'mini'
        _use_full_batch = False

    batch_size = params.get('batch_size', 128)

    if _use_full_batch:
        # [S96A] Full-batch: no DataLoader, no Python loop over batches
        loader = None
        print(f"[S96A] Full-batch mode: {_data_bytes / (1024*1024):.1f}MB on GPU, "
              f"no DataLoader (eliminates ~{max(1, X_train_t.shape[0] // batch_size)} "
              f"batch iters/epoch)", file=sys.stderr)
    else:
        # [S95] Mini-batch: standard DataLoader path
        dataset = TensorDataset(X_train_t, y_train_t)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        print(f"[S96A] Mini-batch mode: batch_size={batch_size}, "
              f"~{max(1, X_train_t.shape[0] // batch_size)} batches/epoch",
              file=sys.stderr)

    # Training loop with early stopping
    epochs = params.get('epochs', 100)
    patience = params.get('early_stopping_patience', 15)
    best_val_loss = float('inf')
    patience_counter = 0
    best_epoch = 0
    best_state_dict = None

    # S93: Wire NNDiagnostics hooks into training loop
    _nn_diag = None
    _base_model = model.module if hasattr(model, 'module') else model  # TB Fix #1: DataParallel
    if enable_diagnostics:
        _, _, _NNDiag = _lazy_import_diagnostics()
        if DIAGNOSTICS_AVAILABLE and _NNDiag is not None:
            try:
                if _diag_full(diagnostics_options):
                    # [CH14-DIAG CD-03/04/07/08/13/23] named, class-tagged, eval-mode gradient probe
                    import training_diagnostics as _td
                    _nn_diag = _td.make_nn_diagnostics_full(
                        diagnostics_options, X_train, X_train_t, y_train_t, criterion)
                else:
                    _nn_diag = _NNDiag()
                _nn_diag.attach(_base_model)
                print(f"[DIAG] NNDiagnostics attached ({len(_nn_diag._layer_names)} layers)", file=sys.stderr)
            except Exception as _diag_err:
                print(f"[DIAG] NNDiagnostics attach failed (non-fatal): {_diag_err}", file=sys.stderr)
                _nn_diag = None

    for epoch in range(epochs):
        model.train()

        if _use_full_batch:
            # [S96A] Full-batch: single forward/backward, all samples
            optimizer.zero_grad()
            preds = model(X_train_t)
            loss = criterion(preds, y_train_t)
            loss.backward()
            if _nn_diag is not None:
                _nn_diag.on_backward_end()  # [B128 c] reads only
            optimizer.step()
            _epoch_train_loss = loss.item()
            _epoch_batches = 1
        else:
            # [S95] Mini-batch: iterate DataLoader
            _epoch_train_loss = 0.0
            _epoch_batches = 0
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                preds = model(batch_X)
                loss = criterion(preds, batch_y)
                loss.backward()
                if _nn_diag is not None:
                    _nn_diag.on_backward_end()  # [B128 c] reads only
                optimizer.step()
                _epoch_train_loss += loss.item()
                _epoch_batches += 1

        # Validation (unchanged — always full-batch)
        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t)
            val_loss = criterion(val_preds, y_val_t).item()

        # S93: Record epoch diagnostics
        if _nn_diag is not None:
            try:
                _avg_train_loss = _epoch_train_loss / max(_epoch_batches, 1)
                _nn_diag.on_round_end(
                    round_num=epoch,
                    train_loss=_avg_train_loss,
                    val_loss=val_loss,
                    learning_rate=lr,
                )
            except Exception as _rnd_err:
                if epoch == 0:
                    print(f"[DIAG] on_round_end failed (non-fatal): {_rnd_err}", file=sys.stderr)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_epoch = epoch + 1
            # Save best state
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    # Restore best model
    if best_state_dict is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
    
    # Final predictions
    model.eval()
    with torch.no_grad():
        train_preds_norm = model(X_train_t).cpu().numpy().flatten()
        val_preds_norm = model(X_val_t).cpu().numpy().flatten()

    # [S121] Inverse-transform predictions back to original scale for metrics
    # Metrics must be on original scale so R² is comparable across model types
    train_preds = train_preds_norm * y_std + y_mean
    val_preds = val_preds_norm * y_std + y_mean

    # Metrics
    train_mse = float(np.mean((train_preds - y_train) ** 2))
    val_mse = float(np.mean((val_preds - y_val) ** 2))
    train_mae = float(np.mean(np.abs(train_preds - y_train)))
    val_mae = float(np.mean(np.abs(val_preds - y_val)))
    
    # R² score
    ss_res = np.sum((y_val - val_preds) ** 2)
    ss_tot = np.sum((y_val - np.mean(y_val)) ** 2)
    r2 = float(1 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
    
    # Save model if path provided
    checkpoint_path = None
    if save_path:
        # Save the model state dict (handles DataParallel)
        state_to_save = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
        checkpoint_data = {
            'state_dict': state_to_save,
            'feature_count': input_dim,
            'hidden_layers': hidden_layers,
            'dropout': dropout,
            'best_epoch': best_epoch,
            # Category B: normalization + activation metadata for Step 6 portability
            'normalize_features': normalize_features,
            'use_leaky_relu': use_leaky_relu,
            # [S121] Y-label normalization params for inverse-transform at inference
            'y_mean': y_mean,
            'y_std': y_std,
        }
        if _sg_requested:
            # [selfplay NN, D2] input scale guard; absent (omitted guard) = legacy_zero_std, key set as before
            checkpoint_data['scale_guard'] = scale_guard
            checkpoint_data['scaler_record'] = scaler_record
        # Team Beta Decision: store mean/scale as arrays, NOT pickled sklearn
        if scaler_mean is not None:
            checkpoint_data['scaler_mean'] = scaler_mean  # numpy array
            checkpoint_data['scaler_scale'] = scaler_scale  # numpy array
        if nan_fill_record is not None:
            # [B150 r2] predict fills the same way (utils/nn_nan_fill.apply_saved); absent key = no fill, as before
            checkpoint_data['nan_fill'] = nan_fill
            checkpoint_data['nan_fill_zero_columns'] = list(nan_fill_zero_columns)
        _w3_ck_sha = None
        if binding and enable_diagnostics and _nn_diag is not None:
            # [W3] the checkpoint is saved ONCE into this model's run-local staging dir, hashed there, and the
            # public trial file is a copy of those bytes. Any failure: the public save as before, unbound.
            try:
                import shutil as _w3_sh
                import training_diagnostics as _w3_td
                os.makedirs(binding['stage_dir'], exist_ok=True)
                _w3_staged = os.path.join(binding['stage_dir'], 'best_model.pth')
                torch.save(checkpoint_data, _w3_staged)
                _w3_ck_sha = _w3_td.w3_sha256_file(_w3_staged)
                _w3_sh.copyfile(_w3_staged, save_path)
            except Exception as _w3_err:
                print(f"[W3] staged checkpoint failed, unbound (non-fatal): {_w3_err}", file=sys.stderr)
                _w3_ck_sha = None
                torch.save(checkpoint_data, save_path)
        else:
            torch.save(checkpoint_data, save_path)
        checkpoint_path = save_path
    

    # Chapter 14: Emit diagnostics
    # S93: Save live diagnostics (replaces empty post-hoc stub)
    # TB Fix C: Always detach hooks (separate try)
    if _nn_diag is not None:
        try:
            _nn_diag.detach()
        except Exception:
            pass
    # TB Fix #2: Robust MSE resolution (None if neither exists — v3 nice-to-have B)
    if _nn_diag is not None and enable_diagnostics:
        try:
            _mse_val = locals().get('val_mse', locals().get('mse', None))
            _nn_diag.set_final_metrics({'r2': r2, 'mse': _mse_val})
            os.makedirs('diagnostics_outputs', exist_ok=True)
            _w3_saved = False
            if binding and locals().get('_w3_ck_sha'):
                # [W3] one byte string to staging, the family file and the canonical copy; it carries the run
                # id, the model id and the sha256 of the staged checkpoint written above
                try:
                    _nn_diag.save_bound(
                        os.path.join(binding['stage_dir'], 'neural_net_diagnostics.json'),
                        ['diagnostics_outputs/neural_net_diagnostics.json',
                         'diagnostics_outputs/training_diagnostics.json'],
                        {'diagnostics_run_id': binding['run_id'],
                         'diagnostics_run_started_at': binding.get('run_started_at'),
                         'binding_model_id': binding['model_id'],
                         'checkpoint_sha256': _w3_ck_sha})
                    _w3_saved = True
                except Exception as _w3_err:
                    print(f"[W3] staged report failed, unbound (non-fatal): {_w3_err}", file=sys.stderr)
            if not _w3_saved:
                _nn_diag.save('diagnostics_outputs/neural_net_diagnostics.json')
                # v3 nice-to-have A: check existence before calling
                if '_write_canonical_diagnostics' in dir() or '_write_canonical_diagnostics' in globals():
                    _write_canonical_diagnostics('diagnostics_outputs/neural_net_diagnostics.json')
            # TB Fix B: try-wrapped private attr access
            try:
                _rnd_count = len(_nn_diag._round_data)
                _lyr_count = len(_nn_diag._layer_names)
            except Exception:
                _rnd_count = _lyr_count = '?'
            print(f"[DIAG] NN diagnostics saved: {_rnd_count} rounds, {_lyr_count} layers", file=sys.stderr)
        except Exception as _save_err:
            print(f"[DIAG] NN diagnostics save failed (non-fatal): {_save_err}", file=sys.stderr)
    elif enable_diagnostics:
        _emit_nn_diagnostics(model, r2, locals().get('val_mse', locals().get('mse', None)), enable_diagnostics)

    _nn_result = {
        'model_type': 'neural_net',
        'device': device_used,
        'train_mse': train_mse,
        'val_mse': val_mse,
        'train_mae': train_mae,
        'val_mae': val_mae,
        'r2': r2,
        'best_iteration': best_epoch,
        'architecture': hidden_layers,
        # [R-22] every setting this fit was built and trained with, for the parent's chosen-vs-built record
        'effective_params': {
            'hidden_layers': list(hidden_layers), 'dropout': dropout, 'learning_rate': lr,
            'batch_size': batch_size, 'full_batch': bool(_use_full_batch), 'epochs': epochs,
            'early_stopping_patience': patience, 'optimizer': optimizer_name,
            'weight_decay': params.get('weight_decay', 1e-5),
        },
        'checkpoint_path': checkpoint_path,
        # Category B metadata
        'normalize_features': normalize_features,
        'use_leaky_relu': use_leaky_relu,
        'dropout_source': 'cli_override' if dropout_override is not None else 'params',
        # [S96A] Checkpoint validation — parent reads this instead of torch.load
        'checkpoint_validated': checkpoint_path is not None,
        'scaler_shape': list(scaler_mean.shape) if scaler_mean is not None else None,
        # [S121] Y normalization params for parent to log/validate
        'y_mean': y_mean,
        'y_std': y_std,
    }
    if nan_fill_record is not None:  # [B150 r2] per-column fill counts of this fit (train fold and validation)
        _nn_result['nan_fill'] = nan_fill
        _nn_result['nan_fill_record'] = nan_fill_record
    if _sg_requested:
        # [selfplay NN, D2] input scale guard and what the net was fed (requested guard only)
        _nn_result.update({
            'scale_guard': scale_guard if normalize_features else None,
            'near_constant_rel_spread': near_constant_rel_spread,
            'scaler_record': scaler_record,
            'train_input_sha256': train_input_sha256,
            'val_input_sha256': val_input_sha256,
            # per-row original-scale predictions of the trainer's own forward pass, for the selfplay
            # NN-VERIFY row parity check (D4); the selfplay worker moves them out of its JSON record
            'train_preds_original_scale': np.asarray(train_preds, dtype=np.float64).tolist(),
            'val_preds_original_scale': np.asarray(val_preds, dtype=np.float64).tolist(),
        })
    return _nn_result




def train_random_forest(X_train, y_train, X_val, y_val, params: dict, save_path: str = None, enable_diagnostics: bool = False) -> dict:
    """
    Train Random Forest model (CPU-based, no GPU conflicts).
    
    Imports sklearn HERE to ensure clean state.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error, r2_score
    import numpy as np
    import joblib
    
    start_time = time.time()
    
    # Extract RF-specific params
    rf_params = {
        "n_estimators": params.get("rf_n_estimators", 100),
        "max_depth": params.get("rf_max_depth", None),
        "min_samples_split": params.get("rf_min_samples_split", 2),
        "min_samples_leaf": params.get("rf_min_samples_leaf", 1),
        "max_features": params.get("rf_max_features", "sqrt"),
        "n_jobs": params.get("rf_n_jobs", -1),
        "random_state": params.get("rf_random_state", 42),
    }
    
    # Train model
    model = RandomForestRegressor(**rf_params)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_val)
    val_mse = mean_squared_error(y_val, y_pred)
    val_r2 = r2_score(y_val, y_pred)
    
    duration = time.time() - start_time
    
    # Save model if path provided
    checkpoint_path = None
    if save_path:
        checkpoint_path = save_path if save_path.endswith(".joblib") else f"{save_path}.joblib"
        joblib.dump(model, checkpoint_path)
    
    return {
        "val_mse": float(val_mse),
        "r2": float(val_r2),
        "duration": duration,
        "device": "cpu",
        "model_type": "random_forest",
        "checkpoint_path": checkpoint_path,
        "feature_importances": model.feature_importances_.tolist() if hasattr(model, "feature_importances_") else None
    }

def main():
    """
    Main entry point for isolated trial worker.
    
    Parses args, loads data, trains model, outputs JSON result.
    """
    parser = argparse.ArgumentParser(
        description='Isolated Single-Trial Trainer - runs in subprocess for GPU isolation'
    )
    parser.add_argument('--model-type', required=True,
                        choices=['lightgbm', 'neural_net', 'xgboost', 'catboost', 'random_forest'],
                        help='Model type to train')
    parser.add_argument('--data-path', required=True,
                        help='Path to .npz file with X_train, y_train, X_val, y_val')
    parser.add_argument('--params', type=str, default='{}',
                        help='JSON string of hyperparameters')
    parser.add_argument('--trial-number', type=int, default=-1,
                        help='Optuna trial number (for logging)')
    parser.add_argument('--output-path', type=str, default=None,
                        help='Optional: write result to file instead of stdout')
    parser.add_argument('--verbose', action='store_true',
                        help='Print progress to stderr')
    # NEW: Model saving args
    parser.add_argument('--save-model', action='store_true',
                        help='Save trained model checkpoint')
    parser.add_argument('--model-output-dir', type=str, default=None,
                        help='Directory for model checkpoint (default: temp dir)')
    # Chapter 14: Training diagnostics
    parser.add_argument('--enable-diagnostics', action='store_true',
                        help='Enable Chapter 14 training diagnostics')
    # Category B: Neural net training enhancements (S92, Team Beta approved)
    parser.add_argument('--normalize-features', action='store_true',
                        help='Apply StandardScaler normalization before NN training (NN-only)')
    parser.add_argument('--use-leaky-relu', action='store_true',
                        help='Use LeakyReLU(0.01) instead of ReLU in neural net (NN-only)')
    parser.add_argument('--batch-mode', type=str, default='auto',
                        choices=['auto', 'mini', 'full'],
                        help='[S96A] auto=full-batch if <200MB, mini=DataLoader, full=always')
    parser.add_argument('--dropout', type=float, default=None,
                        help='Override dropout value (takes precedence over params/Optuna)')
    # [CH14-DIAG wave 1] report-content level; training is identical at every level
    parser.add_argument('--diagnostics-level', type=str, default='legacy',
                        choices=['legacy', 'full'],
                        help='Chapter 14 report content: legacy (default, unchanged) or full '
                             '(named features, NN gradient probe, tree curves, column classes)')
    parser.add_argument('--gradient-probe-rows', type=int, default=512,
                        help='[CH14-DIAG CD-03] rows of the fixed training slice for the NN '
                             'eval-mode input-gradient probe (level full; 0 = no probe)')
    parser.add_argument('--training-curves', action='store_true',
                        help='[B128 c] record every round in the Chapter 14 report: losses, neural net gradient and '
                             'activation figures and weight statistics for each layer and epoch (level full; default off)')
    # [CH14-DIAG wave 2] level full only (same names as meta_prediction_optimizer_anti_overfit.py)
    parser.add_argument('--diagnostics-run-id', type=str, default=None,
                        help='[CH14-DIAG CD-07] run id stamped into the report')
    parser.add_argument('--diagnostics-run-started-at', type=str, default=None,
                        help='[CH14-DIAG CD-07] run start, UTC ISO, stamped into the report')
    parser.add_argument('--dead-unit-definition', type=str, default='linear_zero',
                        choices=['linear_zero', 'always_negative_preact'],
                        help='[CH14-DIAG CD-23] NN dead-unit metric (default linear_zero, unchanged)')
    # [W3 2026-11-27] explicit binding request (final NN model only; passed by Step 5's final-model path)
    parser.add_argument('--binding-run-id', type=str, default=None,
                        help='[W3] run id of the binding request; with --enable-diagnostics the NN checkpoint and '
                             'report go to diagnostics_outputs/<run id>/<model id>/ first (default: off)')
    parser.add_argument('--binding-run-started-at', type=str, default=None, help='[W3] run start, UTC ISO')
    parser.add_argument('--binding-model-id', type=str, default=None, help='[W3] model id inside the run')
    parser.add_argument('--unused-gradient-epsilon', type=float, default=None,
                        help='[CH14-DIAG CD-08] NN column unused below this mean |input gradient|')
    parser.add_argument('--feature-manifest', type=str, default=None,
                        help='[CH14-DIAG TODO-CH14-4] feature manifest naming the run-level columns')
    # [selfplay NN 2026-11-27, D2] NN input scale guard (utils/nn_feature_scaler.py). Omitted = legacy_zero_std
    # with today's output exactly (no new record fields); the selfplay fold worker passes value_constant.
    parser.add_argument('--scale-guard', type=str, default=None,
                        choices=['value_constant', 'legacy_zero_std'],
                        help='NN input scale guard. Omitted: legacy_zero_std (== 0 rule), output as before. '
                             'value_constant: constant-by-value columns map to 0 (selfplay path)')
    parser.add_argument('--nan-fill', type=str, default=None, choices=['train_mean'],
                        help='[B150 r2] NN only, legacy scale guard: NaN-safe train-fold mean/std, non-finite cells '
                             'filled with the train mean (0 after scaling). Omitted: the legacy lines, as before. '
                             'Step 5 passes it under --nn-nan-fill on (its default)')
    parser.add_argument('--near-constant-rel-spread', type=float, default=None,
                        help='value_constant only: treat (max-min) <= t*max|x| as constant '
                             '(scale 1.0). Default OFF')
    
    args = parser.parse_args()
    
    start_time = time.time()
    
    if args.verbose:
        print(f"[Trial {args.trial_number}] Starting {args.model_type} training...", file=sys.stderr)
    
    # Setup GPU environment BEFORE any ML imports
    setup_gpu_environment(args.model_type)
    
    # NOW import numpy (after GPU setup)
    import numpy as np
    
    # Load data
    try:
        data = np.load(args.data_path)
        X_train = data['X_train']
        y_train = data['y_train']
        X_val = data['X_val']
        y_val = data['y_val']
        # [CH14-DIAG CD-04] optional feature names in the private handoff NPZ
        _npz_names = [str(n) for n in data['feature_names']] if 'feature_names' in data.files else None
    except Exception as e:
        result = {
            'success': False,
            'model_type': args.model_type,
            'error': f'Failed to load data: {e}',
            'duration': time.time() - start_time
        }
        print(json.dumps(result))
        return 1
    
    # Parse hyperparameters
    try:
        params = json.loads(args.params)
    except json.JSONDecodeError as e:
        result = {
            'success': False,
            'model_type': args.model_type,
            'error': f'Invalid params JSON: {e}',
            'duration': time.time() - start_time
        }
        print(json.dumps(result))
        return 1
    
    if args.verbose:
        print(f"[Trial {args.trial_number}] Data loaded: X_train={X_train.shape}, params={params}", file=sys.stderr)
    
    # Determine save path if saving model
    save_path = None
    if args.save_model:
        ext = MODEL_EXTENSIONS.get(args.model_type, '.bin')
        if args.model_output_dir:
            os.makedirs(args.model_output_dir, exist_ok=True)
            save_path = os.path.join(args.model_output_dir, f"{args.model_type}_trial{args.trial_number}{ext}")
        else:
            # Use temp directory
            save_path = os.path.join(tempfile.gettempdir(), f"{args.model_type}_trial{args.trial_number}_{int(time.time())}{ext}")
        
        if args.verbose:
            print(f"[Trial {args.trial_number}] Will save model to: {save_path}", file=sys.stderr)
    
    # [CH14-DIAG wave 1] diagnostics options (level 'legacy' = None = unchanged)
    _diag_opts = None
    if getattr(args, 'diagnostics_level', 'legacy') == 'full':
        _names_ok = _npz_names is not None and len(_npz_names) == X_train.shape[1]
        _diag_opts = {
            'level': 'full',
            'feature_names': _npz_names if _names_ok else None,
            'names_source': 'npz' if _names_ok else 'positional',
            'gradient_probe_rows': args.gradient_probe_rows,
            # [CH14-DIAG wave 2]
            'run_id': args.diagnostics_run_id,
            'run_started_at': args.diagnostics_run_started_at,
            'dead_unit_definition': args.dead_unit_definition,
            'unused_gradient_epsilon': args.unused_gradient_epsilon,
            'feature_manifest': args.feature_manifest,
        }
        if args.training_curves:  # [B128 c]
            _diag_opts['training_curves'] = True

    # [W3] binding request: final NN model only; absent = the call below is exactly as before
    _w3_kw = {}
    if getattr(args, 'binding_run_id', None) and args.model_type == 'neural_net':
        import training_diagnostics as _w3_td
        _w3_req = _w3_td.w3_request(args.binding_run_id, args.binding_run_started_at, args.binding_model_id,
                                    'neural_net')
        if _w3_req is not None:
            _w3_kw = {'binding': _w3_req}

    # Train based on model type
    try:
        if args.model_type == 'lightgbm':
            result = train_lightgbm(X_train, y_train, X_val, y_val, params, save_path, getattr(args, 'enable_diagnostics', False), diagnostics_options=_diag_opts)
        elif args.model_type == 'xgboost':
            result = train_xgboost(X_train, y_train, X_val, y_val, params, save_path, getattr(args, 'enable_diagnostics', False), diagnostics_options=_diag_opts)
        elif args.model_type == 'catboost':
            result = train_catboost(X_train, y_train, X_val, y_val, params, save_path, getattr(args, 'enable_diagnostics', False), diagnostics_options=_diag_opts)
        elif args.model_type == 'neural_net':
            # [selfplay NN, D2] flags omitted -> the keywords are omitted, so the call is exactly 33f21ea's
            _sg_kw = {}
            if getattr(args, 'scale_guard', None) is not None:
                _sg_kw['scale_guard'] = args.scale_guard
            if getattr(args, 'near_constant_rel_spread', None) is not None:
                _sg_kw['near_constant_rel_spread'] = args.near_constant_rel_spread
            if getattr(args, 'nan_fill', None) is not None:  # [B150 r2] omitted -> keyword omitted, call as before
                _sg_kw['nan_fill'] = args.nan_fill
            result = train_neural_net(
                X_train, y_train, X_val, y_val, params, save_path,
                getattr(args, 'enable_diagnostics', False),
                normalize_features=getattr(args, 'normalize_features', False),
                use_leaky_relu=getattr(args, 'use_leaky_relu', False),
                dropout_override=getattr(args, 'dropout', None),
                batch_mode=getattr(args, 'batch_mode', 'auto'),  # [S96A]
                diagnostics_options=_diag_opts,  # [CH14-DIAG wave 1]
                **_sg_kw,  # [selfplay NN, D2] only when --scale-guard / --near-constant-rel-spread given
                **_w3_kw,
            )
        elif args.model_type == 'random_forest':
            result = train_random_forest(X_train, y_train, X_val, y_val, params, save_path, getattr(args, 'enable_diagnostics', False))
        else:
            raise ValueError(f"Unknown model type: {args.model_type}")
        
        result['success'] = True
        result['trial_number'] = args.trial_number
        result['params'] = params
        result['duration'] = time.time() - start_time
        result['timestamp'] = datetime.now().isoformat()
        result['data_shape'] = {
            'X_train': list(X_train.shape),
            'X_val': list(X_val.shape)
        }
        
    except Exception as e:
        import traceback
        result = {
            'success': False,
            'model_type': args.model_type,
            'error': str(e),
            'traceback': traceback.format_exc(),
            'duration': time.time() - start_time,
            'trial_number': args.trial_number,
            'checkpoint_path': None
        }
    
    # Output result
    output_json = json.dumps(result, indent=None)  # Compact for stdout parsing
    
    if args.output_path:
        with open(args.output_path, 'w') as f:
            json.dump(result, f, indent=2)
        if args.verbose:
            print(f"[Trial {args.trial_number}] Result written to {args.output_path}", file=sys.stderr)
    
    # Always print to stdout for subprocess capture
    print(output_json)
    
    if args.verbose:
        status = '✅' if result.get('success') else '❌'
        print(f"[Trial {args.trial_number}] {status} Completed in {result['duration']:.2f}s", file=sys.stderr)
    
    return 0 if result.get('success') else 1


if __name__ == '__main__':
    sys.exit(main())
