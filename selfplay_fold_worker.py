#!/usr/bin/env python3
"""
Selfplay fold worker (selfplay_fold_worker.py)
==============================================

Trains ONE cross-validation fold for a selfplay inner episode in a fresh interpreter, so
the parent (selfplay_orchestrator.py / inner_episode_trainer.py) never imports torch and
never opens a GPU context (docs/DESIGN_INVARIANT_GPU_ISOLATION.md).

Spawned only by inner_episode_trainer._train_fold_subprocess with:
    python3 -B selfplay_fold_worker.py --spec <fold_dir>/spec.json
cwd = the fold dir (absolute paths in the spec). The environment is the caller's, with
CUDA_VISIBLE_DEVICES narrowed by the parent only WITHIN the caller's allowed set (lead decision
D3, Beta X-SELFPLAY-NN R1 Q4): never widened, never rewritten from empty to a card.

neural_net : train_single_trial.train_neural_net, the Step 5 code path (input scaler on the
             training fold, S121 y-normalisation, inverse transform before metrics), with
             scale_guard passed explicitly (D2), enable_diagnostics=False, and no
             diagnostics_options and no binding (so neither Chapter 14 nor W3 fires).
             Device (D3): card first. If no CUDA device is visible to this child, the
             processor with torch threads = n_jobs, recorded. A card that was selected and
             then fails is a failure, never a silent fallback.
             NN-VERIFY inputs (D4): the checkpoint is read back through Step 6's own readers,
             models.inference_bundle.load_nn_scaler and NeuralNetWrapper.load; the worker
             reports the scaler state, the loaded y_mean/y_std, the input hashes of the arrays
             rebuilt from the checkpoint, and per-row predictions. The parent decides.
xgboost /  : inner_episode_trainer._train_single_fold_inprocess with the in-process GPU
catboost     device, i.e. the selfplay tree code itself (opt-in 'gpu' profile only).

Writes result.json and preds.npz into the fold dir. Exit 0 on success, 1 on failure.

STDLIB ONLY AT MODULE LEVEL (as train_single_trial.py): GPU libraries are imported after
the environment is final.

Version 1.1.0 - 2026-11-27 (lane 1 of origin/selfplay-nn 1338194, lead decisions D2-D4;
LL-12 X_score scoring not carried)
"""

import argparse
import inspect
import json
import logging
import os
import re
import resource
import sys
import time
import traceback
from pathlib import Path

# train_neural_net parameters this worker passes, all by name. Checked with
# inspect.signature before the call (CLAUDE.md section 1.7); a drift fails closed.
# Matches main 33f21ea's signature plus the two D2 keywords appended after `binding`.
EXPECTED_NN_PARAMS = (
    'X_train', 'y_train', 'X_val', 'y_val', 'params', 'save_path', 'enable_diagnostics',
    'normalize_features', 'use_leaky_relu', 'dropout_override', 'batch_mode',
    'diagnostics_options', 'binding', 'scale_guard', 'near_constant_rel_spread',
)
EXPECTED_TREE_PARAMS = (
    'model_type', 'config', 'X_train', 'y_train', 'X_val', 'y_val', 'feature_names',
    'enable_diagnostics', 'device',
)

NO_CARD_MASKS = ('', 'none', '-1', 'nodevfiles')   # kept for readers; parsing is cuda_mask_allowed_entries

# F3 (fix pass 2026-11-27): a CUDA_VISIBLE_DEVICES entry CUDA accepts. CUDA reads the list left to
# right and stops at the first entry it cannot parse, so '-1,0' shows no card at all.
_CUDA_MASK_ENTRY = re.compile(r'(?:[0-9]+|GPU-.+|MIG-.+)')


def cuda_mask_allowed_entries(mask):
    """The caller's allowed card set, read the way CUDA reads CUDA_VISIBLE_DEVICES (F3).

    None  -> the mask is unset: every card is allowed.
    list  -> the entries (spaces stripped) before the first one that is not a non-negative
             integer or a GPU-/MIG- id. [] means no card is allowed ('', ' ', 'none', '-1',
             '-1,0', 'nodevfiles', ...).
    """
    if mask is None:
        return None
    allowed = []
    for entry in mask.split(','):
        e = entry.strip()
        if not _CUDA_MASK_ENTRY.fullmatch(e):
            break
        allowed.append(e)
    return allowed


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
    except Exception:
        pass
    return str(o)


def _check_signature(fn, expected, name):
    params = list(inspect.signature(fn).parameters)
    missing = [p for p in expected if p not in params]
    if missing:
        raise RuntimeError(f"{name} signature drift: missing {missing}; has {params}")


def mask_allows_no_card(mask):
    """True when a CUDA_VISIBLE_DEVICES value hides every card (F3: CUDA's cut-off rule)."""
    return cuda_mask_allowed_entries(mask) == []


def _run_neural_net(spec, data, result):
    import numpy as np

    inproc = spec['inproc_device']
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    n_jobs = int(spec['n_jobs'])
    # Device discovery happens HERE, in the child, after the environment is final.
    import torch
    cuda_ok = bool(torch.cuda.is_available())
    result['cuda_available_in_child'] = cuda_ok
    if inproc == 'cpu':
        if cuda_ok:
            # train_single_trial picks CUDA whenever it is visible; a processor request with a
            # visible card would silently run on the card. The parent narrows the mask to ''
            # for an explicit processor request, so this is a safety net.
            raise RuntimeError("processor requested but CUDA is visible in the child "
                               f"(CUDA_VISIBLE_DEVICES={mask!r})")
        result['device_used'] = 'cpu'
        result['device_fallback_reason'] = None
    elif not cuda_ok:
        # F5 (lead ruling): the caller's mask (before the parent narrowed it) decides.
        caller_set = bool(spec.get('caller_mask_set'))
        caller_allowed = spec.get('caller_mask_allowed')
        if caller_set and caller_allowed:
            # The caller named a card and it cannot be opened: fail, never a silent fallback.
            raise RuntimeError(
                "named card unavailable (cause named_card_unavailable): the caller's "
                f"CUDA_VISIBLE_DEVICES names {caller_allowed!r}, the child was given {mask!r}, "
                "and torch.cuda.is_available() is False")
        # D3: no card allowed by a set mask, or no CUDA device at all with the mask unset ->
        # processor, recorded per fold (and at episode level as nn_arm['device_fallback']).
        result['device_used'] = 'cpu_fallback'
        result['device_fallback_reason'] = (
            'no_card_in_caller_mask' if caller_set else 'no_cuda_device_mask_unset')
    else:
        result['device_used'] = None   # set after training from what train_single_trial used
        result['device_fallback_reason'] = None

    torch.set_num_threads(n_jobs)
    result['torch_threads'] = torch.get_num_threads()
    opts = spec['nn_options']
    torch.manual_seed(int(opts['seed']))
    np.random.seed(int(opts['seed']))

    import train_single_trial as tst
    _check_signature(tst.train_neural_net, EXPECTED_NN_PARAMS, 'train_single_trial.train_neural_net')
    result['train_single_trial_path'] = str(Path(tst.__file__).resolve())

    ckpt = Path(spec['out_dir']) / 'nn_fold.pth'
    X_train, y_train, X_val, y_val = data['X_train'], data['y_train'], data['X_val'], data['y_val']
    result['effective'] = {
        'params': dict(opts['params']), 'seed': int(opts['seed']),
        'dropout_override': opts['dropout'], 'batch_mode': opts['batch_mode'],
        'normalize_features': bool(opts['normalize_features']),
        'use_leaky_relu': bool(opts['use_leaky_relu']),
        'scale_guard': opts['scale_guard'],
        'near_constant_rel_spread': opts['near_constant_rel_spread'],
        'enable_diagnostics': False, 'diagnostics_options': None, 'binding': None,
        'X_dtype': str(X_train.dtype), 'y_dtype': str(y_train.dtype),
    }
    # Named arguments only; enable_diagnostics=False; diagnostics_options and binding omitted
    # (both default to None), so Chapter 14 and W3 never fire from selfplay.
    tst_result = tst.train_neural_net(
        X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
        params=dict(opts['params']),
        save_path=str(ckpt),
        enable_diagnostics=False,
        normalize_features=bool(opts['normalize_features']),
        use_leaky_relu=bool(opts['use_leaky_relu']),
        dropout_override=opts['dropout'],
        batch_mode=opts['batch_mode'],
        scale_guard=opts['scale_guard'],
        near_constant_rel_spread=opts['near_constant_rel_spread'],
    )
    # Per-row trainer predictions travel in preds.npz, not in the JSON record.
    trainer_train_rows = tst_result.pop('train_preds_original_scale', None)
    trainer_val_rows = tst_result.pop('val_preds_original_scale', None)
    result['train_single_trial'] = tst_result
    used = str(tst_result.get('device', ''))
    result['device_actual'] = used
    if inproc != 'cpu' and cuda_ok:
        if not used.startswith('cuda'):
            raise RuntimeError(f"card selected but train_single_trial reports device {used!r}")
        result['device_used'] = spec['device_requested']
    elif used.startswith('cuda'):
        raise RuntimeError(f"processor path but train_single_trial reports device {used!r}")

    # --- Read the checkpoint back through Step 6's own readers (D4) -------------------
    from models.inference_bundle import load_nn_scaler
    from models.wrappers.neural_net_wrapper import NeuralNetWrapper
    from utils.nn_feature_scaler import array_sha256
    n_features = int(X_train.shape[1])
    sc = load_nn_scaler(str(ckpt), logging.getLogger('selfplay_fold_worker.load_nn_scaler'))
    scaler_check = {'normalize_features': bool(sc.get('normalize_features')),
                    'reason': sc.get('reason'), 'n_clamped': int(sc.get('n_clamped') or 0),
                    'mean_shape': None, 'scale_shape': None, 'finite': None}
    if sc.get('normalize_features'):
        mean = np.asarray(sc['scaler_mean'], dtype=np.float32)
        scale = np.asarray(sc['scaler_scale'], dtype=np.float32)
        scaler_check.update(mean_shape=list(mean.shape), scale_shape=list(scale.shape),
                            finite=bool(np.isfinite(mean).all() and np.isfinite(scale).all()))
        if mean.shape != (n_features,) or scale.shape != (n_features,):
            raise RuntimeError(f"NN-VERIFY: scaler shape {mean.shape}/{scale.shape} != ({n_features},)")
        # Step 6's arithmetic (prediction_generator.py:888-903): float32 X, minus mean, over scale.
        Xs_train = (np.asarray(X_train, dtype=np.float32) - mean) / scale
        Xs_val = (np.asarray(X_val, dtype=np.float32) - mean) / scale
    else:
        Xs_train = np.asarray(X_train, dtype=np.float32)
        Xs_val = np.asarray(X_val, dtype=np.float32)
    result['scaler_check'] = scaler_check
    # F2: report the scaler exactly as STORED in the checkpoint (float32), so the parent can
    # compare it with the scaler it fits itself on its own training fold.
    stored = torch.load(str(ckpt), map_location='cpu', weights_only=False)
    stored_mean = stored.get('scaler_mean') if isinstance(stored, dict) else None
    stored_scale = stored.get('scaler_scale') if isinstance(stored, dict) else None
    result['worker_inputs'] = {'train_input_sha256': array_sha256(Xs_train),
                               'val_input_sha256': array_sha256(Xs_val),
                               'step6_clamp_fired': scaler_check['n_clamped']}
    load_device = 'cuda:0' if (inproc != 'cpu' and cuda_ok) else 'cpu'
    wrapper = NeuralNetWrapper.load(str(ckpt), device=load_device)
    result['wrapper_y'] = {'y_mean': getattr(wrapper, '_y_mean', None),
                           'y_std': getattr(wrapper, '_y_std', None)}
    train_pred = np.asarray(wrapper.predict(Xs_train), dtype=np.float64).reshape(-1)
    val_pred = np.asarray(wrapper.predict(Xs_val), dtype=np.float64).reshape(-1)
    arrays = {'train_pred': train_pred, 'val_pred': val_pred}
    if trainer_train_rows is not None and trainer_val_rows is not None:
        arrays['trainer_train_pred'] = np.asarray(trainer_train_rows, dtype=np.float64).reshape(-1)
        arrays['trainer_val_pred'] = np.asarray(trainer_val_rows, dtype=np.float64).reshape(-1)
    if stored_mean is not None and stored_scale is not None:
        arrays['scaler_mean'] = np.asarray(stored_mean, dtype=np.float32).reshape(-1)
        arrays['scaler_scale'] = np.asarray(stored_scale, dtype=np.float32).reshape(-1)
    np.savez(Path(spec['out_dir']) / 'preds.npz', **arrays)


def _run_tree(spec, data, result):
    import numpy as np
    import inner_episode_trainer as iet
    _check_signature(iet._train_single_fold_inprocess, EXPECTED_TREE_PARAMS,
                     'inner_episode_trainer._train_single_fold_inprocess')
    cfg = iet.TrainerConfig(**spec['trainer_config'])
    model_type = spec['model_type']
    args = (model_type, cfg, data['X_train'], data['y_train'], data['X_val'], data['y_val'],
            spec['feature_names'])
    device = spec['inproc_device']
    iet._FOLD_DIAGNOSTICS_COLLECTOR.clear()
    try:
        out = iet._train_single_fold_inprocess(*args, enable_diagnostics=spec['enable_diagnostics'],
                                               device=device)
        result['device_used'] = spec['device_requested']
    except Exception as e:
        if device == 'cpu' or spec['gpu_fallback'] != 'cpu':
            raise
        # Step 5 style CPU fallback (train_single_trial.py:318-331), opt-in, recorded.
        result['gpu_fallback_error'] = f"{type(e).__name__}: {e}"
        result['device_fallback_reason'] = 'gpu_fallback=cpu after tree GPU failure'
        iet._FOLD_DIAGNOSTICS_COLLECTOR.clear()
        out = iet._train_single_fold_inprocess(*args, enable_diagnostics=spec['enable_diagnostics'],
                                               device='cpu')
        result['device_used'] = 'cpu_fallback'
    train_mse, val_mse, val_mae, val_r2, val_pred, importance = out
    result['metrics'] = {'train_mse': float(train_mse), 'val_mse': float(val_mse),
                         'val_mae': float(val_mae), 'val_r2': float(val_r2)}
    result['diag_reports'] = list(iet._FOLD_DIAGNOSTICS_COLLECTOR)
    arrays = {'val_pred': np.asarray(val_pred, dtype=np.float64).reshape(-1)}
    if importance is not None:
        arrays['importance'] = np.asarray(importance, dtype=np.float64)
    np.savez(Path(spec['out_dir']) / 'preds.npz', **arrays)


def main() -> int:
    ap = argparse.ArgumentParser(description='Selfplay fold worker (one fold, one model)')
    ap.add_argument('--spec', required=True)
    a = ap.parse_args()
    t0 = time.time()
    spec = json.loads(Path(a.spec).read_text())
    out_dir = Path(spec['out_dir'])
    result = {'success': False, 'model_type': spec.get('model_type'), 'worker_pid': os.getpid(),
              'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'device_requested': spec.get('device_requested'), 'gpu_fallback_error': None,
              'device_fallback_reason': None}
    rc = 1
    try:
        code_root = str(Path(spec['code_root']).resolve())
        if sys.path[0] != code_root:
            sys.path.insert(0, code_root)
        import numpy as np
        with np.load(spec['data_path']) as npz:
            data = {k: npz[k] for k in npz.files}
        if spec['model_type'] == 'neural_net':
            _run_neural_net(spec, data, result)
        elif spec['model_type'] in ('xgboost', 'catboost', 'lightgbm'):
            _run_tree(spec, data, result)
        else:
            raise ValueError(f"Unknown model type {spec['model_type']!r}")
        result['success'] = True
        rc = 0
    except Exception as e:
        result['error'] = f"{type(e).__name__}: {e}"
        result['traceback'] = traceback.format_exc()
        print(result['traceback'], file=sys.stderr)
    result['wall_s'] = time.time() - t0
    result['ru_maxrss_kb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tmp = out_dir / 'result.json.tmp'
    tmp.write_text(json.dumps(result, default=_json_default, indent=2))
    os.replace(tmp, out_dir / 'result.json')
    return rc


if __name__ == '__main__':
    sys.exit(main())
