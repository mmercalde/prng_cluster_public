"""
NN input NaN fill for Step 5's legacy scaler and its predict paths (row B150, round 2, s475a)
============================================================================================

Owner ruling 2026-12-20 (12:00 PM block, approved 11:56 AM), Q1 B150 (b), safe setting on by default:
  - the NN normalisation gets a NaN-safe mean and std, computed on the train fold only;
  - each NaN cell is then filled with the train mean, which is 0 after scaling;
  - behind a registered setting, default on (Step 5 --nn-nan-fill on|off);
  - the record counts filled cells per column per fold;
  - no missing-indicator columns (NN input width and feature manifest unchanged).

What this module does (numpy only; no torch, no project import):
  fit(X_train)           -> (mean, scale, zero_columns). Columns whose train-fold cells are all finite get EXACTLY
                            the legacy arithmetic of train_single_trial.py (X_train.mean(axis=0), X_train.std(axis=0),
                            float32, then scale == 0 -> 1.0). A column with a non-finite train cell (NaN, +Infinity
                            or -Infinity) gets the mean and std (ddof 0, as legacy) of its FINITE train cells only.
                            A column with no finite train cell has no train statistic: mean 0.0, scale 1.0, and the
                            column is listed in zero_columns; it is 0 in every split and at predict (the train fold's
                            filled column is all 0, so 0 is its train mean after scaling).
  transform(X, mean, scale, zero_columns)
                         -> (Xs, counts). Xs = (X - mean) / scale (the legacy expression), then every cell that was
                            non-finite in X is set to 0.0 and every zero column is set to 0.0. When X has no
                            non-finite cell and zero_columns is empty, Xs is the legacy array byte for byte.
Infinity: treated as NaN (the ruling names NaN; an Infinity in the legacy scaler spreads the same way: an infinite
mean, then inf - inf = NaN for the whole column). The fill acts on the feature matrix only; the target is never
filled (Step 5 refuses a non-finite target before any family runs, B136).
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np

NAN_FILL_POLICY = "train_mean"            # the one policy (the checkpoint's 'nan_fill' value)
CHECKPOINT_KEYS = ("nan_fill", "nan_fill_zero_columns")


def fit(X_train) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Train-fold statistics. X_train is the train fold only; the caller never passes validation or test rows."""
    X_train = np.asarray(X_train)
    # legacy lines (train_single_trial.py legacy_zero_std branch), unchanged
    mean = X_train.mean(axis=0).astype(np.float32)
    scale = X_train.std(axis=0).astype(np.float32)
    bad = ~np.isfinite(X_train)
    zero_columns = []
    if bad.any():
        for j in np.flatnonzero(bad.any(axis=0)):
            finite = X_train[~bad[:, j], j]
            if finite.size == 0:
                mean[j] = 0.0
                scale[j] = 1.0
                zero_columns.append(int(j))
            else:
                mean[j] = finite.mean()
                scale[j] = finite.std()
    scale[scale == 0] = 1.0
    return mean, scale, zero_columns


def transform(X, mean, scale, zero_columns: Sequence[int] = ()) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Scale with the saved train statistics, then fill. counts: per column, nan / inf cells filled and finite cells
    set to 0 because the column is a zero column."""
    X = np.asarray(X)
    nan = np.isnan(X)
    inf = np.isinf(X)
    Xs = (X - mean) / scale
    bad = nan | inf
    if bad.any():
        Xs[bad] = 0.0
    zeroed = np.zeros(X.shape[1] if X.ndim == 2 else 0, dtype=np.int64)
    if len(zero_columns):
        zc = list(zero_columns)
        zeroed[zc] = (~bad[:, zc]).sum(axis=0)
        Xs[:, zc] = 0.0
    return Xs, {"nan": nan.sum(axis=0), "inf": inf.sum(axis=0), "zeroed": zeroed}


def fold_record(train_counts, val_counts, zero_columns, n_train, n_val) -> Dict:
    """Bounded per-fold record: one entry per column that had a filled cell (bound: the feature count), keyed by the
    column index as a string (the Step 5 parent names them)."""
    cols = {}
    zc = set(int(j) for j in zero_columns)
    for j in range(len(train_counts["nan"])):
        e = {"train_nan": int(train_counts["nan"][j]), "train_inf": int(train_counts["inf"][j]),
             "val_nan": int(val_counts["nan"][j]), "val_inf": int(val_counts["inf"][j])}
        if any(e.values()) or j in zc:
            if j in zc:
                e["train_all_nonfinite"] = True
                e["val_finite_zeroed"] = int(val_counts["zeroed"][j])
            cols[str(j)] = e
    return {"policy": NAN_FILL_POLICY, "rows_train": int(n_train), "rows_val": int(n_val), "columns": cols}


def apply_saved(X, mean, scale, nan_fill, zero_columns) -> Tuple[np.ndarray, int]:
    """Predict path (Step 6, the Chapter 13 bundle). nan_fill None (a checkpoint without the key: written by
    --nn-nan-fill off or before this change): the legacy expression only, so a NaN input still gives a NaN score
    as before. Otherwise transform() with the saved train statistics. Returns (Xs, cells filled)."""
    if not nan_fill:
        return (X - mean) / scale, 0
    return fill_scaled(X, (X - mean) / scale, nan_fill, zero_columns)


def fill_scaled(X_raw, Xs, nan_fill, zero_columns) -> Tuple[np.ndarray, int]:
    """Predict paths: the fill alone, after the caller's own unchanged scaling line Xs = (X_raw - mean) / scale. Every
    cell non-finite in X_raw and every zero column is set to 0.0 (the same result as transform()). Returns (Xs, cells
    filled)."""
    if nan_fill != NAN_FILL_POLICY:
        raise ValueError(f"checkpoint nan_fill {nan_fill!r} is not {NAN_FILL_POLICY!r}")
    X_raw = np.asarray(X_raw)
    Xs = np.asarray(Xs)
    if np.shares_memory(Xs, X_raw):
        Xs = Xs.copy()   # never write into the caller's input
    bad = ~np.isfinite(X_raw)
    n = int(bad.sum())
    if n:
        Xs[bad] = 0.0
    zc = [int(j) for j in (zero_columns or ())]
    if zc:
        n += int((~bad[:, zc]).sum())
        Xs[:, zc] = 0.0
    return Xs, n
