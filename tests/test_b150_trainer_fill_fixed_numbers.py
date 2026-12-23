"""[B150 s535a] What a fold trains on under the NN fill policy train_mean@v1, with fixed numbers worked out by hand.

Why (Beta X-B150-NN-NAN-FILL R2 Q5; owner 2026-12-22 10:35 AM block, item 1): tests/test_b150_fill_module_pin.py pins
the bytes of utils/nn_nan_fill.py only. A change in the caller (train_single_trial.train_neural_net) can change what
a fold trains on while the pin and the identity stay the same. Beta showed one: `_nf.fit(X_train)` changed to
`_nf.fit(np.nan_to_num(X_train))` moved a saved column mean and kept `train_mean@v1`. This test runs the real
trainer on a tiny fixed fold and checks the saved column mean and scale, the zero columns, and the exact inputs the
net receives for the train and the validation rows, against numbers written below. It ties them to the identity
`train_mean@v1` (B150_NN_FILL_POLICY and B150_NN_FILL_POLICY_VERSION, read by ast, no import of the optimizer).

CPU only. Synthetic numbers only. B150_ROOT=<dir> runs it against another tree (a mutant farm). Nothing here
measures hit rate.
"""
import ast
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ["B150_ROOT"]).resolve() if os.environ.get("B150_ROOT") else REPO
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

IDENTITY = "train_mean@v1"   # the expected numbers below belong to this identity and no other

WHAT_TO_DO = (
    "What an NN fold trains on under the fill policy changed (train_single_trial.train_neural_net or "
    "utils/nn_nan_fill.py). If the change is wanted, it is a new fill policy version: bump "
    "B150_NN_FILL_POLICY_VERSION in meta_prediction_optimizer_anti_overfit.py, so no NN study scored under "
    "train_mean@v1 is reused (the Step 5 fit identity), then write the new hand-worked numbers and the new "
    "identity into tests/test_b150_trainer_fill_fixed_numbers.py, and update tests/test_b150_fill_module_pin.py "
    "if the module changed. If the change is not wanted, it is a bug."
)

# ------------------------------------------------------------------------------------------------- the fixed fold
# 4 train rows, 2 validation rows, 3 columns. NaN marks a missing cell. All values are exact in float32.
NAN = float("nan")
X_TRAIN = np.array([[2.0, 1.0, NAN],
                    [4.0, NAN, NAN],
                    [2.0, 5.0, NAN],
                    [4.0, NAN, NAN]], dtype=np.float32)
X_VAL = np.array([[5.0, 7.0, 9.0],
                  [1.0, NAN, 9.0]], dtype=np.float32)
Y_TRAIN = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
Y_VAL = np.array([0.5, 0.6], dtype=np.float32)

# ---------------------------------------------------------------------------------- expected numbers, by hand
# Statistics come from the TRAIN rows only, finite cells only, population std (ddof 0):
#   column 0: cells 2, 4, 2, 4.        mean = 12 / 4 = 3.  deviations -1, 1, -1, 1; squares sum 4; 4 / 4 = 1;
#                                      std = sqrt(1) = 1.
#   column 1: finite cells 1 and 5.    mean = 6 / 2 = 3.   deviations -2, 2; squares sum 8; 8 / 2 = 4; std = 2.
#                                      (Beta's mutant nan_to_num reads 1, 0, 5, 0: mean 6 / 4 = 1.5.)
#   column 2: no finite train cell.    a zero column: mean 0, scale 1, and 0 in every split.
#                                      (A fit over train and validation together would see 9, 9: mean 9.)
EXPECTED_MEAN = [3.0, 3.0, 0.0]
EXPECTED_SCALE = [1.0, 2.0, 1.0]
EXPECTED_ZERO_COLUMNS = [2]
# Inputs the net receives: (x - mean) / scale; a non-finite cell becomes 0; a zero column is 0.
#   train col 0: (2-3)/1 = -1, (4-3)/1 = 1, -1, 1
#   train col 1: (1-3)/2 = -1, NaN -> 0, (5-3)/2 = 1, NaN -> 0
#   train col 2: all 0
EXPECTED_TRAIN_INPUT = [[-1.0, -1.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [-1.0, 1.0, 0.0],
                        [1.0, 0.0, 0.0]]
#   val col 0: (5-3)/1 = 2, (1-3)/1 = -2
#   val col 1: (7-3)/2 = 2, NaN -> 0
#   val col 2: 9 and 9 are finite, but column 2 is a zero column -> 0, 0
EXPECTED_VAL_INPUT = [[2.0, 2.0, 0.0],
                      [-2.0, 0.0, 0.0]]
TOL = 1e-6   # every expected number is exact in float32; the tolerance only absorbs the last bit


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _module_constants(path, names):
    tree = ast.parse(path.read_text(), filename=str(path))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in names:
                found[node.targets[0].id] = ast.literal_eval(node.value)
    missing = set(names) - set(found)
    assert not missing, f"{path.name}: module-level constants not found: {sorted(missing)}"
    return found


def _identity():
    c = _module_constants(ROOT / "meta_prediction_optimizer_anti_overfit.py",
                          ("B150_NN_FILL_POLICY", "B150_NN_FILL_POLICY_VERSION"))
    return f"{c['B150_NN_FILL_POLICY']}@v{c['B150_NN_FILL_POLICY_VERSION']}"


@pytest.fixture(scope="module")
def fit(tmp_path_factory):
    """One real CPU fit of the fixed fold with nan_fill='train_mean'. Records the first two 2-D arrays handed to
    torch.FloatTensor with the feature width: the train inputs, then the validation inputs (train_single_trial.py
    builds X_train_t, y_train_t, X_val_t, y_val_t in that order)."""
    import torch
    nf = _load(ROOT / "utils/nn_nan_fill.py", "s535a_nf_under_test")
    sys.modules["utils.nn_nan_fill"] = nf
    tst = _load(ROOT / "train_single_trial.py", "s535a_tst_under_test")
    seen = []
    real = torch.FloatTensor

    def spy(*args, **kwargs):
        if len(args) == 1 and isinstance(args[0], np.ndarray) and args[0].ndim == 2 \
                and args[0].shape[1] == X_TRAIN.shape[1]:
            seen.append(np.array(args[0], dtype=np.float64, copy=True))
        return real(*args, **kwargs)

    save = tmp_path_factory.mktemp("s535a") / "best_model.pth"
    torch.manual_seed(0)
    mp = pytest.MonkeyPatch()
    mp.setattr(torch, "FloatTensor", spy)
    try:
        res = tst.train_neural_net(X_TRAIN.copy(), Y_TRAIN.copy(), X_VAL.copy(), Y_VAL.copy(),
                                   {"epochs": 1, "hidden_layers": [4]}, save_path=str(save),
                                   normalize_features=True, use_leaky_relu=True, nan_fill="train_mean")
    finally:
        mp.undo()
    ck = torch.load(str(save), map_location="cpu", weights_only=False)
    return {"res": res, "ck": ck, "seen": seen}


def test_identity_is_the_one_these_numbers_belong_to():
    now = _identity()
    assert now == IDENTITY, (
        f"the NN fill identity is now {now!r}; the fixed numbers in this test were worked out for {IDENTITY!r}. "
        "Work the numbers out again for the new policy version and write them here with the new identity.\n"
        + WHAT_TO_DO)


def test_saved_column_mean_scale_and_zero_columns(fit):
    ck = fit["ck"]
    assert ck.get("nan_fill") == "train_mean", f"checkpoint nan_fill {ck.get('nan_fill')!r}\n" + WHAT_TO_DO
    got = {"scaler_mean": np.asarray(ck["scaler_mean"], dtype=np.float64).tolist(),
           "scaler_scale": np.asarray(ck["scaler_scale"], dtype=np.float64).tolist(),
           "nan_fill_zero_columns": list(ck["nan_fill_zero_columns"])}
    want = {"scaler_mean": EXPECTED_MEAN, "scaler_scale": EXPECTED_SCALE,
            "nan_fill_zero_columns": EXPECTED_ZERO_COLUMNS}
    bad = []
    for k in ("scaler_mean", "scaler_scale"):
        if len(got[k]) != len(want[k]) or not np.allclose(got[k], want[k], rtol=0, atol=TOL):
            bad.append(f"{k}: expected {want[k]} ({IDENTITY}), got {got[k]}")
    if got["nan_fill_zero_columns"] != want["nan_fill_zero_columns"]:
        bad.append(f"nan_fill_zero_columns: expected {want['nan_fill_zero_columns']}, got {got['nan_fill_zero_columns']}")
    assert not bad, "B150 trainer fill red: " + "; ".join(bad) + "\n" + WHAT_TO_DO


def test_inputs_the_net_receives_for_train_and_validation_rows(fit):
    seen = fit["seen"]
    assert len(seen) >= 2, f"expected the train and validation input arrays, saw {len(seen)}\n" + WHAT_TO_DO
    tr, vl = seen[0], seen[1]
    bad = []
    for name, got, want in (("train inputs", tr, EXPECTED_TRAIN_INPUT), ("validation inputs", vl, EXPECTED_VAL_INPUT)):
        want = np.asarray(want, dtype=np.float64)
        if got.shape != want.shape:
            bad.append(f"{name}: shape {got.shape}, expected {want.shape}")
        elif not np.all(np.isfinite(got)) or not np.allclose(got, want, rtol=0, atol=TOL):
            bad.append(f"{name}: expected {want.tolist()} ({IDENTITY}), got {got.tolist()}")
    assert not bad, "B150 trainer fill red: " + "; ".join(bad) + "\n" + WHAT_TO_DO


def test_fill_record_counts_of_the_fixed_fold(fit):
    # train: column 1 has 2 NaN, column 2 has 4 NaN (a zero column); validation: column 1 has 1 NaN, column 2 has
    # 2 finite cells set to 0 by the zero column. Column 0 is clean and is not listed.
    rec = fit["res"]["nan_fill_record"]
    want = {"1": {"train_nan": 2, "train_inf": 0, "val_nan": 1, "val_inf": 0},
            "2": {"train_nan": 4, "train_inf": 0, "val_nan": 0, "val_inf": 0,
                  "train_all_nonfinite": True, "val_finite_zeroed": 2}}
    assert rec["policy"] == "train_mean" and rec["rows_train"] == 4 and rec["rows_val"] == 2 \
        and rec["columns"] == want, f"fill record {rec}\n" + WHAT_TO_DO
