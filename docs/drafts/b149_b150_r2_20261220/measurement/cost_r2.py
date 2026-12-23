#!/usr/bin/env python3
"""[s475a round 2] Added cost of the NaN-safe statistics and fill (utils/nn_nan_fill) against the legacy lines, and of
the B150 location record, on synthetic arrays of the real scored file's class (row B136 F5 / round 0-1: 66,577 rows,
91 float features). Step 5's NN final fit sees 80% of the 80% train+val split: 42,609 train rows and 10,652 validation
rows. Each figure is the median of 7 timed repeats in this process (time.perf_counter), CPU, one thread.
Usage: OMP_NUM_THREADS=1 python cost_r2.py <repo> <out.json>"""
import json
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[1])
from utils import nn_nan_fill as nf                                  # noqa: E402
import meta_prediction_optimizer_anti_overfit as mpo                 # noqa: E402

ROWS, P = 66577, 91
NTR, NVL = 42609, 10652


def timed(fn, reps=7):
    t = []
    for _ in range(reps):
        a = time.perf_counter()
        fn()
        t.append(time.perf_counter() - a)
    return statistics.median(t)


def legacy(Xtr, Xvl):
    m = Xtr.mean(axis=0).astype(np.float32)
    s = Xtr.std(axis=0).astype(np.float32)
    s[s == 0] = 1.0
    return (Xtr - m) / s, (Xvl - m) / s


def safe(Xtr, Xvl):
    m, s, z = nf.fit(Xtr)
    a, ca = nf.transform(Xtr, m, s, z)
    b, cb = nf.transform(Xvl, m, s, z)
    return nf.fold_record(ca, cb, z, len(Xtr), len(Xvl))


out = {"rows": ROWS, "features": P, "train_rows": NTR, "val_rows": NVL}
r = np.random.RandomState(1)
X = r.rand(ROWS, P).astype(np.float32)
cases = {"finite": X}
Xs = X.copy()
Xs[::10, 10:15] = np.nan
cases["five_columns_10pct"] = Xs
Xe = X.copy()
Xe[:, 10:15] = np.nan
cases["five_columns_every_row"] = Xe
names = [f"c{j}" for j in range(P)]
for name, A in cases.items():
    Xtr, Xvl = A[:NTR], A[NTR:NTR + NVL]
    out[name] = {
        "legacy_s": timed(lambda: legacy(Xtr, Xvl)),
        "nan_safe_s": timed(lambda: safe(Xtr, Xvl)),
        "location_record_full_matrix_s": timed(lambda: mpo._b150_nonfinite_record(A, names)),
    }
    print(name, out[name], flush=True)
with open(sys.argv[2], "w") as f:
    json.dump(out, f, indent=1)
