#!/usr/bin/env python3
"""[s475a] read cost of the round 2 loader fallback on a file of the real class (66,577 rows, 91 float features,
indent=2 as Step 3 writes; ~232 MB). make <path> <nan|finite> writes it (NaN in the LAST row: ijson reads the
whole file before it fails, the worst case); load <repo> <path> times load_survivors_with_features in this process.
Run each load in its own process under /usr/bin/time -v (max RSS)."""
import json, random, sys, time
if sys.argv[1] == "make":
    r = random.Random(3)
    rows = [{"seed": i, "features": {**{f"c{j:02d}": r.random() for j in range(90)}, "holdout_quality": r.random()},
             "score": r.random()} for i in range(66577)]
    if sys.argv[3] == "nan":
        rows[-1]["features"]["c05"] = float("nan")
    with open(sys.argv[2], "w") as f:
        json.dump(rows, f, indent=2)
else:
    sys.path.insert(0, sys.argv[2])
    import meta_prediction_optimizer_anti_overfit as mpo
    t = time.perf_counter()
    X, y, fs, ym = mpo.load_survivors_with_features(sys.argv[3])
    print(json.dumps({"load_s": round(time.perf_counter() - t, 2), "shape": list(X.shape)}))
