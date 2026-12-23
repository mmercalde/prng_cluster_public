#!/usr/bin/env python3
"""[s470a] B149 scan cost on VM101 (round 0 measured on kamrui). Usage:
  python cost_b149.py make <out.json>          a 281 MB-class synthetic scored file (66,577 rows, 91 float features,
                                                indent=2 as Step 3 writes; size of the real file in row B136 F5)
  python cost_b149.py time <repo> <file> <fn>   fn = b149 | b136; prints wall seconds inside the call and max RSS"""
import json
import random
import resource
import sys
import time

if sys.argv[1] == "make":
    r = random.Random(3)
    names = [f"feat_{i:02d}" for i in range(87)] + ["score", "confidence", "holdout_hits", "holdout_quality"]
    with open(sys.argv[2], "w") as f:
        json.dump([{"seed": i, "score": r.random(), "features": {n: r.random() for n in names}}
                   for i in range(66577)], f, indent=2)
else:
    sys.path.insert(0, sys.argv[2])
    import meta_prediction_optimizer_anti_overfit as m
    t = time.perf_counter()
    out = m._b149_long_int_fault(sys.argv[3]) if sys.argv[4] == "b149" else m._b136_input_fault(sys.argv[3], 0.2)
    dt = time.perf_counter() - t
    print(f"{sys.argv[4]} result={out!r} wall={dt:.3f}s maxrss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f}MB")
