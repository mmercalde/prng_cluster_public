"""A made-up scored file for the Step 5 CLI tests whose fits are replaced (the b119 compare tests).

Step 5's main opens the scored file itself (sequence_alignment: it looks for a place on the draws), so the file
named by --survivors must exist. These rows have the shape Step 3's worker writes with the setting off: no
`sequence_alignment` key. Every value is made up; nothing is read from any real file.
"""
import json
from pathlib import Path


def scored_rows(n=3):
    return [{"seed": 1000 + i, "score": 10.0 * i,
             "features": {"score": 10.0 * i, "confidence": 0.1, "exact_matches": float(i), "lane_agreement_8": 0.125},
             "metadata": {"prng_type": "java_lcg", "mod": 1000, "worker_hostname": "made-up", "worker_gpu": 0,
                          "timestamp": 0.0},
             "holdout_hits": 0.0, "holdout_features": {"residue_1000_match_rate": 0.0}, "holdout_quality": 0.1}
            for i in range(n)]


def write_scored_rows(path="stub.json"):
    """Writes the rows to path (relative: the test's own temporary folder, its working directory)."""
    Path(path).write_text(json.dumps(scored_rows()))
