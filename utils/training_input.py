"""
[grading fix 5, attack-3 B2] The identity of a model's training input.

Step 5 (meta_prediction_optimizer_anti_overfit.py) writes this record into the sidecar's
data_context.training_input with --record-training-input on, the default since grading fix 6
(owner ruling 2026-11-29 21:00). off writes nothing (the sidecar as before fix 5). The record
is added after the fingerprint is computed, so fingerprint_hash and the other data_context
keys do not move.

Step 6 (prediction_generator.py, --survivor-source scored) reads it and refuses scored rows
whose file sha256 or row count is not the one the model was trained on
(_w2_training_input_binding).

    {"schema": SCHEMA, "file": <name>, "file_sha256": <sha256 of the file's bytes>,
     "rows": <rows Step 5 loaded from it>}
"""
import hashlib
from pathlib import Path

SCHEMA = "tfm.step5.training_input.v1"


def file_sha256(path):
    """sha256 of a file's bytes, read in 1 MB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record_for_file(path, rows):
    """The data_context.training_input record for the survivors file Step 5 trained on.
    rows is the number of rows Step 5 loaded from it (len of its feature matrix)."""
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
        raise ValueError(f"training_input rows {rows!r} is not a row count")
    p = Path(path)
    return {"schema": SCHEMA, "file": p.name, "file_sha256": file_sha256(p), "rows": rows}
