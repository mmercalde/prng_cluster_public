"""TEST DOUBLE of utils/step2_provenance.py (U4, brief §2.3), for U2's tests only.
The provenance fixture may carry "_double_refuse": "<CODE>" to make the double refuse."""
import hashlib
import json
from pathlib import Path

DOUBLE = True
CALLS = []


class ProvenanceError(Exception):
    def __init__(self, code, detail):
        self.code = code
        super().__init__(f"{code}: {detail}")


def validate_step2_proposal(config_path, *, expect_npz, provenance_path, slice_start, reservation):
    CALLS.append(("validate", str(config_path), str(expect_npz)))
    if expect_npz is None or not Path(expect_npz).is_file():
        raise ProvenanceError("NPZ_MISMATCH", f"expect_npz {expect_npz} missing")
    if not Path(provenance_path).is_file():
        raise ProvenanceError("NO_PROVENANCE", str(provenance_path))
    pb = Path(provenance_path).read_bytes()
    prov = json.loads(pb)
    if prov.get("_double_refuse"):
        raise ProvenanceError(prov["_double_refuse"], "fixture refusal")
    cb = Path(config_path).read_bytes()
    return {"config_sha256": hashlib.sha256(cb).hexdigest(), "pin_digest": "f" * 64,
            "provenance_sha256": hashlib.sha256(pb).hexdigest(),
            "npz_sha256": hashlib.sha256(Path(expect_npz).read_bytes()).hexdigest(),
            "horizon_exclusive": prov.get("horizon_exclusive", 0)}
