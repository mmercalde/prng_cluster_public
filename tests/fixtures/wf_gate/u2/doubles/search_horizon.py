"""TEST DOUBLE of utils/search_horizon.py (U4, brief §2.3), for U2's tests only.
The generation dir holds horizon.json {"horizon_exclusive": int} (fixture); absent -> unknown."""
import json
from pathlib import Path

DOUBLE = True


class HorizonError(Exception):
    def __init__(self, code, detail):
        self.code = code
        super().__init__(f"{code}: {detail}")


def horizon_exclusive(generation_dir, *, source, dataset_path, search_bounds=None, trial_db=None):
    p = Path(generation_dir) / "horizon.json"
    if not p.is_file():
        raise HorizonError("HORIZON_UNKNOWN", str(p))
    h = json.loads(p.read_bytes())["horizon_exclusive"]
    return {"horizon_exclusive": h, "source": source,
            "per_generation": [{"generation_id": "fixture", "horizon_exclusive": h, "source": source}],
            "cross_check": {"trial_table": None, "agrees": None}, "mapping_rule": "fixture",
            "inputs_sha256": {}}


def check_against_slice(h, slice_start, slice_end):
    if h["horizon_exclusive"] > slice_end:
        raise HorizonError("HORIZON_AFTER_SLICE", f"{h['horizon_exclusive']} > {slice_end}")
    if h["horizon_exclusive"] > slice_start:
        raise HorizonError("HORIZON_INSIDE_SLICE", f"{h['horizon_exclusive']} > {slice_start}")


def require_agreement(h):
    """[s99f3 R-9] Same contract as utils.search_horizon.require_agreement: a record whose
    trial-table cross-check disagrees is refused; records without a cross_check pass."""
    if isinstance(h, dict) and (h.get("cross_check") or {}).get("agrees") is False:
        raise HorizonError("HORIZON_CROSS_CHECK_DISAGREES", str(h.get("cross_check")))
