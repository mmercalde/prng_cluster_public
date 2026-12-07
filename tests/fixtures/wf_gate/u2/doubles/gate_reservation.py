"""TEST DOUBLE of utils/gate_reservation.py (U4, brief §2.3), for U2's tests only.
Implements the frozen call shapes over the gate config's "slices" and "reservation"."""
import hashlib
import json
from pathlib import Path

DOUBLE = True
CALLS = []


class ReservationError(Exception):
    def __init__(self, code, detail):
        self.code = code
        super().__init__(f"{code}: {detail}")


def load_reservation(config_path=None):
    cfg = json.loads(Path(config_path).read_bytes())
    if "reservation" not in cfg or "slices" not in cfg:
        raise ReservationError("RESERVATION_MISSING", str(config_path))
    return {"slices": cfg["slices"], "reservation": cfg["reservation"]}


def date_session_map_sha256(rows):
    ds = [[str(r["date"]), str(r["session"])] for r in rows]
    return hashlib.sha256(json.dumps(ds, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def check_dataset(dataset_path, *, purpose, config_path=None):
    CALLS.append(("check_dataset", str(dataset_path), purpose))
    r = load_reservation(config_path)["reservation"]
    b = Path(dataset_path).read_bytes()
    sha = hashlib.sha256(b).hexdigest()
    if sha != r["dataset_sha256"]:
        raise ReservationError("DATASET_MISMATCH", f"{sha} != {r['dataset_sha256']}")
    return {"dataset_sha256": sha, "record_count": r["record_count"], "match": "sha",
            "offset_valid": True}                  # [s101x X1-1] a sha match keeps the offsets


def require_committed_reservation(config_path):
    """[s101x X1-3] Double: the U2 sandbox has one config; the real rule is tested in U4's suites."""
    CALLS.append(("require_committed_reservation", str(config_path)))
    return load_reservation(config_path)


def require_committed_config(config_path):
    """[s109e A3-1] Double: the U2 sandbox has one config; the real rule is tested in U4's suites
    and tests/test_walk_forward_gate_fixpass_s109e.py."""
    CALLS.append(("require_committed_config", str(config_path)))
    return {"reservation": load_reservation(config_path)}


def check_range(start, end, *, purpose, dataset_path=None, dataset_sha256=None, gate_try=None,
                config_path=None):
    CALLS.append(("check_range", start, end, purpose, gate_try))
    res = load_reservation(config_path)
    for name, s in res["slices"].items():
        if start < s["end"] and s["start"] < end:
            if s["state"] == "sealed":
                raise ReservationError("RESERVATION_OVERLAP", f"sealed slice {name}")
            if gate_try is None or gate_try.get("slice") != name:
                raise ReservationError("ACTIVE_SLICE_OUTSIDE_TRY", f"active slice {name}")
