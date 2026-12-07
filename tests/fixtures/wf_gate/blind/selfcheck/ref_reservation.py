"""REFERENCE DOUBLES of utils/gate_reservation.py and utils/search_horizon.py (check_against_slice and
the unknown-horizon refusal only), written by T from brief section 2.3 only.

Purpose: self-check of the blind tests (`-p selfcheck_plugin`). NOT the unit's code; never imported
by production. Assumes the PROPOSED reservation keys `dataset_sha256`, `record_count`,
`date_session_map_sha256` and the shipped-config shape the self-check writes (see plugin).
Mutants via env WF_GATE_BLIND_MUTANT.
"""
import hashlib
import json
import os
from pathlib import Path

MUT = os.environ.get("WF_GATE_BLIND_MUTANT", "")
REPO = Path(__file__).resolve().parents[5]


class ReservationError(Exception):
    def __init__(self, code, detail=""):
        self.code = code
        super().__init__(f"{code}: {detail}")


class HorizonError(Exception):
    def __init__(self, code, detail=""):
        self.code = code
        super().__init__(f"{code}: {detail}")


def _canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":")).encode("ascii")


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _cfg(config_path):
    p = Path(config_path) if config_path else REPO / "configs" / "walk_forward_gate.json"
    if not p.exists():
        raise ReservationError("RESERVATION_MISSING", str(p))
    return json.loads(p.read_text())


def load_reservation(config_path=None):
    c = _cfg(config_path)
    if "reservation" not in c or "slices" not in c:
        raise ReservationError("RESERVATION_MISSING", "no reservation")
    return {"slices": c["slices"], "reservation": c["reservation"], "state_root": c.get("state_root")}


def date_session_map_sha256(rows):
    return _sha(_canon([[r["date"], r["session"]] for r in rows]))


def check_range(start, end, *, purpose, dataset_path=None, dataset_sha256=None, gate_try=None, config_path=None):
    r = load_reservation(config_path)
    if dataset_sha256 is not None and dataset_sha256 != r["reservation"].get("dataset_sha256"):
        raise ReservationError("DATASET_MISMATCH")
    for name, s in r["slices"].items():
        a, b = s["start"], s["end"]
        overlap = (start <= b and end > a) if MUT == "res_closed_interval" else (start < b and end > a)
        if not overlap:
            continue
        if s["state"] == "sealed":
            raise ReservationError("RESERVATION_OVERLAP", name)
        if MUT == "res_active_unchecked":
            continue
        if gate_try and gate_try.get("slice") == name:
            root = Path(r["state_root"] or REPO / "gate_state")
            f = root / "tries" / name / str(gate_try["try_index"]) / "declaration.json"
            if f.exists() and _sha(f.read_bytes()) == gate_try.get("declaration_sha256"):
                continue
        raise ReservationError("ACTIVE_SLICE_OUTSIDE_TRY", name)


def check_dataset(dataset_path, *, purpose, config_path=None):
    c = _cfg(config_path)
    res = c["reservation"]
    b = Path(dataset_path).read_bytes()
    if _sha(b) == res["dataset_sha256"]:
        return {"match": "sha"}
    if c.get("reservation_dataset_match", "sha_or_key_prefix") == "sha_only":
        raise ReservationError("DATASET_MISMATCH")
    rows = json.loads(b)
    n = res["record_count"]
    if len(rows) >= n and date_session_map_sha256(rows[:n]) == res["date_session_map_sha256"]:
        return {"match": "key_prefix"}
    raise ReservationError("DATASET_MISMATCH")


def horizon_exclusive(generation_dir, *, source, dataset_path, search_bounds=None, trial_db=None):
    raise HorizonError("HORIZON_UNKNOWN", "reference double knows no record")


def check_against_slice(h, slice_start, slice_end):
    x = h["horizon_exclusive"]
    if x > slice_end and MUT != "hz_after_accepted":
        raise HorizonError("HORIZON_AFTER_SLICE")
    limit = slice_start + (1 if MUT == "hz_closed" else 0)
    if x > limit:
        raise HorizonError("HORIZON_INSIDE_SLICE")
