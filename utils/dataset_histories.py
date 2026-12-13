#!/usr/bin/env python3
"""utils/dataset_histories.py -- the one builder of train_history.json and holdout_history.json
from a run's frozen dataset (one-dataset repair, finding B2 of docs/CHAPTER_13_AUDIT.md, piece R1;
s203a and s209a, 2026-12-10). Plan: docs/drafts/one_dataset_b2_20261210/PLAN_s199a.md section 3.1.

It writes what Step 1 writes for the same dataset version, byte for byte (window_optimizer.py
run_bayesian_optimization, "Create train/holdout split"): the split is Step 1's own function
window_optimizer.step1_holdout_split_point on the FULL version's row count, and the JSON layout is
Step 1's. `leave_out_last` = M ends the holdout at n - M; it never moves the split.

    rec = build_histories(path, sha256, out_dir, version_id=..., pointer_sha256=...)
    rec = build_from_frozen(frozen, out_dir)          # miner.dataset_authority.FrozenDataset
    chk = verify_histories(out_dir, frozen.sha256)             # the RUN'S dataset, always given
    if not chk.ok: ...chk.reason...

history_build.json is the proof of a finished build. It is removed before the first history byte
changes and written last, so a build that stopped part-way has none. Missing or unreadable means
NOT BUILT. No message and no record of this module holds a draw value.

No production route calls build_histories yet (wiring it into the retrain route is piece R2).
agents/watcher_loop.derive_histories uses split_history and encode_history.
"""
import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA = "tfm.dataset_histories.v1"
TRAIN_NAME = "train_history.json"
HOLDOUT_NAME = "holdout_history.json"
RECORD_NAME = "history_build.json"
_HEX64 = re.compile(r"[0-9a-f]{64}")


class HistoryBuildError(RuntimeError):
    """The build was refused. `code`: BAD_INPUT, DATASET_SHA_MISMATCH or DATASET_SHAPE. (A label
    range over a reserved slice raises utils.gate_reservation.ReservationError, as in Step 1.)"""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code


@dataclass(frozen=True)
class HistoryCheck:
    """Result of verify_histories. Read `.ok`; `reason` says what is wrong when it is False."""
    ok: bool
    reason: str
    record: Optional[Dict[str, Any]] = None

    def __bool__(self) -> bool:
        return self.ok


# ------------------------------------------------------------------ the core (one split, one format)
def split_history(draws: Sequence[Any], leave_out_last: int = 0) -> Tuple[int, List[Any], List[Any]]:
    """(split index, train part, holdout part). The split is Step 1's function on ALL of `draws`;
    leave_out_last only shortens the holdout."""
    import window_optimizer as WO
    split = WO.step1_holdout_split_point(len(draws))
    return split, list(draws[:split]), list(draws[split:len(draws) - leave_out_last])


def encode_history(values: Sequence[Any]) -> bytes:
    """Step 1's file format for a history (window_optimizer.py: json.dumps(..., indent=2), UTF-8)."""
    return json.dumps(values, indent=2).encode("utf-8")


# ------------------------------------------------------------------ files
def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fsync_dir(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_atomic(path: str, data: bytes) -> None:
    """Temporary file in the same folder, fsync, rename, fsync of the folder."""
    folder, name = os.path.split(path)
    tmp = os.path.join(folder, f".{name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    _fsync_dir(folder)


def _rows_of(raw: bytes, path: str) -> List[Dict[str, Any]]:
    """The version's rows, parsed as Step 1 parses them. Every row must hold draw, date, session."""
    import window_optimizer as WO
    try:
        rows = WO._parse_json_bytes(raw)
    except ValueError as e:
        # only the type: a decode message may quote file text
        raise HistoryBuildError("DATASET_SHAPE", f"{path} is not valid JSON ({type(e).__name__})") from None
    if not isinstance(rows, list) or not rows:
        raise HistoryBuildError("DATASET_SHAPE", f"{path} is not a non-empty JSON list")
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or not {"draw", "date", "session"} <= r.keys():
            raise HistoryBuildError("DATASET_SHAPE", f"{path}: row {i} has no draw, date and session")
    return rows


# ------------------------------------------------------------------ build
def build_histories(dataset_path: str, dataset_sha256: str, out_dir: str, *,
                    version_id: Optional[str] = None, pointer_sha256: Optional[str] = None,
                    leave_out_last: int = 0) -> Dict[str, Any]:
    """Write holdout_history.json, train_history.json and then history_build.json into `out_dir`
    (an existing folder). Returns the record. Every refusal comes before any file is touched."""
    if not isinstance(dataset_path, str) or not os.path.isabs(dataset_path):
        raise HistoryBuildError("BAD_INPUT", f"dataset path {dataset_path!r} is not absolute")
    for what, value, optional in (("dataset_sha256", dataset_sha256, False),
                                  ("pointer_sha256", pointer_sha256, True)):
        if not (optional and value is None) and \
                not (isinstance(value, str) and _HEX64.fullmatch(value)):
            raise HistoryBuildError("BAD_INPUT", f"{what} {value!r} is not 64 lowercase hex digits")
    if version_id is not None and os.path.basename(dataset_path) != f"{version_id}.json":
        raise HistoryBuildError("BAD_INPUT", f"version {version_id!r} is not the file {dataset_path}")
    if not os.path.isdir(out_dir):
        raise HistoryBuildError("BAD_INPUT", f"output folder {out_dir} does not exist")
    if type(leave_out_last) is not int or leave_out_last < 0:
        raise HistoryBuildError("BAD_INPUT", f"leave_out_last {leave_out_last!r} is not an integer >= 0")

    with open(dataset_path, "rb") as f:          # one read: the bytes hashed are the bytes split
        raw = f.read()
    got = _sha256(raw)
    if got != dataset_sha256:
        raise HistoryBuildError("DATASET_SHA_MISMATCH", f"{dataset_path} has sha256 {got}; the run's "
                                                        f"dataset is {dataset_sha256}. Nothing written")
    rows = _rows_of(raw, dataset_path)
    n = len(rows)
    split, train, holdout = split_history([r["draw"] for r in rows], leave_out_last)
    end = n - leave_out_last
    if not 0 < split < end:
        raise HistoryBuildError("BAD_INPUT", f"{n} rows, split {split}, leave_out_last {leave_out_last}: "
                                             "the train or the holdout part would be empty")

    # Step 1's reservation check on the label range that will be written; raises ReservationError
    from utils.gate_reservation import check_range
    chk = check_range(split, end, purpose="step1_split", dataset_path=dataset_path,
                      dataset_sha256=dataset_sha256)

    out_dir = os.path.abspath(out_dir)
    record_path = os.path.join(out_dir, RECORD_NAME)
    record: Dict[str, Any] = {
        "schema": SCHEMA, "version_id": version_id, "dataset_path": dataset_path,
        "dataset_sha256": got, "pointer_sha256": pointer_sha256, "record_count": n,
        "split_index": split, "leave_out_last": leave_out_last, "label_range": [split, end],
        "last_training_key": {"date": rows[split - 1]["date"], "session": rows[split - 1]["session"]},
        "reservation": {"config_sha256": chk["config_sha256"],
                        "match": (chk.get("binding") or {}).get("match"),
                        "checked_against": chk.get("checked_against")}}
    with open(os.path.abspath(__file__), "rb") as f:
        record["builder_sha256"] = _sha256(f.read())

    if os.path.lexists(record_path):             # from here until the last line: "not built"
        os.unlink(record_path)
        _fsync_dir(out_dir)
    for key, name, part in (("holdout", HOLDOUT_NAME, holdout), ("train", TRAIN_NAME, train)):
        data = encode_history(part)
        _write_atomic(os.path.join(out_dir, name), data)
        record[key] = {"file": name, "sha256": _sha256(data), "rows": len(part)}
    _write_atomic(record_path, json.dumps(record, indent=2, sort_keys=True).encode("ascii"))
    return record


def build_from_frozen(frozen: Any, out_dir: str, *, leave_out_last: int = 0) -> Dict[str, Any]:
    """build_histories for the run's miner.dataset_authority.FrozenDataset."""
    return build_histories(frozen.path, frozen.sha256, out_dir, version_id=frozen.version_id,
                           pointer_sha256=frozen.manifest_sha256, leave_out_last=leave_out_last)


# ------------------------------------------------------------------ verify
def verify_histories(out_dir: str, dataset_sha256: Optional[str], *,
                     leave_out_last: int = 0) -> HistoryCheck:
    """Re-hash both files in `out_dir` against history_build.json, and require the record to be a
    build of the RUN'S dataset with the M the caller expects (0: nothing left out).

    `dataset_sha256` must be given: a complete folder built from an older version matches its own
    record, so without the run's hash it would pass. None (the caller does not know its dataset)
    or a value that is not a sha256 is not ok, never a pass."""
    if not (isinstance(dataset_sha256, str) and _HEX64.fullmatch(dataset_sha256)):
        return HistoryCheck(False, f"{out_dir}: the run's dataset sha256 was not given "
                                   f"({dataset_sha256!r}); an older build cannot be told apart")
    path = os.path.join(out_dir, RECORD_NAME)
    try:
        with open(path, "rb") as f:
            rec = json.loads(f.read())
        if rec["schema"] != SCHEMA:
            raise ValueError("unknown schema")
        want = [(name, rec[key]["sha256"]) for key, name in (("train", TRAIN_NAME),
                                                            ("holdout", HOLDOUT_NAME))]
        built_from, built_m = rec["dataset_sha256"], rec["leave_out_last"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        return HistoryCheck(False, f"not built: {path} is missing or unreadable ({type(e).__name__})")
    for name, sha in want:
        p = os.path.join(out_dir, name)
        try:
            with open(p, "rb") as f:
                got = _sha256(f.read())
        except OSError as e:
            return HistoryCheck(False, f"{p} cannot be read ({type(e).__name__})", rec)
        if got != sha:
            return HistoryCheck(False, f"{p} has sha256 {got}; its build record says {sha}", rec)
    if built_from != dataset_sha256:
        return HistoryCheck(False, f"{out_dir}: built from dataset {built_from}, expected dataset "
                                   f"{dataset_sha256}", rec)
    if type(built_m) is not int or built_m != leave_out_last:
        return HistoryCheck(False, f"{out_dir}: built with leave_out_last {built_m}, expected "
                                   f"{leave_out_last}", rec)
    return HistoryCheck(True, "both files match their build record", rec)
