#!/usr/bin/env python3
"""Standalone JSONL owner notice writer (v2 contract + B133 v1 compatibility)."""

from __future__ import annotations

import copy
import errno
import fcntl
import hashlib
import json
import os
import re
import stat
import sys
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn

import utils.staged_label as _staged_label


__all__ = [
    "ALL_CODES",
    "ALL_DAMAGE_CODES",
    "B133_DAMAGE_CODES",
    "B193_DAMAGE_CODES",
    "NOT_A_VERSION_NAME",
    "NOTICE_BAD_PATH",
    "NOTICE_BAD_RECORD",
    "NOTICE_WRITE_FAILED",
    "NoticeValidationError",
    "NoticeWriteError",
    "OWNER_NOTICES_NAME",
    "RETIRED_CODES",
    "SCHEMA_V1",
    "SCHEMA_V2",
    "SEAL_CODES",
    "SafeNotice",
    "TORN_CLOSER",
    "ValidatedNotice",
    "WRITTEN_BY_CALLERS",
    "append_owner_notice",
    "build_notice",
    "notice_for_output",
    "owner_notice_for_grade",
    "read_owner_notices",
]

SCHEMA_V2 = "tfm.e2e.owner_notice.v2"
SCHEMA_V1 = "tfm.e2e.owner_notice.v1"
OWNER_NOTICES_NAME = "owner_notices.jsonl"
TORN_CLOSER = b"#TORN-TAIL-CLOSED\n"
_CAP_LEN = 1000

NOTICE_BAD_RECORD = "NOTICE_BAD_RECORD"
NOTICE_BAD_PATH = "NOTICE_BAD_PATH"
NOT_A_VERSION_NAME = "NOT_A_VERSION_NAME"
NOTICE_WRITE_FAILED = "NOTICE_WRITE_FAILED"

WRITTEN_BY_CALLERS = frozenset(
    {"grader", "release", "stage", "scraper", "watcher", "k4", "image_step"}
)
SESSIONS = frozenset({"midday", "evening"})
SEAL_CODES = frozenset(
    {"SEAL_DAMAGED", "SEAL_DAMAGED_AFTER_FINAL_GRADE", "SEAL_LOSS_SEEN_COUNT_UNSETTLED"}
)
RETIRED_CODES = frozenset(
    {
        "OFFICIAL_DISAGREE",
        "OFFICIAL_OVERDUE",
        "CROSS_CHECK_OVERDUE",
        "PAGE_FAILED",
        "CATCHUP_HELD",
    }
)
BUILDABLE_CODES = frozenset(
    {
        "ERROR_BACKLOG_STATE_UNKNOWN",
        "RELEASE_NOT_READY",
        "PENDING",
        "FLOOR_LOG_NOT_OPEN",
        "SEAL_FILE_NOT_OPEN",
        "FLOOR_LOG_CHANGED",
        "STAGE_WAITS_IMAGE",
        "IMAGE_WAITS",
        "BACKUP_DIFFERS",
        "RECORD_WRITTEN",
        "NOTHING_ADDED",
        "SLOT_NEVER_DRAWN",
        "RESOLVED",
    }
)
ALL_CODES = SEAL_CODES | BUILDABLE_CODES | {"ERROR_FIRST_SEAL_UNKNOWN"}

B133_DAMAGE_CODES = frozenset(
    {
        "LINE_UNREADABLE",
        "LINE_NO_RECEIPT",
        "RECEIPT_NAMES_OTHER_BYTES",
        "RECEIPTS_FILE_LOST",
        "RECEIPTS_FILE_UNREADABLE",
        "LEDGER_UNREADABLE",
        "LEDGER_MISSING_SEAL_SHOWN",
        "GRADED_LINE_CHANGED",
        "RECEIPTED_RECORD_MALFORMED",
        "PINNED_LINE_LOST",
    }
)
B193_DAMAGE_CODES = frozenset(
    {"MISSING_DISPROVED_BY_CHECKED_GRADE", "CHECKED_GRADE_SEEN"}
)
ALL_DAMAGE_CODES = B133_DAMAGE_CODES | B193_DAMAGE_CODES

_SOURCE_KEYS = frozenset({"official", "lottery_net", "lotterycorner", "lotteryextreme"})
_SOURCE_WORDS = frozenset({"agrees", "differs", "no row", "not read", "row"})
_BACKLOG_FAULTS = frozenset({"MISSING", "CANNOT_OPEN", "BAD_LINES"})
_RELEASE_NOT_READY_STATES = frozenset(
    {"PENDING", "ERROR_STALE", "ERROR_SEAL_UNPROVEN", "UNKNOWN_STATE", "NO_GRADE_LINE"}
)
_PENDING_REASONS = frozenset(
    {"PROOF_REPORT_MISSING", "PROOF_REPORT_ALTERED", "SLOT_NOT_LISTED", "NO_PROOF"}
)
_OPEN_ERROR_KINDS = frozenset(
    {"missing folder", "no permission", "lock", "read error", "WRITE_FAILED"}
)
_CHANGED_REASONS = frozenset({"SHORTER", "PREFIX_CHANGED"})
_IMAGE_WAITS_ANSWERS = frozenset({"HELD", "UNKNOWN"})

_RESOLVED_SPECS: dict[str, tuple[tuple[str, ...], frozenset[str]]] = {
    "FLOOR_LOG_NOT_OPEN": (("code", "file", "first_seen_utc"), frozenset({"OPENS_AGAIN", "WRITE_DURABLE"})),
    "SEAL_FILE_NOT_OPEN": (("code", "file", "first_seen_utc"), frozenset({"OPENS_AGAIN", "WRITE_DURABLE"})),
    "FLOOR_LOG_CHANGED": (("code", "file", "mark_utc"), frozenset({"HANDLED_BY_OWNER"})),
    "STAGE_WAITS_IMAGE": (("code", "wait_since_utc"), frozenset({"STAGE_GOES_ON"})),
    "IMAGE_WAITS": (("code", "wait_since_utc"), frozenset({"CLEAR"})),
}
_RESOLVED_MESSAGES = {
    "OPENS_AGAIN": "the file opens again and begins with the bytes its mark remembers",
    "WRITE_DURABLE": "a line was made durable in this file again",
    "HANDLED_BY_OWNER": "the owner's entry marks this handled",
    "STAGE_GOES_ON": "the stage went on",
    "CLEAR": "VM101 answered CLEAR",
}
_FIXED_MESSAGES = {
    "SEAL_DAMAGED": (
        "A sealed pool record for this draw is damaged, or its receipt or seal file is lost, "
        "so 'not sealed' cannot be shown. The draw is recorded as seal damaged and is not "
        "counted; its release does not wait for the seal, and once it is released as not "
        "counted it is never counted later (owner 2026-12-10 18:59 and 19:33, 2026-12-19 "
        "answers 1 and 3, row B133)."
    ),
    "SEAL_LOSS_SEEN_COUNT_UNSETTLED": (
        "The sealed pool record for this draw, or its receipt, was found damaged or lost after "
        "a final grade made while the seal still checked out (the damage evidence names that "
        "grade). The release record could not be read on this run, so whether the draw counts "
        "is unsettled; this notice makes no claim about counting. The run that reads the "
        "release record again decides (row B193; owner 2026-12-10 18:59)."
    ),
    "ERROR_FIRST_SEAL_UNKNOWN": (
        "The record cannot show whether the first seal was interrupted or its receipt was lost. "
        "The draw is released as not counted; the loop goes on."
    ),
    "ERROR_BACKLOG_STATE_UNKNOWN": (
        "The receipts or the floor log cannot be read, or files are missing while another "
        "record shows a seal. The draw is released as not counted; the loop goes on."
    ),
    "RELEASE_NOT_READY": (
        "The release is refused: this draw has no final grade on the candidate yet. It is "
        "tried again on the next call."
    ),
    "PENDING": (
        "This target stays pending: no accepted proof shows that its slot was never drawn. "
        "The release and the loop go on."
    ),
    "SEAL_FILE_NOT_OPEN": "no new pool can be sealed until this file opens",
    "STAGE_WAITS_IMAGE": (
        "The stage waits for a running image, or cannot tell whether one runs. It goes on "
        "when the wait clears."
    ),
    "IMAGE_WAITS": "An image waits: VM101 has not answered CLEAR.",
    "BACKUP_DIFFERS": (
        "A backup site differed from the official site for this draw. The official number went "
        "in, and the difference is recorded."
    ),
    "RECORD_WRITTEN": (
        "The record of the backup difference for this draw is saved. Its path is in this line."
    ),
    "NOTHING_ADDED": (
        "Nothing could be added from any site for the next slot. It is tried again on the next "
        "cycle, and this notice comes again each period while nothing is added."
    ),
    "SLOT_NEVER_DRAWN": "This slot was skipped as never drawn.",
}

_DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$", re.ASCII)
_UTC_RE = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z$",
    re.ASCII,
)
_VERSION_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$", re.ASCII)
_FILE_REF_RE = re.compile(r"^[A-Za-z0-9._/-]{1,255}$", re.ASCII)
_BARE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,255}$", re.ASCII)
_ERROR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$", re.ASCII)

# "child_journal" is not output until K4 sets its list (row B209).
_OUTPUT_KEPT_SCALARS = frozenset(
    {
        "schema",
        "code",
        "noted_at_utc",
        "written_by",
        "message",
        "target",
        "arm_id",
        "arm_ids",
        "state",
        "reason",
        "fault",
        "error_kind",
        "last_answer",
        "period",
        "first_seen_utc",
        "mark_utc",
        "wait_since_utc",
        "opens_but_changed",
        "old_bytes_back",
        "file",
        "record",
        "sources",
        "ledger_lines",
        "ledger_lines_cut",
        "ledger_lines_total",
        "bad_lines",
        "bad_lines_cut",
        "bad_lines_total",
        "seal_shown_by",
        "seal_shown_keys",
        "candidate_keys",
        "mark_length",
        "mark_lines",
        "found_length",
        "found_lines",
    }
)
_OUTPUT_VERSION_KEYS = frozenset({"grading_version_id", "candidate_version_id"})
_EVIDENCE_OUTPUT_KEYS = frozenset({"code", "ledger_line", "file", "error"})

_MAX_INT_4300 = 10 ** 4300
_MAX_READ_DEPTH = 128

SafeNotice = dict[str, Any]


class NoticeValidationError(ValueError):
    """Raised when a notice record, destination path, or output label violates the contract."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class NoticeWriteError(OSError):
    """Raised when locking, reading, closing a torn tail, appending, flushing, or fsyncing fails."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class ValidatedNotice(Mapping[str, Any]):
    """Read-only wrapper around one notice line's dict."""

    __slots__ = ("_data", "_legacy_v1_key")

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        raise TypeError("ValidatedNotice can only be constructed by builders or read_owner_notices")

    @classmethod
    def _create(
        cls, data: dict[str, Any], *, legacy_v1_key: str | None = None
    ) -> "ValidatedNotice":
        obj = object.__new__(cls)
        object.__setattr__(obj, "_data", _clone_json_value(data))
        object.__setattr__(obj, "_legacy_v1_key", legacy_v1_key)
        return obj

    def __setattr__(self, _name: str, _value: Any) -> NoReturn:
        raise TypeError("ValidatedNotice is read-only")

    def __delattr__(self, _name: str) -> NoReturn:
        raise TypeError("ValidatedNotice is read-only")

    def __getitem__(self, key: str) -> Any:
        return _clone_json_value(self._data[key])

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ValidatedNotice):
            return self._data == other._data
        if isinstance(other, Mapping):
            return self._data == dict(other)
        return NotImplemented

    def __repr__(self) -> str:
        return (
            f"ValidatedNotice(schema={self._data.get('schema')!r}, "
            f"code={self._data.get('code')!r})"
        )

    @property
    def schema(self) -> Any:
        return self._data.get("schema")

    @property
    def code(self) -> Any:
        return self._data.get("code")

    @property
    def identity(self) -> Any:
        return _clone_json_value(self._data.get("identity"))

    def to_dict(self) -> dict[str, Any]:
        return _clone_json_value(self._data)


def _fail_record() -> NoReturn:
    raise NoticeValidationError(NOTICE_BAD_RECORD) from None


def _fail_path() -> NoReturn:
    raise NoticeValidationError(NOTICE_BAD_PATH) from None


def _fail_write() -> NoReturn:
    raise NoticeWriteError(NOTICE_WRITE_FAILED) from None


def _utc_now_z() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _clone_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        root: Any = {}
        stack: list[tuple[Any, Any]] = [(value, root)]
    elif isinstance(value, list):
        root = []
        stack = [(value, root)]
    else:
        return copy.deepcopy(value)
    while stack:
        src, dst = stack.pop()
        if isinstance(src, dict):
            for k, v in src.items():
                if isinstance(v, dict):
                    child_d: dict[Any, Any] = {}
                    dst[k] = child_d
                    stack.append((v, child_d))
                elif isinstance(v, list):
                    child_l: list[Any] = []
                    dst[k] = child_l
                    stack.append((v, child_l))
                else:
                    dst[k] = v
        else:
            for item in src:
                if isinstance(item, dict):
                    child_d = {}
                    dst.append(child_d)
                    stack.append((item, child_d))
                elif isinstance(item, list):
                    child_l = []
                    dst.append(child_l)
                    stack.append((item, child_l))
                else:
                    dst.append(item)
    return root


def _exact_equal(a: Any, b: Any) -> bool:
    """Compare JSON-like structures with exact Python types (1, 1.0, True are distinct)."""
    stack: list[tuple[Any, Any]] = [(a, b)]
    while stack:
        x, y = stack.pop()
        if type(x) is not type(y):
            return False
        if isinstance(x, dict):
            if x.keys() != y.keys():
                return False
            for k in x:
                stack.append((x[k], y[k]))
        elif isinstance(x, list):
            if len(x) != len(y):
                return False
            for xi, yi in zip(x, y):
                stack.append((xi, yi))
        elif x != y:
            return False
    return True


def _exceeds_json_depth(obj: Any, max_depth: int = _MAX_READ_DEPTH) -> bool:
    stack: list[tuple[Any, int]] = [(obj, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > max_depth:
            return True
        if isinstance(node, dict):
            next_depth = depth + 1
            for v in node.values():
                if isinstance(v, (dict, list)):
                    stack.append((v, next_depth))
        elif isinstance(node, list):
            next_depth = depth + 1
            for item in node:
                if isinstance(item, (dict, list)):
                    stack.append((item, next_depth))
    return False


def _line_exceeds_json_depth(line: bytes, max_depth: int = _MAX_READ_DEPTH) -> bool:
    """Scan raw JSON bytes without recursion; return True iff bracket nesting exceeds max_depth."""
    depth = 0
    in_string = False
    escaped = False
    for b in line:
        if in_string:
            if escaped:
                escaped = False
            elif b == 92:  # '\\'
                escaped = True
            elif b == 34:  # '"'
                in_string = False
        else:
            if b == 34:  # '"'
                in_string = True
            elif b == 123 or b == 91:  # '{' or '['
                depth += 1
                if depth > max_depth:
                    return True
            elif b == 125 or b == 93:  # '}' or ']'
                if depth > 0:
                    depth -= 1
    return False


def _is_forbidden_key(key: Any) -> bool:
    return isinstance(key, str) and (
        key.endswith("sha256")
        or key.endswith("sha256s")
        or key in ("notice_key", "legacy_notice_key")
    )


def _is_version_id_key(key: Any) -> bool:
    return isinstance(key, str) and "version_id" in key.lower()


def _is_dropped_nested_output_key(key: Any) -> bool:
    return _is_forbidden_key(key) or key == "identity" or _is_version_id_key(key)


def _has_forbidden_digest_key(obj: Any) -> bool:
    clean_ids: set[int] = set()
    active_ids: set[int] = set()
    stack: list[tuple[Any, bool]] = [(obj, False)]
    while stack:
        node, exiting = stack.pop()
        if exiting:
            active_ids.discard(id(node))
            clean_ids.add(id(node))
            continue
        if isinstance(node, dict):
            nid = id(node)
            if nid in clean_ids:
                continue
            if nid in active_ids:
                return True
            active_ids.add(nid)
            stack.append((node, True))
            for k, v in node.items():
                if _is_forbidden_key(k):
                    return True
                if isinstance(v, (dict, list)):
                    stack.append((v, False))
        elif isinstance(node, list):
            nid = id(node)
            if nid in clean_ids:
                continue
            if nid in active_ids:
                return True
            active_ids.add(nid)
            stack.append((node, True))
            for item in node:
                if isinstance(item, (dict, list)):
                    stack.append((item, False))
    return False


def _validate_int_fits_json(value: int) -> int:
    if value >= _MAX_INT_4300 or value <= -_MAX_INT_4300:
        _fail_record()
    limit = sys.get_int_max_str_digits()
    if limit > 0 and value.bit_length() >= limit * 3:
        bad_int = False
        try:
            str(value)
        except ValueError:
            bad_int = True
        if bad_int:
            _fail_record()
    return value


def _validate_non_neg_int(value: Any) -> int:
    if not _is_int(value) or value < 0:
        _fail_record()
    return _validate_int_fits_json(value)


def _validate_pos_int(value: Any) -> int:
    if not _is_int(value) or value < 1:
        _fail_record()
    return _validate_int_fits_json(value)


def _validate_bool(value: Any) -> bool:
    if not isinstance(value, bool):
        _fail_record()
    return value


def _validate_date(value: Any) -> str:
    if not isinstance(value, str) or _DATE_RE.fullmatch(value) is None:
        _fail_record()
    bad_date = False
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        bad_date = True
    if bad_date:
        _fail_record()
    return value


def _validate_session(value: Any) -> str:
    if not isinstance(value, str) or value not in SESSIONS:
        _fail_record()
    return value


def _validate_target(value: Any, *, allow_combined_index: bool = False) -> dict[str, str]:
    if not isinstance(value, dict):
        _fail_record()
    keys = set(value.keys())
    if allow_combined_index:
        if not ({"date", "session"} <= keys <= {"date", "session", "combined_index"}):
            _fail_record()
        if "combined_index" in value and value["combined_index"] is not None:
            _validate_non_neg_int(value["combined_index"])
    elif keys != {"date", "session"}:
        _fail_record()
    return {
        "date": _validate_date(value.get("date")),
        "session": _validate_session(value.get("session")),
    }


def _validate_utc(value: Any) -> str:
    if not isinstance(value, str) or _UTC_RE.fullmatch(value) is None:
        _fail_record()
    bad_utc = False
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
    except ValueError:
        bad_utc = True
    if bad_utc:
        _fail_record()
    return value


def _validate_version_id(value: Any) -> str:
    if not isinstance(value, str) or _VERSION_ID_RE.fullmatch(value) is None:
        _fail_record()
    return value


def _validate_arm_id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail_record()
    return value


def _validate_file_ref(value: Any) -> str:
    if not isinstance(value, str) or _FILE_REF_RE.fullmatch(value) is None:
        _fail_record()
    if value.startswith("/"):
        _fail_record()
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        _fail_record()
    return value


def _validate_bare_name(value: Any) -> str:
    if not isinstance(value, str) or _BARE_NAME_RE.fullmatch(value) is None:
        _fail_record()
    if value in (".", ".."):
        _fail_record()
    return value


def _validate_line_numbers(value: Any) -> tuple[list[int], bool, int]:
    if not isinstance(value, list):
        _fail_record()
    prev: int | None = None
    for item in value:
        _validate_pos_int(item)
        if prev is not None and item <= prev:
            _fail_record()
        prev = item
    total = len(value)
    return list(value[:_CAP_LEN]), total > _CAP_LEN, total


def _validate_target_list(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        _fail_record()
    return [_validate_target(item) for item in value]


def _validate_sources(value: Any) -> dict[str, str]:
    if not isinstance(value, dict) or set(value.keys()) != _SOURCE_KEYS:
        _fail_record()
    out: dict[str, str] = {}
    for k in sorted(_SOURCE_KEYS):
        v = value[k]
        if not isinstance(v, str) or v not in _SOURCE_WORDS:
            _fail_record()
        out[k] = v
    return out


def _is_valid_record_path_for_target(value: Any, target: dict[str, str]) -> bool:
    if not isinstance(value, str) or _FILE_REF_RE.fullmatch(value) is None:
        return False
    if value.startswith("/"):
        return False
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    expected_name = f"{target['date']}_{target['session']}_CONTAINS_UNSEEN.jsonl"
    return parts[-1] == expected_name


def _validate_record_path(
    value: Any, target: dict[str, str], *, allow_not_written: bool
) -> str:
    if not isinstance(value, str):
        _fail_record()
    if allow_not_written and value == "NOT_WRITTEN":
        return "NOT_WRITTEN"
    if not _is_valid_record_path_for_target(value, target):
        _fail_record()
    return value


def _validate_choice(value: Any, allowed: frozenset[str]) -> str:
    if not isinstance(value, str) or value not in allowed:
        _fail_record()
    return value


def _validate_resolves(value: Any, reason: Any) -> tuple[dict[str, str], str, str]:
    if not isinstance(value, dict):
        _fail_record()
    target_code = value.get("code")
    if not isinstance(target_code, str) or target_code not in _RESOLVED_SPECS:
        _fail_record()
    req_keys, allowed_reasons = _RESOLVED_SPECS[target_code]
    if set(value.keys()) != set(req_keys):
        _fail_record()
    clean: dict[str, str] = {"code": target_code}
    for key in req_keys:
        if key == "code":
            continue
        if key == "file":
            clean["file"] = _validate_file_ref(value["file"])
        else:
            clean[key] = _validate_utc(value[key])
    clean_reason = _validate_choice(reason, allowed_reasons)
    return clean, clean_reason, _RESOLVED_MESSAGES[clean_reason]


def _validate_evidence_item(item: Any, *, from_grade: bool) -> dict[str, Any]:
    if not isinstance(item, dict):
        _fail_record()
    ev_code = item.get("code")
    if not isinstance(ev_code, str) or ev_code not in ALL_DAMAGE_CODES:
        _fail_record()
    keys = set(item.keys())
    if ev_code in B133_DAMAGE_CODES:
        allowed = {"code", "ledger_line", "file", "error"} | (
            {"line_sha256"} if from_grade else set()
        )
        if not (keys <= allowed):
            _fail_record()
        out: dict[str, Any] = {"code": ev_code}
        if "ledger_line" in item:
            ln = item["ledger_line"]
            if ln is not None:
                ln = _validate_pos_int(ln)
            out["ledger_line"] = ln
        if "file" in item:
            out["file"] = _validate_bare_name(item["file"])
        if "error" in item:
            err = item["error"]
            if not isinstance(err, str) or _ERROR_NAME_RE.fullmatch(err) is None:
                _fail_record()
            out["error"] = err
        return out

    allowed = {"code", "ledger_line", "grading_version_id", "state"} | (
        {"line_sha256", "grading_dataset_sha256"} if from_grade else set()
    )
    if not (keys <= allowed):
        _fail_record()
    if "state" not in item or "grading_version_id" not in item:
        _fail_record()
    ev_state = _validate_choice(item["state"], frozenset({"GRADED_HIT", "GRADED_MISS"}))
    ev_vid = _validate_version_id(item["grading_version_id"])
    out = {"code": ev_code, "state": ev_state, "grading_version_id": ev_vid}
    if "ledger_line" in item:
        ln = item["ledger_line"]
        if ln is not None:
            ln = _validate_pos_int(ln)
        out["ledger_line"] = ln
    return out


def _validate_damage(dmg: Any, *, is_stored: bool) -> dict[str, Any]:
    if not isinstance(dmg, dict):
        _fail_record()
    expected_keys = {"evidence", "evidence_cut", "evidence_total"} if is_stored else {"evidence"}
    if set(dmg.keys()) != expected_keys:
        _fail_record()
    raw_ev = dmg["evidence"]
    if not isinstance(raw_ev, list):
        _fail_record()
    if is_stored and len(raw_ev) > _CAP_LEN:
        _fail_record()
    copied = [_validate_evidence_item(it, from_grade=not is_stored) for it in raw_ev]
    if is_stored:
        ev_cut = _validate_bool(dmg["evidence_cut"])
        ev_total = _validate_non_neg_int(dmg["evidence_total"])
        if ev_total > _CAP_LEN:
            if len(copied) != _CAP_LEN or not ev_cut:
                _fail_record()
        elif len(copied) != ev_total or ev_cut:
            _fail_record()
        return {"evidence": copied, "evidence_cut": ev_cut, "evidence_total": ev_total}
    total = len(copied)
    return {
        "evidence": copied[:_CAP_LEN],
        "evidence_cut": total > _CAP_LEN,
        "evidence_total": total,
    }


def _seal_message(code: str, state: Any) -> str:
    if code == "SEAL_DAMAGED_AFTER_FINAL_GRADE":
        return (
            "The sealed pool record for this draw, or its receipt, was damaged AFTER its final "
            f"grade ({state}) was made while the seal still checked out (the grade line's "
            "line_sha256, grade_key and seal_durable_utc show it). That grade stands and is "
            "counted (owner 2026-12-19 answer 2, row B133)."
        )
    return _FIXED_MESSAGES[code]


def _validate_buildable_fields(
    code: str, raw: dict[str, Any], *, is_stored: bool
) -> tuple[dict[str, Any], dict[str, Any], str]:
    if not is_stored and _has_forbidden_digest_key(raw):
        _fail_record()
    keys = set(raw.keys())
    if code == "ERROR_BACKLOG_STATE_UNKNOWN":
        expected = {
            "file",
            "fault",
            "bad_lines",
            "seal_shown_by",
            "seal_shown_keys",
            "candidate_version_id",
            "candidate_keys",
        }
        if is_stored:
            expected |= {"bad_lines_cut", "bad_lines_total"}
        if keys != expected:
            _fail_record()
        clean_file = _validate_bare_name(raw["file"])
        fault = _validate_choice(raw["fault"], _BACKLOG_FAULTS)
        if is_stored and isinstance(raw["bad_lines"], list) and len(raw["bad_lines"]) > _CAP_LEN:
            _fail_record()
        kept_lines, cut_val, total_val = _validate_line_numbers(raw["bad_lines"])
        if is_stored:
            stored_cut = _validate_bool(raw["bad_lines_cut"])
            stored_total = _validate_non_neg_int(raw["bad_lines_total"])
            if stored_total > _CAP_LEN:
                if len(kept_lines) != _CAP_LEN or not stored_cut:
                    _fail_record()
            elif len(kept_lines) != stored_total or stored_cut:
                _fail_record()
            cut_val, total_val = stored_cut, stored_total
        shown_by = None if raw["seal_shown_by"] is None else _validate_bare_name(raw["seal_shown_by"])
        shown_keys = _validate_target_list(raw["seal_shown_keys"])
        cand_vid = _validate_version_id(raw["candidate_version_id"])
        cand_keys = _validate_target_list(raw["candidate_keys"])
        body = {
            "file": clean_file,
            "fault": fault,
            "bad_lines": kept_lines,
            "bad_lines_cut": cut_val,
            "bad_lines_total": total_val,
            "seal_shown_by": shown_by,
            "seal_shown_keys": shown_keys,
            "candidate_version_id": cand_vid,
            "candidate_keys": cand_keys,
        }
        ident = {
            "code": code,
            "candidate_version_id": cand_vid,
            "file": clean_file,
            "fault": fault,
            "bad_lines": list(kept_lines),
            "bad_lines_total": total_val,
            "seal_shown_by": shown_by,
        }
        return body, ident, _FIXED_MESSAGES[code]

    if code == "RELEASE_NOT_READY":
        if keys != {"candidate_version_id", "arm_id", "target", "state"}:
            _fail_record()
        cand_vid = _validate_version_id(raw["candidate_version_id"])
        arm_id = _validate_arm_id(raw["arm_id"])
        target = _validate_target(raw["target"])
        state = _validate_choice(raw["state"], _RELEASE_NOT_READY_STATES)
        body = {
            "candidate_version_id": cand_vid,
            "arm_id": arm_id,
            "target": target,
            "state": state,
        }
        ident = dict(body, code=code)
        return body, ident, _FIXED_MESSAGES[code]

    if code == "PENDING":
        if keys != {"target", "candidate_version_id", "reason"}:
            _fail_record()
        target = _validate_target(raw["target"])
        cand_vid = _validate_version_id(raw["candidate_version_id"])
        reason = _validate_choice(raw["reason"], _PENDING_REASONS)
        body = {"target": target, "candidate_version_id": cand_vid, "reason": reason}
        ident = {"code": code, "target": dict(target), "candidate_version_id": cand_vid}
        return body, ident, _FIXED_MESSAGES[code]

    if code == "FLOOR_LOG_NOT_OPEN":
        if keys != {"file", "error_kind", "first_seen_utc", "period", "opens_but_changed"}:
            _fail_record()
        clean_file = _validate_file_ref(raw["file"])
        err_kind = _validate_choice(raw["error_kind"], _OPEN_ERROR_KINDS)
        first_seen = _validate_utc(raw["first_seen_utc"])
        period = _validate_non_neg_int(raw["period"])
        changed = _validate_bool(raw["opens_but_changed"])
        body = {
            "file": clean_file,
            "error_kind": err_kind,
            "first_seen_utc": first_seen,
            "period": period,
            "opens_but_changed": changed,
        }
        ident = {"code": code, "file": clean_file, "first_seen_utc": first_seen, "period": period}
        msg = "no new draw can be fetched until this file opens"
        if changed:
            msg += "; the file opens, but it is not the file that was there"
        return body, ident, msg

    if code == "SEAL_FILE_NOT_OPEN":
        if keys != {"file", "error_kind", "first_seen_utc", "period"}:
            _fail_record()
        clean_file = _validate_file_ref(raw["file"])
        err_kind = _validate_choice(raw["error_kind"], _OPEN_ERROR_KINDS)
        first_seen = _validate_utc(raw["first_seen_utc"])
        period = _validate_non_neg_int(raw["period"])
        body = {
            "file": clean_file,
            "error_kind": err_kind,
            "first_seen_utc": first_seen,
            "period": period,
        }
        ident = {"code": code, "file": clean_file, "first_seen_utc": first_seen, "period": period}
        return body, ident, _FIXED_MESSAGES[code]

    if code == "FLOOR_LOG_CHANGED":
        expected = {
            "file",
            "reason",
            "mark_length",
            "mark_lines",
            "found_length",
            "found_lines",
            "mark_utc",
            "period",
            "old_bytes_back",
        }
        if keys != expected:
            _fail_record()
        clean_file = _validate_file_ref(raw["file"])
        reason = _validate_choice(raw["reason"], _CHANGED_REASONS)
        m_len = _validate_non_neg_int(raw["mark_length"])
        m_lines = _validate_non_neg_int(raw["mark_lines"])
        f_len = _validate_non_neg_int(raw["found_length"])
        f_lines = _validate_non_neg_int(raw["found_lines"])
        mark_utc = _validate_utc(raw["mark_utc"])
        period = _validate_non_neg_int(raw["period"])
        back = _validate_bool(raw["old_bytes_back"])
        body = {
            "file": clean_file,
            "reason": reason,
            "mark_length": m_len,
            "mark_lines": m_lines,
            "found_length": f_len,
            "found_lines": f_lines,
            "mark_utc": mark_utc,
            "period": period,
            "old_bytes_back": back,
        }
        ident = {"code": code, "file": clean_file, "mark_utc": mark_utc, "period": period}
        msg = (
            "the old lines are in place again; this still waits for your entry"
            if back
            else "the file opens, but lines that were there are missing or changed"
        )
        return body, ident, msg

    if code == "STAGE_WAITS_IMAGE":
        if keys != {"wait_since_utc"}:
            _fail_record()
        wait_utc = _validate_utc(raw["wait_since_utc"])
        body = {"wait_since_utc": wait_utc}
        ident = {"code": code, "wait_since_utc": wait_utc}
        return body, ident, _FIXED_MESSAGES[code]

    if code == "IMAGE_WAITS":
        if keys != {"wait_since_utc", "last_answer", "period"}:
            _fail_record()
        wait_utc = _validate_utc(raw["wait_since_utc"])
        last_ans = _validate_choice(raw["last_answer"], _IMAGE_WAITS_ANSWERS)
        period = _validate_non_neg_int(raw["period"])
        body = {"wait_since_utc": wait_utc, "last_answer": last_ans, "period": period}
        ident = {"code": code, "wait_since_utc": wait_utc, "period": period}
        return body, ident, _FIXED_MESSAGES[code]

    if code == "BACKUP_DIFFERS":
        if keys != {"target", "sources", "record"}:
            _fail_record()
        target = _validate_target(raw["target"])
        sources = _validate_sources(raw["sources"])
        rec = _validate_record_path(raw["record"], target, allow_not_written=True)
        body = {"target": target, "sources": sources, "record": rec}
        ident = {"code": code, "target": dict(target)}
        return body, ident, _FIXED_MESSAGES[code]

    if code == "RECORD_WRITTEN":
        if keys != {"target", "record"}:
            _fail_record()
        target = _validate_target(raw["target"])
        rec = _validate_record_path(raw["record"], target, allow_not_written=False)
        body = {"target": target, "record": rec}
        ident = {"code": code, "target": dict(target)}
        return body, ident, _FIXED_MESSAGES[code]

    if code == "NOTHING_ADDED":
        if keys != {"target", "sources", "period"}:
            _fail_record()
        target = _validate_target(raw["target"])
        sources = _validate_sources(raw["sources"])
        period = _validate_non_neg_int(raw["period"])
        body = {"target": target, "sources": sources, "period": period}
        ident = {"code": code, "target": dict(target), "period": period}
        return body, ident, _FIXED_MESSAGES[code]

    if code == "SLOT_NEVER_DRAWN":
        if keys != {"target"}:
            _fail_record()
        target = _validate_target(raw["target"])
        body = {"target": target}
        ident = {"code": code, "target": dict(target)}
        return body, ident, _FIXED_MESSAGES[code]

    if code == "RESOLVED":
        if keys != {"resolves", "reason"}:
            _fail_record()
        resolves, reason, msg = _validate_resolves(raw["resolves"], raw["reason"])
        body = {"resolves": resolves, "reason": reason}
        ident = {"code": code, "resolves": _clone_json_value(resolves)}
        return body, ident, msg

    _fail_record()


def _validate_seal_state(code: str, state: Any) -> Any:
    if code == "SEAL_DAMAGED":
        return _validate_choice(state, frozenset({"ERROR_SEAL_DAMAGED", "ERROR_MALFORMED"}))
    if code == "SEAL_DAMAGED_AFTER_FINAL_GRADE":
        return _validate_choice(state, frozenset({"GRADED_HIT", "GRADED_MISS"}))
    if code == "SEAL_LOSS_SEEN_COUNT_UNSETTLED":
        if state is not None:
            _fail_record()
        return None
    _fail_record()


def _validate_v2_record_dict(d: dict[str, Any]) -> None:
    if not isinstance(d, dict) or _has_forbidden_digest_key(d):
        _fail_record()
    if d.get("schema") != SCHEMA_V2:
        _fail_record()
    code = d.get("code")
    if not isinstance(code, str) or code not in ALL_CODES or code == "ERROR_FIRST_SEAL_UNKNOWN":
        _fail_record()
    wb = d.get("written_by")
    if not isinstance(wb, str) or wb not in WRITTEN_BY_CALLERS:
        _fail_record()
    _validate_utc(d.get("noted_at_utc"))
    env_keys = {"schema", "code", "identity", "noted_at_utc", "written_by", "message"}
    if not (env_keys <= set(d.keys())):
        _fail_record()
    body_in = {k: v for k, v in d.items() if k not in env_keys}
    if code in SEAL_CODES:
        if set(body_in.keys()) != {"grading_version_id", "arm_id", "target", "state", "damage"}:
            _fail_record()
        gvid = _validate_version_id(body_in["grading_version_id"])
        arm_id = _validate_arm_id(body_in["arm_id"])
        target = _validate_target(body_in["target"])
        state = _validate_seal_state(code, body_in["state"])
        _validate_damage(body_in["damage"], is_stored=True)
        ident = {
            "code": code,
            "grading_version_id": gvid,
            "arm_id": arm_id,
            "target": target,
            "state": state,
        }
        msg = _seal_message(code, state)
    else:
        _body, ident, msg = _validate_buildable_fields(code, body_in, is_stored=True)
    if not _exact_equal(d.get("identity"), ident) or not _exact_equal(d.get("message"), msg):
        _fail_record()


def build_notice(code: str, *, written_by: str, **fields: Any) -> ValidatedNotice:
    """Build a validated v2 owner notice for any buildable non-grade code."""
    if not isinstance(code, str) or code not in BUILDABLE_CODES:
        _fail_record()
    if not isinstance(written_by, str) or written_by not in WRITTEN_BY_CALLERS:
        _fail_record()
    body, ident, msg = _validate_buildable_fields(code, fields, is_stored=False)
    noted_at = _validate_utc(_utc_now_z())
    rec: dict[str, Any] = {
        "schema": SCHEMA_V2,
        "code": code,
        "identity": ident,
        "noted_at_utc": noted_at,
        "written_by": written_by,
        "message": msg,
    }
    rec.update(body)
    return ValidatedNotice._create(rec)


def owner_notice_for_grade(
    grade: dict[str, Any], *, written_by: str, code: str
) -> ValidatedNotice:
    """Build a validated v2 seal notice from a B133/B193 grade dict."""
    if not isinstance(grade, dict):
        _fail_record()
    if "notice_key" in grade or "legacy_notice_key" in grade:
        _fail_record()
    if not isinstance(written_by, str) or written_by not in WRITTEN_BY_CALLERS:
        _fail_record()
    if not isinstance(code, str) or code not in SEAL_CODES:
        _fail_record()
    if "state" not in grade:
        _fail_record()
    gvid = _validate_version_id(grade.get("grading_version_id"))
    arm_id = _validate_arm_id(grade.get("arm_id"))
    target = _validate_target(grade.get("target"), allow_combined_index=True)
    state = _validate_seal_state(code, grade["state"])

    raw_dmg = grade.get("damage")
    if "damage" in grade and raw_dmg is not None:
        damage = _validate_damage(raw_dmg, is_stored=False)
    elif code == "SEAL_DAMAGED" and state == "ERROR_MALFORMED":
        ln = grade.get("ledger_line")
        if ln is not None:
            ln = _validate_pos_int(ln)
        damage = _validate_damage(
            {"evidence": [{"code": "RECEIPTED_RECORD_MALFORMED", "ledger_line": ln}]},
            is_stored=False,
        )
    else:
        _fail_record()

    gsha = grade.get("grading_dataset_sha256")
    if gsha is not None and not isinstance(gsha, str):
        _fail_record()
    v1_core = {
        "code": code,
        "grading_version_id": gvid,
        "grading_dataset_sha256": gsha,
        "arm_id": arm_id,
        "target": target,
        "state": state,
    }
    legacy_key = _sha256_bytes(_canonical_json(v1_core).encode("ascii"))

    noted_at = _validate_utc(_utc_now_z())
    ident = {
        "code": code,
        "grading_version_id": gvid,
        "arm_id": arm_id,
        "target": dict(target),
        "state": state,
    }
    rec: dict[str, Any] = {
        "schema": SCHEMA_V2,
        "code": code,
        "identity": ident,
        "noted_at_utc": noted_at,
        "written_by": written_by,
        "message": _seal_message(code, state),
        "grading_version_id": gvid,
        "arm_id": arm_id,
        "target": target,
        "state": state,
        "damage": damage,
    }
    return ValidatedNotice._create(rec, legacy_v1_key=legacy_key)


def _reject_json_const(_val: str) -> NoReturn:
    raise ValueError("non-standard JSON constant")


def _lstat_or_none(path: Path) -> os.stat_result | None:
    err_kind: str | None = None
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None
    except (NotADirectoryError, ValueError):
        err_kind = "bad_path"
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.ENAMETOOLONG):
            err_kind = "bad_path"
        else:
            err_kind = "write_fail"
    except (TypeError, RuntimeError):  # path is the module's own Path: a memory failure that Python renamed
        err_kind = "write_fail"
    if err_kind == "bad_path":
        _fail_path()
    _fail_write()


def _check_parent_chain(parent: Path) -> None:
    prefixes: list[Path] = []
    if parent.is_absolute():
        parts = parent.parts
        cur = Path(parts[0])
        prefixes.append(cur)
        for part in parts[1:]:
            cur = cur / part
            prefixes.append(cur)
    else:
        cwd: Path | None = None
        cwd_failed = False
        try:
            cwd = Path.cwd()
        except OSError:
            cwd_failed = True
        if cwd_failed or cwd is None:
            _fail_write()
        cwd_parts = cwd.parts
        if cwd_parts:
            cur = Path(cwd_parts[0])
            prefixes.append(cur)
            for part in cwd_parts[1:]:
                cur = cur / part
                prefixes.append(cur)
        rel_parts = parent.parts
        if rel_parts:
            cur = Path(".")
            for part in rel_parts:
                cur = cur / part
                prefixes.append(cur)
        else:
            prefixes.append(Path("."))
    for prefix in prefixes:
        st = _lstat_or_none(prefix)
        if st is not None:
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                _fail_path()


def _check_regular_or_absent(path: Path) -> os.stat_result | None:
    st = _lstat_or_none(path)
    if st is not None:
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            _fail_path()
    return st


def _lock_path(path: Path) -> Path:
    return Path(str(path) + ".lock")


def _validate_path_common(path: Any) -> Path:
    if not isinstance(path, (str, os.PathLike)):
        _fail_path()
    raw_str = os.fspath(path)
    if not isinstance(raw_str, str) or not raw_str or raw_str.endswith(("/", os.sep)):
        _fail_path()
    if "\x00" in raw_str:
        _fail_path()
    bad_surrogate = False
    try:
        raw_str.encode("utf-8")
    except UnicodeEncodeError:
        bad_surrogate = True
    if bad_surrogate:
        _fail_path()
    if os.path.basename(raw_str) != OWNER_NOTICES_NAME:
        _fail_path()
    p = Path(raw_str)
    if p.name != OWNER_NOTICES_NAME:
        _fail_path()
    _check_parent_chain(p.parent)
    _check_regular_or_absent(p)
    return p


def _validate_dest_path(path: Any) -> Path:
    p = _validate_path_common(path)
    _check_regular_or_absent(_lock_path(p))
    return p


def _validate_read_path(path: Any) -> Path:
    return _validate_path_common(path)


def _ensure_parent_dir(parent: Path) -> None:
    err_kind: str | None = None
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except (NotADirectoryError, FileExistsError):
        err_kind = "bad_path"
    except OSError as exc:
        if exc.errno in (errno.EEXIST, errno.ELOOP, errno.ENOTDIR):
            err_kind = "bad_path"
        else:
            err_kind = "write_fail"
    except (TypeError, RuntimeError):  # as in _lstat_or_none
        err_kind = "write_fail"
    if err_kind == "bad_path":
        _fail_path()
    if err_kind == "write_fail":
        _fail_write()
    _check_parent_chain(parent)
    st = _lstat_or_none(parent)
    if st is None or stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        _fail_path()


def _safe_open_fd(
    path: os.PathLike[str] | str,
    flags: int,
    mode: int = 0o666,
    *,
    missing_is_enoent: bool = False,
) -> int:
    err_kind: str | None = None
    fd: int | None = None
    try:
        fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, mode)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            err_kind = "bad_path"
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.EISDIR, errno.ENXIO, errno.ENOTDIR):
            err_kind = "bad_path"
        elif missing_is_enoent and fd is None and exc.errno == errno.ENOENT:
            err_kind = "enoent"
        else:
            err_kind = "write_fail"
    except (RecursionError, MemoryError):
        err_kind = "write_fail"
    if err_kind is not None:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if err_kind == "enoent":
            raise FileNotFoundError(errno.ENOENT, "missing") from None
        if err_kind == "bad_path":
            _fail_path()
        _fail_write()
    assert fd is not None
    return fd


def _read_closed_bytes(path: Path, *, missing_ok: bool = False) -> bytes | None:
    err_kind: str | None = None
    opened = False
    in_open = True  # False while the module's own code runs (the opener, the read)

    def _opener(p: str, f: int) -> int:
        nonlocal in_open, opened
        in_open = False
        fd = _safe_open_fd(p, f, missing_is_enoent=missing_ok)
        in_open = True
        opened = True
        return fd

    try:
        with open(path, "rb", opener=_opener) as f:
            in_open = False
            return f.read()
    except FileNotFoundError:
        # "Not found" means an absent file only when the open itself failed.
        if missing_ok and not opened:
            return None
        err_kind = "write_fail"
    except (OSError, RecursionError, MemoryError):
        err_kind = "write_fail"
    except (TypeError, RuntimeError):
        if not in_open:
            raise
        err_kind = "write_fail"  # open() on a checked path: a memory failure that Python renamed
    if err_kind == "write_fail":
        _fail_write()
    return None


def _parse_closed_lines(
    raw: bytes, *, fail_on_resource_error: bool = False
) -> tuple[list[dict[str, Any]], bool]:
    parts: list[bytes] = []
    tail = b""
    split_resource_error = False
    try:
        parts = raw.split(b"\n")
        tail = parts.pop()
    except (RecursionError, MemoryError):
        split_resource_error = True
    if split_resource_error:
        if fail_on_resource_error:
            _fail_write()
        return [], False
    has_open_tail = bool(tail)
    records: list[dict[str, Any]] = []
    for line in parts:
        if _line_exceeds_json_depth(line, _MAX_READ_DEPTH):
            continue
        obj: Any = None
        malformed = False
        resource_error = False
        try:
            obj = json.loads(line.decode("ascii"), parse_constant=_reject_json_const)
        except (ValueError, UnicodeDecodeError):
            malformed = True
        except (RecursionError, MemoryError):
            resource_error = True
        if resource_error:
            if fail_on_resource_error:
                _fail_write()
            continue
        if malformed:
            continue
        accept = False
        step_resource_error = False
        try:
            if isinstance(obj, dict) and not _exceeds_json_depth(obj, _MAX_READ_DEPTH):
                schema = obj.get("schema")
                if (
                    schema == SCHEMA_V2
                    and isinstance(obj.get("code"), str)
                    and obj["code"] in ALL_CODES
                    and isinstance(obj.get("identity"), dict)
                ):
                    accept = True
                elif schema == SCHEMA_V1 and isinstance(obj.get("notice_key"), str):
                    accept = True
        except (RecursionError, MemoryError):
            step_resource_error = True
        if step_resource_error:
            if fail_on_resource_error:
                _fail_write()
            continue
        if accept:
            records.append(obj)
    return records, has_open_tail


def _fsync_file(path: Path) -> None:
    fd = _safe_open_fd(str(path), os.O_RDONLY)
    err_kind: str | None = None
    try:
        os.fsync(fd)
    except OSError:
        err_kind = "write_fail"
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    if err_kind == "write_fail":
        _fail_write()


def _fsync_dir_strict(parent: Path) -> None:
    fd: int | None = None
    err_kind: str | None = None
    try:
        fd = os.open(str(parent), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            err_kind = "bad_path"
        else:
            os.fsync(fd)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.ENXIO):
            err_kind = "bad_path"
        else:
            err_kind = "write_fail"
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
    if err_kind == "bad_path":
        _fail_path()
    if err_kind == "write_fail":
        _fail_write()


def _write_append_and_sync(path: Path, data: bytes) -> None:
    err_kind: str | None = None
    in_open = True  # False while the module's own code runs (the opener, the write)

    def _opener(p: str, f: int) -> int:
        nonlocal in_open
        in_open = False
        fd = _safe_open_fd(p, f)
        in_open = True
        return fd

    try:
        # Unbuffered: a buffer whose write fails after the disk took the line writes it again on close.
        with open(path, "ab", buffering=0, opener=_opener) as f:
            in_open = False
            written = f.write(data)
            if written != len(data):
                err_kind = "write_fail"
            else:
                f.flush()
                os.fsync(f.fileno())
    except OSError:
        err_kind = "write_fail"
    except (TypeError, RuntimeError):
        if not in_open:
            raise
        err_kind = "write_fail"  # open() on a checked path: a memory failure that Python renamed
    if err_kind == "write_fail":
        _fail_write()


def _close_open_tail(path: Path) -> None:
    _write_append_and_sync(path, TORN_CLOSER)


def _append_line(path: Path, line_bytes: bytes) -> None:
    _write_append_and_sync(path, line_bytes)


# The wait for the lock ends (owner 2026-12-24 12:02 PM), as in agents/walk_forward_gate_io.py journal_lock.
LOCK_WAIT_S = 30.0
LOCK_POLL_S = 0.01


def _append_steps(path: Path, notice: ValidatedNotice) -> bool:
    if not isinstance(notice, ValidatedNotice):
        _fail_record()
    _validate_v2_record_dict(notice._data)

    p = _validate_dest_path(path)
    _ensure_parent_dir(p.parent)
    lp = _lock_path(p)
    _check_regular_or_absent(lp)

    lock_fd = _safe_open_fd(str(lp), os.O_RDWR | os.O_CREAT, 0o644)

    locked = False
    try:
        flock_failed = False
        deadline = time.monotonic() + LOCK_WAIT_S
        while not locked and not flock_failed:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except OSError as exc:
                busy = exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES)
                flock_failed = not busy or time.monotonic() >= deadline
            if not locked and not flock_failed:
                time.sleep(LOCK_POLL_S)
        if flock_failed:
            _fail_write()

        st = _check_regular_or_absent(p)
        existed = st is not None
        has_open_tail = False

        if existed:
            assert st is not None
            raw = _read_closed_bytes(p)
            assert raw is not None
            records, has_open_tail = _parse_closed_lines(raw, fail_on_resource_error=True)

            v2_identities: set[str] = set()
            v1_keys: set[str] = set()
            backup_differs_records: dict[tuple[str, str], Any] = {}
            already = False
            rw_already = False
            rw_bad = False
            scan_resource_error = False

            try:
                for obj in records:
                    if obj.get("schema") == SCHEMA_V1:
                        v1_keys.add(obj["notice_key"])
                        continue
                    v2_identities.add(_canonical_json(obj["identity"]))
                    if obj.get("code") == "BACKUP_DIFFERS":
                        tgt = obj.get("target")
                        if (
                            isinstance(tgt, dict)
                            and isinstance(tgt.get("date"), str)
                            and isinstance(tgt.get("session"), str)
                        ):
                            backup_differs_records[(tgt["date"], tgt["session"])] = obj.get("record")

                my_canon_id = _canonical_json(notice._data["identity"])
                already = my_canon_id in v2_identities
                if not already and notice._legacy_v1_key is not None:
                    already = notice._legacy_v1_key in v1_keys

                if not already and notice._data["code"] == "RECORD_WRITTEN":
                    tgt = notice._data["target"]
                    tkey = (tgt["date"], tgt["session"])
                    if tkey not in backup_differs_records:
                        rw_bad = True
                    else:
                        bd_rec = backup_differs_records[tkey]
                        if bd_rec != "NOT_WRITTEN":
                            if _is_valid_record_path_for_target(bd_rec, tgt):
                                rw_already = True
                            else:
                                rw_bad = True
            except (RecursionError, MemoryError):
                scan_resource_error = True

            if scan_resource_error:
                _fail_write()
            if rw_bad:
                _fail_record()
            if already or rw_already:
                _fsync_file(p)
                _fsync_dir_strict(p.parent)
                return False
        else:
            if notice._data["code"] == "RECORD_WRITTEN":
                _fail_record()

        if existed and has_open_tail:
            _close_open_tail(p)

        line_bytes = (_canonical_json(notice._data) + "\n").encode("ascii")
        _append_line(p, line_bytes)

        new_st = _check_regular_or_absent(p)
        if new_st is None:
            _fail_write()
        _fsync_dir_strict(p.parent)
        return True
    finally:
        try:
            if locked:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                os.close(lock_fd)
            except OSError:
                pass


def append_owner_notice(path: Path, notice: ValidatedNotice) -> bool:
    """Append one validated v2 notice line durably under <path>.lock.

    A lock that another process holds for LOCK_WAIT_S seconds is NOTICE_WRITE_FAILED; nothing is written then.
    A memory or stack error at any step is NOTICE_WRITE_FAILED (limits: row B209). After it, whether
    the line was written is unknown, but never twice; the next good call with the same notice settles it.
    """
    result = False
    resource_error = False
    try:
        result = _append_steps(path, notice)
    except (RecursionError, MemoryError):
        resource_error = True
    if resource_error:
        _fail_write()
    return result


def _read_steps(path: Path) -> list[ValidatedNotice]:
    p = _validate_read_path(path)
    raw = _read_closed_bytes(p, missing_ok=True)
    if raw is None:
        return []
    records, _has_open_tail = _parse_closed_lines(raw, fail_on_resource_error=True)
    return [ValidatedNotice._create(obj) for obj in records]


def read_owner_notices(path: Path) -> list[ValidatedNotice]:
    """Return well-formed closed v1 and v2 notices from path, unchanged.

    A memory or stack error at any step is NOTICE_WRITE_FAILED (limits: row B209), never a partial list.
    """
    result: list[ValidatedNotice] = []
    resource_error = False
    try:
        result = _read_steps(path)
    except (RecursionError, MemoryError):
        resource_error = True
    if resource_error:
        _fail_write()
    return result


def _scrub_output_nested(value: Any) -> Any:
    if isinstance(value, dict):
        root: Any = {}
        stack: list[tuple[Any, Any]] = [(value, root)]
    elif isinstance(value, list):
        root = []
        stack = [(value, root)]
    else:
        return copy.deepcopy(value)
    while stack:
        src, dst = stack.pop()
        if isinstance(src, dict):
            for k, v in src.items():
                if _is_dropped_nested_output_key(k):
                    continue
                if isinstance(v, dict):
                    child_d: dict[Any, Any] = {}
                    dst[k] = child_d
                    stack.append((v, child_d))
                elif isinstance(v, list):
                    child_l: list[Any] = []
                    dst[k] = child_l
                    stack.append((v, child_l))
                else:
                    dst[k] = v
        else:
            for item in src:
                if isinstance(item, dict):
                    child_d = {}
                    dst.append(child_d)
                    stack.append((item, child_d))
                elif isinstance(item, list):
                    child_l = []
                    dst.append(child_l)
                    stack.append((item, child_l))
                else:
                    dst.append(item)
    return root


def _label_version_value(value: Any, *, released: bool | None, practice: bool) -> Any:
    if practice is True:
        return _scrub_output_nested(value)
    sl_mod = sys.modules.get("utils.staged_label", _staged_label)
    try:
        return sl_mod.name_for_output(value, released)
    except sl_mod.StagedLabelError:
        raise NoticeValidationError(NOT_A_VERSION_NAME) from None


def notice_for_output(
    notice: ValidatedNotice, *, released: bool | None, practice: bool
) -> SafeNotice:
    """Return a safe new dict for output, masking version ids unless released is True or practice=True."""
    if not isinstance(notice, ValidatedNotice):
        _fail_record()
    if not isinstance(practice, bool):
        _fail_record()
    d = notice._data
    out: SafeNotice = {}

    for key in _OUTPUT_KEPT_SCALARS:
        if key in d:
            out[key] = _scrub_output_nested(d[key])

    for vkey in _OUTPUT_VERSION_KEYS:
        if vkey in d:
            out[vkey] = _label_version_value(d[vkey], released=released, practice=practice)

    if "resolves" in d and isinstance(d["resolves"], dict):
        res_out: dict[str, Any] = {}
        for rk, rv in d["resolves"].items():
            if _is_forbidden_key(rk) or rk == "identity":
                continue
            if rk in _OUTPUT_VERSION_KEYS:
                res_out[rk] = _label_version_value(rv, released=released, practice=practice)
            elif _is_version_id_key(rk):
                continue
            else:
                res_out[rk] = _scrub_output_nested(rv)
        out["resolves"] = res_out

    if "damage" in d and isinstance(d["damage"], dict):
        dmg = d["damage"]
        dmg_out: dict[str, Any] = {}
        if "evidence" in dmg and isinstance(dmg["evidence"], list):
            ev_out: list[dict[str, Any]] = []
            for item in dmg["evidence"]:
                if isinstance(item, dict):
                    ev_out.append(
                        {
                            ek: _scrub_output_nested(ev)
                            for ek, ev in item.items()
                            if ek in _EVIDENCE_OUTPUT_KEYS
                        }
                    )
            dmg_out["evidence"] = ev_out
        if "evidence_cut" in dmg:
            dmg_out["evidence_cut"] = _scrub_output_nested(dmg["evidence_cut"])
        if "evidence_total" in dmg:
            dmg_out["evidence_total"] = _scrub_output_nested(dmg["evidence_total"])
        out["damage"] = dmg_out

    return out

