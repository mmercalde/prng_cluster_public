#!/usr/bin/env python3
"""Synthetic unit tests for utils/owner_notice.py (standalone JSONL v2 notice writer)."""

import sys

sys.dont_write_bytecode = True

import fcntl
import hashlib
import io
import json
import os
import re
import signal
import socket
import stat
import tempfile
import threading
import traceback
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from utils import owner_notice as ON  # noqa: E402
from utils import staged_label as SL  # noqa: E402


V_REL_1 = "daily3-20261222T010203000000Z-abcdef012345"
V_REL_2 = "daily3-20261221T112233000000Z-012345abcdef.json"
V_EVID = "daily3-20261220T040506000000Z-fedcba987654"
V_NOT_NAME = "synthetic-not-a-version-id-99"
ARM_1 = "arm_alpha"
T1 = {"date": "2026-12-22", "session": "midday"}
T2 = {"date": "2026-12-22", "session": "evening"}
T3 = {"date": "2026-12-23", "session": "midday"}
UTC_1 = "2026-12-22T01:02:03.000001Z"
UTC_2 = "2026-12-22T02:03:04.000002Z"
SHA_DS = "a" * 64
SHA_LINE = "b" * 64
SHA_REC = "c" * 64
SHA_OTHER = "d" * 64
SECRET_MARKER = "SECRET_ERR_SENTINEL_999"
SENTINEL_POOL_REASON = "SENTINEL_VAL_777"

SOURCES_DIFF = {
    "official": "row",
    "lottery_net": "differs",
    "lotterycorner": "agrees",
    "lotteryextreme": "no row",
}
SOURCES_NONE = {
    "official": "no row",
    "lottery_net": "not read",
    "lotterycorner": "no row",
    "lotteryextreme": "not read",
}

RETIRED_CODES = (
    "OFFICIAL_DISAGREE",
    "OFFICIAL_OVERDUE",
    "CROSS_CHECK_OVERDUE",
    "PAGE_FAILED",
    "CATCHUP_HELD",
)

EXPECTED_MESSAGES = {
    "SEAL_DAMAGED": (
        "A sealed pool record for this draw is damaged, or its receipt or seal file is lost, "
        "so 'not sealed' cannot be shown. The draw is recorded as seal damaged and is not "
        "counted; its release does not wait for the seal, and once it is released as not "
        "counted it is never counted later (owner 2026-12-10 18:59 and 19:33, 2026-12-19 "
        "answers 1 and 3, row B133)."
    ),
    "SEAL_DAMAGED_AFTER_FINAL_GRADE_HIT": (
        "The sealed pool record for this draw, or its receipt, was damaged AFTER its final "
        "grade (GRADED_HIT) was made while the seal still checked out (the grade line's "
        "line_sha256, grade_key and seal_durable_utc show it). That grade stands and is "
        "counted (owner 2026-12-19 answer 2, row B133)."
    ),
    "SEAL_DAMAGED_AFTER_FINAL_GRADE_MISS": (
        "The sealed pool record for this draw, or its receipt, was damaged AFTER its final "
        "grade (GRADED_MISS) was made while the seal still checked out (the grade line's "
        "line_sha256, grade_key and seal_durable_utc show it). That grade stands and is "
        "counted (owner 2026-12-19 answer 2, row B133)."
    ),
    "SEAL_LOSS_SEEN_COUNT_UNSETTLED": (
        "The sealed pool record for this draw, or its receipt, was found damaged or lost after "
        "a final grade made while the seal still checked out (the damage evidence names that "
        "grade). The release record could not be read on this run, so whether the draw counts "
        "is unsettled; this notice makes no claim about counting. The run that reads the "
        "release record again decides (row B193; owner 2026-12-10 18:59)."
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
    "FLOOR_LOG_NOT_OPEN_PLAIN": "no new draw can be fetched until this file opens",
    "FLOOR_LOG_NOT_OPEN_CHANGED": (
        "no new draw can be fetched until this file opens; the file opens, but it is not the "
        "file that was there"
    ),
    "SEAL_FILE_NOT_OPEN": "no new pool can be sealed until this file opens",
    "FLOOR_LOG_CHANGED_PLAIN": "the file opens, but lines that were there are missing or changed",
    "FLOOR_LOG_CHANGED_BACK": "the old lines are in place again; this still waits for your entry",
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
    "RESOLVED_OPENS_AGAIN": "the file opens again and begins with the bytes its mark remembers",
    "RESOLVED_WRITE_DURABLE": "a line was made durable in this file again",
    "RESOLVED_HANDLED_BY_OWNER": "the owner's entry marks this handled",
    "RESOLVED_STAGE_GOES_ON": "the stage went on",
    "RESOLVED_CLEAR": "VM101 answered CLEAR",
}


def _canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _make_v1_line(code: str, *, state, evidence: list, version_id: str = V_REL_1) -> dict:
    core = {
        "code": code,
        "grading_version_id": version_id,
        "grading_dataset_sha256": SHA_DS,
        "arm_id": ARM_1,
        "target": dict(T1),
        "state": state,
    }
    nkey = hashlib.sha256(_canonical_json(core).encode("ascii")).hexdigest()
    msg_key = "SEAL_DAMAGED_AFTER_FINAL_GRADE_HIT" if code == "SEAL_DAMAGED_AFTER_FINAL_GRADE" else code
    return dict(
        core,
        schema="tfm.e2e.owner_notice.v1",
        damage={"evidence": evidence},
        notice_key=nkey,
        noted_at_utc=UTC_1,
        written_by="grader",
        message=EXPECTED_MESSAGES[msg_key],
    )


def _valid_kwargs_for_code(code: str) -> dict:
    if code == "ERROR_BACKLOG_STATE_UNKNOWN":
        return {
            "file": "receipts.jsonl",
            "fault": "BAD_LINES",
            "bad_lines": [1, 4, 9],
            "seal_shown_by": "sealed_pools.jsonl",
            "seal_shown_keys": [dict(T1)],
            "candidate_version_id": V_REL_1,
            "candidate_keys": [dict(T2)],
        }
    if code == "RELEASE_NOT_READY":
        return {"candidate_version_id": V_REL_1, "arm_id": ARM_1, "target": dict(T1), "state": "PENDING"}
    if code == "PENDING":
        return {"target": dict(T1), "candidate_version_id": V_REL_1, "reason": "PROOF_REPORT_MISSING"}
    if code == "FLOOR_LOG_NOT_OPEN":
        return {
            "file": "logs/floor.jsonl",
            "error_kind": "lock",
            "first_seen_utc": UTC_1,
            "period": 0,
            "opens_but_changed": False,
        }
    if code == "SEAL_FILE_NOT_OPEN":
        return {
            "file": "predictions/sealed_pools.jsonl",
            "error_kind": "missing folder",
            "first_seen_utc": UTC_1,
            "period": 1,
        }
    if code == "FLOOR_LOG_CHANGED":
        return {
            "file": "logs/floor.jsonl",
            "reason": "PREFIX_CHANGED",
            "mark_length": 100,
            "mark_lines": 5,
            "found_length": 90,
            "found_lines": 4,
            "mark_utc": UTC_1,
            "period": 0,
            "old_bytes_back": False,
        }
    if code == "STAGE_WAITS_IMAGE":
        return {"wait_since_utc": UTC_1}
    if code == "IMAGE_WAITS":
        return {"wait_since_utc": UTC_1, "last_answer": "HELD", "period": 0}
    if code == "BACKUP_DIFFERS":
        return {
            "target": dict(T1),
            "sources": dict(SOURCES_DIFF),
            "record": f"diffs/{T1['date']}_{T1['session']}_CONTAINS_UNSEEN.jsonl",
        }
    if code == "RECORD_WRITTEN":
        return {
            "target": dict(T1),
            "record": f"diffs/{T1['date']}_{T1['session']}_CONTAINS_UNSEEN.jsonl",
        }
    if code == "NOTHING_ADDED":
        return {"target": dict(T1), "sources": dict(SOURCES_NONE), "period": 0}
    if code == "SLOT_NEVER_DRAWN":
        return {"target": dict(T1)}
    if code == "RESOLVED":
        return {
            "resolves": {"code": "FLOOR_LOG_NOT_OPEN", "file": "logs/floor.jsonl", "first_seen_utc": UTC_1},
            "reason": "OPENS_AGAIN",
        }
    raise AssertionError(f"unexpected code {code}")


class OwnerNoticeTestBase(unittest.TestCase):
    def _assert_true(self, cond: bool, msg: str) -> None:
        if not cond:
            self.fail(msg)

    def _assert_absent(self, needle: str, haystack: str, *, surface: str, field: str) -> None:
        if needle in haystack:
            self.fail(f"protected value leaked in {surface} ({field})")

    def _assert_present(self, needle: str, haystack: str, *, surface: str, field: str) -> None:
        if needle not in haystack:
            self.fail(f"positive control missing marker in {surface} ({field})")

    def _assert_raises_code(self, exc_type, expected_code: str, fn, *args, case: str, **kwargs):
        try:
            fn(*args, **kwargs)
        except exc_type as exc:
            self._assert_true(getattr(exc, "code", None) == expected_code, f"{case}: wrong .code")
            self._assert_true(exc.args == (expected_code,), f"{case}: wrong .args")
            self._assert_true(str(exc) == expected_code, f"{case}: wrong str(exc)")
            self._assert_true(exc.__cause__ is None, f"{case}: __cause__ is not None")
            self._assert_true(exc.__context__ is None, f"{case}: __context__ is not None")
            self._assert_true(
                exc.__suppress_context__ is True, f"{case}: __suppress_context__ is not True"
            )
            return exc
        except Exception as other:
            self.fail(f"{case}: raised {type(other).__name__} instead of {exc_type.__name__}")
        self.fail(f"{case}: expected {exc_type.__name__} ({expected_code}) but succeeded")


class TestBuildAndValidation(OwnerNoticeTestBase):
    def test_thirteen_buildable_codes_fields_messages_identity_and_dedup(self):
        cases = [
            (
                "ERROR_BACKLOG_STATE_UNKNOWN",
                "k4",
                _valid_kwargs_for_code("ERROR_BACKLOG_STATE_UNKNOWN"),
                EXPECTED_MESSAGES["ERROR_BACKLOG_STATE_UNKNOWN"],
                {
                    "code": "ERROR_BACKLOG_STATE_UNKNOWN",
                    "candidate_version_id": V_REL_1,
                    "file": "receipts.jsonl",
                    "fault": "BAD_LINES",
                    "bad_lines": [1, 4, 9],
                    "bad_lines_total": 3,
                    "seal_shown_by": "sealed_pools.jsonl",
                },
                {"written_by": "watcher", "candidate_keys": []},
            ),
            (
                "RELEASE_NOT_READY",
                "release",
                _valid_kwargs_for_code("RELEASE_NOT_READY"),
                EXPECTED_MESSAGES["RELEASE_NOT_READY"],
                {
                    "code": "RELEASE_NOT_READY",
                    "candidate_version_id": V_REL_1,
                    "arm_id": ARM_1,
                    "target": dict(T1),
                    "state": "PENDING",
                },
                {"written_by": "stage"},
            ),
            (
                "PENDING",
                "release",
                _valid_kwargs_for_code("PENDING"),
                EXPECTED_MESSAGES["PENDING"],
                {"code": "PENDING", "target": dict(T1), "candidate_version_id": V_REL_1},
                {"written_by": "k4", "reason": "NO_PROOF"},
            ),
            (
                "FLOOR_LOG_NOT_OPEN",
                "scraper",
                _valid_kwargs_for_code("FLOOR_LOG_NOT_OPEN"),
                EXPECTED_MESSAGES["FLOOR_LOG_NOT_OPEN_PLAIN"],
                {
                    "code": "FLOOR_LOG_NOT_OPEN",
                    "file": "logs/floor.jsonl",
                    "first_seen_utc": UTC_1,
                    "period": 0,
                },
                {"written_by": "watcher", "error_kind": "read error", "opens_but_changed": True},
            ),
            (
                "SEAL_FILE_NOT_OPEN",
                "grader",
                _valid_kwargs_for_code("SEAL_FILE_NOT_OPEN"),
                EXPECTED_MESSAGES["SEAL_FILE_NOT_OPEN"],
                {
                    "code": "SEAL_FILE_NOT_OPEN",
                    "file": "predictions/sealed_pools.jsonl",
                    "first_seen_utc": UTC_1,
                    "period": 1,
                },
                {"written_by": "release", "error_kind": "WRITE_FAILED"},
            ),
            (
                "FLOOR_LOG_CHANGED",
                "scraper",
                _valid_kwargs_for_code("FLOOR_LOG_CHANGED"),
                EXPECTED_MESSAGES["FLOOR_LOG_CHANGED_PLAIN"],
                {
                    "code": "FLOOR_LOG_CHANGED",
                    "file": "logs/floor.jsonl",
                    "mark_utc": UTC_1,
                    "period": 0,
                },
                {"written_by": "watcher", "old_bytes_back": True, "found_length": 100},
            ),
            (
                "STAGE_WAITS_IMAGE",
                "stage",
                _valid_kwargs_for_code("STAGE_WAITS_IMAGE"),
                EXPECTED_MESSAGES["STAGE_WAITS_IMAGE"],
                {"code": "STAGE_WAITS_IMAGE", "wait_since_utc": UTC_1},
                {"written_by": "watcher"},
            ),
            (
                "IMAGE_WAITS",
                "image_step",
                _valid_kwargs_for_code("IMAGE_WAITS"),
                EXPECTED_MESSAGES["IMAGE_WAITS"],
                {"code": "IMAGE_WAITS", "wait_since_utc": UTC_1, "period": 0},
                {"written_by": "watcher", "last_answer": "UNKNOWN"},
            ),
            (
                "BACKUP_DIFFERS",
                "scraper",
                _valid_kwargs_for_code("BACKUP_DIFFERS"),
                EXPECTED_MESSAGES["BACKUP_DIFFERS"],
                {"code": "BACKUP_DIFFERS", "target": dict(T1)},
                {"written_by": "watcher", "record": "NOT_WRITTEN"},
            ),
            (
                "NOTHING_ADDED",
                "scraper",
                _valid_kwargs_for_code("NOTHING_ADDED"),
                EXPECTED_MESSAGES["NOTHING_ADDED"],
                {"code": "NOTHING_ADDED", "target": dict(T1), "period": 0},
                {"written_by": "watcher", "sources": dict(SOURCES_DIFF)},
            ),
            (
                "SLOT_NEVER_DRAWN",
                "scraper",
                _valid_kwargs_for_code("SLOT_NEVER_DRAWN"),
                EXPECTED_MESSAGES["SLOT_NEVER_DRAWN"],
                {"code": "SLOT_NEVER_DRAWN", "target": dict(T1)},
                {"written_by": "watcher"},
            ),
            (
                "RESOLVED",
                "scraper",
                _valid_kwargs_for_code("RESOLVED"),
                EXPECTED_MESSAGES["RESOLVED_OPENS_AGAIN"],
                {
                    "code": "RESOLVED",
                    "resolves": {
                        "code": "FLOOR_LOG_NOT_OPEN",
                        "file": "logs/floor.jsonl",
                        "first_seen_utc": UTC_1,
                    },
                },
                {"written_by": "watcher", "reason": "WRITE_DURABLE"},
            ),
        ]

        with tempfile.TemporaryDirectory() as td:
            for idx, (code, writer, kwargs, exp_msg, exp_ident, alt) in enumerate(cases):
                path = Path(td) / f"c{idx}" / "owner_notices.jsonl"
                n1 = ON.build_notice(code, written_by=writer, **kwargs)
                self._assert_true(isinstance(n1, ON.ValidatedNotice), f"{code}: not ValidatedNotice")
                self._assert_true(n1["schema"] == "tfm.e2e.owner_notice.v2", f"{code}: schema")
                self._assert_true(n1["code"] == code, f"{code}: code")
                self._assert_true(n1["written_by"] == writer, f"{code}: written_by")
                self._assert_true(n1["message"] == exp_msg, f"{code}: message mismatch")
                self._assert_true(n1["identity"] == exp_ident, f"{code}: identity mismatch")
                self._assert_true(
                    bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z", n1["noted_at_utc"])),
                    f"{code}: noted_at_utc format",
                )
                for k, v in kwargs.items():
                    self._assert_true(n1[k] == v, f"{code}: field {k}")
                self._assert_true(ON.append_owner_notice(path, n1) is True, f"{code}: first write")
                alt_writer = alt.get("written_by", writer)
                alt_kwargs = dict(kwargs)
                for ak, av in alt.items():
                    if ak != "written_by":
                        alt_kwargs[ak] = av
                n2 = ON.build_notice(code, written_by=alt_writer, **alt_kwargs)
                self._assert_true(ON.append_owner_notice(path, n2) is False, f"{code}: second write")

            rw_path = Path(td) / "rw" / "owner_notices.jsonl"
            bd = ON.build_notice(
                "BACKUP_DIFFERS",
                written_by="scraper",
                target=dict(T1),
                sources=dict(SOURCES_DIFF),
                record="NOT_WRITTEN",
            )
            self._assert_true(ON.append_owner_notice(rw_path, bd) is True, "RECORD_WRITTEN prep")
            rw_kw = _valid_kwargs_for_code("RECORD_WRITTEN")
            rw1 = ON.build_notice("RECORD_WRITTEN", written_by="scraper", **rw_kw)
            self._assert_true(rw1["message"] == EXPECTED_MESSAGES["RECORD_WRITTEN"], "RECORD_WRITTEN msg")
            self._assert_true(
                rw1["identity"] == {"code": "RECORD_WRITTEN", "target": dict(T1)},
                "RECORD_WRITTEN identity",
            )
            self._assert_true(ON.append_owner_notice(rw_path, rw1) is True, "RECORD_WRITTEN write 1")
            rw2 = ON.build_notice("RECORD_WRITTEN", written_by="watcher", **rw_kw)
            self._assert_true(ON.append_owner_notice(rw_path, rw2) is False, "RECORD_WRITTEN write 2")

    def test_variant_messages_and_resolved_mappings(self):
        n_changed = ON.build_notice(
            "FLOOR_LOG_NOT_OPEN",
            written_by="scraper",
            file="logs/floor.jsonl",
            error_kind="read error",
            first_seen_utc=UTC_1,
            period=0,
            opens_but_changed=True,
        )
        self._assert_true(
            n_changed["message"] == EXPECTED_MESSAGES["FLOOR_LOG_NOT_OPEN_CHANGED"],
            "FLOOR_LOG_NOT_OPEN opens_but_changed=True message",
        )
        n_back = ON.build_notice(
            "FLOOR_LOG_CHANGED",
            written_by="scraper",
            file="logs/floor.jsonl",
            reason="SHORTER",
            mark_length=10,
            mark_lines=1,
            found_length=10,
            found_lines=1,
            mark_utc=UTC_1,
            period=2,
            old_bytes_back=True,
        )
        self._assert_true(
            n_back["message"] == EXPECTED_MESSAGES["FLOOR_LOG_CHANGED_BACK"],
            "FLOOR_LOG_CHANGED old_bytes_back=True message",
        )
        resolved_cases = [
            (
                {"code": "FLOOR_LOG_NOT_OPEN", "file": "a/b.jsonl", "first_seen_utc": UTC_1},
                "WRITE_DURABLE",
                EXPECTED_MESSAGES["RESOLVED_WRITE_DURABLE"],
            ),
            (
                {"code": "SEAL_FILE_NOT_OPEN", "file": "a/s.jsonl", "first_seen_utc": UTC_1},
                "OPENS_AGAIN",
                EXPECTED_MESSAGES["RESOLVED_OPENS_AGAIN"],
            ),
            (
                {"code": "FLOOR_LOG_CHANGED", "file": "a/b.jsonl", "mark_utc": UTC_1},
                "HANDLED_BY_OWNER",
                EXPECTED_MESSAGES["RESOLVED_HANDLED_BY_OWNER"],
            ),
            (
                {"code": "STAGE_WAITS_IMAGE", "wait_since_utc": UTC_1},
                "STAGE_GOES_ON",
                EXPECTED_MESSAGES["RESOLVED_STAGE_GOES_ON"],
            ),
            ({"code": "IMAGE_WAITS", "wait_since_utc": UTC_1}, "CLEAR", EXPECTED_MESSAGES["RESOLVED_CLEAR"]),
        ]
        for resolves_obj, reason, exp_msg in resolved_cases:
            rn = ON.build_notice("RESOLVED", written_by="watcher", resolves=resolves_obj, reason=reason)
            self._assert_true(rn["message"] == exp_msg, f"RESOLVED {reason} message")

    def test_missing_extra_wrong_type_and_bad_value_for_all_buildable_codes(self):
        buildable = [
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
        ]
        for code in buildable:
            base = _valid_kwargs_for_code(code)
            first_key = next(iter(base))
            missing = dict(base)
            missing.pop(first_key)
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.build_notice,
                code,
                written_by="watcher",
                case=f"{code}: missing {first_key}",
                **missing,
            )
            extra = dict(base, unexpected_extra_field="x")
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.build_notice,
                code,
                written_by="watcher",
                case=f"{code}: extra field",
                **extra,
            )
            wrong_type = dict(base)
            wrong_type[first_key] = 12345 if not isinstance(base[first_key], int) else "not_int"
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.build_notice,
                code,
                written_by="watcher",
                case=f"{code}: wrong type for {first_key}",
                **wrong_type,
            )

        bad_value_cases = [
            ("bad_written_by", "SLOT_NEVER_DRAWN", {"written_by": "unknown", "target": dict(T1)}),
            ("bad_date_cal", "SLOT_NEVER_DRAWN", {"written_by": "scraper", "target": {"date": "2026-02-30", "session": "midday"}}),
            ("bad_session", "SLOT_NEVER_DRAWN", {"written_by": "scraper", "target": {"date": "2026-12-22", "session": "night"}}),
            ("target_extra", "SLOT_NEVER_DRAWN", {"written_by": "scraper", "target": {"date": "2026-12-22", "session": "midday", "combined_index": 1}}),
            ("utc_no_micro", "STAGE_WAITS_IMAGE", {"written_by": "stage", "wait_since_utc": "2026-12-22T01:02:03Z"}),
            ("utc_offset", "STAGE_WAITS_IMAGE", {"written_by": "stage", "wait_since_utc": "2026-12-22T01:02:03.000001+00:00"}),
            ("utc_bad_hour", "STAGE_WAITS_IMAGE", {"written_by": "stage", "wait_since_utc": "2026-12-22T25:02:03.000001Z"}),
            ("period_bool", "IMAGE_WAITS", {"written_by": "image_step", "wait_since_utc": UTC_1, "last_answer": "HELD", "period": True}),
            ("period_neg", "IMAGE_WAITS", {"written_by": "image_step", "wait_since_utc": UTC_1, "last_answer": "HELD", "period": -1}),
            ("image_no_answer", "IMAGE_WAITS", {"written_by": "image_step", "wait_since_utc": UTC_1, "last_answer": "NO_ANSWER", "period": 0}),
            ("ver_too_long", "PENDING", {"written_by": "release", "target": dict(T1), "candidate_version_id": "a" * 129, "reason": "NO_PROOF"}),
            ("ver_bad_char", "PENDING", {"written_by": "release", "target": dict(T1), "candidate_version_id": "bad/ver", "reason": "NO_PROOF"}),
            ("pending_reason", "PENDING", {"written_by": "release", "target": dict(T1), "candidate_version_id": V_REL_1, "reason": "OTHER"}),
            ("arm_whitespace", "RELEASE_NOT_READY", {"written_by": "release", "candidate_version_id": V_REL_1, "arm_id": "   ", "target": dict(T1), "state": "PENDING"}),
            ("rel_state", "RELEASE_NOT_READY", {"written_by": "release", "candidate_version_id": V_REL_1, "arm_id": ARM_1, "target": dict(T1), "state": "GRADED_HIT"}),
            ("file_abs", "FLOOR_LOG_NOT_OPEN", {"written_by": "scraper", "file": "/etc/passwd", "error_kind": "lock", "first_seen_utc": UTC_1, "period": 0, "opens_but_changed": False}),
            ("file_dotdot", "FLOOR_LOG_NOT_OPEN", {"written_by": "scraper", "file": "a/../b", "error_kind": "lock", "first_seen_utc": UTC_1, "period": 0, "opens_but_changed": False}),
            ("file_too_long", "FLOOR_LOG_NOT_OPEN", {"written_by": "scraper", "file": "x" * 256, "error_kind": "lock", "first_seen_utc": UTC_1, "period": 0, "opens_but_changed": False}),
            ("err_kind", "FLOOR_LOG_NOT_OPEN", {"written_by": "scraper", "file": "a.jsonl", "error_kind": "timeout", "first_seen_utc": UTC_1, "period": 0, "opens_but_changed": False}),
            ("seal_extra_changed", "SEAL_FILE_NOT_OPEN", {"written_by": "grader", "file": "a.jsonl", "error_kind": "lock", "first_seen_utc": UTC_1, "period": 0, "opens_but_changed": False}),
            ("changed_reason", "FLOOR_LOG_CHANGED", dict(_valid_kwargs_for_code("FLOOR_LOG_CHANGED"), written_by="scraper", reason="LONGER")),
            ("changed_neg", "FLOOR_LOG_CHANGED", dict(_valid_kwargs_for_code("FLOOR_LOG_CHANGED"), written_by="scraper", mark_length=-1)),
            ("backlog_dir_file", "ERROR_BACKLOG_STATE_UNKNOWN", dict(_valid_kwargs_for_code("ERROR_BACKLOG_STATE_UNKNOWN"), written_by="k4", file="dir/receipts.jsonl")),
            ("backlog_dir_shown", "ERROR_BACKLOG_STATE_UNKNOWN", dict(_valid_kwargs_for_code("ERROR_BACKLOG_STATE_UNKNOWN"), written_by="k4", seal_shown_by="dir/sealed.jsonl")),
            ("backlog_unsorted", "ERROR_BACKLOG_STATE_UNKNOWN", dict(_valid_kwargs_for_code("ERROR_BACKLOG_STATE_UNKNOWN"), written_by="k4", bad_lines=[3, 1])),
            ("backlog_dup", "ERROR_BACKLOG_STATE_UNKNOWN", dict(_valid_kwargs_for_code("ERROR_BACKLOG_STATE_UNKNOWN"), written_by="k4", bad_lines=[2, 2])),
            ("backlog_zero", "ERROR_BACKLOG_STATE_UNKNOWN", dict(_valid_kwargs_for_code("ERROR_BACKLOG_STATE_UNKNOWN"), written_by="k4", bad_lines=[0, 1])),
            ("backlog_bool", "ERROR_BACKLOG_STATE_UNKNOWN", dict(_valid_kwargs_for_code("ERROR_BACKLOG_STATE_UNKNOWN"), written_by="k4", bad_lines=[True])),
            ("sources_missing", "NOTHING_ADDED", {"written_by": "scraper", "target": dict(T1), "sources": {"official": "no row"}, "period": 0}),
            ("sources_word", "NOTHING_ADDED", {"written_by": "scraper", "target": dict(T1), "sources": dict(SOURCES_NONE, official="bad"), "period": 0}),
            ("resolved_with_period", "RESOLVED", {"written_by": "watcher", "resolves": {"code": "FLOOR_LOG_NOT_OPEN", "file": "a.jsonl", "first_seen_utc": UTC_1, "period": 0}, "reason": "OPENS_AGAIN"}),
            ("resolved_wrong_reason", "RESOLVED", {"written_by": "watcher", "resolves": {"code": "FLOOR_LOG_CHANGED", "file": "a.jsonl", "mark_utc": UTC_1}, "reason": "OPENS_AGAIN"}),
            ("resolved_non_resolvable", "RESOLVED", {"written_by": "watcher", "resolves": {"code": "BACKUP_DIFFERS", "target": dict(T1)}, "reason": "CLEAR"}),
        ]
        for label, code, kw in bad_value_cases:
            self._assert_raises_code(
                ON.NoticeValidationError, "NOTICE_BAD_RECORD", ON.build_notice, code, case=f"bad_value:{label}", **kw
            )

    def test_error_first_seal_unknown_refused_until_k4_child_journal(self):
        self._assert_raises_code(
            ON.NoticeValidationError,
            "NOTICE_BAD_RECORD",
            ON.build_notice,
            "ERROR_FIRST_SEAL_UNKNOWN",
            written_by="k4",
            target=dict(T1),
            arm_ids=[ARM_1],
            ledger_lines=[1, 2],
            child_journal="unknown",
            case="ERROR_FIRST_SEAL_UNKNOWN refused",
        )
        self._assert_raises_code(
            ON.NoticeValidationError,
            "NOTICE_BAD_RECORD",
            ON.owner_notice_for_grade,
            {"grading_version_id": V_REL_1, "arm_id": ARM_1, "target": dict(T1), "state": "ERROR_SEAL_DAMAGED"},
            written_by="k4",
            code="ERROR_FIRST_SEAL_UNKNOWN",
            case="ERROR_FIRST_SEAL_UNKNOWN via owner_notice_for_grade",
        )

    def test_retired_codes_refused(self):
        for code in RETIRED_CODES:
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.build_notice,
                code,
                written_by="scraper",
                target=dict(T1),
                case=f"retired:{code}",
            )

    def test_digest_fields_refused(self):
        for key in ("record_sha256", "extra_sha256s", "notice_key", "legacy_notice_key"):
            kw = _valid_kwargs_for_code("SLOT_NEVER_DRAWN")
            kw[key] = SHA_REC
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.build_notice,
                "SLOT_NEVER_DRAWN",
                written_by="scraper",
                case=f"build top-level {key}",
                **kw,
            )

        for dmg_key in ("extra_sha256", "extra_sha256s", "notice_key", "legacy_notice_key"):
            grade_bad_dmg = {
                "grading_version_id": V_REL_1,
                "arm_id": ARM_1,
                "target": dict(T1),
                "state": "ERROR_SEAL_DAMAGED",
                "damage": {"evidence": [{"code": "LINE_UNREADABLE", "ledger_line": 1}], dmg_key: SHA_REC},
            }
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.owner_notice_for_grade,
                grade_bad_dmg,
                written_by="grader",
                code="SEAL_DAMAGED",
                case=f"damage.{dmg_key}",
            )

        for ev_key in ("extra_sha256", "extra_sha256s", "notice_key", "legacy_notice_key"):
            grade_bad_ev = {
                "grading_version_id": V_REL_1,
                "arm_id": ARM_1,
                "target": dict(T1),
                "state": "ERROR_SEAL_DAMAGED",
                "damage": {"evidence": [{"code": "LINE_UNREADABLE", "ledger_line": 1, ev_key: SHA_REC}]},
            }
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.owner_notice_for_grade,
                grade_bad_ev,
                written_by="grader",
                code="SEAL_DAMAGED",
                case=f"evidence.{ev_key}",
            )

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src" / "owner_notices.jsonl"
            dst = Path(td) / "dst" / "owner_notices.jsonl"
            src.parent.mkdir(parents=True, exist_ok=True)
            base_notice = ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target=dict(T1))
            tainted = base_notice.to_dict()
            tainted["bad_sha256"] = SHA_REC
            src.write_text(_canonical_json(tainted) + "\n", encoding="ascii")
            loaded = ON.read_owner_notices(src)
            self._assert_true(len(loaded) == 1, "lenient read should accept v2 tainted line")
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.append_owner_notice,
                dst,
                loaded[0],
                case="append lenient tainted notice",
            )


class TestSealAndGradeNotices(OwnerNoticeTestBase):
    def test_three_seal_codes_from_grades_and_malformed_and_b193_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            g_damaged = {
                "schema": "tfm.e2e.pool_grade.v1",
                "state": "ERROR_SEAL_DAMAGED",
                "reason": SENTINEL_POOL_REASON,
                "in_hit_rate": False,
                "record_sha256": SHA_REC,
                "arm_id": ARM_1,
                "target": {"date": T1["date"], "session": T1["session"], "combined_index": 7},
                "grading_version_id": V_REL_1,
                "grading_dataset_sha256": SHA_DS,
                "ledger_line": 4,
                "line_sha256": SHA_LINE,
                "damage": {
                    "evidence": [
                        {
                            "code": "LINE_NO_RECEIPT",
                            "ledger_line": 4,
                            "line_sha256": SHA_LINE,
                            "file": "sealed_pools.jsonl",
                            "error": "OSError",
                        }
                    ]
                },
            }
            n_dmg = ON.owner_notice_for_grade(g_damaged, written_by="grader", code="SEAL_DAMAGED")
            self._assert_true(n_dmg["message"] == EXPECTED_MESSAGES["SEAL_DAMAGED"], "SEAL_DAMAGED msg")
            self._assert_true(
                n_dmg["identity"]
                == {
                    "code": "SEAL_DAMAGED",
                    "grading_version_id": V_REL_1,
                    "arm_id": ARM_1,
                    "target": dict(T1),
                    "state": "ERROR_SEAL_DAMAGED",
                },
                "SEAL_DAMAGED identity",
            )
            self._assert_true(
                n_dmg["damage"]
                == {
                    "evidence": [
                        {"code": "LINE_NO_RECEIPT", "ledger_line": 4, "file": "sealed_pools.jsonl", "error": "OSError"}
                    ],
                    "evidence_cut": False,
                    "evidence_total": 1,
                },
                "SEAL_DAMAGED copied damage without line_sha256",
            )
            dumped = _canonical_json(n_dmg.to_dict())
            self._assert_absent(SHA_DS, dumped, surface="SEAL_DAMAGED", field="grading_dataset_sha256")
            self._assert_absent(SHA_LINE, dumped, surface="SEAL_DAMAGED", field="line_sha256")
            self._assert_absent(SHA_REC, dumped, surface="SEAL_DAMAGED", field="record_sha256")
            self._assert_absent(SENTINEL_POOL_REASON, dumped, surface="SEAL_DAMAGED", field="reason")

            p1 = Path(td) / "s1" / "owner_notices.jsonl"
            self._assert_true(ON.append_owner_notice(p1, n_dmg) is True, "SEAL_DAMAGED first append")
            n_dmg_rel = ON.owner_notice_for_grade(g_damaged, written_by="release", code="SEAL_DAMAGED")
            self._assert_true(ON.append_owner_notice(p1, n_dmg_rel) is False, "SEAL_DAMAGED second append")

            g_mal = {
                "schema": "tfm.e2e.pool_grade.v1",
                "state": "ERROR_MALFORMED",
                "reason": SENTINEL_POOL_REASON,
                "arm_id": ARM_1,
                "target": {"date": T2["date"], "session": T2["session"], "combined_index": 8},
                "grading_version_id": V_REL_1,
                "grading_dataset_sha256": SHA_DS,
                "ledger_line": 9,
                "line_sha256": SHA_LINE,
            }
            n_mal = ON.owner_notice_for_grade(g_mal, written_by="release", code="SEAL_DAMAGED")
            self._assert_true(n_mal["state"] == "ERROR_MALFORMED", "ERROR_MALFORMED state")
            self._assert_true(
                n_mal["damage"]
                == {"evidence": [{"code": "RECEIPTED_RECORD_MALFORMED", "ledger_line": 9}], "evidence_cut": False, "evidence_total": 1},
                "ERROR_MALFORMED synthesized evidence",
            )
            self._assert_absent(SHA_LINE, _canonical_json(n_mal.to_dict()), surface="ERROR_MALFORMED", field="line_sha256")
            self._assert_true(ON.append_owner_notice(p1, n_mal) is True, "ERROR_MALFORMED write")
            self._assert_true(ON.append_owner_notice(p1, n_mal) is False, "ERROR_MALFORMED dedup")

            for st_val, msg_key in (
                ("GRADED_HIT", "SEAL_DAMAGED_AFTER_FINAL_GRADE_HIT"),
                ("GRADED_MISS", "SEAL_DAMAGED_AFTER_FINAL_GRADE_MISS"),
            ):
                g_after = {
                    "arm_id": ARM_1,
                    "target": dict(T1),
                    "grading_version_id": V_REL_2,
                    "grading_dataset_sha256": SHA_DS,
                    "state": st_val,
                    "damage": {"evidence": [{"code": "PINNED_LINE_LOST", "ledger_line": 2, "line_sha256": SHA_LINE}]},
                }
                n_af = ON.owner_notice_for_grade(g_after, written_by="grader", code="SEAL_DAMAGED_AFTER_FINAL_GRADE")
                self._assert_true(n_af["grading_version_id"] == V_REL_2, f"after-final {st_val} version")
                self._assert_true(n_af["message"] == EXPECTED_MESSAGES[msg_key], f"after-final {st_val} msg")
                p_af = Path(td) / f"af_{st_val}" / "owner_notices.jsonl"
                self._assert_true(ON.append_owner_notice(p_af, n_af) is True, f"after-final {st_val} write")
                self._assert_true(ON.append_owner_notice(p_af, n_af) is False, f"after-final {st_val} dedup")

            g_loss = {
                "arm_id": ARM_1,
                "target": dict(T1),
                "grading_version_id": V_REL_1,
                "grading_dataset_sha256": SHA_DS,
                "state": None,
                "count": "unsettled: the release record cannot be read",
                "damage": {
                    "evidence": [
                        {
                            "code": "MISSING_DISPROVED_BY_CHECKED_GRADE",
                            "ledger_line": 5,
                            "line_sha256": SHA_LINE,
                            "grading_version_id": V_EVID,
                            "grading_dataset_sha256": SHA_OTHER,
                            "state": "GRADED_MISS",
                        },
                        {
                            "code": "CHECKED_GRADE_SEEN",
                            "ledger_line": 6,
                            "line_sha256": SHA_LINE,
                            "grading_version_id": V_REL_2,
                            "grading_dataset_sha256": SHA_OTHER,
                            "state": "GRADED_HIT",
                        },
                    ]
                },
            }
            n_loss = ON.owner_notice_for_grade(g_loss, written_by="grader", code="SEAL_LOSS_SEEN_COUNT_UNSETTLED")
            self._assert_true(n_loss["state"] is None, "loss_seen state must be None")
            self._assert_true("count" not in n_loss, "loss_seen count must not be copied")
            self._assert_true(n_loss["message"] == EXPECTED_MESSAGES["SEAL_LOSS_SEEN_COUNT_UNSETTLED"], "loss_seen msg")
            self._assert_true(
                n_loss["identity"]
                == {
                    "code": "SEAL_LOSS_SEEN_COUNT_UNSETTLED",
                    "grading_version_id": V_REL_1,
                    "arm_id": ARM_1,
                    "target": dict(T1),
                    "state": None,
                },
                "loss_seen identity",
            )
            self._assert_true(
                n_loss["damage"]["evidence"]
                == [
                    {"code": "MISSING_DISPROVED_BY_CHECKED_GRADE", "ledger_line": 5, "state": "GRADED_MISS", "grading_version_id": V_EVID},
                    {"code": "CHECKED_GRADE_SEEN", "ledger_line": 6, "state": "GRADED_HIT", "grading_version_id": V_REL_2},
                ],
                "B193 evidence items fields copied without digests",
            )
            dumped_loss = _canonical_json(n_loss.to_dict())
            self._assert_absent(SHA_DS, dumped_loss, surface="loss_seen", field="grading_dataset_sha256")
            self._assert_absent(SHA_OTHER, dumped_loss, surface="loss_seen", field="ev.grading_dataset_sha256")
            self._assert_absent(SHA_LINE, dumped_loss, surface="loss_seen", field="line_sha256")
            p_loss = Path(td) / "loss" / "owner_notices.jsonl"
            self._assert_true(ON.append_owner_notice(p_loss, n_loss) is True, "loss_seen write")
            self._assert_true(ON.append_owner_notice(p_loss, n_loss) is False, "loss_seen dedup")

            for seal_code in ("SEAL_DAMAGED", "SEAL_DAMAGED_AFTER_FINAL_GRADE", "SEAL_LOSS_SEEN_COUNT_UNSETTLED"):
                self._assert_raises_code(
                    ON.NoticeValidationError,
                    "NOTICE_BAD_RECORD",
                    ON.build_notice,
                    seal_code,
                    written_by="grader",
                    grading_version_id=V_REL_1,
                    arm_id=ARM_1,
                    target=dict(T1),
                    state="ERROR_SEAL_DAMAGED",
                    damage={"evidence": []},
                    case=f"build_notice rejects {seal_code}",
                )

            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.owner_notice_for_grade,
                g_damaged,
                written_by="grader",
                code="PENDING",
                case="owner_notice_for_grade rejects non-seal code",
            )
            g_bad_ev_code = dict(g_damaged, damage={"evidence": [{"code": "NO_SUCH_DMG", "ledger_line": 1}]})
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.owner_notice_for_grade,
                g_bad_ev_code,
                written_by="grader",
                code="SEAL_DAMAGED",
                case="bad evidence code",
            )
            bad_grade_cases = [
                ("missing arm_id", {k: v for k, v in g_damaged.items() if k != "arm_id"}, "SEAL_DAMAGED"),
                ("missing damage on ERROR_SEAL_DAMAGED", {k: v for k, v in g_damaged.items() if k != "damage"}, "SEAL_DAMAGED"),
                ("wrong state on SEAL_DAMAGED", dict(g_damaged, state="GRADED_HIT"), "SEAL_DAMAGED"),
                ("wrong state on after-final", dict(g_damaged, state="ERROR_SEAL_DAMAGED"), "SEAL_DAMAGED_AFTER_FINAL_GRADE"),
                ("non-null state on loss-seen", dict(g_loss, state="ERROR_SEAL_DAMAGED"), "SEAL_LOSS_SEEN_COUNT_UNSETTLED"),
                ("slash in ev.file", dict(g_damaged, damage={"evidence": [{"code": "LINE_UNREADABLE", "file": "dir/a.jsonl"}]}), "SEAL_DAMAGED"),
                ("bad ev.error regex", dict(g_damaged, damage={"evidence": [{"code": "LINE_UNREADABLE", "error": "123Bad"}]}), "SEAL_DAMAGED"),
                ("bad ev.ledger_line 0", dict(g_damaged, damage={"evidence": [{"code": "LINE_UNREADABLE", "ledger_line": 0}]}), "SEAL_DAMAGED"),
            ]
            for label, bad_g, scode in bad_grade_cases:
                self._assert_raises_code(
                    ON.NoticeValidationError,
                    "NOTICE_BAD_RECORD",
                    ON.owner_notice_for_grade,
                    bad_g,
                    written_by="grader",
                    code=scode,
                    case=f"grade validation: {label}",
                )

    def test_b193_evidence_grading_version_id_rules(self):
        def _make_grade(ev_vid):
            return {
                "arm_id": ARM_1,
                "target": dict(T1),
                "grading_version_id": V_REL_1,
                "state": "ERROR_SEAL_DAMAGED",
                "damage": {
                    "evidence": [
                        {
                            "code": "MISSING_DISPROVED_BY_CHECKED_GRADE",
                            "ledger_line": 3,
                            "state": "GRADED_HIT",
                            "grading_version_id": ev_vid,
                            "line_sha256": SHA_LINE,
                            "grading_dataset_sha256": SHA_OTHER,
                        }
                    ]
                },
            }

        n_a = ON.owner_notice_for_grade(_make_grade(V_EVID), written_by="grader", code="SEAL_DAMAGED")
        n_b = ON.owner_notice_for_grade(_make_grade(V_REL_2), written_by="grader", code="SEAL_DAMAGED")
        self._assert_true(
            n_a["damage"]["evidence"][0]["grading_version_id"] == V_EVID,
            "stored item keeps grading_version_id",
        )
        self._assert_true(n_a["identity"] == n_b["identity"], "same identity despite different ev grading_version_id")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "owner_notices.jsonl"
            self._assert_true(ON.append_owner_notice(p, n_a) is True, "first B193 ev write")
            self._assert_true(ON.append_owner_notice(p, n_b) is False, "second B193 ev is already there")

        self._assert_present(V_EVID, _canonical_json(n_a.to_dict()), surface="stored notice", field="ev.grading_version_id")
        for pr in (False, True):
            out = ON.notice_for_output(n_a, released=True, practice=pr)
            out_json = _canonical_json(out)
            self._assert_absent(V_EVID, out_json, surface=f"output(practice={pr})", field="ev.grading_version_id")
            self._assert_absent(V_EVID[-12:], out_json, surface=f"output(practice={pr})", field="ev.hash")
            self._assert_true("grading_version_id" not in out["damage"]["evidence"][0], f"dropped (practice={pr})")

        for bad_vid in ("", "x" * 129, "bad vid", "bad/vid"):
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.owner_notice_for_grade,
                _make_grade(bad_vid),
                written_by="grader",
                code="SEAL_DAMAGED",
                case=f"bad B193 ev grading_version_id ({len(bad_vid)})",
            )


class TestCutListsAndU2Record(OwnerNoticeTestBase):
    def test_cut_lists_1000_and_1001_plus(self):
        kw_1000 = _valid_kwargs_for_code("ERROR_BACKLOG_STATE_UNKNOWN")
        kw_1000["bad_lines"] = list(range(1, 1001))
        n_1000 = ON.build_notice("ERROR_BACKLOG_STATE_UNKNOWN", written_by="k4", **kw_1000)
        self._assert_true(len(n_1000["bad_lines"]) == 1000, "bad_lines 1000 kept")
        self._assert_true(n_1000["bad_lines_cut"] is False, "bad_lines_cut False at 1000")
        self._assert_true(n_1000["bad_lines_total"] == 1000, "bad_lines_total == 1000")

        kw_1005 = _valid_kwargs_for_code("ERROR_BACKLOG_STATE_UNKNOWN")
        kw_1005["bad_lines"] = list(range(1, 1006))
        n_1005_a = ON.build_notice("ERROR_BACKLOG_STATE_UNKNOWN", written_by="k4", **kw_1005)
        n_1005_b = ON.build_notice(
            "ERROR_BACKLOG_STATE_UNKNOWN", written_by="watcher", **dict(kw_1005, candidate_keys=[dict(T3)])
        )
        self._assert_true(n_1005_a["bad_lines"] == list(range(1, 1001)), "bad_lines first 1000 kept")
        self._assert_true(n_1005_a["bad_lines_cut"] is True, "bad_lines_cut True at 1005")
        self._assert_true(n_1005_a["bad_lines_total"] == 1005, "bad_lines_total == 1005")
        self._assert_true("bad_lines_cut" not in n_1005_a["identity"], "bad_lines_cut not in identity")
        self._assert_true(n_1005_a["identity"] == n_1005_b["identity"], "cut backlog notices equal identity")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "owner_notices.jsonl"
            self._assert_true(ON.append_owner_notice(p, n_1005_a) is True, "cut backlog first write")
            self._assert_true(ON.append_owner_notice(p, n_1005_b) is False, "cut backlog second is already there")

        self._assert_raises_code(
            ON.NoticeValidationError,
            "NOTICE_BAD_RECORD",
            ON.build_notice,
            "ERROR_BACKLOG_STATE_UNKNOWN",
            written_by="k4",
            case="bad_lines duplicate after 1000",
            **dict(kw_1005, bad_lines=list(range(1, 1002)) + [1001]),
        )
        self._assert_raises_code(
            ON.NoticeValidationError,
            "NOTICE_BAD_RECORD",
            ON.build_notice,
            "ERROR_BACKLOG_STATE_UNKNOWN",
            written_by="k4",
            case="bad_lines bad type after 1000",
            **dict(kw_1005, bad_lines=list(range(1, 1002)) + ["bad"]),
        )

        for cut_field in ("bad_lines_cut", "bad_lines_total", "ledger_lines_cut", "ledger_lines_total"):
            bad_kw = _valid_kwargs_for_code("ERROR_BACKLOG_STATE_UNKNOWN")
            bad_kw[cut_field] = False if cut_field.endswith("_cut") else 3
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.build_notice,
                "ERROR_BACKLOG_STATE_UNKNOWN",
                written_by="k4",
                case=f"caller supplied {cut_field}",
                **bad_kw,
            )

        ev_1000 = [{"code": "LINE_NO_RECEIPT", "ledger_line": i} for i in range(1, 1001)]
        g_1000 = {
            "arm_id": ARM_1,
            "target": dict(T1),
            "grading_version_id": V_REL_1,
            "state": "ERROR_SEAL_DAMAGED",
            "damage": {"evidence": ev_1000},
        }
        ne_1000 = ON.owner_notice_for_grade(g_1000, written_by="grader", code="SEAL_DAMAGED")
        self._assert_true(len(ne_1000["damage"]["evidence"]) == 1000, "evidence 1000 kept")
        self._assert_true(ne_1000["damage"]["evidence_cut"] is False, "evidence_cut False at 1000")
        self._assert_true(ne_1000["damage"]["evidence_total"] == 1000, "evidence_total == 1000")

        ev_1003 = [{"code": "LINE_NO_RECEIPT", "ledger_line": i} for i in range(1, 1004)]
        ne_1003 = ON.owner_notice_for_grade(
            dict(g_1000, damage={"evidence": ev_1003}), written_by="grader", code="SEAL_DAMAGED"
        )
        self._assert_true(len(ne_1003["damage"]["evidence"]) == 1000, "evidence first 1000 kept")
        self._assert_true(ne_1003["damage"]["evidence"][999]["ledger_line"] == 1000, "evidence order preserved")
        self._assert_true(ne_1003["damage"]["evidence_cut"] is True, "evidence_cut True at 1003")
        self._assert_true(ne_1003["damage"]["evidence_total"] == 1003, "evidence_total == 1003")

        ev_bad_after = ev_1000 + [{"code": "INVALID_CODE_1001", "ledger_line": 1001}]
        self._assert_raises_code(
            ON.NoticeValidationError,
            "NOTICE_BAD_RECORD",
            ON.owner_notice_for_grade,
            dict(g_1000, damage={"evidence": ev_bad_after}),
            written_by="grader",
            code="SEAL_DAMAGED",
            case="bad evidence item after 1000",
        )

        for dmg_cut in ("evidence_cut", "evidence_total"):
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.owner_notice_for_grade,
                dict(g_1000, damage={"evidence": ev_1000[:2], dmg_cut: False}),
                written_by="grader",
                code="SEAL_DAMAGED",
                case=f"caller supplied damage.{dmg_cut}",
            )

    def test_backup_differs_and_record_written_edge_cases(self):
        path_rec = f"diffs/{T1['date']}_{T1['session']}_CONTAINS_UNSEEN.jsonl"
        bare_rec = f"{T1['date']}_{T1['session']}_CONTAINS_UNSEEN.jsonl"

        bd_path = ON.build_notice(
            "BACKUP_DIFFERS", written_by="scraper", target=dict(T1), sources=dict(SOURCES_DIFF), record=path_rec
        )
        bd_bare = ON.build_notice(
            "BACKUP_DIFFERS", written_by="scraper", target=dict(T1), sources=dict(SOURCES_DIFF), record=bare_rec
        )
        bd_not = ON.build_notice(
            "BACKUP_DIFFERS", written_by="scraper", target=dict(T1), sources=dict(SOURCES_DIFF), record="NOT_WRITTEN"
        )
        self._assert_true(bd_path["record"] == path_rec, "BACKUP_DIFFERS path")
        self._assert_true(bd_bare["record"] == bare_rec, "BACKUP_DIFFERS bare path")
        self._assert_true(bd_not["record"] == "NOT_WRITTEN", "BACKUP_DIFFERS NOT_WRITTEN")

        self._assert_raises_code(
            ON.NoticeValidationError,
            "NOTICE_BAD_RECORD",
            ON.build_notice,
            "RECORD_WRITTEN",
            written_by="scraper",
            target=dict(T1),
            record="NOT_WRITTEN",
            case="RECORD_WRITTEN refuses NOT_WRITTEN",
        )
        for bad_rec in (
            f"diffs/{T2['date']}_{T2['session']}_CONTAINS_UNSEEN.jsonl",
            f"diffs/2026-12-21_{T1['session']}_CONTAINS_UNSEEN.jsonl",
            f"/{bare_rec}",
            f"../{bare_rec}",
            f"diffs/{T1['date']}_{T1['session']}_OTHER.jsonl",
        ):
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.build_notice,
                "BACKUP_DIFFERS",
                written_by="scraper",
                target=dict(T1),
                sources=dict(SOURCES_DIFF),
                record=bad_rec,
                case=f"bad BACKUP_DIFFERS record {bad_rec}",
            )
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.build_notice,
                "RECORD_WRITTEN",
                written_by="scraper",
                target=dict(T1),
                record=bad_rec,
                case=f"bad RECORD_WRITTEN record {bad_rec}",
            )

        rw = ON.build_notice("RECORD_WRITTEN", written_by="scraper", target=dict(T1), record=path_rec)
        self._assert_true("resolves" not in rw, "RECORD_WRITTEN has no resolves")
        self._assert_raises_code(
            ON.NoticeValidationError,
            "NOTICE_BAD_RECORD",
            ON.build_notice,
            "RESOLVED",
            written_by="scraper",
            resolves={"code": "RECORD_WRITTEN", "target": dict(T1)},
            reason="CLEAR",
            case="RESOLVED rejects RECORD_WRITTEN",
        )

        with tempfile.TemporaryDirectory() as td:
            p_empty = Path(td) / "empty" / "owner_notices.jsonl"
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.append_owner_notice,
                p_empty,
                rw,
                case="RECORD_WRITTEN without BACKUP_DIFFERS (missing file)",
            )
            self._assert_true(not p_empty.exists(), "missing file not created on refused RECORD_WRITTEN")

            p_other = Path(td) / "other" / "owner_notices.jsonl"
            bd_t2 = ON.build_notice(
                "BACKUP_DIFFERS", written_by="scraper", target=dict(T2), sources=dict(SOURCES_DIFF), record="NOT_WRITTEN"
            )
            self._assert_true(ON.append_owner_notice(p_other, bd_t2) is True, "write T2 BACKUP_DIFFERS")
            before_other = p_other.read_bytes()
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.append_owner_notice,
                p_other,
                rw,
                case="RECORD_WRITTEN without matching target BACKUP_DIFFERS",
            )
            self._assert_true(p_other.read_bytes() == before_other, "bytes unchanged on refused RECORD_WRITTEN")

            p_c1 = Path(td) / "c1" / "owner_notices.jsonl"
            self._assert_true(ON.append_owner_notice(p_c1, bd_path) is True, "BACKUP_DIFFERS with path")
            before_c1 = p_c1.read_bytes()
            self._assert_true(ON.append_owner_notice(p_c1, rw) is False, "RECORD_WRITTEN after path returns False")
            self._assert_true(p_c1.read_bytes() == before_c1, "bytes unchanged after False RECORD_WRITTEN")

            p_c2 = Path(td) / "c2" / "owner_notices.jsonl"
            self._assert_true(ON.append_owner_notice(p_c2, bd_not) is True, "BACKUP_DIFFERS NOT_WRITTEN")
            self._assert_true(ON.append_owner_notice(p_c2, rw) is True, "RECORD_WRITTEN after NOT_WRITTEN True")
            self._assert_true(len(p_c2.read_bytes().splitlines()) == 2, "exactly 2 lines after RECORD_WRITTEN")
            self._assert_true(ON.append_owner_notice(p_c2, rw) is False, "second RECORD_WRITTEN returns False")
            self._assert_true(len(p_c2.read_bytes().splitlines()) == 2, "no third line added")


class TestLegacyAndStorage(OwnerNoticeTestBase):
    def test_v1_lines_readable_unchanged_and_matched_in_memory(self):
        v1_damaged = _make_v1_line(
            "SEAL_DAMAGED",
            state="ERROR_SEAL_DAMAGED",
            evidence=[{"code": "LINE_NO_RECEIPT", "ledger_line": 1, "line_sha256": SHA_LINE}],
        )
        v1_after = _make_v1_line(
            "SEAL_DAMAGED_AFTER_FINAL_GRADE",
            state="GRADED_HIT",
            evidence=[{"code": "PINNED_LINE_LOST", "ledger_line": 2, "line_sha256": SHA_LINE}],
        )
        v1_loss = _make_v1_line(
            "SEAL_LOSS_SEEN_COUNT_UNSETTLED",
            state=None,
            evidence=[
                {
                    "code": "CHECKED_GRADE_SEEN",
                    "ledger_line": 3,
                    "line_sha256": SHA_LINE,
                    "grading_version_id": V_EVID,
                    "grading_dataset_sha256": SHA_OTHER,
                    "state": "GRADED_MISS",
                }
            ],
        )

        b1 = _canonical_json(v1_damaged).encode("ascii")
        b2 = _canonical_json(v1_after).encode("ascii")
        b3 = _canonical_json(v1_loss).encode("ascii")
        b_bad = b"{not-valid-json"
        b_tail = _canonical_json(
            {
                "schema": "tfm.e2e.owner_notice.v2",
                "code": "SLOT_NEVER_DRAWN",
                "identity": {"code": "SLOT_NEVER_DRAWN", "target": T1},
            }
        ).encode("ascii")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "owner_notices.jsonl"
            p.write_bytes(b1 + b"\n" + b2 + b"\n" + b_bad + b"\n" + b3 + b"\n" + b_tail)

            read1 = ON.read_owner_notices(p)
            self._assert_true(len(read1) == 3, "read_owner_notices skips bad line and torn tail")
            self._assert_true(read1[0].to_dict() == v1_damaged, "v1 SEAL_DAMAGED unchanged")
            self._assert_true(read1[1].to_dict() == v1_after, "v1 SEAL_DAMAGED_AFTER_FINAL_GRADE unchanged")
            self._assert_true(read1[2].to_dict() == v1_loss, "v1 SEAL_LOSS_SEEN_COUNT_UNSETTLED unchanged")

            g1 = {
                "arm_id": ARM_1,
                "target": dict(T1),
                "grading_version_id": V_REL_1,
                "grading_dataset_sha256": SHA_DS,
                "state": "ERROR_SEAL_DAMAGED",
                "damage": {"evidence": [{"code": "LINE_NO_RECEIPT", "ledger_line": 1}]},
            }
            g2 = {
                "arm_id": ARM_1,
                "target": dict(T1),
                "grading_version_id": V_REL_1,
                "grading_dataset_sha256": SHA_DS,
                "state": "GRADED_HIT",
                "damage": {"evidence": [{"code": "PINNED_LINE_LOST", "ledger_line": 2}]},
            }
            g3 = {
                "arm_id": ARM_1,
                "target": dict(T1),
                "grading_version_id": V_REL_1,
                "grading_dataset_sha256": SHA_DS,
                "state": None,
                "damage": {
                    "evidence": [
                        {
                            "code": "CHECKED_GRADE_SEEN",
                            "ledger_line": 3,
                            "state": "GRADED_MISS",
                            "grading_version_id": V_EVID,
                        }
                    ]
                },
            }
            before_bytes = p.read_bytes()
            for g, scode in (
                (g1, "SEAL_DAMAGED"),
                (g2, "SEAL_DAMAGED_AFTER_FINAL_GRADE"),
                (g3, "SEAL_LOSS_SEEN_COUNT_UNSETTLED"),
            ):
                nv2 = ON.owner_notice_for_grade(g, written_by="grader", code=scode)
                self._assert_true(ON.append_owner_notice(p, nv2) is False, f"v1 key match {scode}")
            self._assert_true(p.read_bytes() == before_bytes, "bytes unchanged after v1 matches")

            n_new = ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target=dict(T2))
            self._assert_true(ON.append_owner_notice(p, n_new) is True, "append v2 after v1 + torn tail")
            after_bytes = p.read_bytes()
            self._assert_true(
                after_bytes.startswith(before_bytes + b"#TORN-TAIL-CLOSED\n"),
                "earlier bytes intact and torn tail closed before new line",
            )
            read2 = ON.read_owner_notices(p)
            self._assert_true(len(read2) == 4, "3 v1 lines + 1 v2 line")
            self._assert_true(read2[3]["code"] == "SLOT_NEVER_DRAWN", "4th notice is new v2")

    def test_destination_paths_and_missing_folder(self):
        n = ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target=dict(T1))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nested = root / "nested" / "predictions" / "owner_notices.jsonl"
            self._assert_true(ON.append_owner_notice(nested, n) is True, "missing parent created")
            self._assert_true(nested.is_file(), "file created in nested dir")

            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.append_owner_notice,
                root / "other_notices.jsonl",
                n,
                case="wrong filename",
            )

            real_dir = root / "real_dir"
            real_dir.mkdir()
            link_dir = root / "link_dir"
            link_dir.symlink_to(real_dir)
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.append_owner_notice,
                link_dir / "owner_notices.jsonl",
                n,
                case="symlinked parent folder",
            )

            target_file = root / "target.jsonl"
            target_file.write_text("", encoding="ascii")
            sym_dir = root / "sym_file_dir"
            sym_dir.mkdir()
            sym_file = sym_dir / "owner_notices.jsonl"
            sym_file.symlink_to(target_file)
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.append_owner_notice,
                sym_file,
                n,
                case="symlinked file",
            )

            dir_as_file = root / "dir_target" / "owner_notices.jsonl"
            dir_as_file.mkdir(parents=True)
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.append_owner_notice,
                dir_as_file,
                n,
                case="directory as destination file",
            )

            fifo_dir = root / "fifo_dir"
            fifo_dir.mkdir()
            fifo_path = fifo_dir / "owner_notices.jsonl"
            os.mkfifo(fifo_path)
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.append_owner_notice,
                fifo_path,
                n,
                case="FIFO as destination file",
            )

            # Point 6: symlink above parent when parent exists vs missing, plus reader name/symlink rules.
            existing_sub = real_dir / "existing_sub"
            existing_sub.mkdir()
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.append_owner_notice,
                link_dir / "existing_sub" / "owner_notices.jsonl",
                n,
                case="symlink above existing parent on append",
            )
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.read_owner_notices,
                link_dir / "existing_sub" / "owner_notices.jsonl",
                case="symlink above existing parent on read",
            )
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.append_owner_notice,
                link_dir / "missing_a" / "missing_b" / "owner_notices.jsonl",
                n,
                case="symlink above missing parent on append",
            )
            self._assert_true(not (real_dir / "missing_a").exists(), "missing subdir not created under symlink")
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.read_owner_notices,
                link_dir / "missing_a" / "missing_b" / "owner_notices.jsonl",
                case="symlink above missing parent on read",
            )
            dangling_dir = root / "dangling_dir"
            dangling_dir.symlink_to(root / "does_not_exist")
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.append_owner_notice,
                dangling_dir / "missing_sub" / "owner_notices.jsonl",
                n,
                case="dangling symlink above missing parent on append",
            )
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.read_owner_notices,
                dangling_dir / "missing_sub" / "owner_notices.jsonl",
                case="dangling symlink above missing parent on read",
            )

            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.read_owner_notices,
                root / "other_notices.jsonl",
                case="reader wrong filename",
            )
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.read_owner_notices,
                f"{root}/owner_notices.jsonl/",
                case="reader trailing slash",
            )
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.read_owner_notices,
                f"{root}/owner_notices.jsonl/.",
                case="reader trailing dot",
            )
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.read_owner_notices,
                sym_file,
                case="reader symlinked file",
            )
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.read_owner_notices,
                dir_as_file,
                case="reader directory file",
            )
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.read_owner_notices,
                fifo_path,
                case="reader FIFO file",
            )
            sock_dir = root / "sock_dir"
            sock_dir.mkdir()
            sock_path = sock_dir / "owner_notices.jsonl"
            with socket.socket(socket.AF_UNIX) as sock:
                sock.bind(str(sock_path))
                self._assert_raises_code(
                    ON.NoticeValidationError,
                    "NOTICE_BAD_PATH",
                    ON.read_owner_notices,
                    sock_path,
                    case="reader UNIX socket file",
                )
            self._assert_true(
                ON.read_owner_notices(root / "clean_missing" / "sub" / "owner_notices.jsonl") == [],
                "read missing file under clean missing parent returns []",
            )

    def test_failed_folder_sync_and_retry_fsync_before_already_there(self):
        n = ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target=dict(T1))
        real_fsync = os.fsync

        def _is_dir_fd(fd: int) -> bool:
            return stat.S_ISDIR(os.fstat(fd).st_mode)

        def fail_dir_sync(fd):
            if _is_dir_fd(fd):
                raise OSError(f"dir sync fail {SECRET_MARKER}")
            return real_fsync(fd)

        def fail_file_sync(fd):
            if not _is_dir_fd(fd):
                raise OSError(f"file sync fail {SECRET_MARKER}")
            return real_fsync(fd)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a" / "owner_notices.jsonl"
            with mock.patch("os.fsync", side_effect=fail_dir_sync):
                self._assert_raises_code(
                    ON.NoticeWriteError,
                    "NOTICE_WRITE_FAILED",
                    ON.append_owner_notice,
                    p,
                    n,
                    case="failed folder sync on create",
                )
            self._assert_true(p.exists() and p.read_bytes().endswith(b"\n"), "bytes on disk after dir sync failure")

            with mock.patch("os.fsync", side_effect=fail_file_sync):
                self._assert_raises_code(
                    ON.NoticeWriteError,
                    "NOTICE_WRITE_FAILED",
                    ON.append_owner_notice,
                    p,
                    n,
                    case="retry fails when file fsync fails",
                )

            with mock.patch("os.fsync", side_effect=fail_dir_sync):
                self._assert_raises_code(
                    ON.NoticeWriteError,
                    "NOTICE_WRITE_FAILED",
                    ON.append_owner_notice,
                    p,
                    n,
                    case="retry fails when folder fsync fails on already-there call",
                )

            synced_kinds = []

            def trace_fsync(fd):
                synced_kinds.append("dir" if _is_dir_fd(fd) else "file")
                return real_fsync(fd)

            with mock.patch("os.fsync", side_effect=trace_fsync):
                res = ON.append_owner_notice(p, n)
            self._assert_true(res is False, "retry returns False once file and folder synced")
            self._assert_true(synced_kinds == ["file", "dir"], "retry synced file then dir")

            # Point 1: folder is synced on every True or False call, even in the same process.
            synced_repeat = []

            def trace_repeat(fd):
                synced_repeat.append("dir" if _is_dir_fd(fd) else "file")
                return real_fsync(fd)

            with mock.patch("os.fsync", side_effect=trace_repeat):
                res_repeat = ON.append_owner_notice(p, n)
            self._assert_true(res_repeat is False, "repeat call returns False")
            self._assert_true(synced_repeat == ["file", "dir"], "repeat False call syncs file and dir")

            with mock.patch("os.fsync", side_effect=fail_dir_sync):
                self._assert_raises_code(
                    ON.NoticeWriteError,
                    "NOTICE_WRITE_FAILED",
                    ON.append_owner_notice,
                    p,
                    n,
                    case="repeat False fails when folder sync fails",
                )

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "b" / "owner_notices.jsonl"
            n1 = ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target=dict(T1))
            n2 = ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target=dict(T2))
            n3 = ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target=dict(T3))
            synced_first = []

            def trace_first(fd):
                synced_first.append("dir" if _is_dir_fd(fd) else "file")
                return real_fsync(fd)

            with mock.patch("os.fsync", side_effect=trace_first):
                self._assert_true(ON.append_owner_notice(p, n1) is True, "initial write succeeds")
            self._assert_true(synced_first == ["file", "dir"], "initial True syncs file and dir")

            synced_n3 = []

            def trace_n3(fd):
                synced_n3.append("dir" if _is_dir_fd(fd) else "file")
                return real_fsync(fd)

            with mock.patch("os.fsync", side_effect=trace_n3):
                self._assert_true(ON.append_owner_notice(p, n3) is True, "subsequent new write succeeds")
            self._assert_true(synced_n3 == ["file", "dir"], "subsequent True in same process syncs file and dir")

            with mock.patch("os.fsync", side_effect=fail_dir_sync):
                self._assert_raises_code(
                    ON.NoticeWriteError,
                    "NOTICE_WRITE_FAILED",
                    ON.append_owner_notice,
                    p,
                    n2,
                    case="subsequent True fails when folder sync fails",
                )

            with mock.patch("os.fsync", side_effect=fail_file_sync):
                self._assert_raises_code(
                    ON.NoticeWriteError,
                    "NOTICE_WRITE_FAILED",
                    ON.append_owner_notice,
                    p,
                    n2,
                    case="retry of second notice must fsync file before False",
                )

            synced_retry = []

            def trace_retry(fd):
                synced_retry.append("dir" if _is_dir_fd(fd) else "file")
                return real_fsync(fd)

            with mock.patch("os.fsync", side_effect=trace_retry):
                res2 = ON.append_owner_notice(p, n2)
            self._assert_true(res2 is False, "retry returns False after file and dir fsync")
            self._assert_true(synced_retry == ["file", "dir"], "retry fsynced file and dir")

    def test_all_seven_failure_injection_points_and_secret_redaction(self):
        n1 = ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target=dict(T1))
        n2 = ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target=dict(T2))
        real_open = open
        real_fsync = os.fsync

        def _check_secret_absent(err, path: Path, stage: str):
            tb = "".join(traceback.format_exception(type(err), err, err.__traceback__))
            self._assert_absent(SECRET_MARKER, tb, surface=f"traceback({stage})", field="error")
            self._assert_absent(SECRET_MARKER, str(err), surface=f"str(err)({stage})", field="error")
            self._assert_true(err.__cause__ is None, f"{stage}: __cause__ is not None")
            self._assert_true(err.__context__ is None, f"{stage}: __context__ is not None")
            self._assert_absent(
                SECRET_MARKER,
                repr(err.__context__) + str(err.__context__),
                surface=f"context({stage})",
                field="error",
            )
            if path.exists():
                self._assert_absent(
                    SECRET_MARKER,
                    path.read_bytes().decode("ascii", errors="replace"),
                    surface=f"file({stage})",
                    field="bytes",
                )

        # 1. Locking
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "owner_notices.jsonl"
            with mock.patch("fcntl.flock", side_effect=OSError(f"lock {SECRET_MARKER}")):
                err = self._assert_raises_code(
                    ON.NoticeWriteError, "NOTICE_WRITE_FAILED", ON.append_owner_notice, p, n1, case="lock fail"
                )
            _check_secret_absent(err, p, "lock")

        # 2. Reading
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "owner_notices.jsonl"
            p.write_text("", encoding="ascii")

            def open_fail_read(file, mode="r", *args, **kwargs):
                if Path(file) == p and mode == "rb":
                    raise OSError(f"read {SECRET_MARKER}")
                return real_open(file, mode, *args, **kwargs)

            with mock.patch("builtins.open", side_effect=open_fail_read):
                err = self._assert_raises_code(
                    ON.NoticeWriteError, "NOTICE_WRITE_FAILED", ON.append_owner_notice, p, n1, case="read fail"
                )
            _check_secret_absent(err, p, "read")

        # 3. Tail close, 4. Append, 5. Flush
        for fail_mode in ("tail", "append", "flush"):
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "owner_notices.jsonl"
                if fail_mode == "tail":
                    p.write_bytes(b'{"partial":true')

                class FailStream:
                    def __init__(self, inner):
                        self._inner = inner

                    def write(self, data):
                        if fail_mode == "tail" and data == b"#TORN-TAIL-CLOSED\n":
                            raise OSError(f"tail {SECRET_MARKER}")
                        if fail_mode == "append" and data != b"#TORN-TAIL-CLOSED\n":
                            raise OSError(f"append {SECRET_MARKER}")
                        return self._inner.write(data)

                    def flush(self):
                        if fail_mode == "flush":
                            raise OSError(f"flush {SECRET_MARKER}")
                        return self._inner.flush()

                    def fileno(self):
                        return self._inner.fileno()

                    def __enter__(self):
                        return self

                    def __exit__(self, exc_type, exc, tb):
                        return self._inner.__exit__(exc_type, exc, tb)

                def open_wrap(file, mode="r", *args, **kwargs):
                    f = real_open(file, mode, *args, **kwargs)
                    if Path(file) == p and mode == "ab":
                        return FailStream(f)
                    return f

                with mock.patch("builtins.open", side_effect=open_wrap):
                    err = self._assert_raises_code(
                        ON.NoticeWriteError,
                        "NOTICE_WRITE_FAILED",
                        ON.append_owner_notice,
                        p,
                        n1,
                        case=f"{fail_mode} fail",
                    )
                _check_secret_absent(err, p, fail_mode)

        # 6. File sync and 7. Folder sync + sync before True
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "owner_notices.jsonl"

            def fail_file_sync(fd):
                if not stat.S_ISDIR(os.fstat(fd).st_mode):
                    raise OSError(f"fsync_file {SECRET_MARKER}")
                return real_fsync(fd)

            with mock.patch("os.fsync", side_effect=fail_file_sync):
                err = self._assert_raises_code(
                    ON.NoticeWriteError, "NOTICE_WRITE_FAILED", ON.append_owner_notice, p, n1, case="file sync fail"
                )
            _check_secret_absent(err, p, "file_sync")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "owner_notices.jsonl"

            def fail_dir_sync(fd):
                if stat.S_ISDIR(os.fstat(fd).st_mode):
                    raise OSError(f"fsync_dir {SECRET_MARKER}")
                return real_fsync(fd)

            with mock.patch("os.fsync", side_effect=fail_dir_sync):
                err = self._assert_raises_code(
                    ON.NoticeWriteError, "NOTICE_WRITE_FAILED", ON.append_owner_notice, p, n2, case="dir sync fail"
                )
            _check_secret_absent(err, p, "dir_sync")

            events = []

            def trace_sync(fd):
                events.append("dir_sync" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file_sync")
                return real_fsync(fd)

            p2 = Path(td) / "clean" / "owner_notices.jsonl"
            with mock.patch("os.fsync", side_effect=trace_sync):
                res = ON.append_owner_notice(p2, n2)
            self._assert_true(res is True, "clean append returns True")
            self._assert_true(events == ["file_sync", "dir_sync"], "syncs completed before True returned")

    def test_concurrency_torn_tail_periods_episodes_and_resolved_survival(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "owner_notices.jsonl"
            results = []
            barrier = threading.Barrier(8)
            lock = threading.Lock()

            def worker():
                notice = ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target=dict(T1))
                barrier.wait()
                r = ON.append_owner_notice(p, notice)
                with lock:
                    results.append(r)

            threads = [threading.Thread(target=worker) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self._assert_true(results.count(True) == 1, "exactly one thread writes")
            self._assert_true(results.count(False) == 7, "seven threads get False")
            self._assert_true(len(ON.read_owner_notices(p)) == 1, "exactly one notice stored")

            p2 = Path(td) / "tail" / "owner_notices.jsonl"
            n_first = ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target=dict(T1))
            self._assert_true(ON.append_owner_notice(p2, n_first) is True, "first line written")
            first_bytes = p2.read_bytes()
            with open(p2, "ab") as f:
                f.write(b'{"schema":"tfm.e2e.owner_notice.v2","code":"SLOT_NEVER_DRAWN"')

            n_second = ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target=dict(T2))
            self._assert_true(ON.append_owner_notice(p2, n_second) is True, "append closes torn tail")
            all_bytes = p2.read_bytes()
            self._assert_true(all_bytes.startswith(first_bytes), "earlier line bytes preserved")
            self._assert_true(b"#TORN-TAIL-CLOSED\n{" in all_bytes, "torn tail closed before new line")

            p3 = Path(td) / "episodes" / "owner_notices.jsonl"
            items = [
                ON.build_notice(
                    "FLOOR_LOG_NOT_OPEN",
                    written_by="scraper",
                    file="a.jsonl",
                    error_kind="lock",
                    first_seen_utc=UTC_1,
                    period=0,
                    opens_but_changed=False,
                ),
                ON.build_notice(
                    "FLOOR_LOG_NOT_OPEN",
                    written_by="scraper",
                    file="a.jsonl",
                    error_kind="lock",
                    first_seen_utc=UTC_1,
                    period=1,
                    opens_but_changed=False,
                ),
                ON.build_notice(
                    "FLOOR_LOG_NOT_OPEN",
                    written_by="scraper",
                    file="a.jsonl",
                    error_kind="lock",
                    first_seen_utc=UTC_2,
                    period=0,
                    opens_but_changed=False,
                ),
                ON.build_notice(
                    "FLOOR_LOG_NOT_OPEN",
                    written_by="scraper",
                    file="b.jsonl",
                    error_kind="lock",
                    first_seen_utc=UTC_1,
                    period=0,
                    opens_but_changed=False,
                ),
                ON.build_notice(
                    "RESOLVED",
                    written_by="scraper",
                    resolves={"code": "FLOOR_LOG_NOT_OPEN", "file": "a.jsonl", "first_seen_utc": UTC_1},
                    reason="OPENS_AGAIN",
                ),
            ]
            for item in items:
                self._assert_true(ON.append_owner_notice(p3, item) is True, f"append {item['code']}")
            self._assert_true(ON.append_owner_notice(p3, items[-1]) is False, "RESOLVED retry False")
            loaded = ON.read_owner_notices(p3)
            self._assert_true(len(loaded) == 5, "all 5 distinct lines survive")
            self._assert_true(loaded[-1]["code"] == "RESOLVED", "RESOLVED survives")


class TestOutputMasking(OwnerNoticeTestBase):
    def test_output_released_variants_practice_and_v1(self):
        expected_label = SL.staged_label(V_REL_1)
        g = {
            "arm_id": ARM_1,
            "target": dict(T1),
            "grading_version_id": V_REL_1,
            "grading_dataset_sha256": SHA_DS,
            "state": "ERROR_SEAL_DAMAGED",
            "reason": SENTINEL_POOL_REASON,
            "damage": {
                "evidence": [
                    {
                        "code": "MISSING_DISPROVED_BY_CHECKED_GRADE",
                        "ledger_line": 2,
                        "line_sha256": SHA_LINE,
                        "grading_version_id": V_EVID,
                        "grading_dataset_sha256": SHA_OTHER,
                        "state": "GRADED_HIT",
                    }
                ]
            },
        }
        notice = ON.owner_notice_for_grade(g, written_by="grader", code="SEAL_DAMAGED")
        raw_grade_str = _canonical_json(g)
        stored_str = _canonical_json(notice.to_dict())
        self._assert_present(V_REL_1, stored_str, surface="stored", field="grading_version_id")
        self._assert_present(V_EVID, stored_str, surface="stored", field="ev.grading_version_id")
        self._assert_present(SHA_DS, raw_grade_str, surface="raw_grade", field="grading_dataset_sha256")
        self._assert_present(SHA_LINE, raw_grade_str, surface="raw_grade", field="line_sha256")
        self._assert_present(SENTINEL_POOL_REASON, raw_grade_str, surface="raw_grade", field="reason")

        out_true = ON.notice_for_output(notice, released=True, practice=False)
        self._assert_true(isinstance(out_true, dict), "SafeNotice is a dict")
        self._assert_true(out_true["grading_version_id"] == V_REL_1, "released=True shows version name")
        self._assert_true("identity" not in out_true, "identity dropped")
        out_true_s = _canonical_json(out_true)
        self._assert_absent(V_EVID, out_true_s, surface="output(released=True)", field="ev.grading_version_id")
        self._assert_absent(SHA_DS[:16], out_true_s, surface="output(released=True)", field="sha256")
        self._assert_absent(SENTINEL_POOL_REASON, out_true_s, surface="output(released=True)", field="reason")

        for rel_val in (False, None, 1, "yes"):
            out_masked = ON.notice_for_output(notice, released=rel_val, practice=False)
            self._assert_true(out_masked["grading_version_id"] == expected_label, f"released={rel_val!r} label")
            masked_s = _canonical_json(out_masked)
            self._assert_absent(V_REL_1, masked_s, surface=f"output(released={rel_val!r})", field="version_id")
            self._assert_absent(V_REL_1[-12:], masked_s, surface=f"output(released={rel_val!r})", field="hash")
            self._assert_absent(V_EVID, masked_s, surface=f"output(released={rel_val!r})", field="ev.version_id")

        n_non_name = ON.build_notice(
            "RELEASE_NOT_READY",
            written_by="release",
            candidate_version_id=V_NOT_NAME,
            arm_id=ARM_1,
            target=dict(T1),
            state="PENDING",
        )
        with mock.patch("utils.staged_label.name_for_output", side_effect=AssertionError("must not be called")):
            out_pr = ON.notice_for_output(n_non_name, released=False, practice=True)
        self._assert_true(out_pr["candidate_version_id"] == V_NOT_NAME, "practice=True keeps stored id")
        self._assert_true("identity" not in out_pr, "practice=True drops identity")

        v1 = _make_v1_line(
            "SEAL_LOSS_SEEN_COUNT_UNSETTLED",
            state=None,
            evidence=[
                {
                    "code": "CHECKED_GRADE_SEEN",
                    "ledger_line": 2,
                    "line_sha256": SHA_LINE,
                    "grading_version_id": V_EVID,
                    "grading_dataset_sha256": SHA_OTHER,
                    "state": "GRADED_HIT",
                }
            ],
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "owner_notices.jsonl"
            v1_str = _canonical_json(v1)
            self._assert_present(v1["notice_key"], v1_str, surface="v1_line", field="notice_key")
            self._assert_present(SHA_DS, v1_str, surface="v1_line", field="grading_dataset_sha256")
            p.write_text(v1_str + "\n", encoding="ascii")
            loaded = ON.read_owner_notices(p)
            v1_out = ON.notice_for_output(loaded[0], released=False, practice=False)
            v1_out_s = _canonical_json(v1_out)
            self._assert_true(v1_out["grading_version_id"] == expected_label, "v1 version masked")
            self._assert_absent(v1["notice_key"], v1_out_s, surface="v1_output", field="notice_key")
            self._assert_absent(SHA_DS[:16], v1_out_s, surface="v1_output", field="grading_dataset_sha256")
            self._assert_absent(V_EVID, v1_out_s, surface="v1_output", field="ev.grading_version_id")

    def test_not_a_version_name_outputs_nothing_and_leaks_no_traceback_or_handler_error(self):
        n_bad = ON.build_notice(
            "PENDING", written_by="release", target=dict(T1), candidate_version_id=V_NOT_NAME, reason="NO_PROOF"
        )
        outer_secret = "OUTER_HANDLER_SECRET_NAME_888"

        for rel in (False, True):
            buf_out = io.StringIO()
            buf_err = io.StringIO()
            err = None
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                try:
                    raise RuntimeError(f"failed while handling {outer_secret} and {V_NOT_NAME}")
                except RuntimeError:
                    try:
                        ON.notice_for_output(n_bad, released=rel, practice=False)
                    except ON.NoticeValidationError as caught:
                        err = caught

            self._assert_true(err is not None, f"expected NOT_A_VERSION_NAME for released={rel}")
            self._assert_true(err.code == "NOT_A_VERSION_NAME", "error code NOT_A_VERSION_NAME")
            self._assert_true(err.args == ("NOT_A_VERSION_NAME",), "error args")
            self._assert_true(str(err) == "NOT_A_VERSION_NAME", "str(err)")
            self._assert_true(err.__cause__ is None, "__cause__ is None")
            self._assert_true(err.__suppress_context__ is True, "__suppress_context__ is True")
            self._assert_true(buf_out.getvalue() == "", "stdout must be empty")
            self._assert_true(buf_err.getvalue() == "", "stderr must be empty")
            tb = "".join(traceback.format_exception(type(err), err, err.__traceback__))
            self._assert_absent(V_NOT_NAME, tb, surface="traceback", field="candidate_version_id")
            self._assert_absent(outer_secret, tb, surface="traceback", field="outer_handler")
            self._assert_absent("StagedLabelError", tb, surface="traceback", field="staged_label_error")


class TestWrapperAndEdgeContracts(OwnerNoticeTestBase):
    def test_validated_notice_readonly_direct_construction_and_non_notice_inputs(self):
        n = ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target=dict(T1))
        with self.assertRaises(TypeError):
            n["code"] = "OTHER"  # type: ignore[index]
        with self.assertRaises(TypeError):
            ON.ValidatedNotice({"code": "SLOT_NEVER_DRAWN"})
        tgt = n["target"]
        tgt["date"] = "1999-01-01"
        self._assert_true(n["target"] == T1, "mutating returned dict does not mutate ValidatedNotice")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "owner_notices.jsonl"
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.append_owner_notice,
                p,
                {"code": "SLOT_NEVER_DRAWN"},
                case="raw dict rejected by append_owner_notice",
            )
            self._assert_true(ON.read_owner_notices(p) == [], "read_owner_notices on missing file")

        self._assert_raises_code(
            ON.NoticeValidationError,
            "NOTICE_BAD_RECORD",
            ON.notice_for_output,
            {"code": "SLOT_NEVER_DRAWN"},
            released=False,
            practice=False,
            case="raw dict rejected by notice_for_output",
        )
        self._assert_raises_code(
            ON.NoticeValidationError,
            "NOTICE_BAD_RECORD",
            ON.notice_for_output,
            n,
            released=False,
            practice=1,
            case="non-bool practice rejected by notice_for_output",
        )

    def test_lenient_read_first_seal_unknown_and_clock_replacement(self):
        with mock.patch.object(ON, "_utc_now_z", return_value=UTC_2):
            n = ON.build_notice("STAGE_WAITS_IMAGE", written_by="stage", wait_since_utc=UTC_1)
        self._assert_true(n["noted_at_utc"] == UTC_2, "clock replaceable")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "owner_notices.jsonl"
            raw_line = {
                "schema": "tfm.e2e.owner_notice.v2",
                "code": "ERROR_FIRST_SEAL_UNKNOWN",
                "identity": {"code": "ERROR_FIRST_SEAL_UNKNOWN", "target": dict(T1)},
                "noted_at_utc": UTC_1,
                "written_by": "k4",
                "message": "The record cannot show whether the first seal was interrupted or its receipt was lost. The draw is released as not counted; the loop goes on.",
                "target": dict(T1),
                "arm_ids": [ARM_1],
                "ledger_lines": [1, 2],
                "ledger_lines_cut": False,
                "ledger_lines_total": 2,
                "child_journal": "FUTURE_LIST_VALUE",
                "extra_read_field": "kept_on_read",
            }
            p.write_text(_canonical_json(raw_line) + "\n", encoding="ascii")
            loaded = ON.read_owner_notices(p)
            self._assert_true(len(loaded) == 1, "lenient read accepts ERROR_FIRST_SEAL_UNKNOWN")
            self._assert_true(loaded[0]["extra_read_field"] == "kept_on_read", "extra field kept on read")
            out = ON.notice_for_output(loaded[0], released=False, practice=False)
            self._assert_true(loaded[0]["child_journal"] == "FUTURE_LIST_VALUE", "child_journal kept on read")
            self._assert_true("child_journal" not in out, "child_journal not on output until K4 sets its list")
            self._assert_true("extra_read_field" not in out, "extra field dropped on output")
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.append_owner_notice,
                Path(td) / "dst" / "owner_notices.jsonl",
                loaded[0],
                case="ERROR_FIRST_SEAL_UNKNOWN cannot be written",
            )

    def test_no_cause_or_context_on_public_handler_errors(self):
        n = ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target=dict(T1))
        # Handler-caught NOTICE_BAD_RECORD errors carry no __cause__ and no __context__.
        self._assert_raises_code(
            ON.NoticeValidationError,
            "NOTICE_BAD_RECORD",
            ON.build_notice,
            "SLOT_NEVER_DRAWN",
            written_by="scraper",
            target={"date": "2026-02-30", "session": "midday"},
            case="calendar ValueError date",
        )
        self._assert_raises_code(
            ON.NoticeValidationError,
            "NOTICE_BAD_RECORD",
            ON.build_notice,
            "STAGE_WAITS_IMAGE",
            written_by="stage",
            wait_since_utc="2026-12-22T25:02:03.000001Z",
            case="calendar ValueError utc",
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            reg = root / "reg"
            reg.write_text("", encoding="ascii")
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.append_owner_notice,
                reg / "owner_notices.jsonl",
                n,
                case="NotADirectoryError on append",
            )
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_PATH",
                ON.read_owner_notices,
                reg / "owner_notices.jsonl",
                case="NotADirectoryError on read",
            )
            for label, bad_path in (
                ("NUL", f"{root}/a\0b/owner_notices.jsonl"),
                ("surrogate-hi", f"{root}/a\ud800/owner_notices.jsonl"),
                ("surrogate-lo", f"{root}/a\udcff/owner_notices.jsonl"),
            ):
                self._assert_raises_code(
                    ON.NoticeValidationError,
                    "NOTICE_BAD_PATH",
                    ON.append_owner_notice,
                    bad_path,
                    n,
                    case=f"{label} on append",
                )
                self._assert_raises_code(
                    ON.NoticeValidationError,
                    "NOTICE_BAD_PATH",
                    ON.read_owner_notices,
                    bad_path,
                    case=f"{label} on read",
                )

            with mock.patch("os.lstat", side_effect=OSError(f"lstat {SECRET_MARKER}")):
                err_lstat = self._assert_raises_code(
                    ON.NoticeWriteError,
                    "NOTICE_WRITE_FAILED",
                    ON.append_owner_notice,
                    root / "lstat_fail" / "owner_notices.jsonl",
                    n,
                    case="lstat OSError",
                )
            self._assert_absent(SECRET_MARKER, repr(err_lstat.__context__), surface="lstat context", field="error")

            with mock.patch("pathlib.Path.mkdir", side_effect=OSError(f"mkdir {SECRET_MARKER}")):
                err_mkdir = self._assert_raises_code(
                    ON.NoticeWriteError,
                    "NOTICE_WRITE_FAILED",
                    ON.append_owner_notice,
                    root / "mkdir_fail" / "owner_notices.jsonl",
                    n,
                    case="mkdir OSError",
                )
            self._assert_absent(SECRET_MARKER, repr(err_mkdir.__context__), surface="mkdir context", field="error")

        # U0 GAP-1: label error remains in __context__ while __cause__ is None and __suppress_context__ is True.
        n_bad = ON.build_notice(
            "PENDING", written_by="release", target=dict(T1), candidate_version_id=V_NOT_NAME, reason="NO_PROOF"
        )
        caught = None
        try:
            ON.notice_for_output(n_bad, released=False, practice=False)
        except ON.NoticeValidationError as exc:
            caught = exc
        self._assert_true(caught is not None and caught.code == "NOT_A_VERSION_NAME", "expected NOT_A_VERSION_NAME")
        self._assert_true(caught.__cause__ is None, "NOT_A_VERSION_NAME __cause__ is None")
        self._assert_true(caught.__suppress_context__ is True, "NOT_A_VERSION_NAME __suppress_context__ is True")
        self._assert_true(isinstance(caught.__context__, SL.StagedLabelError), "U0 GAP-1 context holds StagedLabelError")

    def test_deep_lines_type_exact_identity_and_nested_output_scrubbing(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "owner_notices.jsonl"
            # F1: line 600 deep that passes json.loads (with valid envelope keys) is skipped on read and append.
            nested_extra = 1
            for _ in range(600):
                nested_extra = [nested_extra]
            deep_v2 = (
                b'{"schema":"tfm.e2e.owner_notice.v2","code":"SLOT_NEVER_DRAWN",'
                b'"identity":{"code":"SLOT_NEVER_DRAWN","target":{"date":"2026-12-22","session":"midday"}},'
                b'"extra":'
                + json.dumps(nested_extra).encode("ascii")
                + b"}\n"
            )
            huge_deep = b"[" * 100000 + b"]" * 100000 + b"\n"
            p.write_bytes(deep_v2 + huge_deep)
            self._assert_true(ON.read_owner_notices(p) == [], "deep malformed lines skipped on read")
            n1 = ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target=dict(T1))
            self._assert_true(ON.append_owner_notice(p, n1) is True, "append succeeds past deep malformed lines")
            loaded = ON.read_owner_notices(p)
            self._assert_true(len(loaded) == 1 and loaded[0]["target"] == T1, "valid line read after deep lines")

            # F6: 1000-deep buildable field and >4300-digit ints rejected at build; 4300-digit accepted.
            deep_obj = {}
            for _ in range(1000):
                deep_obj = {"a": deep_obj}
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.build_notice,
                "SLOT_NEVER_DRAWN",
                written_by="scraper",
                target=deep_obj,
                case="1000-deep target",
            )
            over_4300 = 10 ** 4300
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.build_notice,
                "IMAGE_WAITS",
                written_by="image_step",
                wait_since_utc=UTC_1,
                last_answer="HELD",
                period=over_4300,
                case="4301-digit period",
            )
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.build_notice,
                "ERROR_BACKLOG_STATE_UNKNOWN",
                **dict(_valid_kwargs_for_code("ERROR_BACKLOG_STATE_UNKNOWN"), bad_lines=[over_4300]),
                written_by="k4",
                case="4301-digit bad_lines item",
            )
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.build_notice,
                "FLOOR_LOG_CHANGED",
                **dict(_valid_kwargs_for_code("FLOOR_LOG_CHANGED"), mark_length=over_4300),
                written_by="scraper",
                case="4301-digit mark_length",
            )
            self._assert_raises_code(
                ON.NoticeValidationError,
                "NOTICE_BAD_RECORD",
                ON.owner_notice_for_grade,
                {
                    "arm_id": ARM_1,
                    "target": dict(T1),
                    "grading_version_id": V_REL_1,
                    "state": "ERROR_SEAL_DAMAGED",
                    "damage": {"evidence": [{"code": "LINE_NO_RECEIPT", "ledger_line": over_4300}]},
                },
                written_by="grader",
                code="SEAL_DAMAGED",
                case="4301-digit evidence ledger_line",
            )
            exact_4300 = ON.build_notice(
                "IMAGE_WAITS", written_by="image_step", wait_since_utc=UTC_1, last_answer="HELD", period=10 ** 4299
            )
            self._assert_true(ON.append_owner_notice(Path(td) / "exact4300" / "owner_notices.jsonl", exact_4300) is True, "4300-digit int accepted")

            # F6 + F8: read line with dict written_by or loose numeric identity rejected on append.
            dirty_p = Path(td) / "dirty" / "owner_notices.jsonl"
            dirty_p.parent.mkdir()
            n_wait = ON.build_notice(
                "IMAGE_WAITS", written_by="image_step", wait_since_utc=UTC_1, last_answer="HELD", period=1
            )
            bad_wb = n_wait.to_dict()
            bad_wb["written_by"] = {"caller": "image_step"}
            bad_id_float = n_wait.to_dict()
            bad_id_float["identity"]["period"] = 1.0
            bad_id_bool = n_wait.to_dict()
            bad_id_bool["identity"]["period"] = True
            dirty_p.write_text(
                "\n".join(_canonical_json(x) for x in (bad_wb, bad_id_float, bad_id_bool)) + "\n",
                encoding="ascii",
            )
            dirty_loaded = ON.read_owner_notices(dirty_p)
            self._assert_true(len(dirty_loaded) == 3, "lenient read keeps all three lines")
            for idx, item in enumerate(dirty_loaded):
                self._assert_raises_code(
                    ON.NoticeValidationError,
                    "NOTICE_BAD_RECORD",
                    ON.append_owner_notice,
                    Path(td) / f"dst_{idx}" / "owner_notices.jsonl",
                    item,
                    case=f"dirty append rejected idx={idx}",
                )

            # F5: nested version-id and digest keys in read lines scrubbed on output in both practice modes.
            v1_dirty = _make_v1_line(
                "SEAL_DAMAGED",
                state="ERROR_SEAL_DAMAGED",
                evidence=[{"code": "LINE_NO_RECEIPT", "ledger_line": 1, "file": {"line_sha256": SHA_LINE, "grading_version_id": V_EVID}}],
            )
            n_ready = ON.build_notice(
                "RELEASE_NOT_READY",
                written_by="release",
                candidate_version_id=V_REL_1,
                arm_id=ARM_1,
                target=dict(T1),
                state="PENDING",
            ).to_dict()
            v2_dirty_target = dict(n_ready, target={"candidate_version_id": V_REL_2})
            v2_dirty_resolves = dict(n_ready, resolves={"x": {"candidate_version_id": V_REL_2}})
            f5_p = Path(td) / "f5" / "owner_notices.jsonl"
            f5_p.parent.mkdir()
            f5_p.write_text(
                "\n".join(_canonical_json(x) for x in (v1_dirty, v2_dirty_target, v2_dirty_resolves)) + "\n",
                encoding="ascii",
            )
            for loaded_item in ON.read_owner_notices(f5_p):
                for rel_opt in (False, True):
                    for prac_opt in (False, True):
                        out_s = _canonical_json(ON.notice_for_output(loaded_item, released=rel_opt, practice=prac_opt))
                        self._assert_absent(V_EVID, out_s, surface="F5 output", field="nested v1 ev.file vid")
                        self._assert_absent(V_REL_2, out_s, surface="F5 output", field="nested v2 vid")
                        self._assert_absent(SHA_LINE, out_s, surface="F5 output", field="nested sha256")
                        if not rel_opt and not prac_opt:
                            self._assert_absent(V_REL_1, out_s, surface="F5 output", field="top vid")

            # F7: lock-file FIFO swap after the final pre-open check does not block.
            lock_fifo_p = Path(td) / "lock_fifo" / "owner_notices.jsonl"
            lock_fifo_p.parent.mkdir()
            lock_path = Path(str(lock_fifo_p) + ".lock")
            real_check = ON._check_regular_or_absent
            lock_seen = []

            def swap_lock_fifo(target_path: Path):
                st = real_check(target_path)
                if target_path == lock_path:
                    lock_seen.append(1)
                    if len(lock_seen) == 2:
                        os.mkfifo(lock_path)
                return st

            class _AlarmHang(BaseException):
                pass

            def _on_alarm(*_args):
                raise _AlarmHang

            old_alarm = signal.signal(signal.SIGALRM, _on_alarm)
            signal.alarm(3)
            try:
                with mock.patch.object(ON, "_check_regular_or_absent", side_effect=swap_lock_fifo):
                    self._assert_raises_code(
                        ON.NoticeValidationError,
                        "NOTICE_BAD_PATH",
                        ON.append_owner_notice,
                        lock_fifo_p,
                        n1,
                        case="lock file FIFO TOCTOU",
                    )
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_alarm)

    def test_a1_resource_error_on_good_line_and_bracket_scan_bounds(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "mem" / "owner_notices.jsonl"
            n1 = ON.build_notice("SLOT_NEVER_DRAWN", written_by="scraper", target=dict(T1))
            self._assert_true(ON.append_owner_notice(p, n1) is True, "initial write")
            before = p.read_bytes()
            with mock.patch("json.loads", side_effect=MemoryError):
                err = self._assert_raises_code(
                    ON.NoticeWriteError,
                    "NOTICE_WRITE_FAILED",
                    ON.append_owner_notice,
                    p,
                    n1,
                    case="MemoryError during parse of good line",
                )
            self._assert_true(err.__cause__ is None and err.__context__ is None, "no cause or context")
            self._assert_true(p.read_bytes() == before, "nothing appended on MemoryError")
            self._assert_true(ON.append_owner_notice(p, n1) is False, "lock released after MemoryError")

            # 128 levels (1 outer + 127 nested) read; 129 levels skipped and append goes on.
            raw_tpl = _canonical_json(dict(n1.to_dict(), extra="@"))
            p128 = root / "d128" / "owner_notices.jsonl"
            p128.parent.mkdir()
            p128.write_text(raw_tpl.replace('"@"', "[" * 127 + "]" * 127) + "\n", encoding="ascii")
            self._assert_true(len(ON.read_owner_notices(p128)) == 1, "128-level line read")
            self._assert_true(ON.append_owner_notice(p128, n1) is False, "128-level line deduplicated")

            p129 = root / "d129" / "owner_notices.jsonl"
            p129.parent.mkdir()
            p129.write_text(raw_tpl.replace('"@"', "[" * 128 + "]" * 128) + "\n", encoding="ascii")
            self._assert_true(ON.read_owner_notices(p129) == [], "129-level line skipped on read")
            self._assert_true(ON.append_owner_notice(p129, n1) is True, "append goes on past 129-level line")
            self._assert_true(len(ON.read_owner_notices(p129)) == 1, "new line read after 129-level line")

            # 200 brackets inside JSON string with escaped quotes/backslashes are not over-counted.
            p_str = root / "str_brackets" / "owner_notices.jsonl"
            p_str.parent.mkdir()
            s_val = 'x\\"y\\\\' + ("[" * 200) + ("{" * 200) + '\\"'
            p_str.write_text(_canonical_json(dict(n1.to_dict(), extra=s_val)) + "\n", encoding="ascii")
            self._assert_true(len(ON.read_owner_notices(p_str)) == 1, "brackets inside string not counted")
            self._assert_true(ON.append_owner_notice(p_str, n1) is False, "dedup holds with string brackets")

    def test_a3_nested_version_id_substrings_and_case_scrubbed(self):
        n_pending = ON.build_notice(
            "PENDING",
            written_by="release",
            target=dict(T1),
            candidate_version_id=V_REL_1,
            reason="NO_PROOF",
        ).to_dict()
        n_res = ON.build_notice(
            "RESOLVED",
            written_by="k4",
            resolves={"code": "IMAGE_WAITS", "wait_since_utc": UTC_1},
            reason="CLEAR",
        ).to_dict()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "owner_notices.jsonl"
            for key in ("grading_version_ids", "Grading_Version_Id", "version_id_2", "VERSION_ID"):
                recs = [
                    dict(n_pending, target={key: [V_REL_2]}),
                    dict(n_res, resolves=dict(n_res["resolves"], **{key: V_REL_2})),
                ]
                p.write_text("\n".join(_canonical_json(r) for r in recs) + "\n", encoding="ascii")
                for item in ON.read_owner_notices(p):
                    for rel_opt in (True, False, None):
                        for prac_opt in (False, True):
                            out_s = _canonical_json(
                                ON.notice_for_output(item, released=rel_opt, practice=prac_opt)
                            )
                            self._assert_absent(
                                V_REL_2,
                                out_s,
                                surface=f"output(rel={rel_opt}, prac={prac_opt})",
                                field=key,
                            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
