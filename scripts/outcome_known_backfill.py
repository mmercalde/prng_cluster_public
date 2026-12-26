#!/usr/bin/env python3
"""K4 part 1. Backfill whole dates from release metadata, with a dry run by default."""

import argparse
import fcntl
import json
import os
import re
import stat
import sys
from contextlib import ExitStack, contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import pool_contract as PC
from miner.dataset_authority import DatasetAuthorityError, read_pointer_manifest
from scripts.stage_release import LEGACY_ALIAS_NAME, stream_paths
from scripts.outcome_known_setup import SetupError, validate_recorded_headers

(
    K4_END_NOT_PAST,
    K4_END_NOT_WHOLE_DATE,
    BACKLOG_CLOSED,
    K4_END_AT_OR_AFTER_SEAL,
    ERROR_BACKLOG_STATE_UNKNOWN,
    K4_FRONTIER_UNKNOWN,
    K4_INVALID_ARGUMENT,
    K4_DATE_LIMIT_EXCEEDED,
) = REFUSAL_CODES = (
    "K4_END_NOT_PAST",
    "K4_END_NOT_WHOLE_DATE",
    "BACKLOG_CLOSED",
    "K4_END_AT_OR_AFTER_SEAL",
    "ERROR_BACKLOG_STATE_UNKNOWN",
    "K4_FRONTIER_UNKNOWN",
    "K4_INVALID_ARGUMENT",
    "K4_DATE_LIMIT_EXCEEDED",
)
K4_WRITE_FAILED = "K4_WRITE_FAILED"
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_PACIFIC = ZoneInfo("America/Los_Angeles")
_SETTINGS_PATH = _REPO / "configs" / "outcome_known_backfill_config.json"


class Refusal(Exception):
    def __init__(self, code, reason):
        super().__init__(reason)
        self.code = code


class WriteFailure(Exception):
    """The K1 writer reported an I/O failure after preflight."""


class Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse can echo arbitrary input. Keep diagnostics to option names.
        required = ", ".join(name for name in ("--root", "--to-date", "--sealed-ledger")
                             if name in message) if message.startswith(
                                 "the following arguments are required:") else ""
        reason = f"{required} must be supplied." if required else "The K4 CLI arguments are invalid."
        raise Refusal(K4_INVALID_ARGUMENT, reason)


def _whole_date(value):
    if isinstance(value, str) and _DATE.fullmatch(value):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    return None


def _key_from(obj):
    if isinstance(obj, dict):
        day, session = obj.get("date"), obj.get("session")
        if _whole_date(day) is not None and session in PC.SESSIONS:
            return day, session
    return None


def _closing_line_state(root):
    # Part 2: U7 writes the closing line and U8 provides its reader.
    return "absent"


def _first_seal_state(root, ledger):
    # Part 2: U8 reads retained seal evidence and children.jsonl.
    return "absent"


def _owner_notice_preview():
    # Part 2: U4 supplies the shared owner notice writer.
    return " [owner notice preview]"


def _floor_log_mark(root):
    # Part 2: U4 advances the floor-log mark.
    pass


@contextmanager
def _existing_ledger_lock(ledger):
    """Take the same flock as append_sealed without creating a file on refusal."""
    path = PC.lock_path(ledger)
    with ExitStack() as stack:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            stack.callback(os.close, fd)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise OSError
            if info.st_nlink > 1:
                raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN,
                              "The sealed ledger lock has more than one hard link.")
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError:
            raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN,
                          f"The existing sealed ledger lock {str(path)!r} cannot be acquired.") from None
        yield


def _require_file(path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise OSError


def _ledger_targets(path):
    try:
        _require_file(path)
        targets = []
        for record in _closed_objects(path, ascii_only=False, damaged_seal="sealed ledger"):
            if PC._check_shape(record, "live"):
                raise ValueError
            key = _key_from(record.get("target"))
            if key is None:
                raise ValueError
            targets.append(key)
    except (OSError, ValueError, OverflowError, RecursionError):
        raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN,
                      f"The sealed ledger {str(path)!r} is missing, unreadable or malformed.") from None
    return targets


def _is_known_empty(path, lines):
    """Only a single closed setup header establishes a known-empty file."""
    return len(lines) == 1 and PC.is_setup_header(lines[0][1])


def _closed_objects(path, *, ascii_only=True, damaged_seal=None):
    lines, tail = PC._jsonl_closed_lines(path)
    if tail is not None:
        raise ValueError
    if _is_known_empty(path, lines):
        return
    if not lines:
        raise ValueError
    closer = PC.TORN_CLOSER.removesuffix(b"\n")
    saw_record = False
    for number, line in lines:
        if number == 1 and PC.is_setup_header(line):
            continue
        # The writer appends the suffix directly to an unterminated object line.
        prefix, marker, remainder = line.partition(closer)
        if prefix.startswith(b"{") and prefix.isascii() and marker and not remainder:
            if damaged_seal is not None:
                raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN,
                              f"The {damaged_seal} contains a closed torn seal line.")
            continue
        row = json.loads(line.decode("ascii") if ascii_only else line)
        if not isinstance(row, dict):
            raise ValueError
        saw_record = True
        yield row
    if not saw_record:
        raise ValueError


def _has_receipts(path):
    try:
        _require_file(path)
        for row in _closed_objects(path, damaged_seal="receipts file"):
            digest = row.get("line_sha256")
            number = row.get("ledger_line")
            if (row.get("schema") != PC.SCHEMA_SEAL_RECEIPT
                    or type(number) is not int or number < 1
                    or not isinstance(digest, str) or not PC._SHA_RE.fullmatch(digest)
                    or PC.parse_utc(row.get("durable_utc")) is None):
                raise ValueError
        return bool(PC.read_receipts(path))
    except (OSError, ValueError, OverflowError, RecursionError):
        raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN,
                      f"The receipts file {str(path)!r} is missing, unreadable or malformed.") from None


def _read_floor_log(path):
    try:
        _require_file(path)
        for row in _closed_objects(path):
            if (row.get("schema") != PC.SCHEMA_OUTCOME_KNOWN or _key_from(row) is None
                    or PC.parse_utc(row.get("known_utc")) is None
                    or row.keys() - PC.OUTCOME_KNOWN_FIELDS):
                raise ValueError
            for field in ("source", "run_id"):
                if field in row and (not isinstance(row[field], str) or not row[field]):
                    raise ValueError
        known = PC.OutcomeKnown(path)
        if known.error:
            raise OSError
        return known
    except (OSError, ValueError, OverflowError, RecursionError):
        raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN,
                      f"The floor log {str(path)!r} is missing, unreadable or malformed.") from None


def _unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def _date_limit():
    try:
        settings = json.loads(_SETTINGS_PATH.read_text(encoding="utf-8"),
                              object_pairs_hook=_unique_keys)
        spec = settings["max_backfill_dates"]
        limit, lower, upper = spec["default"], spec["min"], spec["max"]
        if (settings["schema"] != "tfm.k4.config.v1"
                or any(type(value) is not int for value in (limit, lower, upper))
                or not 1 <= lower <= limit <= upper):
            raise ValueError
        return limit
    except (KeyError, OSError, TypeError, ValueError, RecursionError):
        raise Refusal(K4_INVALID_ARGUMENT, "The registered K4 date limit is invalid.") from None


def _frontier_date(path, today, *, lineage=None):
    try:
        _require_file(path)
        manifest = read_pointer_manifest(str(path))
        strict = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
        key = _key_from(manifest.get("last_draw"))
        if (strict != manifest or key is None
                or (lineage is not None and manifest.get("dataset_lineage_id") != lineage)):
            raise ValueError
        frontier = date.fromisoformat(key[0])
        if frontier > today:
            raise Refusal(K4_FRONTIER_UNKNOWN,
                          f"The pointer {str(path)!r} has a last_draw date after today.")
        return frontier
    except (DatasetAuthorityError, OSError, TypeError, ValueError, RecursionError):
        raise Refusal(K4_FRONTIER_UNKNOWN,
                      f"The pointer {str(path)!r} does not have valid manifest metadata.") from None


def _resolve_path(path):
    try:
        return path.resolve()
    except (OSError, RuntimeError, ValueError):
        raise Refusal(K4_INVALID_ARGUMENT, "A K4 input or lock path could not be resolved.") from None


def _check_paths(input_paths, single_link_paths):
    resolved = {_resolve_path(path) for path in input_paths}
    try:
        identities = []
        has_multiple_links = False
        for path in input_paths:
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            identities.append((info.st_dev, info.st_ino))
            if path in single_link_paths and stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
                has_multiple_links = True
        if len(resolved) != len(input_paths) or len(set(identities)) != len(identities):
            raise Refusal(K4_INVALID_ARGUMENT, "The K4 input and lock paths must be distinct.")
        if has_multiple_links:
            raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN,
                          "A K4 data file or floor log lock has more than one hard link.")
    except OSError:
        raise Refusal(K4_INVALID_ARGUMENT, "The K4 input and lock file identities could not be read.") from None


def _check_floor_lock(path):
    try:
        _require_file(path)
        if not os.access(path, os.R_OK | os.W_OK):
            raise OSError
    except FileNotFoundError:
        # The K1 writer creates the lock on first use.
        return
    except OSError:
        raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN,
                      f"The floor log lock {str(path)!r} is not a readable and writable regular file.") from None


def _check_seam(state, subject):
    if state == "closed":
        raise Refusal(BACKLOG_CLOSED, f"The backlog is closed according to {subject}.")
    if state != "absent":
        raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN, f"The backlog state from {subject} is unknown.")


def _check_setup_record(root):
    try:
        validate_recorded_headers(root)
    except SetupError as exc:
        raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN, str(exc)) from None


def _seal_snapshot_file(path, *, optional=False):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                return stream.read()
    except FileNotFoundError:
        return b""
    except OSError:
        pass
    return None if optional else b""


def _closed_grade_rows(raw):
    """Apply the grader's physical-line and byte-hash repair markers."""
    *lines, tail = raw.split(b"\n")
    if tail:
        raise ValueError("open grade tail")
    rows, bad = [], {}
    for number, line in enumerate(lines, 1):
        try:
            row = PC._seal_strict_object(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            bad[number] = PC.sha256_bytes(line)
            continue
        if row.get("schema") == PC.SCHEMA_GRADE_TORN:
            repaired = row.get("torn_line")
            digest = row.get("torn_line_sha256")
            if type(repaired) is not int or not PC._seal_digest(digest) or bad.get(repaired) != digest:
                raise ValueError("grade repair does not name a torn line")
            del bad[repaired]
        else:
            rows.append((number, line, row))
    if bad:
        raise ValueError("unrepaired grade line")
    return rows


_RECEIPT_STATES = {PC.GRADED_HIT, PC.GRADED_MISS, PC.ERROR_NOT_FROZEN, PC.SUPERSEDED}


def _cut_notice_blocks(tail, stream_id):
    from utils import owner_notice  # here, not above: utils/__init__.py needs numpy
    if not tail.startswith(b"{") or not tail.isascii():
        return True
    if tail.startswith(b'{"arm_id"') or b'{"arm_id"'.startswith(tail):
        return True
    for field, value, quote in re.findall(rb'"(code|stream_id)"\s*:\s*"((?:[^"\\]|\\.)*)("|$)', tail):
        name = json.loads(b'"' + value + b'"')
        if field == b"code" and (name in owner_notice.SEAL_CODES or (
                not quote and name and any(code.startswith(name) for code in owner_notice.SEAL_CODES))):
            return True
        if field == b"stream_id" and name == stream_id:
            return True
    return (re.search(rb'"(?:ledger_line|line_sha256|record_sha256)"\s*:', tail) is not None
            or b"sealed_pools.jsonl" in tail or b"sealed_pools.receipts.jsonl" in tail)


def _sibling_seal_evidence(paths, stream_id, *, interrupted=None, ledger=b""):
    """Return the first unreadable record or independent evidence against opening."""
    from utils import owner_notice  # here, not above: utils/__init__.py needs numpy

    cuts = {}
    pools, _ = PC._seal_closed_rows(ledger if interrupted else b"", header=True, cuts=cuts)
    indexed = {(n, PC.sha256_bytes(raw)): row for n, raw, row in pools}
    indexed.update(((n, PC.sha256_bytes(raw)), None)
                   for n, variants in cuts.items() for raw in variants)

    def names_pool(number, digest):
        return type(number) is int and PC._seal_digest(digest) and (number, digest) in indexed

    def grade_blocks(row):
        state = row.get("state")
        if (state not in PC.STATES or state in _RECEIPT_STATES or PC.is_loss_seen_line(row)
                or row.get("first_for_key") is True or row.get("seal_durable_utc") is not None):
            return True
        number, digest = row.get("ledger_line"), row.get("line_sha256")
        if state == PC.ERROR_MISSING:
            return (number is not None or digest is not None
                    or _key_from(row.get("target")) is None)
        if state == PC.ERROR_SEAL_DAMAGED:
            damage = row.get("damage")
            refs = damage.get("evidence") if isinstance(damage, dict) else None
            if (number is not None or digest is not None or _key_from(row.get("target")) is None
                    or not isinstance(refs, list) or not refs):
                return True
        else:
            refs = [row]
        for ref in refs:
            if not isinstance(ref, dict) or not names_pool(ref.get("ledger_line"), ref.get("line_sha256")):
                return True
            pool = indexed[ref["ledger_line"], ref["line_sha256"]]
            if state == PC.ERROR_SEAL_DAMAGED:
                code = PC.DMG_LINE_UNREADABLE if pool is None else PC.DMG_LINE_NO_RECEIPT
                if ref.get("code") != code:
                    return True
                if pool is None:
                    continue
            if pool is None:
                if state != PC.ERROR_MALFORMED or row.get("arm_id") is not None:
                    return True
            elif (row.get("arm_id") != pool["arm_id"]
                  or _key_from(row.get("target")) != _key_from(pool["target"])):
                return True
        return False

    def release_blocks(row):
        refs = row.get("grade_refs")
        if row.get("phase") not in PC.RELEASE_HOLD_PHASES or not isinstance(refs, list) or not refs:
            return True
        for ref in refs:
            state, key = (ref.get("state"), ref.get("grade_key")) if isinstance(ref, dict) else (None, None)
            if state not in PC.STATES or state in _RECEIPT_STATES or not isinstance(key, list) or not key:
                return True
            if not PC._seal_digest(key[-1]) or (row.get("sha256") is not None and key[-1] != row["sha256"]):
                return True
            if key[0] == "line" and len(key) == 4:
                if state == PC.ERROR_MISSING or not names_pool(*key[1:3]):
                    return True
                pool = indexed.get((key[1], key[2]))
                if pool is not None and ref.get("arm_id") != pool["arm_id"]:
                    return True
            elif key[0] == "missing" and len(key) == 5:
                if key[1] != ref.get("arm_id") or not PC.valid_target(*key[2:4]):
                    return True
                if state == PC.ERROR_MISSING:
                    continue
                # A target-only damage reference carries no digest. Cuts may
                # affect any draw, whereas whole pools identify a draw and arm.
                if state != PC.ERROR_SEAL_DAMAGED or (not cuts and not any(
                        (pool["arm_id"], *_key_from(pool["target"])) == tuple(key[1:4])
                        for _, _, pool in pools)):
                    return True
            else:
                return True
        return PC._release_line_evidence(row) or any(
            not isinstance(item, dict) or item.get("state") not in PC.STATES
            or item["state"] in _RECEIPT_STATES | {PC.ERROR_VALUE, PC.ABSTAINED}
            for item in row.get("not_counted", []))

    schemas = {"grades": (PC.SCHEMA_GRADE,),
               "notices": (owner_notice.SCHEMA_V1, owner_notice.SCHEMA_V2),
               "release": (PC.SCHEMA_RELEASE_RECORD,)}
    for name, allowed in schemas.items():
        raw = _seal_snapshot_file(paths[name], optional=True)
        if raw == b"":
            continue
        if raw is None:
            return name
        try:
            if name == "grades":
                rows = _closed_grade_rows(raw)
            else:
                if name == "notices" and not raw.endswith(b"\n"):
                    closed, newline, tail = raw.rpartition(b"\n")
                    if _cut_notice_blocks(tail, stream_id):
                        return name
                    raw = closed + newline
                    if not raw:
                        continue
                rows, fault = PC._seal_closed_rows(raw, floor=True)
                if fault:
                    return name
                # A writer can close a line that lost only its final newline.
                for number, line in enumerate(raw.split(b"\n")[:-1], 1):
                    if line.endswith(PC.TORN_CLOSER[:-1]):
                        prefix = line.removesuffix(PC.TORN_CLOSER[:-1])
                        try:
                            rows.append((number, prefix, PC._seal_strict_object(prefix)))
                        except (json.JSONDecodeError, UnicodeDecodeError):
                            pass
            for number, line, row in rows:
                if number == 1 and PC.is_setup_header(line):
                    continue
                if row.get("schema") not in allowed:
                    return name
                if name == "grades" and grade_blocks(row):
                    return name
                if name == "notices":
                    code = row.get("code")
                    if not isinstance(code, str) or (code in owner_notice.SEAL_CODES
                            and (row["schema"] != owner_notice.SCHEMA_V1
                                 or code != PC.NOTICE_SEAL_DAMAGED or grade_blocks(row))):
                        return name
                if name == "release":
                    stream = row.get("stream_id")
                    if not isinstance(stream, str) or not stream or (stream == stream_id and release_blocks(row)):
                        return name
        except (ValueError, TypeError, RecursionError):
            return name
    return None


def _first_seal_decision(context, paths, ledger, attempt_reader):
    binding = context.binding
    if (not isinstance(binding, PC.FirstSealBinding)
            or binding.workspace != paths["root"] or binding.role != "practice"
            or not isinstance(binding.stream_id, str) or not binding.stream_id
            or not isinstance(binding.lineage, str) or not binding.lineage):
        raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN, "The first-seal stream binding is invalid.")
    if attempt_reader is None:
        raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN, "The first-seal attempt reader is missing.")
    try:
        reference = {"attempt": attempt_reader()}
    except Exception:
        reference = {}
    ledger_bytes = _seal_snapshot_file(ledger)
    choice = PC.classify_first_seal(
        context, ledger=ledger_bytes,
        receipts=_seal_snapshot_file(PC.receipts_path(ledger)),
        floor=_seal_snapshot_file(paths["known"]),
        **reference,
    )
    if choice.backlog == "closed":
        return choice
    if not reference:
        raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN,
                      "The first-seal cycle reference cannot be read.")
    if reference and "attempt_binding_missing" in choice.faults:
        raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN, "The first-seal attempt binding is missing.")
    if "attempt_binding_mismatch" in choice.faults:
        raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN,
                      "The first-seal attempt binding contradicts the stream binding.")
    for fault, field in (("attempt_arms", "arms"), ("attempt_journal", "journal")):
        if fault in choice.faults:
            raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN, f"The first-seal attempt {field} is invalid.")
    if choice.backlog == "open":
        sibling = _sibling_seal_evidence(paths, binding.stream_id, ledger=ledger_bytes,
                                         interrupted=choice.finding == "interrupted")
        if sibling:
            raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN,
                          f"The {sibling} file shows prior seal evidence or cannot be read.")
    return choice


def _run(args, paths, ledger, clock, *, first_seal_context=None, first_seal_attempt=None):
    root, log = paths["root"], paths["known"]
    if first_seal_context is not None and not isinstance(first_seal_context, PC.FirstSealContext):
        raise Refusal(K4_INVALID_ARGUMENT, "The first-seal context is invalid.")
    enabled = first_seal_context is not None and first_seal_context.enabled
    if type(enabled) is not bool:
        raise Refusal(K4_INVALID_ARGUMENT, "First-seal enabled must be a boolean.")
    if not enabled:
        _check_seam(_closing_line_state(root), f"the closing line for {str(root)!r}")
    receipts = PC.receipts_path(ledger)
    end = _whole_date(args.to_date)
    if end is None:
        raise Refusal(K4_END_NOT_WHOLE_DATE, "--to-date must be a whole date in YYYY-MM-DD format.")
    now = clock()
    if now.utcoffset() is None:
        raise Refusal(K4_INVALID_ARGUMENT, "The K4 clock must supply a time zone.")
    today = now.astimezone(_PACIFIC).date()
    if end >= today:
        raise Refusal(K4_END_NOT_PAST, "--to-date must be before today in America/Los_Angeles.")
    run_id = now.astimezone(timezone.utc).isoformat() if args.run_id is None else args.run_id
    if not run_id:
        raise Refusal(K4_INVALID_ARGUMENT, "--run-id must be nonempty.")

    if enabled:
        choice = _first_seal_decision(first_seal_context, paths, ledger, first_seal_attempt)
        state = "absent" if choice.backlog == "open" else choice.backlog
        _check_seam(state, "stream-bound first-seal evidence")
        targets, known = choice.ledger_targets, choice.known
    else:
        _check_seam(_first_seal_state(root, ledger), f"first-seal evidence for {str(ledger)!r}")
        targets = _ledger_targets(ledger)
        if _has_receipts(receipts):
            raise Refusal(BACKLOG_CLOSED, f"The receipts file {str(receipts)!r} contains a seal receipt.")
    if targets and end >= date.fromisoformat(min(targets)[0]):
        raise Refusal(K4_END_AT_OR_AFTER_SEAL,
                      f"--to-date reaches a target date in the sealed ledger {str(ledger)!r}.")
    _check_floor_lock(PC.lock_path(log))
    if enabled:
        frontier = _frontier_date(paths["current"], today, lineage=first_seal_context.binding.lineage)
    else:
        known = _read_floor_log(log)
        frontier = _frontier_date(paths["current"], today)
    if (end - frontier).days > _date_limit():
        raise Refusal(K4_DATE_LIMIT_EXCEEDED, "The requested date range exceeds the K4 date limit.")

    result = []
    for ordinal in range(frontier.toordinal() + 1, end.toordinal() + 1):
        day = date.fromordinal(ordinal).isoformat()
        keys = [(day, session) for session in PC.SESSIONS]
        if args.write:
            # Give K1 the full batch so retries fsync even when its prior lines are visible.
            try:
                result.extend(PC.append_outcome_known(log, keys, f"{day}T00:00:00Z",
                                                      source="backfill_floor", run_id=run_id))
            except OSError:
                raise WriteFailure(
                    f"A write to floor log {str(log)!r} failed and may have reached disk."
                ) from None
        else:
            result.extend(key for key in keys if known.known(key) is None)
    if args.write:
        _floor_log_mark(root)
    return result


def main(argv=None, *, clock=lambda: datetime.now(timezone.utc),
         first_seal_context=None, first_seal_attempt=None):
    """The enabled caller supplies a verified context and a callable attempt reader.

    The reader supplies all Step 6 starts in every cycle that could write this
    stream, with verified stream, lineage, draw, journal, child and argv digest.
    Supply a tuple of FirstSealAttempt references, or None for verified absence.
    Step 6 must write first_seal_binding, and the caller must supply draw-specific
    entry close times and setup headers for ledger, receipts and floor. Restore
    the enabled closing-line check and use the snapshot and sibling checks together.
    Refuse both closed and unknown. Persist the unknown notice through a writer
    that accepts its code. Resolve the practice-stream restriction and the item 6
    bootstrap and backlog release lines before enabling that caller. The release
    caller takes stage, grade and ledger locks in that order, even when the
    ledger file does not exist, and holds them through the pointer move and
    the sync of its directory. Integrate the sibling reader without a circular import.
    Under the held ledger lock, call `_first_seal_decision` and `_sibling_seal_evidence`
    directly because `main()` takes the same lock again and would wait for itself.
    """
    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--to-date", required=True)
    parser.add_argument("--sealed-ledger", required=True, type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--run-id")
    try:
        args = parser.parse_args(argv)
        paths = stream_paths(_resolve_path(args.root))
        ledger = args.sealed_ledger.absolute()
        root, log = paths["root"], paths["known"]
        if (not root.is_dir() or root == _REPO or root in _REPO.parents
                or (root / LEGACY_ALIAS_NAME).exists() or log.parent.is_symlink()):
            raise Refusal(K4_INVALID_ARGUMENT, f"The stream root {str(root)!r} is not eligible for K4.")
        if (isinstance(first_seal_context, PC.FirstSealContext)
                and first_seal_context.enabled is True and ledger.is_symlink()):
            raise Refusal(ERROR_BACKLOG_STATE_UNKNOWN, "The sealed ledger path is a symbolic link.")
        ledger_location = _resolve_path(ledger)
        if ledger_location != log.parent / "sealed_pools.jsonl":
            raise Refusal(K4_INVALID_ARGUMENT,
                          "--sealed-ledger must resolve to predictions/sealed_pools.jsonl under --root.")
        data_paths = (log, ledger, PC.receipts_path(ledger))
        single_link_paths = (*data_paths, PC.lock_path(log))
        with ExitStack() as stack:
            try:
                _check_paths((paths["current"], PC.lock_path(ledger), *single_link_paths),
                             single_link_paths)
                stack.enter_context(_existing_ledger_lock(ledger))
            except Refusal:
                # A missing setup lock must be reported alongside other damaged members.
                _check_setup_record(root)
                raise
            _check_setup_record(root)
            result = _run(args, paths, ledger, clock, first_seal_context=first_seal_context,
                          first_seal_attempt=first_seal_attempt)
    except Refusal as exc:
        notice = _owner_notice_preview() if exc.code == ERROR_BACKLOG_STATE_UNKNOWN else ""
        print(f"{exc.code}{notice} {exc}", file=sys.stderr)
        return 2
    except WriteFailure as exc:
        print(f"{K4_WRITE_FAILED} {exc}", file=sys.stderr)
        return 1

    first = " ".join(result[0]) if result else "-"
    last = " ".join(result[-1]) if result else "-"
    mode = "WRITE" if args.write else "DRY RUN"
    print(f"{mode} count={len(result)} first={first} last={last} log={str(paths['known'])!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
