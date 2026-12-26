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


def _frontier_date(path, today):
    try:
        _require_file(path)
        manifest = read_pointer_manifest(str(path))
        strict = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
        key = _key_from(manifest.get("last_draw"))
        if strict != manifest or key is None:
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


def _run(args, paths, ledger, clock):
    root, log = paths["root"], paths["known"]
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

    _check_seam(_first_seal_state(root, ledger), f"first-seal evidence for {str(ledger)!r}")
    targets = _ledger_targets(ledger)
    if _has_receipts(receipts):
        raise Refusal(BACKLOG_CLOSED, f"The receipts file {str(receipts)!r} contains a seal receipt.")
    if targets and end >= date.fromisoformat(min(targets)[0]):
        raise Refusal(K4_END_AT_OR_AFTER_SEAL,
                      f"--to-date reaches a target date in the sealed ledger {str(ledger)!r}.")
    _check_floor_lock(PC.lock_path(log))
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


def main(argv=None, *, clock=lambda: datetime.now(timezone.utc)):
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
        if _resolve_path(ledger) != log.parent / "sealed_pools.jsonl":
            raise Refusal(K4_INVALID_ARGUMENT,
                          "--sealed-ledger must resolve to predictions/sealed_pools.jsonl under --root.")
        single_link_paths = (log, ledger, PC.receipts_path(ledger), PC.lock_path(log))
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
            result = _run(args, paths, ledger, clock)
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
