"""Initial seal files and records for the registered K3/K4 predictions layout.

The setup command supplies the stream evidence check and stage exclusion.
K4 checks the record locally while holding the ledger lock.
"""

import fcntl
import hashlib
import json
import os
import pwd
import re
import stat
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pool_contract as PC

_INTENT = "outcome_known_setup.intent.json"
_COMPLETE = "outcome_known_setup.json"
_PENDING = "outcome_known_setup.pending.json"
_BASE_SCHEMA = "tfm.outcome_known_setup"
_STREAM_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_OUTCOME_KNOWN = Path("predictions/outcome_known.jsonl")
_REVISION = re.compile(r"[0-9a-f]{40}")


class SetupError(Exception):
    """The local setup state was refused or could not be established."""


@contextmanager
def _predictions(root):
    root = Path(root)
    if not root.is_absolute() or root != root.resolve(strict=True):
        raise SetupError("Setup requires the canonical stream root.")
    known = root / _OUTCOME_KNOWN
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    root_fd = os.open(root, directory_flags)
    try:
        try:
            fd = os.open(_OUTCOME_KNOWN.parent, directory_flags, dir_fd=root_fd)
        except FileNotFoundError:
            raise SetupError("The predictions/ folder is missing. Nothing was written.") from None
        try:
            ledger = known.with_name("sealed_pools.jsonl")
            yield root, fd, (ledger, PC.receipts_path(ledger), known, PC.lock_path(ledger))
        finally:
            os.close(fd)
    finally:
        os.close(root_fd)


def _exists(fd, name):
    try:
        os.stat(name, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def _header(created_utc):
    value = json.dumps(
        {"format_version": 1, "created_by": "outcome-known-setup", "created_utc": created_utc},
        separators=(",", ":"),
    ).encode("ascii")
    if not PC.is_setup_header(value):
        raise SetupError("Setup requires an approved UTC header time.")
    return value + b"\n"


def _hashes(root, members, header):
    digest = hashlib.sha256(header).hexdigest()
    return {path.relative_to(root).as_posix(): digest for path in members}


def _record_bytes(record, status):
    return (json.dumps(dict(record, schema=f"{_BASE_SCHEMA}.{status}.v1"),
                       sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def _create(fd, name, content, mode=0o600):
    with os.fdopen(os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                           mode, dir_fd=fd), "wb") as output:
        output.write(content)
        output.flush()
        os.fsync(output.fileno())


def _read(fd, name, size=-1, *, links=1):
    with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd),
                   "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != links:
            raise SetupError(f"Setup entry is not a singly linked regular file: {name}.")
        return source.read(size)


def _record_matches(record, root, members, stream_id, header):
    recorded_stream = record.get("stream_id")
    return (
        record.get("root") == str(root)
        and isinstance(recorded_stream, str)
        and _STREAM_ID.fullmatch(recorded_stream)
        and (stream_id is None or recorded_stream == stream_id)
        and isinstance(record.get("revision"), str)
        and _REVISION.fullmatch(record["revision"])
        and isinstance(record.get("owner_reference"), str)
        and bool(record["owner_reference"].strip())
        and isinstance(record.get("operator"), str)
        and bool(record["operator"])
        and type(record.get("operator_uid")) is int
        and record["operator_uid"] >= 0
        and record.get("files") == _hashes(root, members, header)
    )


def _validate(fd, root, members, stream_id, exact):
    if _exists(fd, _PENDING):
        raise SetupError(f"Setup completion publication is incomplete: {_PENDING}.")
    if not _exists(fd, _COMPLETE):
        raise SetupError(f"Setup completion record is missing: {_COMPLETE}.")
    encoded = _read(fd, _COMPLETE)
    record = json.loads(encoded)
    if not isinstance(record, dict):
        raise SetupError("Setup completion record is invalid.")
    schema = record.pop("schema", None)
    header = _header(record.get("created_utc"))
    if (
        schema != f"{_BASE_SCHEMA}.complete.v1"
        or not _record_matches(record, root, members, stream_id, header)
        or encoded != _record_bytes(record, "complete")
        or _read(fd, _INTENT) != _record_bytes(record, "intent")
    ):
        raise SetupError("Setup intent and completion do not match the registered stream.")
    lock = members[-1]
    damage = []
    for path in members:
        size = len(header) + 1 if exact or path == lock else len(header)
        try:
            prefix = _read(fd, path.name, size)
        except FileNotFoundError:
            reason = "missing"
        except (OSError, SetupError):
            reason = "unreadable or unsafe"
        else:
            if prefix == header:
                continue
            if not prefix:
                reason = "empty"
            elif len(prefix) < len(header):
                reason = "short"
            else:
                reason = "changed"
        damage.append(f"{path.name} ({reason})")
    if damage:
        raise SetupError(f"Setup files are damaged: {', '.join(damage)}.")
    return dict(record, schema=schema)


def validate_recorded_headers(root):
    """Check K4's local setup evidence when any publication record remains."""
    directory = Path(root) / _OUTCOME_KNOWN.parent
    try:
        for name in (_INTENT, _PENDING, _COMPLETE):
            try:
                (directory / name).lstat()
            except (FileNotFoundError, NotADirectoryError):
                continue
            break
        else:
            return
        with _predictions(root) as (root, fd, members):
            _validate(fd, root, members, stream_id=None, exact=False)
    except (OSError, ValueError, TypeError, RuntimeError):
        raise SetupError("The outcome_known_setup records could not be verified.") from None


def validate_initial_headers(root, stream_id, *, exact=False):
    """Require completion and intact first lines; the lock must be header-only.

    The caller decides externally when setup is required and holds any exclusion
    needed to use the validated files. Later records belong to the normal readers.
    """
    if not isinstance(stream_id, str) or not _STREAM_ID.fullmatch(stream_id):
        raise SetupError("Setup requires a registered stream identifier.")
    try:
        with _predictions(root) as (root, fd, members):
            return _validate(fd, root, members, stream_id, exact)
    except (OSError, ValueError, TypeError, RuntimeError):
        raise SetupError("Setup state could not be verified.") from None


def _resume_state(fd, root, members, stream_id):
    names = [path.name for path in members]
    if not _exists(fd, _INTENT):
        for name in (*names, _PENDING, _COMPLETE):
            if _exists(fd, name):
                raise SetupError(f"Setup entry already exists: {name}.")
        return None, False

    name = _INTENT
    try:
        data = _read(fd, name)
        record = json.loads(data)
        if not isinstance(record, dict):
            raise ValueError
        schema = record.pop("schema", None)
        header = _header(record.get("created_utc"))
        if (schema != f"{_BASE_SCHEMA}.intent.v1"
                or not _record_matches(record, root, members, stream_id, header)
                or data != _record_bytes(record, "intent")):
            raise ValueError

        missing = []
        out_of_order = None
        # The command publishes the ledger lock first, then the three data files.
        for name in [names[-1], *names[:-1]]:
            if not _exists(fd, name):
                missing.append(name)
            elif _read(fd, name, len(header) + 1) != header:
                raise ValueError
            elif missing and out_of_order is None:
                out_of_order = name

        pending = _exists(fd, _PENDING)
        complete = _exists(fd, _COMPLETE)
        if pending or complete:
            name = _PENDING if pending else _COMPLETE
            if missing:
                name = missing[0]
                raise ValueError
            expected = _record_bytes(record, "complete")
            if pending and complete:
                a = os.stat(_PENDING, dir_fd=fd, follow_symlinks=False)
                b = os.stat(_COMPLETE, dir_fd=fd, follow_symlinks=False)
                if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
                    raise ValueError
            if _read(fd, name, len(expected) + 1, links=2 if pending and complete else 1) != expected:
                raise ValueError
        if out_of_order is not None:
            raise SetupError(f"Setup found {out_of_order} after missing {missing[0]}.")
        return record, complete and not pending
    except SetupError as exc:
        raise SetupError(f"Setup cannot verify {name} against its original intent ({exc}).") from None
    except (OSError, ValueError, TypeError, RecursionError):
        raise SetupError(f"Setup cannot verify {name} against its original intent.") from None


def inspect_publication(root, stream_id):
    """Read the four members and any retained records without creating a lock."""
    with _predictions(root) as (root, fd, members):
        record, complete = _resume_state(fd, root, members, stream_id)
        return "done" if complete else "resume" if record else "new"


@contextmanager
def _atomic_file(fd, content, mode):
    # An interrupted write or fsync leaves no named partial file.
    file_fd = os.open(".", os.O_TMPFILE | os.O_RDWR, mode, dir_fd=fd)
    try:
        if os.write(file_fd, content) != len(content):
            raise OSError("short setup write")
        os.fsync(file_fd)
        yield file_fd
    finally:
        os.close(file_fd)


def _link_file(fd, source, name):
    # With dir_fd this uses linkat and follows the procfs descriptor link.
    # The destination is no-replace and retains the open inode's flock.
    os.link(f"/proc/self/fd/{source}", name, src_dir_fd=fd, dst_dir_fd=fd,
            follow_symlinks=True)


def _publish_file(fd, name, content, mode=0o600):
    with _atomic_file(fd, content, mode) as source:
        _link_file(fd, source, name)
    os.fsync(fd)


@contextmanager
def _publication_lock(fd, name, header):
    if _exists(fd, name):
        lock_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held = os.fstat(lock_fd)
            current = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if (held.st_dev, held.st_ino) != (current.st_dev, current.st_ino):
                raise SetupError(f"The ledger lock changed: {name}.")
            yield None
        finally:
            os.close(lock_fd)
    else:
        with _atomic_file(fd, header, 0o644) as lock_fd:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield lock_fd


def _publish_locked(root, fd, members, proposed, recheck):
    stream_id = proposed["stream_id"]
    prior, complete = _resume_state(fd, root, members, stream_id)
    record = prior or proposed
    header = _header(record["created_utc"])
    name = members[-1].name
    try:
        with _publication_lock(fd, name, header) as new_lock:
            recheck()
            if _resume_state(fd, root, members, stream_id) != (prior, complete):
                raise SetupError("Another writer changed the setup files during inspection.")
            if complete:
                return None
            if prior is None:
                name = _INTENT
                _publish_file(fd, name, _record_bytes(record, "intent"))
            if new_lock is not None:
                name = members[-1].name
                _link_file(fd, new_lock, name)
                os.fsync(fd)
            for path in members[:-1]:
                name = path.name
                if not _exists(fd, name):
                    _publish_file(fd, name, header, mode=0o644)
            recheck()
            for path in members:
                name = path.name
                if _read(fd, name, len(header) + 1) != header:
                    raise SetupError(f"Setup cannot verify {name} before completion.")
            name = _PENDING
            if not _exists(fd, name):
                _publish_file(fd, name, _record_bytes(record, "complete"))
            if not _exists(fd, _COMPLETE):
                os.link(_PENDING, _COMPLETE, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
            os.fsync(fd)
            # Check both names still refer to the verified setup-owned inode.
            _resume_state(fd, root, members, stream_id)
            os.unlink(_PENDING, dir_fd=fd)
            os.fsync(fd)
            _validate(fd, root, members, stream_id, exact=True)
            return members[0].parent / _COMPLETE
    except OSError as exc:
        raise SetupError(f"Setup could not finish {name} ({exc.strerror or 'write interrupted'}).") from None


def publish_initial_files(root, stream_id, *, revision, owner_reference, now, recheck=None):
    """Publish after the caller's authorized preflight and locked recheck.

    Local destinations are checked again and each create is no-replace. A failed
    publication leaves its evidence in place. The command holds the stage lock
    and supplies recheck to use the ledger lock and resume its own publication.
    """
    if (
        not isinstance(stream_id, str) or not _STREAM_ID.fullmatch(stream_id)
        or not isinstance(revision, str) or not _REVISION.fullmatch(revision)
        or not isinstance(owner_reference, str) or not owner_reference.strip()
        or not isinstance(now, datetime)
    ):
        raise SetupError("Setup requires stream, revision, owner reference and UTC time.")
    try:
        if now.utcoffset() is None:
            raise SetupError("Setup requires a time with a UTC offset.")
        created_utc = now.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    except (OverflowError, TypeError, ValueError):
        raise SetupError("Setup time cannot be converted to UTC.") from None
    header = _header(created_utc)
    try:
        operator = pwd.getpwuid(os.geteuid())
        with _predictions(root) as (root, fd, members):
            record = {
                "stream_id": stream_id,
                "root": str(root),
                "created_utc": created_utc,
                "operator": operator.pw_name,
                "operator_uid": operator.pw_uid,
                "owner_reference": owner_reference,
                "revision": revision,
                "files": _hashes(root, members, header),
            }
            if recheck is not None:
                return _publish_locked(root, fd, members, record, recheck)
            for name in (_INTENT, _COMPLETE, _PENDING, *(path.name for path in members)):
                if _exists(fd, name):
                    raise SetupError(f"Setup entry already exists: {name}.")
            try:
                _create(fd, _INTENT, _record_bytes(record, "intent"))
            except FileExistsError:
                raise SetupError(f"Setup entry already exists: {_INTENT}.") from None
            os.fsync(fd)
            for path in members:
                _create(fd, path.name, header, mode=0o644)
                os.fsync(fd)
            for path in members:
                if _read(fd, path.name, len(header) + 1) != header:
                    raise SetupError(f"Initial setup bytes could not be verified: {path.name}.")
            _create(fd, _PENDING, _record_bytes(record, "complete"))
            os.link(_PENDING, _COMPLETE, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
            os.fsync(fd)
            os.unlink(_PENDING, dir_fd=fd)
            os.fsync(fd)
            _validate(fd, root, members, stream_id, exact=True)
            return members[0].parent / _COMPLETE
    except (OSError, KeyError, ValueError, TypeError, RuntimeError):
        raise SetupError("Setup could not be verified or may be incomplete.") from None
