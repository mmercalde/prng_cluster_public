"""Stand-alone release-boundary check and pointer-only identity reader (M1 item 5 P1).

Implements ``check_released`` and ``read_pointer_identity`` (REV6:303-314;
REV10 section 5.2 and section 9.4), and ``release_status`` (M1 item 17), which
says whether a digest is released without opening any version file. Only
``agents/watcher_loop.py`` calls this module, for its messages, and only outside
replay. Importing it performs no file I/O.

Stated limits:
- ``old_keys`` means only that every row's date and session, as read, lie at or
  before the current frontier. Draw values and other fields are not checked, so
  the bytes handed over can still hold a later draw: in an extra field, or behind
  a name given twice (next limit).
- In a dataset row or a pointer, a JSON name given twice is read with its last
  value. Only a release record line with a repeated name is refused.
- The path is resolved, opened and resolved again. Someone who swaps a folder
  link and swaps it back at exact moments between those steps is not stopped.
  A file replaced by a rename at the moment of the open is refused; try again.
- Another game's file containing dates after the frontier is refused here; the
  list that exempts it comes in P2.
- No program writes the record lines ``bootstrap``, ``pending_root``, ``root`` and
  ``withdrawn`` yet. Their form is set by ``_read_release_record``; the writer must
  follow it, because a closed line in any other form stops every read.
- ``release_status`` believes the digest the current pointer declares. It does not
  open the version file, so it does not show that the file holds those bytes;
  ``check_released`` does, on the bytes that are read.
- A pending root or a withdrawn version is refused to every role, also to
  ``grader`` and ``release`` when the candidate pointer names it. The design orders
  this: "Rules 1, 2b and 5 bind them too" (REV9 5.2, lines 1251-1252).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Any

from utils.staged_label import StagedLabelError, staged_label

__all__ = [
    "Admission",
    "DatasetNotReleased",
    "GRADER",
    "PointerIdentity",
    "PointerIdentityError",
    "READER",
    "RELEASE",
    "ReleaseStatus",
    "check_released",
    "read_pointer_identity",
    "release_status",
]

READER, GRADER, RELEASE = "reader", "grader", "release"
_VALID_ROLES = frozenset({READER, GRADER, RELEASE})

_RESTRICTED_LABEL = "restricted dataset"
_CURRENT_POINTER_NAME = "daily3_current.json"
_CANDIDATE_POINTER_NAME = "daily3_candidate.json"
_RELEASE_RECORD_REL = ("predictions", "release_record.jsonl")
_STAGING_REL = ("data", "dataset_staging")
_UNSEEN_MARKER = "CONTAINS_UNSEEN"

_RELEASE_RECORD_SCHEMA = "tfm.e2e.release_record.v1"
_RELEASE_RECORD_PHASES = frozenset({"releasing", "released"})
# Line kinds of REV9 section 5.2 and 9.4. A line without ``kind`` is a release line of today.
_ROOT_KIND = "root"
_OTHER_KINDS = frozenset({"bootstrap", "pending_root", "withdrawn"})
# The one ``phase`` that _reconcile_release_record (scripts/stage_release.py) can add to a line.
_REPAIRED_PHASE = "released"
_ROOT_PHASES = frozenset({"intent", "completed"})
_ROOT_PLACEMENTS = frozenset({"main", "beside"})
_DECIDING_NAMES = frozenset({"schema", "sha256", "phase", "kind", "placement"})
_TORN_CLOSER_BYTES = b"#TORN-TAIL-CLOSED"
_MAX_JSON_DEPTH = 128

_SESSIONS = frozenset({"midday", "evening"})
_SESSION_RANK = {"midday": 0, "evening": 1}
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", re.ASCII)
_SHA256_RE = re.compile(r"[0-9a-f]{64}", re.ASCII)
_VERSION_ID_RE = re.compile(r"daily3-[0-9]{8}T[0-9]{12}Z-([0-9a-f]{12})", re.ASCII)
_VERSION_FILENAME_RE = re.compile(r"daily3-[0-9]{8}T[0-9]{12}Z-([0-9a-f]{12})\.json", re.ASCII)
_KEY_FIELDS = frozenset({"date", "session"})
_REQUIRED_POINTER_FIELDS = (
    "manifest_schema_version",
    "version_id",
    "filename",
    "sha256",
    "size_bytes",
    "record_count",
    "first_draw",
    "last_draw",
    "published_utc",
    "dataset_lineage_id",
    "predecessor_sha256",
)


class DatasetNotReleased(Exception):
    """Raised when a dataset path is refused at the release boundary."""

    code = "DATASET_NOT_RELEASED"

    def __init__(self, reason: str, label: str = _RESTRICTED_LABEL) -> None:
        self.code = "DATASET_NOT_RELEASED"
        self.reason = reason
        self.label = label
        super().__init__(f"{self.code}: {reason} ({label})")


class PointerIdentityError(Exception):
    """Raised when a pointer manifest cannot be read or fails validation."""

    code = "POINTER_IDENTITY_REFUSED"

    def __init__(self, reason: str) -> None:
        self.code = "POINTER_IDENTITY_REFUSED"
        self.reason = reason
        super().__init__(f"{self.code}: {reason}")


@dataclass(frozen=True, repr=False)
class PointerIdentity:
    """Pointer-declared dataset identity. Carries machine data; do not print the fields.

    Note: ``last_draw`` is returned exactly as declared in the pointer manifest.
    ``stage_release`` and ``make_loop_workspace`` write the chronologically latest
    key, whereas ``make_run_cut`` writes the last stored row (and canonical order
    stores a date's evening before its midday). A caller must not take
    ``last_draw`` for the newest draw.
    """

    version_id: str
    filename: str
    sha256: str
    size_bytes: int
    record_count: int
    first_draw: tuple[str, str]
    last_draw: tuple[str, str]
    published_utc: str
    dataset_lineage_id: str
    predecessor_sha256: str | None
    manifest_sha256: str

    def __repr__(self) -> str:
        label = _safe_label(self.filename)
        return f"PointerIdentity(label={label!r})"


@dataclass(frozen=True, repr=False)
class Admission:
    """Verified release-boundary admission. Carries machine data; do not print the fields."""

    real_path: Path
    sha256: str
    data: bytes
    admitted_as: str

    def __repr__(self) -> str:
        name = ""
        try:
            raw_path = os.fspath(self.real_path)
            if isinstance(raw_path, str):
                name = os.path.basename(raw_path)
        except (OSError, ValueError, TypeError):
            name = ""
        label = _safe_label(name)
        return f"Admission(label={label!r}, admitted_as={self.admitted_as!r})"


@dataclass(frozen=True)
class ReleaseStatus:
    """Answer of ``release_status``: fixed words only, never a name or a digest."""

    state: str  # "released", "not_released" or "unknown"
    reason: str

    @property
    def released(self) -> bool:
        return self.state == "released"


@dataclass(frozen=True, repr=False)
class _ReleaseRecord:
    """Digests by what the release record says of them."""

    released: frozenset[str] = frozenset()
    pending_root: frozenset[str] = frozenset()
    withdrawn: frozenset[str] = frozenset()


def _default_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _safe_label(name: Any) -> str:
    if not isinstance(name, str):
        return _RESTRICTED_LABEL
    plain = name if type(name) is str else str.__add__("", name)
    try:
        return staged_label(plain)
    except StagedLabelError:
        return _RESTRICTED_LABEL


def _coerce_path_text(value: Any) -> str | None:
    raw: Any = value
    if not isinstance(raw, str):
        if isinstance(raw, os.PathLike):
            try:
                raw = os.fspath(raw)
            except Exception:
                return None
        else:
            return None
    if not isinstance(raw, str):
        return None
    text = raw if type(raw) is str else str.__add__("", raw)
    if not text or "\x00" in text:
        return None
    ok_utf8 = True
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        ok_utf8 = False
    if not ok_utf8:
        return None
    return text


def _reject_json_constant(_value: str) -> None:
    raise ValueError("non-standard JSON constant")


def _plain_name(name: str) -> str:
    return name.replace("\x00", " ").strip().lower()


def _reject_repeated_names(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # Names that differ only in case or surrounding white space (NUL counts as white space) are repeats too.
    if len({_plain_name(name) for name, _value in pairs}) != len(pairs):
        raise ValueError("repeated JSON name")
    return dict(pairs)


def _bytes_exceeds_json_depth(raw: bytes, max_depth: int = _MAX_JSON_DEPTH) -> bool:
    depth = 0
    in_string = False
    escaped = False
    for b in raw:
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


def _read_regular_file_bytes(path_text: str, expected_real: str | None = None) -> tuple[bytes | None, str | None]:
    """Open once and read. With ``expected_real``, refuse unless the open file is still the one resolved there."""
    nonblock = getattr(os, "O_NONBLOCK", 0)
    not_regular = False
    moved = False

    def _opener(name: str, flags: int) -> int:
        nonlocal not_regular, moved
        fd = os.open(name, flags | nonblock)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                not_regular = True
                raise OSError(errno.EINVAL, "not a regular file")
            if expected_real is not None:
                moved = True
                if os.path.realpath(name) != expected_real:
                    raise OSError(errno.EINVAL, "path changed")
                if not os.path.samestat(st, os.lstat(expected_real)):
                    raise OSError(errno.EINVAL, "path changed")
                moved = False
        except BaseException:
            os.close(fd)
            raise
        return fd

    data: bytes | None = None
    err: str | None = None
    try:
        with open(path_text, "rb", opener=_opener) as stream:
            data = stream.read()
    except (OSError, ValueError, RecursionError):
        err = "not_regular" if not_regular else "moved" if moved else "unreadable"
    if err is not None:
        return None, err
    return data, None


def _decode_utf8_json(raw: bytes, *, check_depth: bool) -> tuple[Any, str | None]:
    if check_depth and _bytes_exceeds_json_depth(raw, _MAX_JSON_DEPTH):
        return None, "too_deep"
    obj: Any = None
    err: str | None = None
    try:
        text = raw.decode("utf-8", errors="strict")
        obj = json.loads(text, parse_constant=_reject_json_constant)
    except RecursionError:
        err = "too_deep"
    except ValueError:
        err = "bad_json"
    if err is not None:
        return None, err
    return obj, None


def _is_valid_key(d: Any, s: Any) -> bool:
    if type(d) is not str or type(s) is not str or s not in _SESSIONS:
        return False
    if _DATE_RE.fullmatch(d) is None:
        return False
    valid_cal = True
    try:
        date.fromisoformat(d)
    except ValueError:
        valid_cal = False
    return valid_cal


def _parse_endpoint(obj: Any) -> tuple[str, str] | None:
    if type(obj) is not dict or set(obj.keys()) != _KEY_FIELDS:
        return None
    d = obj.get("date")
    s = obj.get("session")
    if not _is_valid_key(d, s):
        return None
    return (d, s)


def _time_order_key(key: tuple[str, str]) -> tuple[str, int]:
    return (key[0], _SESSION_RANK[key[1]])


def read_pointer_identity(pointer_path: str | os.PathLike[str]) -> PointerIdentity:
    """Read and validate a pointer manifest once without opening or resolving its version file."""
    ptr_text = _coerce_path_text(pointer_path)
    if ptr_text is None:
        raise PointerIdentityError("pointer path is invalid")

    raw, read_err = _read_regular_file_bytes(ptr_text)
    if read_err is not None or raw is None:
        raise PointerIdentityError("pointer file is missing, unreadable, or not a regular file")

    manifest_sha = hashlib.sha256(raw).hexdigest()
    doc, parse_err = _decode_utf8_json(raw, check_depth=True)
    if parse_err == "too_deep":
        raise PointerIdentityError("pointer JSON nesting is too deep")
    if parse_err is not None:
        raise PointerIdentityError("pointer is not valid UTF-8 JSON")
    if type(doc) is not dict:
        raise PointerIdentityError("pointer must be a JSON object")

    for field in _REQUIRED_POINTER_FIELDS:
        if field not in doc:
            raise PointerIdentityError(f"missing required pointer field '{field}'")

    schema_ver = doc["manifest_schema_version"]
    if type(schema_ver) is not int or schema_ver != 1:
        raise PointerIdentityError("invalid pointer field 'manifest_schema_version'")

    version_id = doc["version_id"]
    if type(version_id) is not str or _VERSION_ID_RE.fullmatch(version_id) is None:
        raise PointerIdentityError("invalid pointer field 'version_id'")

    filename = doc["filename"]
    m_fn = _VERSION_FILENAME_RE.fullmatch(filename) if type(filename) is str else None
    if m_fn is None or filename != f"{version_id}.json":
        raise PointerIdentityError("invalid pointer field 'filename'")

    sha = doc["sha256"]
    if type(sha) is not str or _SHA256_RE.fullmatch(sha) is None:
        raise PointerIdentityError("invalid pointer field 'sha256'")
    if not sha.startswith(m_fn.group(1)):
        raise PointerIdentityError("pointer filename digest prefix does not match 'sha256'")

    size_bytes = doc["size_bytes"]
    if type(size_bytes) is not int or size_bytes < 0:
        raise PointerIdentityError("invalid pointer field 'size_bytes'")

    record_count = doc["record_count"]
    if type(record_count) is not int or record_count < 0:
        raise PointerIdentityError("invalid pointer field 'record_count'")

    first_draw = _parse_endpoint(doc["first_draw"])
    if first_draw is None:
        raise PointerIdentityError("invalid pointer field 'first_draw'")

    last_draw = _parse_endpoint(doc["last_draw"])
    if last_draw is None:
        raise PointerIdentityError("invalid pointer field 'last_draw'")

    published_utc = doc["published_utc"]
    if type(published_utc) is not str:
        raise PointerIdentityError("invalid pointer field 'published_utc'")

    dataset_lineage_id = doc["dataset_lineage_id"]
    if type(dataset_lineage_id) is not str:
        raise PointerIdentityError("invalid pointer field 'dataset_lineage_id'")

    predecessor = doc["predecessor_sha256"]
    if predecessor is not None and (type(predecessor) is not str or _SHA256_RE.fullmatch(predecessor) is None):
        raise PointerIdentityError("invalid pointer field 'predecessor_sha256'")

    return PointerIdentity(
        version_id=version_id,
        filename=filename,
        sha256=sha,
        size_bytes=size_bytes,
        record_count=record_count,
        first_draw=first_draw,
        last_draw=last_draw,
        published_utc=published_utc,
        dataset_lineage_id=dataset_lineage_id,
        predecessor_sha256=predecessor,
        manifest_sha256=manifest_sha,
    )


def _read_release_record(record_path: str) -> tuple[_ReleaseRecord | None, str | None]:
    """Read ``predictions/release_record.jsonl`` and return its digests by what they mean.

    A missing record file yields empty sets (point 1 in section 4.3 and old-key
    checks still apply). An open trailing line without a newline and any closed
    line ending in ``#TORN-TAIL-CLOSED`` are ignored, as are closed lines with
    another schema. A line that gives a JSON name twice in one object, at any depth
    and under any schema, is damaged and stops every read. Two names that are the
    same after lower-casing and removing surrounding white space count as one name
    given twice. Any other name this module does not know is ignored, unless it is
    a look-alike of a name that decides here.

    Every line of ``tfm.e2e.release_record.v1`` needs ``sha256``. What else decides:

    - no ``kind``: a release line. ``phase`` is ``releasing`` (grants nothing) or
      ``released`` (released);
    - ``kind`` ``bootstrap``: released, also with ``phase`` ``released``, which the
      repair step of ``scripts/stage_release.py`` adds when it copies such a line;
    - ``kind`` ``pending_root``: refused until released in another way;
    - ``kind`` ``root``: needs ``phase`` (``intent`` or ``completed``) and
      ``placement`` (``main`` or ``beside``). Only ``completed`` with ``beside``
      releases; ``main`` grants nothing, whatever its phase;
    - ``kind`` ``withdrawn``: refused for good, whatever other lines say.

    Any other ``phase`` on ``bootstrap``, and any ``phase`` on ``pending_root`` or
    ``withdrawn``, is damage. So is a line that lacks one of these fields, or holds
    another value in it. A damaged line stops every read.
    """
    missing = False
    stat_err = False
    try:
        os.lstat(record_path)
    except FileNotFoundError:
        missing = True
    except (OSError, ValueError):
        stat_err = True
    if missing:
        return _ReleaseRecord(), None
    if stat_err:
        return None, "release record could not be accessed"

    raw, read_err = _read_regular_file_bytes(record_path)
    if read_err is not None or raw is None:
        return None, "release record is unreadable or not a regular file"

    parts = raw.split(b"\n")
    parts.pop()  # Drop trailing empty element or unterminated (torn) last line.

    released: set[str] = set()
    pending_root: set[str] = set()
    withdrawn: set[str] = set()
    for line in parts:
        if line.endswith(_TORN_CLOSER_BYTES):
            continue
        if _bytes_exceeds_json_depth(line, _MAX_JSON_DEPTH):
            return None, "release record line exceeds maximum JSON depth"

        obj: Any = None
        parse_err = False
        try:
            obj = json.loads(
                line.decode("ascii", errors="strict"),
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_repeated_names,
            )
        except (ValueError, RecursionError):
            parse_err = True
        if parse_err:
            return None, "release record contains an unreadable line"
        if type(obj) is not dict:
            return None, "release record line is not a JSON object"

        schema = obj.get("schema")
        if type(schema) is not str or not schema:
            return None, "release record line has no valid schema"
        if schema != _RELEASE_RECORD_SCHEMA:
            continue

        sha = obj.get("sha256")
        if type(sha) is not str or _SHA256_RE.fullmatch(sha) is None:
            return None, "release record line has an invalid sha256"
        phase = obj.get("phase")
        if "kind" not in obj:
            if type(phase) is not str or phase not in _RELEASE_RECORD_PHASES:
                return None, "release record line has an unsupported phase"
            if phase == "released":
                released.add(sha)
        else:
            kind = obj["kind"]
            if type(kind) is not str or (kind != _ROOT_KIND and kind not in _OTHER_KINDS):
                return None, "release record line has an unsupported kind"
            if kind == _ROOT_KIND:
                placement = obj.get("placement")
                if type(phase) is not str or phase not in _ROOT_PHASES:
                    return None, "release record line has an unsupported phase"
                if type(placement) is not str or placement not in _ROOT_PLACEMENTS:
                    return None, "release record line has an unsupported placement"
                if phase == "completed" and placement == "beside":
                    released.add(sha)
            elif "phase" in obj and not (kind == "bootstrap" and phase == _REPAIRED_PHASE):
                # A ``bootstrap`` line with ``phase: released`` is no damage. The repair step
                # _reconcile_release_record of scripts/stage_release.py makes it: it copies the last
                # line of the current version and adds that phase, and after the owner's first
                # release line that last line is the ``bootstrap`` line. The copy means what the line
                # means. The step writes no other phase. By the design it never copies a
                # ``pending_root`` or ``withdrawn`` line: ``--release`` writes a ``releasing`` line
                # after them before the pointer moves, and only a waiting candidate is withdrawn.
                return None, "release record line has an unsupported phase"
            elif kind == "bootstrap":
                released.add(sha)
            elif kind == "pending_root":
                pending_root.add(sha)
            else:
                withdrawn.add(sha)
        if any(name not in _DECIDING_NAMES and _plain_name(name) in _DECIDING_NAMES for name in obj):
            return None, "release record line has a look-alike of a known name"

    return _ReleaseRecord(frozenset(released), frozenset(pending_root), frozenset(withdrawn)), None


def _status_in_record(sha256: str, pointer_sha256: str, record: _ReleaseRecord) -> ReleaseStatus:
    """REV9 section 5.2 rules 2 and 2b for one digest."""
    if sha256 in record.withdrawn:
        return ReleaseStatus("not_released", "WITHDRAWN")
    if sha256 == pointer_sha256:
        return ReleaseStatus("released", "CURRENT_POINTER")
    if sha256 in record.released:
        return ReleaseStatus("released", "RELEASE_RECORD")
    if sha256 in record.pending_root:
        return ReleaseStatus("not_released", "PENDING_ROOT")
    return ReleaseStatus("not_released", "NOT_RELEASED")


def release_status(sha256: str, *, root: str | os.PathLike[str]) -> ReleaseStatus:
    """Say whether the version with this digest is released, without opening it.

    Opens ``daily3_current.json`` and ``predictions/release_record.jsonl`` under
    ``root`` and nothing else. A bad argument, or a pointer or record that cannot
    be read, gives ``unknown``; none of them raises. It writes and prints nothing.
    """
    root_text = _coerce_path_text(root)
    if type(sha256) is not str or _SHA256_RE.fullmatch(sha256) is None or root_text is None:
        return ReleaseStatus("unknown", "BAD_ARGUMENT")
    try:
        pointer_sha = read_pointer_identity(os.path.join(root_text, _CURRENT_POINTER_NAME)).sha256
    except Exception:
        return ReleaseStatus("unknown", "POINTER_UNREADABLE")
    try:
        record, record_err = _read_release_record(os.path.join(root_text, *_RELEASE_RECORD_REL))
    except Exception:
        return ReleaseStatus("unknown", "RELEASE_RECORD_UNREADABLE")
    if record_err is not None or record is None:
        return ReleaseStatus("unknown", "RELEASE_RECORD_UNREADABLE")
    return _status_in_record(sha256, pointer_sha, record)


def _validate_dataset_rows(raw_bytes: bytes) -> tuple[int, tuple[str, int] | None, str | None]:
    rows, parse_err = _decode_utf8_json(raw_bytes, check_depth=False)
    if parse_err is not None:
        return 0, None, "dataset file is not valid UTF-8 JSON"
    if type(rows) is not list or not rows:
        return 0, None, "dataset file must be a non-empty JSON list"

    max_order: tuple[str, int] | None = None
    for row in rows:
        if type(row) is not dict:
            return 0, None, "dataset row must be a JSON object"
        d = row.get("date")
        s = row.get("session")
        if not _is_valid_key(d, s):
            return 0, None, "dataset row has an invalid key"
        order = _time_order_key((d, s))
        if max_order is None or order > max_order:
            max_order = order

    return len(rows), max_order, None


def _resolve_direct_child(real_root_path: Path, filename: str) -> Path | None:
    resolved: str | None = None
    try:
        resolved = os.path.realpath(os.path.join(os.fspath(real_root_path), filename), strict=True)
    except (OSError, ValueError, RecursionError):
        return None
    child = Path(resolved)
    if child.parent != real_root_path:
        return None
    return child


def _version_name_matches_sha(name: str, file_sha: str) -> bool:
    match = _VERSION_FILENAME_RE.fullmatch(name)
    if match is None:
        return True
    return file_sha.startswith(match.group(1))


def _is_version_name(name: str) -> bool:
    return _VERSION_FILENAME_RE.fullmatch(name) is not None


def _matches_candidate(real_root_path: Path, real_path_obj: Path, given_sha: str) -> bool:
    cand_ptr = os.path.join(os.fspath(real_root_path), _CANDIDATE_POINTER_NAME)
    cand_ident: PointerIdentity | None = None
    try:
        cand_ident = read_pointer_identity(cand_ptr)
    except PointerIdentityError:
        return False
    cand_real = _resolve_direct_child(real_root_path, cand_ident.filename)
    if cand_real is None:
        return False
    return real_path_obj == cand_real and given_sha == cand_ident.sha256


def check_released(
    path: str | os.PathLike[str],
    role: str = READER,
    *,
    root: str | os.PathLike[str] | None = None,
) -> Admission:
    """Decide whether ``path`` may be read under ``role`` at the release boundary."""
    path_text = _coerce_path_text(path)
    label = _safe_label(os.path.basename(path_text)) if path_text is not None else _RESTRICTED_LABEL

    # 1. Role, path, and root validation
    if type(role) is not str or role not in _VALID_ROLES:
        raise DatasetNotReleased("invalid access role", label)
    if path_text is None:
        raise DatasetNotReleased("dataset path is invalid", label)
    root_text = os.fspath(_default_root()) if root is None else _coerce_path_text(root)
    if root_text is None:
        raise DatasetNotReleased("publication root is invalid", label)

    # 2. Staging directory and CONTAINS_UNSEEN marker check (before any open)
    real_root_str: str | None = None
    staging_str: str | None = None
    real_path_str: str | None = None
    resolve_err = False
    try:
        real_root_str = os.path.realpath(root_text)
        staging_str = os.path.realpath(os.path.join(real_root_str, *_STAGING_REL))
        real_path_str = os.path.realpath(path_text)
    except (OSError, ValueError, RecursionError):
        resolve_err = True
    if resolve_err or real_root_str is None or staging_str is None or real_path_str is None:
        raise DatasetNotReleased("dataset path could not be resolved", label)

    real_path_obj = Path(real_path_str)
    if real_path_obj.is_relative_to(Path(staging_str)):
        raise DatasetNotReleased("file lies in staging directory", label)
    given_name = Path(path_text).name
    real_name = real_path_obj.name
    if _UNSEEN_MARKER in given_name or _UNSEEN_MARKER in real_name:
        raise DatasetNotReleased("file name carries unseen marker", label)

    # 3. Open the given file once (non-blocking, regular file check) and hash its bytes
    given_bytes, read_err = _read_regular_file_bytes(path_text, real_path_str)
    if read_err == "moved":
        raise DatasetNotReleased("dataset path changed while it was opened", label)
    if read_err is not None or given_bytes is None:
        raise DatasetNotReleased("dataset file is missing, unreadable, or not a regular file", label)
    given_sha = hashlib.sha256(given_bytes).hexdigest()

    # 4. Version name digest prefix check
    if not _version_name_matches_sha(os.path.basename(path_text), given_sha) or not _version_name_matches_sha(
        real_name, given_sha
    ):
        raise DatasetNotReleased("version file digest does not match filename prefix", label)

    # 5. Current pointer must resolve
    strict_root_str: str | None = None
    root_err = False
    try:
        strict_root_str = os.path.realpath(root_text, strict=True)
    except (OSError, ValueError, RecursionError):
        root_err = True
    if root_err or strict_root_str is None or not os.path.isdir(strict_root_str):
        raise DatasetNotReleased("publication root does not exist", label)
    real_root_path = Path(strict_root_str)

    cur_ident: PointerIdentity | None = None
    cur_ptr_err = False
    try:
        cur_ident = read_pointer_identity(os.path.join(strict_root_str, _CURRENT_POINTER_NAME))
    except PointerIdentityError:
        cur_ptr_err = True
    if cur_ptr_err or cur_ident is None:
        raise DatasetNotReleased("current pointer does not resolve", label)

    cur_real_path = _resolve_direct_child(real_root_path, cur_ident.filename)
    if cur_real_path is None:
        raise DatasetNotReleased("current pointer target is missing or outside root", label)

    if real_path_obj == cur_real_path:
        cur_bytes = given_bytes
    else:
        cur_bytes, cur_read_err = _read_regular_file_bytes(os.fspath(cur_real_path))
        if cur_read_err is not None or cur_bytes is None:
            raise DatasetNotReleased("current version file is unreadable or not a regular file", label)

    if len(cur_bytes) != cur_ident.size_bytes or hashlib.sha256(cur_bytes).hexdigest() != cur_ident.sha256:
        raise DatasetNotReleased("current version file identity mismatch", label)

    cur_count, frontier_order, cur_rows_err = _validate_dataset_rows(cur_bytes)
    if cur_rows_err is not None or frontier_order is None or cur_count != cur_ident.record_count:
        raise DatasetNotReleased("current version file failed row validation", label)

    # 6. Release record check
    record, record_err = _read_release_record(os.path.join(strict_root_str, *_RELEASE_RECORD_REL))
    if record_err is not None or record is None:
        raise DatasetNotReleased(record_err or "release record could not be read", label)

    # 7. Refused under any name (rule 2b), or admitted as released
    status = _status_in_record(given_sha, cur_ident.sha256, record)
    if status.reason == "WITHDRAWN":
        raise DatasetNotReleased("dataset version is withdrawn", label)
    if status.reason == "PENDING_ROOT":
        raise DatasetNotReleased("dataset is a root that is not released", label)
    if status.released:
        return Admission(
            real_path=real_path_obj,
            sha256=given_sha,
            data=given_bytes,
            admitted_as="released",
        )

    # 8. Admitted as candidate (grader and release roles only; reader never opens candidate pointer)
    if role in (GRADER, RELEASE) and _matches_candidate(real_root_path, real_path_obj, given_sha):
        return Admission(
            real_path=real_path_obj,
            sha256=given_sha,
            data=given_bytes,
            admitted_as="candidate",
        )

    # 9. Any other version-named file is refused
    if _is_version_name(os.path.basename(path_text)) or _is_version_name(real_name):
        raise DatasetNotReleased("version file is not released", label)

    # 10-12. Ordinary dataset file: validate rows and check keys against frontier
    _row_count, max_order, rows_err = _validate_dataset_rows(given_bytes)
    if rows_err is not None or max_order is None:
        raise DatasetNotReleased(rows_err or "dataset file is invalid", label)
    if max_order > frontier_order:
        raise DatasetNotReleased("dataset contains a key after the released frontier", label)

    return Admission(
        real_path=real_path_obj,
        sha256=given_sha,
        data=given_bytes,
        admitted_as="old_keys",
    )
