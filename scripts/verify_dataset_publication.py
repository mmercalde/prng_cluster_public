#!/usr/bin/env python3
"""[Phase 6-P0] Read-only verifier for a published dataset version + pointer manifest.

Re-derives the published version file's sha256 and confirms it agrees with BOTH the
pointer manifest and the compatibility alias (`daily3.json`).

Scoping §8.1.6 is the reason this exists: "without it P0 has published something
nothing has ever checked."  This is P0's clean control.

READ-ONLY BY CONSTRUCTION.  It verifies; it never repairs, never writes, never
renames and never deletes.  Every file is opened in a read mode.  A failure is
reported, not corrected.

No runtime consumer: nothing in the pipeline imports this module.  It is a hand-run
audit tool, the same shape as scripts/extract_search_bounds_snapshot.py.

Contract verified: docs/DATASET_PUBLICATION_SCHEMA_v1.md (manifest_schema_version 1).

Exit status:  0 = PASS,  1 = FAIL,  2 = UNAVAILABLE (an input could not be read at all).

Usage:
    python3 scripts/verify_dataset_publication.py
    python3 scripts/verify_dataset_publication.py --manifest /path/to/daily3_current.json
    python3 scripts/verify_dataset_publication.py --manifest M --alias A --quiet
"""

import argparse
from datetime import datetime
import hashlib
import json
import os
import re
import stat
import sys

# Anchored on __file__, never os.getcwd() — scoping §2.3 records __file__/absolute
# anchoring as the non-CWD-hazardous pattern, and §2.1 shows what CWD anchoring costs.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_MANIFEST = os.path.join(_REPO_ROOT, "daily3_current.json")
DEFAULT_ALIAS = os.path.join(_REPO_ROOT, "daily3.json")

SUPPORTED_SCHEMA_VERSIONS = (1,)

REQUIRED_FIELDS = (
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
    "notes",
)

_ENDPOINT_KEY_DATE = "date"
_ENDPOINT_KEY_SESSION = "session"
_ENDPOINT_KEYS = (_ENDPOINT_KEY_DATE, _ENDPOINT_KEY_SESSION)
_RECORD_ALLOWED_KEYS = (_ENDPOINT_KEY_DATE, _ENDPOINT_KEY_SESSION, "draw")

_FIELD_SCHEMA_VERSION = "manifest_schema_version"
_FIELD_VERSION_ID = "version_id"
_FIELD_FILENAME = "filename"
_FIELD_SHA256 = "sha256"
_FIELD_SIZE_BYTES = "size_bytes"
_FIELD_RECORD_COUNT = "record_count"
_FIELD_FIRST_DRAW = "first_draw"
_FIELD_LAST_DRAW = "last_draw"
_FIELD_LINEAGE_ID = "dataset_lineage_id"
_FIELD_PREDECESSOR = "predecessor_sha256"

_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_SESSIONS = ("midday", "evening")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_DIGEST12_RE = re.compile(r"[0-9a-f]{12}")
# Copied from schema §2 / miner.dataset_authority.VERSION_FILENAME_RE (tightened
# to ASCII [0-9] and fullmatch): importing miner.dataset_authority without
# sys.path edits fails standalone script runs and pulls miner/__init__.py ->
# range_miner_coordinator into this P0 tool.
_VERSION_ID_RE = re.compile(r"daily3-(?P<stamp>[0-9]{8}T[0-9]{12}Z)-([0-9a-f]{12})")
_VERSION_FILENAME_RE = re.compile(r"daily3-[0-9]{8}T[0-9]{12}Z-[0-9a-f]{12}\.json")
# Real lineage from schema §4; practice form from scripts/stage_release.py
# (_lineage_ok + STREAM_ID_RE), tightened to ASCII [0-9]{3} + fullmatch.
_REAL_LINEAGE_RE = re.compile(r"daily3-combined-L[0-9]{3}")
_PRACTICE_LINEAGE_RE = re.compile(r"practice-[a-z0-9][a-z0-9_-]{0,63}-L[0-9]{3}")

_RELEASE_UNAVAILABLE = "RELEASE STATUS UNAVAILABLE"
_ROOT_UNAVAILABLE = "ROOT EVIDENCE UNAVAILABLE"
_PRACTICE_UNAVAILABLE = "PRACTICE CHAIN UNAVAILABLE"
_DIRECT_UNAVAILABLE = "PREDECESSOR EVIDENCE UNAVAILABLE"


def _staged_label(name):
    # Copy of the staged-label timestamp rule for the stdlib-only entry point.
    match = _VERSION_ID_RE.fullmatch(name)
    return "staged-" + match["stamp"] if match else None


_READ_CHUNK = 1024 * 1024


class _BoundaryError(Exception):
    """Boundary I/O or parse failure carrying only the exception's type (no message)."""

    def __init__(self, exc_type):
        self.exc_type = exc_type
        super().__init__()

# ---- diagnostic wall (REV9 §5.3 item 1, owner fix round 2026-12-21) -----------
# The single formatter below is the wall.  It prints only:
#   (a) a fixed code from the program's own closed list (_CODES),
#   (b) a field's content after the formatter itself has checked it against that
#       field's own grammar (_FIELDS), else MALFORMED:<field name>,
#   (c) an exception's type name,
#   (d) an integer the program computed (a count or a measured size).
# Each argument arrives wrapped in one of the token classes below.  Anything else
# (a bare str, int, dict, an unknown code or field name, an unknown layout) makes
# the formatter raise _FormatterMisuse, whose message is fixed and never holds the
# refused argument.  main() turns that error into a fixed FAIL ending.


class _FormatterMisuse(Exception):
    """Programming error: a call handed the formatter something outside its wall."""

    MESSAGE = "verifier formatter refused an argument (programming error)"

    def __init__(self):
        super().__init__(self.MESSAGE)


class _Code(object):
    """(a) A fixed code; printed only if it is in _CODES."""

    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name


class _Field(object):
    """(b) A field's content; printed only if it passes _FIELDS[field]'s grammar."""

    __slots__ = ("field", "value")

    def __init__(self, field, value):
        self.field = field
        self.value = value


class _ExcType(object):
    """(c) An exception (class or instance); only its type name is printed."""

    __slots__ = ("exc",)

    def __init__(self, exc):
        self.exc = exc


class _Count(object):
    """(d) An integer the program computed itself (len(), getsize()).  Never a
    declared value: declared numbers go through _FIELDS, which never prints them."""

    __slots__ = ("n",)

    def __init__(self, n):
        self.n = n


class _Sub(object):
    """A nested layout, rendered by the same formatter under the same wall."""

    __slots__ = ("kind", "parts")

    def __init__(self, kind, parts):
        self.kind = kind
        self.parts = tuple(parts)


_CHECKS = {
    "M0": "pointer manifest exists",
    "M1": "pointer manifest is valid JSON",
    "M2": "pointer manifest is a JSON object",
    "M3": "all required fields present",
    "M4": "manifest_schema_version is supported",
    "M5": "sha256 field is a 64-hex digest",
    "M6": "predecessor_sha256 is null or a 64-hex digest",
    "F1": "filename == version_id + '.json'",
    "F2": "version_id matches daily3-<UTC>Z-<sha256[:12]>",
    "F3": "digest embedded in the filename matches the manifest sha256",
    "V0": "version file exists",
    "V1": "version file size matches size_bytes",
    "V2": "re-derived version-file sha256 matches the manifest",
    "V3": "version file is valid JSON",
    "V4": "version file top level is a JSON array",
    "V5": "record_count matches the manifest",
    "V6": "first record matches first_draw",
    "V7": "last record matches last_draw",
    "A0": "compatibility alias exists",
    "A1": "alias sha256 matches the published version",
    "R0": _RELEASE_UNAVAILABLE,
    "P6": "PUB_P6_PREDECESSOR (direct record prefix only)",
}

# The closed code list: check ids, their fixed texts, marks, terminal states and the
# type names json.load can return at the top level.
_CODES = frozenset(
    tuple(_CHECKS)
    + tuple(_CHECKS.values())
    + ("PASS", "FAIL", "UNAVAILABLE", _ROOT_UNAVAILABLE, _PRACTICE_UNAVAILABLE,
       _DIRECT_UNAVAILABLE)
    + ("dict", "list", "str", "int", "float", "bool", "NoneType")
)

# Command-line paths the current verify() call was given, plus the folder it derived
# from the manifest path.  The "path" grammar accepts only these (the brief: paths
# given on the command line may be printed).
_CLI_PATHS = set()


def _register_cli_paths(manifest_path, alias_path):
    _CLI_PATHS.clear()
    for p in (manifest_path, alias_path):
        if isinstance(p, str):
            _CLI_PATHS.add(p)
    if isinstance(manifest_path, str):
        _CLI_PATHS.add(os.path.dirname(os.path.abspath(manifest_path)))


def _is_cli_path(val):
    return isinstance(val, str) and val in _CLI_PATHS


def _is_int(val):
    return isinstance(val, int) and not isinstance(val, bool)


def _is_valid_date(val):
    if not isinstance(val, str) or not _DATE_RE.fullmatch(val):
        return False
    try:
        datetime.strptime(val, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def _is_valid_session(val):
    return isinstance(val, str) and val in _SESSIONS


def _is_valid_sha256(val):
    return isinstance(val, str) and bool(_SHA256_RE.fullmatch(val))


def _is_valid_digest12(val):
    return isinstance(val, str) and bool(_DIGEST12_RE.fullmatch(val))


def _is_valid_version_id(val):
    return isinstance(val, str) and bool(_VERSION_ID_RE.fullmatch(val))


def _is_valid_filename(val):
    if not isinstance(val, str) or not val:
        return False
    if "/" in val or "\\" in val or val in (".", ".."):
        return False
    return bool(_VERSION_FILENAME_RE.fullmatch(val))


def _is_valid_lineage_id(val):
    return isinstance(val, str) and bool(
        _REAL_LINEAGE_RE.fullmatch(val) or _PRACTICE_LINEAGE_RE.fullmatch(val)
    )


def _is_valid_predecessor(val):
    return val is None or _is_valid_sha256(val)


def _is_valid_version_path(val):
    # (manifest folder, filename): the folder must be the one derived from the
    # command-line manifest path, the filename must pass its own grammar.
    return (
        isinstance(val, tuple)
        and len(val) == 2
        and _is_cli_path(val[0])
        and _is_valid_filename(val[1])
    )


def _is_valid_alias_target(val):
    # (symlink target, alias path): the target's name passes the filename grammar
    # and its folder is empty or the alias's own folder.
    if not (isinstance(val, tuple) and len(val) == 2):
        return False
    target, alias = val
    if not _is_cli_path(alias) or not isinstance(target, str):
        return False
    if not _is_valid_filename(os.path.basename(target)):
        return False
    tdir = os.path.dirname(target)
    return tdir in ("", os.path.dirname(alias), os.path.dirname(os.path.abspath(alias)))


def _is_list_of_any(val):
    return isinstance(val, (list, tuple))


def _always(_val):
    return True


def _render_value(val):
    return val


def _render_prefix12(val):
    return val[:12]


def _render_predecessor(val):
    return "null" if val is None else val


def _render_version_path(val):
    return os.path.join(val[0], val[1])


def _render_alias_target(val):
    return val[0]


def _render_missing(val):
    # Only the program's own field names, in the program's own order.
    return ", ".join(f for f in REQUIRED_FIELDS if f in val)


def _declared_number_suffix(declared, measured):
    # Never prints the declared content.  measured is a _Count the program computed.
    if _is_int(declared) and declared == measured:
        return ""
    if _is_int(declared) and declared >= 0:
        return ", DECLARED_DIFFERS"
    return None


def _render_endpoint(field_name, allowed_keys):
    def render(obj):
        if not isinstance(obj, dict):
            return "MALFORMED:%s" % field_name
        text = "%s=%s %s=%s" % (
            _ENDPOINT_KEY_DATE,
            _render_part(_Field(_ENDPOINT_KEY_DATE, obj.get(_ENDPOINT_KEY_DATE))),
            _ENDPOINT_KEY_SESSION,
            _render_part(_Field(_ENDPOINT_KEY_SESSION, obj.get(_ENDPOINT_KEY_SESSION))),
        )
        if any(k not in allowed_keys for k in obj):
            text += " EXTRA_FIELD"
        return text

    return render


def _render_declared(field_name):
    # value = (declared, measured int).  Prints "" , ", DECLARED_DIFFERS" or
    # ", MALFORMED:<field>" — fixed texts only.
    def render(val):
        declared, measured = val
        suffix = _declared_number_suffix(declared, measured)
        return ", MALFORMED:%s" % field_name if suffix is None else suffix

    return render


def _render_schema(val):
    if _is_int(val) and val in SUPPORTED_SCHEMA_VERSIONS:
        return ""
    if _is_int(val):
        return ", DECLARED_DIFFERS"
    return ", MALFORMED:%s" % _FIELD_SCHEMA_VERSION


def _is_declared_pair(val):
    return (
        isinstance(val, tuple)
        and len(val) == 2
        and type(val[1]) is int
        and val[1] >= 0
    )


# Field name -> (grammar, renderer, name printed after MALFORMED:).
# The renderer runs only on content that passed the grammar.
_FIELDS = {
    _ENDPOINT_KEY_DATE: (_is_valid_date, _render_value, _ENDPOINT_KEY_DATE),
    _ENDPOINT_KEY_SESSION: (_is_valid_session, _render_value, _ENDPOINT_KEY_SESSION),
    _FIELD_SHA256: (_is_valid_sha256, _render_value, _FIELD_SHA256),
    "sha256[:12]": (_is_valid_sha256, _render_prefix12, _FIELD_SHA256),
    "embedded_digest": (_is_valid_digest12, _render_value, _FIELD_VERSION_ID),
    _FIELD_PREDECESSOR: (_is_valid_predecessor, _render_predecessor, _FIELD_PREDECESSOR),
    _FIELD_VERSION_ID: (_is_valid_version_id, _render_value, _FIELD_VERSION_ID),
    _FIELD_FILENAME: (_is_valid_filename, _render_value, _FIELD_FILENAME),
    _FIELD_LINEAGE_ID: (_is_valid_lineage_id, _render_value, _FIELD_LINEAGE_ID),
    "path": (_is_cli_path, _render_value, "path"),
    "version_path": (_is_valid_version_path, _render_version_path, _FIELD_FILENAME),
    "alias_target": (_is_valid_alias_target, _render_alias_target, _FIELD_FILENAME),
    "missing_fields": (_is_list_of_any, _render_missing, "missing_fields"),
    # Declared numbers: the renderers print fixed text only, never the content.
    "staged_version": (_is_valid_version_id, _staged_label, _FIELD_VERSION_ID),
    _FIELD_SCHEMA_VERSION: (_always, _render_schema, _FIELD_SCHEMA_VERSION),
    _FIELD_SIZE_BYTES: (
        _is_declared_pair, _render_declared(_FIELD_SIZE_BYTES), _FIELD_SIZE_BYTES),
    _FIELD_RECORD_COUNT: (
        _is_declared_pair, _render_declared(_FIELD_RECORD_COUNT), _FIELD_RECORD_COUNT),
    # Endpoints: only date and session are read for printing; anything else is
    # EXTRA_FIELD with no name and no content.
    _FIELD_FIRST_DRAW: (
        _always, _render_endpoint(_FIELD_FIRST_DRAW, _ENDPOINT_KEYS), _FIELD_FIRST_DRAW),
    _FIELD_LAST_DRAW: (
        _always, _render_endpoint(_FIELD_LAST_DRAW, _ENDPOINT_KEYS), _FIELD_LAST_DRAW),
    "first_record": (
        _always, _render_endpoint(_FIELD_FIRST_DRAW, _RECORD_ALLOWED_KEYS), _FIELD_FIRST_DRAW),
    "last_record": (
        _always, _render_endpoint(_FIELD_LAST_DRAW, _RECORD_ALLOWED_KEYS), _FIELD_LAST_DRAW),
}

# Layout name -> fixed template.  Each "{}" is filled by one rendered token.
_LAYOUTS = {
    "banner": (
        "Phase 6-P0 dataset publication verifier (read-only)\n"
        "  manifest: {}\n"
        "  alias:    {}\n"
    ),
    "public_banner": (
        "Phase 6-P0 dataset publication verifier (read-only)\n"
        "  inputs: manifest and compatibility alias\n"
        "  RELEASE STATUS UNAVAILABLE"
    ),
    "public_detail": "{}",
    "check_line": "  [{}] {:<6} {}",
    "check_line_detail": "  [{}] {:<6} {}\n           {}",
    "sentinel_header": "DATASET_PUBLICATION_VERIFIER — SENTINEL",
    "sentinel_counts": "  checks run:    {}\n  checks failed: {}",
    "sentinel_fail_row": "    - [{}] {}",
    "sentinel_terminal": "  TERMINAL STATE: {}",
    "not_found": "not found: {}",
    "exc_type": "{}",
    "top_level_type": "top level is {}",
    "missing_fields": "missing: {}",
    "lineage_id": _FIELD_LINEAGE_ID + " {}",
    "schema_version": "supported %r{}" % (list(SUPPORTED_SCHEMA_VERSIONS),),
    "got": "got {}",
    "filename_pair": _FIELD_FILENAME + "={} " + _FIELD_VERSION_ID + "={}",
    "embedded_digest": "filename carries {}, manifest sha256[:12] is {}",
    "version_path": "{}",
    "size_bytes": "on disk {}{}",
    "version_sha256": "re-derived {}\n           manifest   {}",
    "record_count": "counted {}{}",
    "endpoint_pair": "file {} vs manifest {}",
    "alias_symlink": "{} -> {}",
    "alias_regular": "{} (regular file)",
    "alias_sha256": "alias    {}\n           manifest {}",
}

# Fixed ending when the formatter refuses an argument.  Constants, not formatted.
_MISUSE_LINES = (
    "",
    "DATASET_PUBLICATION_VERIFIER — SENTINEL",
    "  " + _FormatterMisuse.MESSAGE,
    "  TERMINAL STATE: FAIL",
)


def _refuse():
    raise _FormatterMisuse() from None


def _render_part(part):
    kind = type(part)
    if kind is _Code:
        name = part.name
        if type(name) is not str or name not in _CODES:
            _refuse()
        return name
    if kind is _Field:
        field = part.field
        if type(field) is not str or field not in _FIELDS:
            _refuse()
        grammar, render, malformed_name = _FIELDS[field]
        try:
            ok = bool(grammar(part.value))
        except Exception:  # noqa: BLE001 - a grammar that cannot decide says no
            ok = False
        if ok:
            text = render(part.value)
            if type(text) is str:
                return text
        return "MALFORMED:%s" % malformed_name
    if kind is _ExcType:
        exc = part.exc
        if isinstance(exc, BaseException):
            return type(exc).__name__
        if isinstance(exc, type) and issubclass(exc, BaseException):
            return exc.__name__
        _refuse()
    if kind is _Count:
        n = part.n
        if type(n) is not int or n < 0:
            _refuse()
        return "%d" % n
    if kind is _Sub:
        return _format_diagnostic(part.kind, *part.parts)
    _refuse()


def _format_diagnostic(kind, *parts):
    """Single formatter for all verifier diagnostic text, and the wall.

    `kind` names a fixed layout; each part is a _Code, _Field, _ExcType, _Count or
    _Sub token.  Any other argument raises _FormatterMisuse (fixed message).
    """
    if type(kind) is not str or kind not in _LAYOUTS:
        _refuse()
    template = _LAYOUTS[kind]
    rendered = [_render_part(p) for p in parts]
    if template.count("{") != len(rendered):
        _refuse()
    return template.format(*rendered)


def _is_file_boundary(path):
    try:
        return os.path.isfile(path)
    except Exception as exc:  # noqa: BLE001
        raise _BoundaryError(type(exc)) from None


def _read_json_boundary(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as exc:  # noqa: BLE001 - any parse failure is a verifier FAIL
        raise _BoundaryError(type(exc)) from None


def _file_size_boundary(path):
    try:
        return os.path.getsize(path)
    except Exception as exc:  # noqa: BLE001
        raise _BoundaryError(type(exc)) from None


def _sha256_file(path):
    """Streaming digest.  Read-only: the handle is opened 'rb' and never written."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_READ_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sha256_file_boundary(path):
    try:
        return _sha256_file(path)
    except Exception as exc:  # noqa: BLE001
        raise _BoundaryError(type(exc)) from None


def _readlink_boundary(path):
    try:
        if os.path.islink(path):
            return True, os.readlink(path)
        return False, None
    except Exception as exc:  # noqa: BLE001
        raise _BoundaryError(type(exc)) from None


class _Report(object):
    """Accumulates check results.  Nothing here mutates the filesystem."""

    def __init__(self, quiet=False, public=False):
        self.public = public
        self.rows = []
        self.quiet = quiet

    def check(self, cid, ok, diag_kind="", *diag_parts, unavailable=False):
        desc = _CHECKS.get(cid)
        if self.public and diag_kind not in (
            "missing_fields", "schema_version", "public_detail"
        ):
            diag_kind, diag_parts = "", ()
        # The detail is rendered with or without --quiet, so the wall holds for both.
        detail = _format_diagnostic(diag_kind, *diag_parts) if diag_kind else ""
        mark = "UNAVAILABLE" if unavailable else ("PASS" if ok else "FAIL")
        head = (_Code(cid), _Code(mark), _Code(desc))
        if diag_kind:
            line = _format_diagnostic(
                "check_line_detail", *(head + (_Sub(diag_kind, diag_parts),)))
        else:
            line = _format_diagnostic("check_line", *head)
        self.rows.append((cid, desc, bool(ok), detail))
        if not self.quiet:
            print(line, flush=True)
        return bool(ok)

    @property
    def failed(self):
        return [r for r in self.rows if not r[2]]


def _read_snapshot(path, *, follow_symlinks=False):
    # Nonblocking open prevents a replacement FIFO from hanging the check.
    open_flags = os.O_NONBLOCK | (0 if follow_symlinks else os.O_NOFOLLOW)
    try:
        with open(path, "rb", opener=lambda name, flags: os.open(
            name, flags | open_flags
        )) as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise OSError
            return stream.read()
    except (OSError, ValueError) as exc:
        raise _BoundaryError(type(exc)) from None


def _decode_snapshot(data, *, object_pairs_hook=None):
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=object_pairs_hook)
    except (ValueError, RecursionError) as exc:
        raise _BoundaryError(type(exc)) from None


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate object key")
    return obj


def _direct_predecessor(manifest, records, predecessor_path):
    """Check one declared byte identity and its strict prefix."""
    lineage = manifest[_FIELD_LINEAGE_ID]
    if isinstance(lineage, str) and _PRACTICE_LINEAGE_RE.fullmatch(lineage):
        return "UNAVAILABLE", _PRACTICE_UNAVAILABLE
    predecessor = manifest[_FIELD_PREDECESSOR]
    if predecessor is None:
        return "UNAVAILABLE", _ROOT_UNAVAILABLE
    if predecessor == manifest[_FIELD_SHA256]:
        return "FAIL", None

    try:
        prior_bytes = _read_snapshot(predecessor_path)
    except _BoundaryError:
        return "UNAVAILABLE", _DIRECT_UNAVAILABLE
    name = os.path.basename(os.fsdecode(predecessor_path))
    match = _VERSION_ID_RE.fullmatch(name[:-5]) if name.endswith(".json") else None
    if (not match or match.group(2) != predecessor[:12]
            or hashlib.sha256(prior_bytes).hexdigest() != predecessor):
        return "FAIL", None

    current_stamp = _VERSION_ID_RE.fullmatch(manifest[_FIELD_VERSION_ID])["stamp"]
    if match["stamp"] > current_stamp:
        return "FAIL", None

    # Only the opt-in direct check requires the project's U1 dependencies.
    try:
        from utils import dataset_publication as publication
    except ImportError:
        return "UNAVAILABLE", _DIRECT_UNAVAILABLE
    try:
        publication._require_fields(manifest)
        publication._require_lineage(manifest, practice_root=False)
        publication._require_endpoints(manifest, records)
        publication._require_records(records)
        publication._require_order(records)
        prior = json.loads(prior_bytes.decode("utf-8"), object_pairs_hook=_unique_object)
        if type(prior) is not list or not 0 < len(prior) < len(records):
            return "FAIL", None
        publication._require_records(prior)
    except (publication.PublicationError, ValueError, RecursionError):
        return "FAIL", None
    return ("PASS" if prior == records[:len(prior)] else "FAIL"), None


def verify(manifest_path, alias_path, quiet=False, *, release_safe=False,
           predecessor_path=None):
    """Returns (terminal_state, report).  terminal_state in PASS/FAIL/UNAVAILABLE.

    Raises _FormatterMisuse (fixed message) if a call site hands the formatter
    anything outside its wall; main() turns that into a fixed FAIL ending.
    """
    if isinstance(manifest_path, os.PathLike):
        manifest_path = os.fspath(manifest_path)
    if isinstance(alias_path, os.PathLike):
        alias_path = os.fspath(alias_path)
    public = release_safe or predecessor_path is not None
    rep = _Report(quiet=quiet, public=public)
    if not public:
        _register_cli_paths(manifest_path, alias_path)

    if not quiet and public:
        print(_format_diagnostic("public_banner"), flush=True)
    elif not quiet:
        print(
            _format_diagnostic(
                "banner", _Field("path", manifest_path), _Field("path", alias_path)),
            flush=True,
        )

    # ---- the manifest itself ------------------------------------------------
    try:
        manifest_exists = _is_file_boundary(manifest_path)
    except _BoundaryError as err:
        rep.check("M0", False, "exc_type", _ExcType(err.exc_type))
        return "UNAVAILABLE", rep
    if not manifest_exists:
        rep.check("M0", False, "not_found", _Field("path", manifest_path))
        return "UNAVAILABLE", rep
    rep.check("M0", True)

    try:
        if public:
            manifest = _decode_snapshot(
                _read_snapshot(manifest_path, follow_symlinks=True),
                object_pairs_hook=_unique_object if predecessor_path is not None else None,
            )
        else:
            manifest = _read_json_boundary(manifest_path)
    except _BoundaryError as err:
        rep.check("M1", False, "exc_type", _ExcType(err.exc_type))
        return "FAIL", rep
    rep.check("M1", True)

    if not isinstance(manifest, dict):
        rep.check("M2", False, "top_level_type", _Code(type(manifest).__name__))
        return "FAIL", rep
    rep.check("M2", True)

    missing = [f for f in REQUIRED_FIELDS if f not in manifest]
    if missing:
        rep.check("M3", False, "missing_fields", _Field("missing_fields", missing))
        return "FAIL", rep
    rep.check(
        "M3", True, "lineage_id", _Field(_FIELD_LINEAGE_ID, manifest[_FIELD_LINEAGE_ID]))

    schema_version = manifest[_FIELD_SCHEMA_VERSION]
    rep.check(
        "M4",
        _is_int(schema_version) and schema_version in SUPPORTED_SCHEMA_VERSIONS,
        "schema_version",
        _Field(_FIELD_SCHEMA_VERSION, schema_version),
    )

    version_id = manifest[_FIELD_VERSION_ID]
    filename = manifest[_FIELD_FILENAME]
    declared_sha = manifest[_FIELD_SHA256]
    declared_size = manifest[_FIELD_SIZE_BYTES]
    declared_records = manifest[_FIELD_RECORD_COUNT]

    rep.check(
        "M5", _is_valid_sha256(declared_sha), "got", _Field(_FIELD_SHA256, declared_sha))

    pred = manifest[_FIELD_PREDECESSOR]
    rep.check(
        "M6",
        pred is None or _is_valid_sha256(pred),
        "got",
        _Field(_FIELD_PREDECESSOR, pred),
    )

    # ---- the filename grammar ----------------------------------------------
    rep.check(
        "F1",
        isinstance(filename, str)
        and isinstance(version_id, str)
        and filename == version_id + ".json",
        "filename_pair",
        _Field(_FIELD_FILENAME, filename),
        _Field(_FIELD_VERSION_ID, version_id),
    )

    m = _VERSION_ID_RE.fullmatch(version_id) if isinstance(version_id, str) else None
    rep.check("F2", bool(m), "got", _Field(_FIELD_VERSION_ID, version_id))

    if m and isinstance(declared_sha, str):
        embedded = m.group(2)
        rep.check(
            "F3",
            embedded == declared_sha[:12],
            "embedded_digest",
            _Field("embedded_digest", embedded),
            _Field("sha256[:12]", declared_sha),
        )

    # ---- the version file ---------------------------------------------------
    # Resolved relative to the MANIFEST's own directory, so a clone or a scratch
    # copy verifies without edit.  Never relative to os.getcwd().
    manifest_dir = os.path.dirname(os.path.abspath(manifest_path))
    if not isinstance(filename, str) or "\x00" in filename:
        rep.check(
            "V0", False, "not_found", _Field("version_path", (manifest_dir, filename)))
        return "FAIL", rep

    if public and not _is_valid_filename(filename):
        rep.check("V0", False)
        return "FAIL", rep
    version_path = os.path.join(manifest_dir, filename)
    try:
        version_exists = _is_file_boundary(version_path)
    except _BoundaryError as err:
        rep.check("V0", False, "exc_type", _ExcType(err.exc_type))
        return "FAIL", rep
    if not version_exists:
        rep.check(
            "V0", False, "not_found", _Field("version_path", (manifest_dir, filename)))
        return "FAIL", rep
    rep.check("V0", True, "version_path", _Field("version_path", (manifest_dir, filename)))

    snapshot = None
    if public:
        try:
            snapshot = _read_snapshot(version_path)
        except _BoundaryError:
            rep.check("V1", False)
            return "FAIL", rep

    try:
        actual_size = len(snapshot) if public else _file_size_boundary(version_path)
    except _BoundaryError as err:
        rep.check("V1", False, "exc_type", _ExcType(err.exc_type))
    else:
        rep.check(
            "V1",
            _is_int(declared_size) and actual_size == declared_size,
            "size_bytes",
            _Count(actual_size),
            _Field(_FIELD_SIZE_BYTES, (declared_size, actual_size)),
        )

    try:
        actual_sha = hashlib.sha256(snapshot).hexdigest() if public else _sha256_file_boundary(version_path)
    except _BoundaryError as err:
        rep.check("V2", False, "exc_type", _ExcType(err.exc_type))
    else:
        rep.check(
            "V2",
            actual_sha == declared_sha,
            "version_sha256",
            _Field(_FIELD_SHA256, actual_sha),
            _Field(_FIELD_SHA256, declared_sha),
        )

    try:
        if public:
            records = _decode_snapshot(
                snapshot, object_pairs_hook=_unique_object if predecessor_path is not None else None,
            )
        else:
            records = _read_json_boundary(version_path)
        parsed = True
    except _BoundaryError as err:
        rep.check("V3", False, "exc_type", _ExcType(err.exc_type))
        parsed = False
        records = None
    if parsed:
        rep.check("V3", True)
        is_list = isinstance(records, list)
        if is_list:
            rep.check("V4", True)
        else:
            rep.check("V4", False, "top_level_type", _Code(type(records).__name__))
        if is_list:
            rep.check(
                "V5",
                _is_int(declared_records) and len(records) == declared_records,
                "record_count",
                _Count(len(records)),
                _Field(_FIELD_RECORD_COUNT, (declared_records, len(records))),
            )
            if records:
                first = records[0]
                last = records[-1]
                want_first = manifest[_FIELD_FIRST_DRAW]
                want_last = manifest[_FIELD_LAST_DRAW]
                rep.check(
                    "V6",
                    isinstance(first, dict)
                    and isinstance(want_first, dict)
                    and first.get("date") == want_first.get("date")
                    and first.get("session") == want_first.get("session"),
                    "endpoint_pair",
                    _Field("first_record", first),
                    _Field(_FIELD_FIRST_DRAW, want_first),
                )
                rep.check(
                    "V7",
                    isinstance(last, dict)
                    and isinstance(want_last, dict)
                    and last.get("date") == want_last.get("date")
                    and last.get("session") == want_last.get("session"),
                    "endpoint_pair",
                    _Field("last_record", last),
                    _Field(_FIELD_LAST_DRAW, want_last),
                )

    version_ok = not rep.failed
    if release_safe:
        if version_ok:
            rep.check("R0", False, "public_detail", _Field("staged_version", version_id))
        else:
            rep.check("R0", False)

    _check_alias(rep, alias_path, declared_sha)

    integrity_failed = any(row[0] != "R0" for row in rep.failed)
    direct_state = "PASS"
    if predecessor_path is not None:
        if version_ok:
            direct_state, detail = _direct_predecessor(manifest, records, predecessor_path)
        else:
            direct_state, detail = "FAIL", None
        if detail:
            rep.check("P6", False, "public_detail", _Code(detail), unavailable=True)
        else:
            rep.check("P6", direct_state == "PASS")

    if integrity_failed or direct_state == "FAIL":
        return "FAIL", rep
    if release_safe or direct_state == "UNAVAILABLE":
        return "UNAVAILABLE", rep
    return "PASS", rep


def _check_alias(rep, alias_path, declared_sha):
    # ---- the compatibility alias -------------------------------------------
    # The instruction's core requirement: the digest must agree with BOTH the
    # manifest and the alias.  The alias is what all 17 existing consumers open.
    try:
        alias_exists = _is_file_boundary(alias_path)
    except _BoundaryError as err:
        rep.check("A0", False, "exc_type", _ExcType(err.exc_type))
        return
    if not alias_exists:
        rep.check("A0", False, "not_found", _Field("path", alias_path))
        return

    try:
        is_link, link_target = _readlink_boundary(alias_path)
    except _BoundaryError as err:
        rep.check("A0", False, "exc_type", _ExcType(err.exc_type))
        return
    if is_link:
        rep.check(
            "A0",
            True,
            "alias_symlink",
            _Field("path", alias_path),
            _Field("alias_target", (link_target, alias_path)),
        )
    else:
        rep.check("A0", True, "alias_regular", _Field("path", alias_path))

    try:
        if rep.public:
            alias_bytes = _read_snapshot(alias_path, follow_symlinks=True)
            alias_sha = hashlib.sha256(alias_bytes).hexdigest()
        else:
            alias_sha = _sha256_file_boundary(alias_path)
    except _BoundaryError as err:
        rep.check("A1", False, "exc_type", _ExcType(err.exc_type))
    else:
        rep.check(
            "A1",
            alias_sha == declared_sha,
            "alias_sha256",
            _Field(_FIELD_SHA256, alias_sha),
            _Field(_FIELD_SHA256, declared_sha),
        )

def _verify_and_sentinel(args):
    state, rep = verify(args.manifest, args.alias, quiet=args.quiet,
                        release_safe=args.release_safe, predecessor_path=args.predecessor)

    print("", flush=True)
    print(_format_diagnostic("sentinel_header"), flush=True)
    print(
        _format_diagnostic(
            "sentinel_counts", _Count(len(rep.rows)), _Count(len(rep.failed))),
        flush=True,
    )
    for cid, desc, _ok, _detail in rep.failed:
        print(_format_diagnostic("sentinel_fail_row", _Code(cid), _Code(desc)), flush=True)
    print(_format_diagnostic("sentinel_terminal", _Code(state)), flush=True)

    return {"PASS": 0, "FAIL": 1, "UNAVAILABLE": 2}[state]


class _PublicArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "INVALID VERIFIER ARGUMENTS\n")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    public = any(arg.partition("=")[0] in ("--release-safe", "--predecessor")
                 for arg in argv)
    parser_class = _PublicArgumentParser if public else argparse.ArgumentParser
    ap = parser_class(
        description="Read-only verifier for the Phase 6-P0 dataset publication.")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST,
                    help="pointer manifest path (default: <repo>/daily3_current.json)")
    ap.add_argument("--alias", default=DEFAULT_ALIAS,
                    help="compatibility alias path (default: <repo>/daily3.json)")
    ap.add_argument("--quiet", action="store_true",
                    help="suppress per-check output; print the sentinel only")
    ap.set_defaults(release_safe=False, predecessor=None)
    if public:
        ap.add_argument("--release-safe", action="store_true",
                        help="show only details supported by release evidence")
        ap.add_argument("--predecessor", metavar="FILE",
                        help="check one retained predecessor's digest and strict record prefix")
    args = ap.parse_args(argv)

    if args.predecessor is not None:
        # The default and public-only CLI never import project dependencies.
        sys.path.insert(0, _REPO_ROOT)
    try:
        return _verify_and_sentinel(args)
    except _FormatterMisuse:
        # A programming error inside the verifier.  The ending is fixed text only:
        # no traceback, no message from the refused argument.
        for line in _MISUSE_LINES:
            print(line, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
