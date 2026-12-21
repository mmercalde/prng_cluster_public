"""Read-side checks for the dataset publication contract."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import stat
from collections.abc import Container, Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import pool_contract
from miner.dataset_authority import (
    DatasetAuthorityError,
    DatasetIdentityError,
    _frozen_from_pointer_manifest,
    _read_pointer_manifest_once,
)

if TYPE_CHECKING:
    from miner.dataset_authority import FrozenDataset


_CODES = (
    "PUB_P1_FIELDS",
    "PUB_P2_ENDPOINTS",
    "PUB_P3_LINEAGE",
    "PUB_P4_RECORDS",
    "PUB_P5_ORDER",
    "PUB_P6_PREDECESSOR",
)
_FIELD_TYPES = {
    "manifest_schema_version": (int,),
    "version_id": (str,),
    "filename": (str,),
    "sha256": (str,),
    "size_bytes": (int,),
    "record_count": (int,),
    "first_draw": (dict,),
    "last_draw": (dict,),
    "published_utc": (str,),
    "dataset_lineage_id": (str,),
    "predecessor_sha256": (str, type(None)),
    "notes": (dict,),
}
_KEY_FIELDS = {"date", "session"}
_RECORD_FIELDS = _KEY_FIELDS | {"draw"}
_PUBLISHED_UTC = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.(?:[0-9]{3}|[0-9]{6}))?Z"
)
_REAL_LINEAGE = re.compile(r"daily3-combined-L[0-9]{3}")
# The practice stream ID grammar and lineage form are from stage_release.py.
_PRACTICE_LINEAGE = re.compile(r"practice-[a-z0-9][a-z0-9_-]{0,63}-L[0-9]{3}")
# Retained files use the bare version filename grammar from publication schema §2.
_VERSION_NAME = re.compile(r"daily3-[0-9]{8}T[0-9]{12}Z-[0-9a-f]{12}\.json")


class PublicationError(DatasetAuthorityError):
    """A publication check refused the input. Callers can branch on code."""

    def __init__(self, code: str, detail: str):
        self.code = code
        super().__init__(f"{code}: {detail}")


def _require_fields(manifest):
    for field, allowed in _FIELD_TYPES.items():
        if field not in manifest or type(manifest[field]) not in allowed:
            raise PublicationError(_CODES[0], f"missing or wrong type: {field}")
    published = manifest["published_utc"]
    if not _PUBLISHED_UTC.fullmatch(published) or pool_contract.parse_utc(published) is None:
        raise PublicationError(
            _CODES[0], "invalid published_utc: expected YYYY-MM-DDThh:mm:ssZ with optional 3 or 6 fractional digits"
        )


def _valid_key(row):
    return (
        type(row) is dict
        and type(row.get("date")) is str
        and type(row.get("session")) is str
        and row["date"].isascii()
        and pool_contract.valid_target(row["date"], row["session"])
    )


def _require_endpoints(manifest, records):
    if not records:
        raise PublicationError(_CODES[1], "dataset has no first or last record")
    for field, row in (("first_draw", records[0]), ("last_draw", records[-1])):
        endpoint = manifest[field]
        if (endpoint.keys() != _KEY_FIELDS or not _valid_key(endpoint)
                or not _valid_key(row)
                or pool_contract.draw_key(endpoint) != pool_contract.draw_key(row)):
            raise PublicationError(_CODES[1], f"invalid endpoint or record mismatch: {field}")


def _require_lineage(manifest, practice_root):
    lineage = manifest["dataset_lineage_id"]
    grammar = _PRACTICE_LINEAGE if practice_root else _REAL_LINEAGE
    if not grammar.fullmatch(lineage):
        raise PublicationError(_CODES[2], "invalid dataset_lineage_id for publication root")


def _valid_record(row):
    return (
        _valid_key(row)
        and row.keys() == _RECORD_FIELDS
        and type(row["draw"]) is int
        and 0 <= row["draw"] < pool_contract.DRAW_SPACE
    )


def _require_records(records):
    for index, row in enumerate(records):
        if not _valid_record(row):
            raise PublicationError(_CODES[3], f"invalid record fields or values at index {index}")


def _require_order(records):
    previous = None
    for row in records:
        key = pool_contract.draw_key(row)
        # The stored order is the raw (date, session) tuple order.
        if previous is not None and key <= previous:
            raise PublicationError(_CODES[4], "duplicate or out-of-order record key")
        previous = key


def _read_regular_bytes(path):
    # A file can be replaced after verification. A FIFO must fail before reading.
    with open(path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NONBLOCK)) as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise OSError("expected a regular version file")
        return stream.read()


def _read_frozen_records(frozen):
    try:
        data = _read_regular_bytes(frozen.path)
    except OSError:
        raise DatasetIdentityError(f"could not read frozen version {frozen.path!r}") from None
    if hashlib.sha256(data).hexdigest() != frozen.sha256:
        raise DatasetIdentityError(f"frozen version digest changed at {frozen.path!r}")
    try:
        records = json.loads(data)
    except (ValueError, RecursionError):
        raise DatasetIdentityError(f"invalid JSON in frozen version {frozen.path!r}") from None
    if type(records) is not list:
        raise DatasetIdentityError(f"frozen version {frozen.path!r} must be a JSON array")
    return records


def _require_predecessor(manifest, records, root_digests, retained_dir, frozen_path):
    if isinstance(root_digests, (str, bytes, bytearray)) or not isinstance(root_digests, (Container, Iterable)):
        raise PublicationError(_CODES[5], "root_digests must be a container or iterable of digests")
    try:
        root_digests = frozenset(root_digests)
    except TypeError:
        raise PublicationError(_CODES[5], "root_digests must be iterable with hashable entries") from None
    predecessor = manifest["predecessor_sha256"]
    if predecessor is None:
        if manifest["sha256"] not in root_digests:
            raise PublicationError(_CODES[5], "missing root evidence for version digest")
        return
    if predecessor == manifest["sha256"]:
        raise PublicationError(_CODES[5], "version cannot be its own predecessor")

    try:
        directory = Path(os.path.realpath(retained_dir, strict=True))
        current = Path(os.path.realpath(frozen_path))
        for candidate in directory.iterdir():
            if candidate == current or not _VERSION_NAME.fullmatch(candidate.name):
                continue
            try:
                path = Path(os.path.realpath(candidate, strict=True))
                if path == current or path.parent != directory:
                    continue
                data = _read_regular_bytes(path)
                if hashlib.sha256(data).hexdigest() != predecessor:
                    continue
                # Match the resolver's default text decoding of version files.
                with io.TextIOWrapper(io.BytesIO(data)) as stream:
                    prior = json.load(stream)
            except (OSError, ValueError, RecursionError):
                continue
            # Validate the prior values before comparing. Python equates bools
            # and floats to integers with the same numeric value.
            if (type(prior) is list and 0 < len(prior) < len(records)
                    and all(_valid_record(row) for row in prior)
                    and prior == records[:len(prior)]):
                return
    except (OSError, ValueError):
        raise PublicationError(
            _CODES[5], f"could not search retained directory {str(retained_dir)!r}"
        ) from None
    raise PublicationError(_CODES[5], "no retained version matches the predecessor digest and record prefix")


def check_publication(
    pointer_path: str | os.PathLike[str],
    *,
    root_digests=frozenset(),
    retained_dir: str | os.PathLike[str] | None = None,
    practice_root: bool = False,
    frozen: FrozenDataset | None = None,
) -> FrozenDataset:
    """Return the verified FrozenDataset for a real publication.

    The caller supplies root evidence in root_digests. A supplied frozen record
    must identify the same manifest bytes. Authority exceptions propagate.
    """
    if practice_root:
        raise PublicationError("PUB_PRACTICE_ROOT", "U1 checks real published versions only")
    pointer_path = os.path.abspath(pointer_path)
    manifest, pointer_sha = _read_pointer_manifest_once(pointer_path)
    verified = _frozen_from_pointer_manifest(
        pointer_path, manifest, pointer_sha, verify_record_count=True
    )
    if frozen is not None and frozen.manifest_sha256 != pointer_sha:
        raise PublicationError("PUB_MANIFEST_MISMATCH", "supplied frozen manifest digest differs")

    _require_fields(manifest)
    records = _read_frozen_records(verified)
    _require_endpoints(manifest, records)
    _require_lineage(manifest, practice_root)
    _require_records(records)
    _require_order(records)
    if retained_dir is None:
        retained_dir = os.path.dirname(pointer_path)
    _require_predecessor(manifest, records, root_digests, retained_dir, verified.path)
    return verified
