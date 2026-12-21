"""Synthetic proofs for U1's authority reuse and its stricter checks."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from miner import dataset_authority as authority
from utils import dataset_publication as publication


_FIRST = "2040-01-01"
_LAST = "2040-01-02"
_LINEAGE = "daily3-combined-L001"
_STAMP = "20400103T000000000000"
_PREDICATES = (
    "_require_fields",
    "_require_endpoints",
    "_require_lineage",
    "_require_records",
    "_require_order",
    "_require_predecessor",
)


def _records():
    return [
        {"date": _FIRST, "session": "evening", "draw": 0},
        {"date": _FIRST, "session": "midday", "draw": 1},
        {"date": _LAST, "session": "evening", "draw": 2},
    ]


def _write_version(directory, records, *, indent=None, stamp=_STAMP):
    data = json.dumps(records, indent=indent).encode()
    digest = hashlib.sha256(data).hexdigest()
    path = directory / f"daily3-{stamp}Z-{digest[:12]}.json"
    path.write_bytes(data)
    return path, digest, len(data)


def _write_pointer(pointer, manifest):
    pointer.write_text(json.dumps(manifest), encoding="utf-8")


def _fixture(directory, records=None):
    if records is None:
        records = _records()
    version, digest, size = _write_version(directory, records)
    manifest = {
        "manifest_schema_version": 1,
        "version_id": version.stem,
        "filename": version.name,
        "sha256": digest,
        "size_bytes": size,
        "record_count": len(records),
        "first_draw": {key: records[0][key] for key in ("date", "session")},
        "last_draw": {key: records[-1][key] for key in ("date", "session")},
        "published_utc": "2040-01-03T00:00:00Z",
        "dataset_lineage_id": _LINEAGE,
        "predecessor_sha256": None,
        "notes": {},
    }
    pointer = directory / authority.POINTER_MANIFEST_NAME
    _write_pointer(pointer, manifest)
    return pointer, manifest, version


def _physical_order():
    records = _records()
    return [records[1], records[0], records[2]]


# All fourteen REV4 §7.3 cases. For four the resolver accepts the input and
# the specified U1 publication predicate supplies the refusal.
_REV4_CASES = (
    ("POINTER-MISSING", authority.PointerResolutionError),
    ("POINTER-MALFORMED", authority.PointerResolutionError),
    ("SCHEMA-MISMATCH", authority.PointerResolutionError),
    ("FORBIDDEN-TARGET-NAME", authority.PointerValidationError),
    ("TARGET-MISSING", authority.PointerResolutionError),
    ("FILENAME-VERSIONID-DISAGREE", authority.PointerValidationError),
    ("SIZE-MISMATCH", authority.DatasetIdentityError),
    ("RECORD-COUNT-MISMATCH", authority.DatasetIdentityError),
    ("FIRST-RECORD-MISMATCH", "PUB_P2_ENDPOINTS"),
    ("LAST-RECORD-MISMATCH", "PUB_P2_ENDPOINTS"),
    ("DIGEST-MISMATCH", authority.DatasetIdentityError),
    ("FILENAME-PREFIX-MISMATCH", authority.PointerValidationError),
    ("INVALID-LINEAGE-ID", "PUB_P3_LINEAGE"),
    ("NONCANONICAL-PRIOR-ORDER", "PUB_P5_ORDER"),
)


def _rev4_bad_input(directory, case):
    rows = _physical_order() if case == "NONCANONICAL-PRIOR-ORDER" else _records()
    pointer, manifest, version = _fixture(directory, rows)
    if case == "POINTER-MISSING":
        pointer.unlink()
    elif case == "POINTER-MALFORMED":
        pointer.write_bytes(b"{")
    elif case == "TARGET-MISSING":
        version.unlink()
    elif case == "DIGEST-MISMATCH":
        rows[1]["draw"] += 1
        changed = json.dumps(rows).encode()
        assert len(changed) == manifest["size_bytes"]
        version.write_bytes(changed)
    else:
        if case == "SCHEMA-MISMATCH":
            manifest["manifest_schema_version"] = 2
        elif case == "FORBIDDEN-TARGET-NAME":
            manifest["filename"] = "daily3.json"
            manifest["version_id"] = "daily3"
        elif case == "FILENAME-VERSIONID-DISAGREE":
            manifest["version_id"] += "-different"
        elif case == "SIZE-MISMATCH":
            manifest["size_bytes"] += 1
        elif case == "RECORD-COUNT-MISMATCH":
            manifest["record_count"] += 1
        elif case == "FIRST-RECORD-MISMATCH":
            manifest["first_draw"]["session"] = "midday"
        elif case == "LAST-RECORD-MISMATCH":
            manifest["last_draw"]["session"] = "midday"
        elif case == "FILENAME-PREFIX-MISMATCH":
            wrong_prefix = ("0" if manifest["sha256"][0] != "0" else "1") * 12
            renamed = version.with_name(f"daily3-{_STAMP}Z-{wrong_prefix}.json")
            version.rename(renamed)
            manifest.update(filename=renamed.name, version_id=renamed.stem)
        elif case == "INVALID-LINEAGE-ID":
            manifest["dataset_lineage_id"] = "daily3-combined-L01"
        _write_pointer(pointer, manifest)
    return pointer, {manifest["sha256"]}


@pytest.mark.parametrize(
    ("case", "refusal"), _REV4_CASES, ids=[name for name, _ in _REV4_CASES]
)
def test_rev4_authority_cases(tmp_path, case, refusal):
    pointer, roots = _rev4_bad_input(tmp_path, case)
    if isinstance(refusal, str):
        authority.resolve_pointer(pointer)
        with pytest.raises(publication.PublicationError) as result:
            publication.check_publication(pointer, root_digests=roots)
        assert result.value.code == refusal
    else:
        with pytest.raises(refusal) as lower:
            authority.resolve_pointer(pointer)
        with pytest.raises(refusal) as checked:
            publication.check_publication(pointer, root_digests=roots)
        assert type(checked.value) is type(lower.value)
        assert checked.value.args == lower.value.args


@pytest.mark.parametrize(
    ("predicate", "code"),
    enumerate((
        "PUB_P1_FIELDS",
        "PUB_P2_ENDPOINTS",
        "PUB_P3_LINEAGE",
        "PUB_P4_RECORDS",
        "PUB_P5_ORDER",
        "PUB_P6_PREDECESSOR",
    ), start=1),
    ids=("P1", "P2", "P3", "P4", "P5", "P6"),
)
def test_authority_stricter(tmp_path, monkeypatch, predicate, code):
    rows = _physical_order() if predicate == 5 else _records()
    if predicate == 4:
        rows[1]["draw"] = True
    pointer, manifest, _ = _fixture(tmp_path, rows)
    if predicate == 1:
        del manifest["notes"]
    elif predicate == 2:
        manifest["last_draw"]["date"] = _FIRST
    elif predicate == 3:
        manifest["dataset_lineage_id"] = "practice-fixture-L001"
    _write_pointer(pointer, manifest)
    roots = set() if predicate == 6 else {manifest["sha256"]}
    authority.resolve_pointer(pointer)

    spies = []
    for name in _PREDICATES:
        spy = Mock(wraps=getattr(publication, name))
        monkeypatch.setattr(publication, name, spy)
        spies.append(spy)

    with pytest.raises(publication.PublicationError) as result:
        publication.check_publication(pointer, root_digests=roots)
    assert result.value.code == code
    assert [spy.call_count for spy in spies] == [1] * predicate + [0] * (6 - predicate)


def test_missing_predecessor_field_differs_from_explicit_null(tmp_path):
    pointer, manifest, _ = _fixture(tmp_path)
    roots = {manifest["sha256"]}
    publication.check_publication(pointer, root_digests=roots)
    del manifest["predecessor_sha256"]
    _write_pointer(pointer, manifest)
    authority.resolve_pointer(pointer)
    with pytest.raises(publication.PublicationError) as refusal:
        publication.check_publication(pointer, root_digests=roots)
    assert refusal.value.code == "PUB_P1_FIELDS"


def test_f2_seam_and_single_reads(tmp_path, monkeypatch):
    pointer, manifest, version = _fixture(tmp_path)
    expected = authority.resolve_pointer(pointer)
    expected_digest = hashlib.sha256(pointer.read_bytes()).hexdigest()
    pointer_modes = []
    version_modes = []

    def open_pointer(path, mode):
        assert Path(path) == pointer
        pointer_modes.append(mode)
        return open(path, mode)

    def open_version(path, mode, **kwargs):
        assert Path(path) == version
        version_modes.append(mode)
        return open(path, mode, **kwargs)

    monkeypatch.setattr(authority, "open", open_pointer, raising=False)
    monkeypatch.setattr(publication, "open", open_version, raising=False)
    result = publication.check_publication(pointer, root_digests={manifest["sha256"]}, frozen=expected)
    assert result.manifest_sha256 == expected_digest
    assert replace(result, frozen_utc=expected.frozen_utc) == expected
    assert pointer_modes == ["rb"]
    assert version_modes == ["rb"]


def test_pointer_replacement_does_not_change_checked_snapshot(tmp_path, monkeypatch):
    pointer, manifest, _ = _fixture(tmp_path)
    expected = authority.resolve_pointer(pointer)
    read_once = publication._read_pointer_manifest_once
    replacement = tmp_path / "replacement.json"
    replacement.write_text(json.dumps({key: value for key, value in manifest.items() if key != "notes"}))

    def read_then_replace(path):
        snapshot = read_once(path)
        replacement.replace(pointer)
        return snapshot

    monkeypatch.setattr(publication, "_read_pointer_manifest_once", read_then_replace)
    result = publication.check_publication(pointer, root_digests={manifest["sha256"]})
    assert result.manifest_sha256 == expected.manifest_sha256
    monkeypatch.setattr(publication, "_read_pointer_manifest_once", read_once)
    authority.resolve_pointer(pointer)
    with pytest.raises(publication.PublicationError) as refusal:
        publication.check_publication(pointer, root_digests={manifest["sha256"]}, frozen=expected)
    assert refusal.value.code == "PUB_MANIFEST_MISMATCH"


def test_version_replaced_after_freeze_is_refused(tmp_path, monkeypatch):
    pointer, manifest, _ = _fixture(tmp_path)
    lower = publication._frozen_from_pointer_manifest

    def freeze_then_replace(*args, **kwargs):
        frozen = lower(*args, **kwargs)
        rows = _records()
        rows[1]["draw"] += 1
        replacement, _, size = _write_version(tmp_path, rows)
        assert size == frozen.size_bytes
        replacement.replace(frozen.path)
        return frozen

    monkeypatch.setattr(publication, "_frozen_from_pointer_manifest", freeze_then_replace)
    with pytest.raises(authority.DatasetIdentityError, match="frozen version digest changed"):
        publication.check_publication(pointer, root_digests={manifest["sha256"]})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("manifest_schema_version", True),
        ("size_bytes", "coercible"),
        ("record_count", "coercible"),
        ("first_draw", []),
        ("last_draw", []),
        ("published_utc", None),
        ("dataset_lineage_id", None),
        ("predecessor_sha256", 0),
        ("notes", []),
    ],
)
def test_exact_manifest_types(tmp_path, field, value):
    pointer, manifest, _ = _fixture(tmp_path)
    manifest[field] = str(manifest[field]) if value == "coercible" else value
    _write_pointer(pointer, manifest)
    authority.resolve_pointer(pointer)
    with pytest.raises(publication.PublicationError) as refusal:
        publication.check_publication(pointer, root_digests={manifest["sha256"]})
    assert refusal.value.code == "PUB_P1_FIELDS"


@pytest.mark.parametrize("lineage", ["practice-fixture-L001", "practice-9_fixture-v2-L012"])
def test_real_root_refuses_practice_lineage(tmp_path, lineage):
    pointer, manifest, _ = _fixture(tmp_path)
    manifest["dataset_lineage_id"] = lineage
    _write_pointer(pointer, manifest)
    roots = {manifest["sha256"]}
    with pytest.raises(publication.PublicationError) as refusal:
        publication.check_publication(pointer, root_digests=roots)
    assert refusal.value.code == "PUB_P3_LINEAGE"


def test_practice_root_refused_before_pointer_lookup(tmp_path):
    with pytest.raises(publication.PublicationError, match="U1 checks real published versions only") as refusal:
        publication.check_publication(tmp_path / "missing.json", practice_root=True)
    assert refusal.value.code == "PUB_PRACTICE_ROOT"


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        ({"date": "2040-02-30"}, "PUB_P4_RECORDS"),
        ({"date": "2040-1-01"}, "PUB_P4_RECORDS"),
        ({"session": []}, "PUB_P4_RECORDS"),
        ({"draw": 1.0}, "PUB_P4_RECORDS"),
        ({"draw": "001"}, "PUB_P4_RECORDS"),
        ({"draw": 1000}, "PUB_P4_RECORDS"),
        ({"draw": -1}, "PUB_P4_RECORDS"),
        ({"extra": 1}, "PUB_P4_RECORDS"),
        ({"session": "evening"}, "PUB_P5_ORDER"),
    ],
    ids=("calendar", "padding", "session", "float", "string", "high", "negative", "extra", "duplicate"),
)
def test_record_contract(tmp_path, edit, code):
    rows = _records()
    rows[1].update(edit)
    pointer, manifest, _ = _fixture(tmp_path, rows)
    with pytest.raises(publication.PublicationError) as refusal:
        publication.check_publication(pointer, root_digests={manifest["sha256"]})
    assert refusal.value.code == code


def test_predecessor_is_a_record_prefix(tmp_path):
    pointer, manifest, _ = _fixture(tmp_path)
    retained_dir = tmp_path / "retained"
    retained_dir.mkdir()
    prior, manifest["predecessor_sha256"], _ = _write_version(retained_dir, _records()[:2], indent=2)
    _write_pointer(pointer, manifest)
    with pytest.raises(publication.PublicationError) as refusal:
        publication.check_publication(pointer)
    assert refusal.value.code == "PUB_P6_PREDECESSOR"
    publication.check_publication(pointer, retained_dir=retained_dir)
    prior.rename(tmp_path / prior.name)
    publication.check_publication(pointer)


def test_retained_search_does_not_reopen_current_version(tmp_path, monkeypatch):
    pointer, manifest, version = _fixture(tmp_path)
    alias = tmp_path / f"daily3-20400102T000000000000Z-{manifest['sha256'][:12]}.json"
    alias.symlink_to(version)
    manifest["predecessor_sha256"] = manifest["sha256"]
    _write_pointer(pointer, manifest)
    read = Mock(wraps=publication._read_regular_bytes)
    monkeypatch.setattr(publication, "_read_regular_bytes", read)

    with pytest.raises(publication.PublicationError) as refusal:
        publication.check_publication(pointer)
    assert refusal.value.code == "PUB_P6_PREDECESSOR"
    read.assert_called_once_with(str(version))


@pytest.mark.parametrize("defect", ["digest", "name", "prefix", "float", "malformed"])
def test_predecessor_checks_bytes_and_records(tmp_path, defect):
    rows = _records()
    pointer, manifest, _ = _fixture(tmp_path, rows)
    prior = rows[:2]
    if defect == "prefix":
        prior[1]["draw"] += 1
    elif defect == "float":
        prior[1]["draw"] = float(prior[1]["draw"])
    elif defect == "malformed":
        prior = {"records": prior}
    path, manifest["predecessor_sha256"], _ = _write_version(tmp_path, prior)
    if defect == "digest":
        path.write_bytes(b"[]")
    elif defect == "name":
        path.rename(tmp_path / "wrong-name.json")
    _write_pointer(pointer, manifest)
    with pytest.raises(publication.PublicationError) as refusal:
        publication.check_publication(pointer)
    assert refusal.value.code == "PUB_P6_PREDECESSOR"
