"""Synthetic replacements around the dataset read and run freeze."""

import builtins
import hashlib
import json
import os
from types import SimpleNamespace

import pytest

import miner.dataset_authority as da


OLD = b"[1]"
NEW = b"[20, 30]"
STAMP = "20261223T000000000000Z"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _version(data):
    return f"daily3-{STAMP}-{_sha(data)[:12]}.json"


@pytest.fixture(autouse=True)
def _pin_provenance(monkeypatch):
    monkeypatch.setattr(da, "_utc_now_iso", lambda: "2026-12-23T00:00:00.000000Z")
    monkeypatch.setattr(da, "local_node_identity", lambda: "node-b181")
    monkeypatch.setattr(da, "_RUN_FREEZE", None)
    monkeypatch.setattr(da, "_RUN_FREEZE_LABEL", None)


class _ReadHook:
    def __init__(self, stream, before_read, after_read):
        self.stream = stream
        self.before_read = before_read
        self.after_read = after_read

    def read(self, size=-1):
        if self.before_read:
            self.before_read()
            self.before_read = None
        data = self.stream.read(size)
        self.after_read(data)
        return data

    def __enter__(self):
        self.stream.__enter__()
        return self

    def __exit__(self, *exc):
        return self.stream.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _after_direct_read(monkeypatch, path, old, replace):
    hits = []

    def after_read(data):
        if data == old and not hits:
            replace()
            hits.append(data)

    def open_file(name, mode="r", *args, **kwargs):
        stream = builtins.open(name, mode, *args, **kwargs)
        if name == str(path) and mode == "rb":
            return _ReadHook(stream, None, after_read)
        return stream

    monkeypatch.setattr(da, "open", open_file, raising=False)
    return hits


def _rename_after_read(monkeypatch, path):
    path.write_bytes(OLD)
    replacement = path.with_suffix(".replacement")
    replacement.write_bytes(NEW)
    return _after_direct_read(monkeypatch, path, OLD, lambda: replacement.replace(path))


@pytest.mark.parametrize(
    "filename,source,allow_alias",
    [
        (_version(OLD), "explicit_version", False),
        ("other.json", "explicit", False),
        (da.LEGACY_ALIAS_NAME, "explicit", True),
    ],
)
def test_replacement_after_direct_read(tmp_path, monkeypatch, filename, source, allow_alias):
    path = tmp_path / filename
    hits = _rename_after_read(monkeypatch, path)

    frozen = da.resolve_dataset_path(str(path), allow_unpublished_alias=allow_alias)

    assert hits == [OLD]
    assert path.read_bytes() == NEW
    assert frozen.identity_key() == (str(path), _sha(OLD), len(OLD), 1)
    assert frozen.resolution_source == source
    assert frozen.dataset_logical_name == ("other" if filename == "other.json" else "daily3")
    assert frozen.version_id == (path.stem if source == "explicit_version" else None)
    assert frozen.manifest_path is None and frozen.manifest_sha256 is None
    assert frozen.beside_pointer_status is None and frozen.beside_pointer_sha256 is None


def test_count_off_streams_replacement_without_parsing(tmp_path, monkeypatch):
    path = tmp_path / "other.json"
    hits = _rename_after_read(monkeypatch, path)

    def unexpected_parse(*args, **kwargs):
        pytest.fail("count disabled")

    monkeypatch.setattr(da, "_count_records_stream", unexpected_parse)
    frozen = da.resolve_dataset_path(str(path), verify_record_count=False)

    assert hits == [OLD]
    assert frozen.identity_key() == (str(path), _sha(OLD), len(OLD), -1)


@pytest.mark.parametrize("old", [OLD, OLD.ljust(len(NEW))], ids=["different_size", "same_size"])
def test_same_inode_rewritten_after_read(tmp_path, monkeypatch, old):
    path = tmp_path / "other.json"
    path.write_bytes(old)
    inode = path.stat().st_ino
    hits = _after_direct_read(monkeypatch, path, old, lambda: path.write_bytes(NEW))

    frozen = da.resolve_dataset_path(str(path))

    assert hits == [old]
    assert path.stat().st_ino == inode and path.read_bytes() == NEW
    assert frozen.identity_key() == (str(path), _sha(old), len(old), 1)


@pytest.mark.parametrize("entry", ["freeze", "run_start"])
def test_run_freezes_the_read_identity(tmp_path, monkeypatch, entry):
    path = tmp_path / "other.json"
    hits = _rename_after_read(monkeypatch, path)

    if entry == "freeze":
        frozen = da.freeze_for_run(str(path), run_label="b181")
    else:
        frozen = da.run_start_dataset_gate(
            str(path),
            run_label="b181",
            provisioning_manifest=str(tmp_path / "missing-provisioning.json"),
            repo_root=str(tmp_path),
            execution_set=SimpleNamespace(remote_execution=True),
            remote_execution=True,
            write_provenance=False,
        )

    assert hits == [OLD]
    assert da.get_frozen_dataset() is frozen
    assert frozen.identity_key() == (str(path), _sha(OLD), len(OLD), 1)


def _pointer(tmp_path, data, size, count):
    target = tmp_path / _version(data)
    pointer = tmp_path / da.POINTER_MANIFEST_NAME
    pointer.write_text(json.dumps({
        "manifest_schema_version": 1,
        "version_id": target.stem,
        "filename": target.name,
        "sha256": _sha(data),
        "size_bytes": size,
        "record_count": count,
        "dataset_lineage_id": "synthetic-b181",
        "published_utc": STAMP,
        "predecessor_sha256": None,
        "first_draw": None,
        "last_draw": None,
    }), encoding="utf-8")
    return pointer, target


@pytest.mark.parametrize("verify_count", [True, False])
def test_pointer_size_comes_from_checked_open(tmp_path, monkeypatch, verify_count):
    count = 2 if verify_count else 13
    pointer, target = _pointer(tmp_path, NEW, len(NEW), count)
    target.write_bytes(OLD)
    replacement = tmp_path / "replacement"
    replacement.write_bytes(NEW)
    real_open = da._open_named_version
    hits = []

    def open_after_swap(path, pointer_path):
        assert path == str(target)
        replacement.replace(target)
        hits.append(path)
        return real_open(path, pointer_path)

    monkeypatch.setattr(da, "_open_named_version", open_after_swap)
    frozen = da.resolve_pointer(str(pointer), verify_record_count=verify_count)

    assert hits == [str(target)]
    assert frozen.identity_key() == (str(target), _sha(NEW), len(NEW), count)


def test_pointer_refuses_size_mismatch_after_open(tmp_path, monkeypatch):
    pointer, target = _pointer(tmp_path, OLD, len(NEW), 1)
    target.write_bytes(NEW)
    real_open = da._open_named_version
    hits = []

    def rewrite_before_read():
        target.write_bytes(OLD)
        hits.append(1)

    def open_then_rewrite(path, pointer_path):
        assert path == str(target)
        return _ReadHook(real_open(path, pointer_path), rewrite_before_read, lambda data: None)

    monkeypatch.setattr(da, "_open_named_version", open_then_rewrite)
    with pytest.raises(da.DatasetIdentityError) as caught:
        da.resolve_pointer(str(pointer))
    assert str(caught.value) == (
        f"published version {str(target)!r}: read {len(OLD)} bytes, "
        f"manifest claims {len(NEW)}"
    )
    assert hits == [1]


def test_pointer_refuses_size_mismatch_before_read(tmp_path, monkeypatch):
    pointer, target = _pointer(tmp_path, OLD, len(NEW), 1)
    target.write_bytes(OLD)
    real_open = da._open_named_version

    def unexpected_read():
        pytest.fail("descriptor size mismatch must be refused before reading")

    def open_with_read_guard(path, pointer_path):
        return _ReadHook(real_open(path, pointer_path), unexpected_read, lambda data: None)

    monkeypatch.setattr(da, "_open_named_version", open_with_read_guard)
    with pytest.raises(da.DatasetIdentityError) as caught:
        da.resolve_pointer(str(pointer))

    assert str(caught.value) == (
        f"published version {str(target)!r} is {len(OLD)} bytes, manifest "
        f"claims {len(NEW)}. Size is the cheap truncation check and it "
        "failed; refusing before any digest work."
    )


def test_pointer_refuses_digest_mismatch_at_equal_size(tmp_path):
    version_bytes = OLD.ljust(len(NEW))
    pointer, target = _pointer(tmp_path, version_bytes, len(version_bytes), 1)
    replacement = b"[2]".ljust(len(version_bytes))
    target.write_bytes(replacement)

    with pytest.raises(da.DatasetIdentityError) as caught:
        da.resolve_pointer(str(pointer))

    assert str(caught.value) == (
        f"published version {str(target)!r} sha256 {_sha(replacement)} does not match "
        f"the pointer manifest's {_sha(version_bytes)}. The immutable version file "
        "has been altered, or the manifest points at the wrong bytes."
    )


def test_pointer_refuses_record_count_mismatch(tmp_path):
    pointer, target = _pointer(tmp_path, OLD, len(OLD), 2)
    target.write_bytes(OLD)

    with pytest.raises(da.DatasetIdentityError) as caught:
        da.resolve_pointer(str(pointer))

    assert str(caught.value) == (
        f"published version {str(target)!r} holds 1 records, manifest claims 2"
    )
