"""F2 fix round 2 (s442a): the last round on case 2 of resolve_dataset_path.

Owner rulings 2026-12-19: 4:38 PM item 4 (check_error), 6:46 PM points 1 (a named file that is
not a regular file is refused before any read, both cases), 5 (check_error scope), 7 (the record
checks its own beside fields). The rule: a fault in the bytes or fields of a file is
`unparseable` or `refused_as_manifest`; a check that could not run is `check_error`.
KeyboardInterrupt and SystemExit propagate. Refused wins over not_this_version.

Every fixture is synthetic (a counter pattern) written under pytest's tmp_path. No real dataset
file, published pointer, raw page or draw value is opened. Nothing here measures hit rate.
"""
import dataclasses
import hashlib
import json
import os
import socket
import stat

import pytest

import miner.dataset_authority as da


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _version(pub, stamp, n, data=None):
    if data is None:
        data = json.dumps([{"draw_index": i, "value": (i * 7 + n) % 1000}
                           for i in range(n)]).encode()
    s = _sha(data)
    fn = f"daily3-{stamp}Z-{s[:12]}.json"
    with open(os.path.join(pub, fn), "wb") as f:
        f.write(data)
    m = {"manifest_schema_version": 1, "version_id": fn[:-5], "filename": fn, "sha256": s,
         "size_bytes": len(data), "record_count": n, "dataset_lineage_id": "synthetic-s442a",
         "published_utc": stamp + "Z", "predecessor_sha256": None,
         "first_draw": None, "last_draw": None}
    return fn, s, m, data


def _w(path, obj):
    with open(path, "wb") as f:
        f.write(obj if isinstance(obj, bytes) else json.dumps(obj).encode())


@pytest.fixture
def lay(tmp_path, monkeypatch):
    monkeypatch.setattr(da, "_utc_now_iso", lambda: "2026-12-19T00:00:00.000000Z")
    monkeypatch.setattr(da, "local_node_identity", lambda: "node-s442a")
    pub = tmp_path / "pub"
    pub.mkdir()
    v1 = _version(str(pub), "20261201T000000000000", 40)
    v2 = _version(str(pub), "20261202T000000000000", 41)
    ptr = pub / da.POINTER_MANIFEST_NAME
    ptr.write_bytes(json.dumps(v1[2], indent=2).encode())
    return {"root": str(tmp_path), "pub": str(pub), "ptr": str(ptr), "v1": v1, "v2": v2,
            "ex": os.path.join(str(pub), v1[0])}


def _case2(lay):
    fr = da.resolve_dataset_path(lay["ex"])
    assert fr.manifest_sha256 is None and fr.manifest_path is None
    assert fr.beside_pointer_sha256 == _sha(open(lay["ptr"], "rb").read())
    return fr.beside_pointer_status


def _name_for(content):
    return f"daily3-20261203T000000000000Z-{_sha(content)[:12]}.json"


def _point_at(lay, fn, sha, size, records=0):
    _w(lay["ptr"], {"manifest_schema_version": 1, "version_id": fn[:-5], "filename": fn,
                    "sha256": sha, "size_bytes": size, "record_count": records})


# ---------------------------------------------------------------- point 1: non-regular files

def _make_dir(lay):
    fn = _name_for(b"dir")
    os.makedirs(os.path.join(lay["pub"], fn))
    _point_at(lay, fn, _sha(b"dir"), os.path.getsize(os.path.join(lay["pub"], fn)))
    return "a directory"


def _make_fifo(lay):
    fn = _name_for(b"fifo")
    os.mkfifo(os.path.join(lay["pub"], fn))
    _point_at(lay, fn, _sha(b"fifo"), 0)
    return "a FIFO"


def _make_socket(lay):
    fn = _name_for(b"sock")
    cwd = os.getcwd()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    os.chdir(lay["pub"])                  # relative bind: AF_UNIX paths are length-limited
    try:
        s.bind(fn)
    finally:
        os.chdir(cwd)
    lay.setdefault("keep", []).append(s)
    _point_at(lay, fn, _sha(b"sock"), 0)
    return "a socket"


# The FIFO is tested only in a child process with a timeout (tests/attack_s440a, BREAK-1 case 1
# and case 2), so a blocking regression fails that test instead of hanging this suite.
NON_REGULAR = {"directory": _make_dir, "socket": _make_socket}


@pytest.mark.parametrize("kind", sorted(NON_REGULAR))
def test_non_regular_named_file_refused_in_both_cases(lay, kind):
    """Case 1 raises the check's own refusal (DatasetIdentityError naming the kind); case 2
    records refused_as_manifest."""
    word = NON_REGULAR[kind](lay)
    with pytest.raises(da.DatasetIdentityError) as ei:
        da.resolve_pointer(lay["ptr"])
    assert word in str(ei.value) and "refused before any read" in str(ei.value)
    assert _case2(lay) == da.BESIDE_POINTER_REFUSED


def test_device_named_file_refused_before_read(lay, monkeypatch):
    """A device cannot be made without root, so fstat of the named file's open fd is made to
    report a character device. The refusal comes from fstat, before any read."""
    fn = _name_for(b"dev")
    target = os.path.join(lay["pub"], fn)
    _w(target, b"dev")
    _point_at(lay, fn, _sha(b"dev"), 3)
    real_fstat = os.fstat
    reads = []

    def fake_fstat(fd):
        st = real_fstat(fd)
        try:
            if os.readlink(f"/proc/self/fd/{fd}") == os.path.realpath(target):
                return os.stat_result((stat.S_IFCHR | 0o644,) + tuple(st)[1:])
        except OSError:
            pass
        return st
    monkeypatch.setattr(da.os, "fstat", fake_fstat)
    real_stream = da._sha256_stream
    monkeypatch.setattr(da, "_sha256_stream", lambda f: reads.append(f.name) or real_stream(f))
    with pytest.raises(da.DatasetIdentityError, match="a device"):
        da.resolve_pointer(lay["ptr"])
    assert reads == [], reads
    reads.clear()
    assert _case2(lay) == da.BESIDE_POINTER_REFUSED
    assert len(reads) == 1, reads                  # the explicit file only, never the device


def test_regular_named_file_unchanged_and_one_open(lay, monkeypatch):
    """The own manifest is still the manifest; the check opens the named file once for both
    the digest and the record count (one checked open)."""
    opened = []
    real = da._open_named_version
    monkeypatch.setattr(da, "_open_named_version",
                        lambda t, p: opened.append(t) or real(t, p))
    fr = da.resolve_dataset_path(lay["ex"])
    assert fr.manifest_sha256 == _sha(open(lay["ptr"], "rb").read())
    assert fr.beside_pointer_status is None and fr.beside_pointer_sha256 is None
    assert opened == [lay["ex"]]
    fp = da.resolve_pointer(lay["ptr"])
    assert (fp.sha256, fp.record_count) == (lay["v1"][1], 40)


def test_named_file_read_from_the_checked_open(lay, monkeypatch):
    """The digest and the record count come from the open that was fstat'ed, not from a second
    open by path: the named file is replaced right after the checked open, and the check still
    reads the bytes it checked (so a FIFO swapped in after the check could not block it)."""
    other = os.path.join(lay["root"], "other.json")
    _w(other, json.dumps([{"draw_index": 0, "value": 1}]).encode())
    real = da._open_named_version

    def open_then_swap(t, p):
        f = real(t, p)
        os.replace(other, t)
        return f
    monkeypatch.setattr(da, "_open_named_version", open_then_swap)
    fr = da.resolve_dataset_path(lay["ex"])
    assert fr.beside_pointer_status is None, fr.beside_pointer_status
    assert fr.manifest_sha256 == _sha(open(lay["ptr"], "rb").read())


def test_open_error_on_regular_file_propagates_case1(lay):
    """No permission on a regular named file is not a refusal: case 1 raises PermissionError
    (as at f7546c4), case 2 records check_error."""
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root reads 0o000 files")
    os.chmod(lay["ex"], 0o644)
    t = os.path.join(lay["pub"], lay["v2"][0])
    os.chmod(t, 0)
    _w(lay["ptr"], lay["v2"][2])
    with pytest.raises(PermissionError):
        da.resolve_pointer(lay["ptr"])
    assert _case2(lay) == da.BESIDE_POINTER_CHECK_ERROR


# ---------------------------------------------------------------- point 5: the split, by bytes

def _ptr_bytes(lay, b):
    _w(lay["ptr"], b)


def _field(name, value):
    def f(lay):
        m = dict(lay["v1"][2]); m[name] = value; _w(lay["ptr"], m)
    return f


def _raw(old, new):
    def f(lay):
        _w(lay["ptr"], json.dumps(lay["v1"][2]).replace(old, new).encode())
    return f


def _named(data, records=1):
    def f(lay):
        fn = _name_for(data)
        _w(os.path.join(lay["pub"], fn), data)
        _point_at(lay, fn, _sha(data), len(data), records)
    return f


BYTES_RULE = {
    # S2: the pointer's own bytes do not decode -> unparseable
    "S2 not JSON (JSONDecodeError)": (lambda lay: _ptr_bytes(lay, b"{not json"), "unparseable"),
    "S2 invalid UTF-8 (UnicodeDecodeError)": (lambda lay: _ptr_bytes(lay, b"\xff\xfe{}"),
                                              "unparseable"),
    "S2 nesting 100000 (RecursionError)": (lambda lay: _ptr_bytes(lay, b"[" * 100000),
                                           "unparseable"),
    "S2 5000-digit integer (ValueError)": (_raw('"record_count": 40',
                                                '"record_count": ' + "9" * 5000), "unparseable"),
    # S3: a field of the wrong type or value -> refused_as_manifest
    "S3 size_bytes null (TypeError)": (_field("size_bytes", None), "refused_as_manifest"),
    "S3 size_bytes 'abc' (ValueError)": (_field("size_bytes", "abc"), "refused_as_manifest"),
    "S3 record_count list (TypeError)": (_field("record_count", [1]), "refused_as_manifest"),
    "S3 record_count 1e400 (OverflowError)": (_raw('"record_count": 40', '"record_count": 1e400'),
                                              "refused_as_manifest"),
    "S3 record_count NaN (ValueError)": (_raw('"record_count": 40', '"record_count": NaN'),
                                         "refused_as_manifest"),
    "S3 schema list (TypeError)": (_field("manifest_schema_version", [1]), "refused_as_manifest"),
    "S3 field missing (own refusal)": (lambda lay: _w(lay["ptr"], {k: v for k, v in
                                       lay["v1"][2].items() if k != "sha256"}),
                                       "refused_as_manifest"),
    # S4: the named file's bytes are faulty -> refused_as_manifest
    "S4 named file not JSON (JSONDecodeError)": (_named(b"not json"), "refused_as_manifest"),
    "S4 named file invalid UTF-8 (UnicodeDecodeError)": (_named(b"[\xff]"), "refused_as_manifest"),
    "S4 named file not an array (own refusal)": (_named(b"{}"), "refused_as_manifest"),
    # S4: a named file nested past the stack is a check that could not run (stated, READY)
    "S4 named file nesting 100000 (RecursionError)": (_named(b"[" * 100000 + b"]" * 100000),
                                                      "check_error"),
    # precedence: another version, refused -> refused (not not_this_version)
    "precedence other version altered": (
        lambda lay: (_w(os.path.join(lay["pub"], lay["v2"][0]), lay["v2"][3][:-1] + b" "),
                     _w(lay["ptr"], lay["v2"][2])), "refused_as_manifest"),
    "control other version intact": (lambda lay: _w(lay["ptr"], lay["v2"][2]), "not_this_version"),
}


@pytest.mark.parametrize("case", sorted(BYTES_RULE))
def test_bytes_and_fields_rule(lay, case):
    layout, want = BYTES_RULE[case]
    layout(lay)
    assert _case2(lay) == want


# ---------------------------------------------------------------- point 5: the check could not run

def _raise_on(nth, exc):
    def wrap(real):
        n = [0]

        def g(*a, **k):
            n[0] += 1
            if n[0] == nth:
                raise exc
            return real(*a, **k)
        return g
    return wrap


CHECK_RULE = {
    # (patched name, nth call in case 2, exception, status or RAISES)
    "S2 decode MemoryError": ("_decode_pointer_bytes", 1, MemoryError(), "check_error"),
    "S2 decode AttributeError": ("_decode_pointer_bytes", 1, AttributeError("x"), "check_error"),
    "S2 decode KeyboardInterrupt": ("_decode_pointer_bytes", 1, KeyboardInterrupt(), "RAISES"),
    "S2 decode SystemExit": ("_decode_pointer_bytes", 1, SystemExit(3), "RAISES"),
    "S3 validate MemoryError": ("_validate_pointer_document", 1, MemoryError(), "check_error"),
    "S3 validate RecursionError": ("_validate_pointer_document", 1, RecursionError(),
                                   "check_error"),
    "S3 validate KeyError": ("_validate_pointer_document", 1, KeyError("x"), "check_error"),
    "S3 validate SystemExit": ("_validate_pointer_document", 1, SystemExit(3), "RAISES"),
    "S4 filename check MemoryError": ("validate_version_filename", 1, MemoryError(),
                                      "check_error"),
    "S4 containment OSError(EIO)": ("_require_containment", 1, OSError(5, "EIO"), "check_error"),
    "S4 open OSError(EIO)": ("_open_named_version", 1, OSError(5, "EIO"), "check_error"),
    "S4 open PermissionError": ("_open_named_version", 1, PermissionError(13, "x"),
                                "check_error"),
    "S4 open FileNotFoundError (gone after exists)": ("_open_named_version", 1,
                                                      FileNotFoundError(2, "x"), "check_error"),
    "S4 hash OSError(EIO)": ("_sha256_stream", 2, OSError(5, "EIO"), "check_error"),
    "S4 hash MemoryError": ("_sha256_stream", 2, MemoryError(), "check_error"),
    "S4 count RecursionError": ("_count_records_stream", 2, RecursionError(), "check_error"),
    "S4 count ValueError (named file bytes)": ("_count_records_stream", 2, ValueError("x"),
                                               "refused_as_manifest"),
    "S4 count ZeroDivisionError": ("_count_records_stream", 2, ZeroDivisionError(),
                                   "check_error"),
    "S4 build TypeError": ("FrozenDataset", 1, TypeError("x"), "check_error"),
    "S4 count KeyboardInterrupt": ("_count_records_stream", 2, KeyboardInterrupt(), "RAISES"),
}


@pytest.mark.parametrize("case", sorted(CHECK_RULE))
def test_check_could_not_run_rule(lay, monkeypatch, case):
    name, nth, exc, want = CHECK_RULE[case]
    monkeypatch.setattr(da, name, _raise_on(nth, exc)(getattr(da, name)))
    if want == "RAISES":
        with pytest.raises(type(exc)):
            da.resolve_dataset_path(lay["ex"])
        return
    assert _case2(lay) == want


def test_case1_unchanged_for_check_errors(lay, monkeypatch):
    """Case 1 is not classified: an exception from the check still leaves resolve_pointer raw."""
    monkeypatch.setattr(da, "_open_named_version",
                        _raise_on(1, OSError(5, "EIO"))(da._open_named_version))
    with pytest.raises(OSError) as ei:
        da.resolve_pointer(lay["ptr"])
    assert not isinstance(ei.value, da.DatasetAuthorityError)


# ---------------------------------------------------------------- point 7: the record's fields

def _base_record(lay):
    return da.resolve_dataset_path(lay["ex"])


@pytest.mark.parametrize("sha,status", [
    ("ab" * 32, None), (None, "unparseable"), ("ab" * 32, "torn"), ("ab" * 32, ""),
    ("ab" * 32, "CHECK_ERROR")])
def test_record_refuses_bad_beside_fields(lay, sha, status):
    fr = _base_record(lay)
    with pytest.raises(ValueError):
        dataclasses.replace(fr, beside_pointer_sha256=sha, beside_pointer_status=status)
    doc = fr.to_provenance()
    doc.update(beside_pointer_sha256=sha, beside_pointer_status=status)
    with pytest.raises(ValueError):
        da.FrozenDataset(**doc)


@pytest.mark.parametrize("status", ["unparseable", "refused_as_manifest", "not_this_version",
                                    "check_error"])
def test_record_accepts_each_status_and_round_trips(lay, status):
    fr = dataclasses.replace(_base_record(lay), manifest_sha256=None, manifest_path=None,
                             beside_pointer_sha256="cd" * 32, beside_pointer_status=status)
    doc = fr.to_provenance()
    assert doc["beside_pointer_status"] == status
    again = da.FrozenDataset(**doc)
    assert again == fr and json.dumps(again.to_provenance()) == json.dumps(doc)


def test_check_error_record_round_trips(lay, monkeypatch):
    monkeypatch.setattr(da, "_open_named_version",
                        _raise_on(1, OSError(5, "EIO"))(da._open_named_version))
    fr = da.resolve_dataset_path(lay["ex"])
    assert fr.beside_pointer_status == da.BESIDE_POINTER_CHECK_ERROR
    assert da.FrozenDataset(**fr.to_provenance()) == fr


def test_undamaged_record_has_no_beside_keys(lay):
    doc = _base_record(lay).to_provenance()
    assert "beside_pointer_sha256" not in doc and "beside_pointer_status" not in doc
    assert da.FrozenDataset(**doc).to_provenance() == doc
