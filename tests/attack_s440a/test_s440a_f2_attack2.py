"""ATTACK round 2 (s440a) on F2 fix round 1 (s436a): case 2 of resolve_dataset_path.

Every fixture is synthetic (a counter pattern) written under pytest's tmp_path. No real dataset
file, published pointer, raw page or draw value is opened. Nothing here measures hit rate.

Strict xfails are the breaks and gaps of ATTACK_s440a.md. The plain tests kill mutants that
survive the three F2 test files (X06, X07, X11, X13, X17 of ATTACK_s440a.md). The
`test_today_*` tests pinned what round 1 recorded for exceptions that are not the pointer
check's own refusals. F2 fix round 2 (s442a; owner 2026-12-19 16:38 item 4, 18:46 points 1, 5, 7)
updated them to the round-2 table (check_error) and flipped BREAK-1 to a passing test; the rows
changed are listed in READY_s442a.md.
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import textwrap

import pytest

import miner.dataset_authority as da

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE_REV = "f7546c4"


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _version(pub, stamp, n):
    data = json.dumps([{"draw_index": i, "value": (i * 7 + n) % 1000} for i in range(n)]).encode()
    s = _sha(data)
    fn = f"daily3-{stamp}Z-{s[:12]}.json"
    with open(os.path.join(pub, fn), "wb") as f:
        f.write(data)
    m = {"manifest_schema_version": 1, "version_id": fn[:-5], "filename": fn, "sha256": s,
         "size_bytes": len(data), "record_count": n, "dataset_lineage_id": "synthetic-s440a",
         "published_utc": stamp + "Z", "predecessor_sha256": None,
         "first_draw": None, "last_draw": None}
    return fn, s, m, data


@pytest.fixture
def lay(tmp_path, monkeypatch):
    monkeypatch.setattr(da, "_utc_now_iso", lambda: "2026-12-19T00:00:00.000000Z")
    monkeypatch.setattr(da, "local_node_identity", lambda: "node-s440a")
    pub = tmp_path / "pub"
    pub.mkdir()
    v1 = _version(str(pub), "20261201T000000000000", 40)
    v2 = _version(str(pub), "20261202T000000000000", 41)
    ptr = pub / da.POINTER_MANIFEST_NAME
    ptr.write_bytes(json.dumps(v1[2], indent=2).encode())
    return {"root": str(tmp_path), "pub": str(pub), "ptr": str(ptr), "v1": v1, "v2": v2,
            "ex": os.path.join(str(pub), v1[0])}


def _base_module(tmp_path):
    """The f7546c4 module, from git, loaded under its own name (no repo file is changed)."""
    try:
        src = subprocess.run(["git", "-C", REPO, "show", f"{BASE_REV}:miner/dataset_authority.py"],
                             check=True, capture_output=True).stdout
    except Exception as e:                                   # pragma: no cover
        pytest.skip(f"git show {BASE_REV} unavailable: {e}")
    p = tmp_path / "da_f7546c4.py"
    p.write_bytes(src)
    spec = importlib.util.spec_from_file_location("da_f7546c4_s440a", str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod._utc_now_iso = lambda: "2026-12-19T00:00:00.000000Z"
    mod.local_node_identity = lambda: "node-s440a"
    return mod


def _w(path, obj):
    with open(path, "wb") as f:
        f.write(obj if isinstance(obj, bytes) else json.dumps(obj).encode())


# ------------------------------------------------------------------ item 1: byte identity

@pytest.mark.parametrize("variant", ["abs_arg", "relative_arg", "relative_explicit",
                                     "vrc_false", "symlinked_dir"])
def test_undamaged_variants_byte_identical_to_f7546c4(lay, tmp_path, monkeypatch, variant):
    """Kills X07 (manifest_path made absolute). READY pins 4 cases; these are 5 more."""
    old = _base_module(tmp_path)
    monkeypatch.chdir(lay["root"])
    link = os.path.join(lay["root"], "publink")
    os.symlink(lay["pub"], link)
    a, k = {
        "abs_arg": ((lay["ex"],), {"pointer_manifest": lay["ptr"]}),
        "relative_arg": ((lay["ex"],), {"pointer_manifest": os.path.relpath(lay["ptr"])}),
        "relative_explicit": ((os.path.relpath(lay["ex"]),), {}),
        "vrc_false": ((lay["ex"],), {"verify_record_count": False}),
        "symlinked_dir": ((os.path.join(link, lay["v1"][0]),), {}),
    }[variant]
    new_doc = json.dumps(da.resolve_dataset_path(*a, **k).to_provenance(), indent=2)
    old_doc = json.dumps(old.resolve_dataset_path(*a, **k).to_provenance(), indent=2)
    assert new_doc == old_doc


def test_to_provenance_one_field_only_emits_that_field(lay):
    """Kills X06. The fields are omitted each on its own when None (READY 'The two new fields').
    Round 2 (owner 18:46 point 7): the record refuses one field without the other, so the
    one-field record is built past the constructor (object.__setattr__) to keep testing
    to_provenance's per-key omission."""
    fr = da.resolve_dataset_path(lay["ex"])
    import dataclasses
    with pytest.raises(ValueError):
        dataclasses.replace(fr, beside_pointer_status=da.BESIDE_POINTER_UNPARSEABLE)
    one = dataclasses.replace(fr)
    object.__setattr__(one, "beside_pointer_status", da.BESIDE_POINTER_UNPARSEABLE)
    keys = list(one.to_provenance())
    assert "beside_pointer_status" in keys and "beside_pointer_sha256" not in keys


# ------------------------------------------------------------------ item 2: the rule

def test_named_file_symlink_out_of_folder_is_refused_not_manifest(lay):
    """Kills X17 (containment skipped). pointer_manifest in folder B names v1; B/v1 is a symlink to
    the explicit file in another folder. The normal check refuses it (containment), so it is not
    this file's manifest; f7546c4 recorded it as the manifest (sha only)."""
    b = os.path.join(lay["root"], "B")
    os.makedirs(b)
    os.symlink(lay["ex"], os.path.join(b, lay["v1"][0]))
    p = os.path.join(b, da.POINTER_MANIFEST_NAME)
    _w(p, lay["v1"][2])
    fr = da.resolve_dataset_path(lay["ex"], pointer_manifest=p)
    assert fr.manifest_sha256 is None and fr.manifest_path is None
    assert fr.beside_pointer_status == da.BESIDE_POINTER_REFUSED
    assert fr.beside_pointer_sha256 == _sha(open(p, "rb").read())


def _set(field, value):
    def f(lay):
        m = dict(lay["v1"][2]); m[field] = value; _w(lay["ptr"], m)
    return f


def _raw_replace(old, new):
    def f(lay):
        _w(lay["ptr"], json.dumps(lay["v1"][2]).replace(old, new).encode())
    return f


def _target_dir(lay):
    m = dict(lay["v2"][2]); t = os.path.join(lay["pub"], lay["v2"][0])
    os.remove(t); os.makedirs(t); m["size_bytes"] = os.path.getsize(t); _w(lay["ptr"], m)


def _target_mode000(lay):
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root reads 0o000 files")
    os.chmod(os.path.join(lay["pub"], lay["v2"][0]), 0)
    _w(lay["ptr"], lay["v2"][2])


def _target_not_json(lay):
    data = b"not json"; s = _sha(data); fn = f"daily3-20261203T000000000000Z-{s[:12]}.json"
    with open(os.path.join(lay["pub"], fn), "wb") as f:
        f.write(data)
    _w(lay["ptr"], {"manifest_schema_version": 1, "version_id": fn[:-5], "filename": fn,
                    "sha256": s, "size_bytes": len(data), "record_count": 1})


# (layout, what case 1 (resolve_pointer) raises, what case 2 records) after round 2 (s442a).
# Case 1 raises the field-type classes raw, as at f7546c4 (stated limit, READY_s442a).
NON_OWN = {
    "size_bytes_null (TypeError)": (_set("size_bytes", None), TypeError, "refused_as_manifest"),
    "schema_version_list (TypeError)": (_set("manifest_schema_version", [1]), TypeError,
                                        "refused_as_manifest"),
    "record_count_1e400 (OverflowError)": (
        _raw_replace('"record_count": 40', '"record_count": 1e400'), OverflowError,
        "refused_as_manifest"),
    # round 2 (BREAK-1 fix): a directory is refused by the check itself, in both cases
    "named_target_is_directory (IsADirectoryError)": (_target_dir, da.DatasetIdentityError,
                                                      "refused_as_manifest"),
    # round 2: no permission = the check could not run
    "named_target_mode000 (PermissionError)": (_target_mode000, PermissionError, "check_error"),
    "named_target_not_json (JSONDecodeError)": (_target_not_json, json.JSONDecodeError,
                                                "refused_as_manifest"),
}


@pytest.mark.parametrize("case", sorted(NON_OWN))
def test_case2_non_own_check_exceptions_recorded_never_raised(lay, case):
    """Kills X11 (check catches only DatasetAuthorityError + ValueError). Each input makes
    resolve_pointer raise (raw, except the directory, which round 2 refuses); case 2 must still
    return, record the digest, and not call it the manifest, with the round-2 status
    (owner 2026-12-19 18:46 point 5; was refused_as_manifest for every row in round 1)."""
    layout, case1_exc, want = NON_OWN[case]
    layout(lay)
    with pytest.raises(Exception) as ei:
        da.resolve_pointer(lay["ptr"])
    assert type(ei.value) is case1_exc, repr(ei.value)
    fr = da.resolve_dataset_path(lay["ex"])
    assert fr.manifest_sha256 is None
    assert fr.beside_pointer_sha256 == _sha(open(lay["ptr"], "rb").read())
    assert fr.beside_pointer_status == want


# ------------------------------------------------------------------ item 5: refusals

def test_case2_dangling_symlink_pointer_returns_unrecorded_as_at_f7546c4(lay, tmp_path):
    """Kills X13 (lexists). A dangling symlink at the pointer path: f7546c4 returned with no
    manifest; round 1 must too (no refusal added)."""
    os.remove(lay["ptr"])
    os.symlink(os.path.join(lay["root"], "absent_s440a.json"), lay["ptr"])
    old = _base_module(tmp_path)
    o = old.resolve_dataset_path(lay["ex"])
    fr = da.resolve_dataset_path(lay["ex"])
    assert o.manifest_sha256 is None
    assert fr.manifest_sha256 is None and fr.beside_pointer_sha256 is None
    assert fr.beside_pointer_status is None


def _break1_layout(tmp_path):
    pub = tmp_path / "pub"
    pub.mkdir()
    v1 = _version(str(pub), "20261201T000000000000", 40)
    h = "ab" * 32
    fn = f"daily3-20261203T000000000000Z-{h[:12]}.json"
    os.mkfifo(str(pub / fn))
    (pub / da.POINTER_MANIFEST_NAME).write_text(json.dumps(
        {"manifest_schema_version": 1, "version_id": fn[:-5], "filename": fn, "sha256": h,
         "size_bytes": 0, "record_count": 0}))
    return pub, v1


def _child(code):
    try:
        return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True,
                              text=True, timeout=10)
    except subprocess.TimeoutExpired:
        pytest.fail("did not return within 10 s (blocked on the FIFO)")


def test_break1_case2_returns_when_pointer_names_a_fifo(tmp_path):
    """BREAK-1 (s440a), fixed in round 2 (s442a): was a strict xfail. The named FIFO is refused
    before any read, so case 2 returns promptly and records refused_as_manifest."""
    pub, v1 = _break1_layout(tmp_path)
    r = _child(f"""
        import sys; sys.path.insert(0, {REPO!r})
        import miner.dataset_authority as da
        fr = da.resolve_dataset_path({os.path.join(str(pub), v1[0])!r})
        print("RETURNED", fr.beside_pointer_status, fr.manifest_sha256)
    """)
    assert r.returncode == 0 and "RETURNED refused_as_manifest None" in r.stdout, (
        r.stdout, r.stderr[-400:])


def test_break1_case1_refuses_promptly_when_pointer_names_a_fifo(tmp_path):
    """BREAK-1 case 1 (hung at f7546c4 already): resolve_pointer refuses the named FIFO with
    DatasetIdentityError before any read, in a child process with a 10 s timeout."""
    pub, v1 = _break1_layout(tmp_path)
    r = _child(f"""
        import sys; sys.path.insert(0, {REPO!r})
        import miner.dataset_authority as da
        try:
            da.resolve_pointer({str(pub / da.POINTER_MANIFEST_NAME)!r})
        except da.DatasetIdentityError as e:
            print("REFUSED", "a FIFO" in str(e))
    """)
    assert r.returncode == 0 and "REFUSED True" in r.stdout, (r.stdout, r.stderr[-400:])


# ------------------------------------------------------------------ item 2: version file

@pytest.mark.xfail(strict=True, reason="GAP-3 (s440a), master-list row 'F2 GAP-3: size and record "
                   "count from other bytes' (not in round 2, owner 2026-12-19 18:46 point 4); "
                   "pre-existing at f7546c4: the record's "
                   "size_bytes is read before the digest; the round-1 check re-derives size but "
                   "does not compare it with the record, so a manifest is recorded beside a size "
                   "taken from other bytes")
def test_gap3_manifest_never_recorded_beside_a_size_from_other_bytes(lay, monkeypatch):
    A = lay["v1"][3]
    B = A + b" " * 7
    with open(lay["ex"], "wb") as f:
        f.write(B)
    real = os.path.getsize

    def getsize(p):
        r = real(p)
        if p == lay["ex"]:
            with open(p, "rb") as f:
                if f.read() == B:
                    with open(p, "wb") as g:
                        g.write(A)
        return r
    monkeypatch.setattr(os.path, "getsize", getsize)
    fr = da.resolve_dataset_path(lay["ex"])
    assert not (fr.manifest_sha256 is not None and fr.size_bytes != len(A)), (
        fr.size_bytes, len(A), fr.manifest_sha256)


# ------------------------------------------------------------------ item 4: today's table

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


# Round 2 (s442a): the check hashes and counts the named file from one checked open, through
# _sha256_stream / _count_records_stream (call 1 = the explicit file, call 2 = the check).
# Each row: (patched name, nth call, exception, what case 2 records after round 2).
TODAY = {
    "decode MemoryError": ("_decode_pointer_bytes", 1, MemoryError(), "check_error"),
    "decode NameError (programming error)": ("_decode_pointer_bytes", 1, NameError("x"), "check_error"),
    "validate NameError (programming error)": ("_validate_pointer_document", 1, NameError("x"), "check_error"),
    "containment OSError(EIO)": ("_require_containment", 1, OSError(5, "EIO"), "check_error"),
    "check sha256_file OSError(EIO)": ("_sha256_stream", 2, OSError(5, "EIO"), "check_error"),
    "check sha256_file MemoryError": ("_sha256_stream", 2, MemoryError(), "check_error"),
    "check count_records RecursionError": ("_count_records_stream", 2, RecursionError(), "check_error"),
    "check FrozenDataset TypeError": ("FrozenDataset", 1, TypeError("x"), "check_error"),
    "check count_records KeyboardInterrupt": ("_count_records_stream", 2, KeyboardInterrupt(), "RAISES"),
}


@pytest.mark.parametrize("case", sorted(TODAY))
def test_today_r1_injected_exception_recording(lay, monkeypatch, case):
    """Name kept from s440a; the rows are round 2's (READY_s442a lists each changed row)."""
    name, nth, exc, want = TODAY[case]
    monkeypatch.setattr(da, name, _raise_on(nth, exc)(getattr(da, name)))
    if want == "RAISES":
        with pytest.raises(type(exc)):
            da.resolve_dataset_path(lay["ex"])
        return
    fr = da.resolve_dataset_path(lay["ex"])
    assert fr.manifest_sha256 is None
    assert fr.beside_pointer_sha256 == _sha(open(lay["ptr"], "rb").read())
    assert fr.beside_pointer_status == want


# ------------------------------------------------------------------ item 2: torn (spliced) reads

def _first_accepted_splice(lay):
    """Smallest k where v1-pointer[:k] + v2-pointer[k:] is recorded by case 2 as v1's manifest.
    This models a NON-atomic writer (test (e)'s truncate_write mode) swapping v1 -> v2."""
    m2 = dict(lay["v2"][2], predecessor_sha256=lay["v1"][1])
    X = json.dumps(lay["v1"][2], indent=2).encode()
    Y = json.dumps(m2, indent=2).encode()
    for k in range(1, min(len(X), len(Y))):
        b = X[:k] + Y[k:]
        if b in (X, Y):
            continue
        _w(lay["ptr"], b)
        fr = da.resolve_dataset_path(lay["ex"])
        if fr.manifest_sha256 is not None:
            return k, b, fr
    return None


@pytest.mark.xfail(strict=True, reason="GAP-1 (s440a), a STATED LIMIT (owner 2026-12-19 7:06 PM; "
                   "READY_s442a Limits, 'GAP-1 torn pointer'): the pointer is replaced only by atomic "
                   "swap from the repo's own writers; a torn pointer needs a hand copy or a writer "
                   "outside the repo. A spliced pointer the normal check accepts is recorded as this "
                   "file's manifest, with no status mark")
def test_gap1_spliced_pointer_never_recorded_as_manifest(lay):
    hit = _first_accepted_splice(lay)
    assert hit is None, (f"splice at byte {hit[0]} recorded as manifest "
                         f"{hit[2].manifest_sha256[:12]}; it is neither whole pointer")


def test_gap1_spliced_pointer_digest_is_of_bytes_read(lay):
    """What does hold: the recorded digest is of the exact (spliced) bytes classified."""
    hit = _first_accepted_splice(lay)
    if hit is None:
        pytest.skip("no accepted splice in this layout")
    k, b, fr = hit
    assert fr.manifest_sha256 == _sha(b)
    assert fr.manifest_sha256 not in (_sha(json.dumps(lay["v1"][2], indent=2).encode()),)
