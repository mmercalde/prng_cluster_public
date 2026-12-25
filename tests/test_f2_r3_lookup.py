"""F2 fix round 3 (s447a; owner 2026-12-19 9:02 PM, items 1, 2, 5 and 6): failed lookups.

Beta X-F2-POINTER-READ R1 Q4/Q7: `os.path.exists` returns False for any OSError, so an
I/O or permission error looking up a file was taken as absence. Round 3 decides existence
by an explicit `os.stat` at the two sites:

- item 1, the version file a pointer names (`_frozen_from_pointer_manifest`): genuine
  absence is still a refusal; any other lookup error raises `NamedVersionLookupError` (a
  `PointerResolutionError`, so case 1's class is unchanged) and case 2 records
  `check_error` beside the pointer's digest. Case 2's containment lookups are strict too.
- item 2, the pointer beside an explicit version (`resolve_dataset_path` case 2): genuine
  absence still gives no pointer evidence; any other lookup error raises before a record
  is returned (stated limit L9: "case 2 raises, as on f7546c4").

Lookup tests inject `OSError(EIO)` into `os.stat` / `os.lstat` for one path at one call
number, or produce a real `PermissionError` / `ELOOP` with a synthetic folder or link.
The explicit open and the checked descriptor's size probe cover the B181 I/O stages
that replaced the two path size probes. Every fixture is synthetic (a counter pattern)
under pytest's tmp_path. Nothing here measures hit rate.

Also here (item 6): an open count that does not depend on the module's names (an audit
hook on "open" in a child process), and the reopen-through-io.open mutant it must see.
"""
import errno
import hashlib
import json
import os
import subprocess
import sys

import pytest

import miner.dataset_authority as da

# Round 2's module has no NamedVersionLookupError; this fallback only lets this file collect
# there (for the round 2 comparison in READY_s447a). On round 3 it is the real class.
_LOOKUP_ERR = getattr(da, "NamedVersionLookupError", da.PointerResolutionError)
_LOOKUP_ONLY = getattr(da, "NamedVersionLookupError", ())     # absence controls

ROOT_SKIP = pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0,
                               reason="root ignores folder permissions; the real "
                                      "PermissionError cannot be produced")


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _version(pub, stamp, n):
    data = json.dumps([{"draw_index": i, "value": (i * 7 + n) % 1000}
                       for i in range(n)]).encode()
    s = _sha(data)
    fn = f"daily3-{stamp}Z-{s[:12]}.json"
    with open(os.path.join(pub, fn), "wb") as f:
        f.write(data)
    m = {"manifest_schema_version": 1, "version_id": fn[:-5], "filename": fn, "sha256": s,
         "size_bytes": len(data), "record_count": n, "dataset_lineage_id": "synthetic-s447a",
         "published_utc": stamp + "Z", "predecessor_sha256": None,
         "first_draw": None, "last_draw": None}
    return fn, s, m, data


def _build(root, layout="plain"):
    """A synthetic publication. layout: plain | symlinked_dir (pub -> realpub) |
    escaping_link (pub/<v1> -> outside/<v1>, a link out of the folder)."""
    real = os.path.join(root, "realpub")
    os.makedirs(real)
    v1 = _version(real, "20261201T000000000000", 40)
    v2 = _version(real, "20261202T000000000000", 41)
    m1 = json.dumps(v1[2], indent=2).encode()
    with open(os.path.join(real, da.POINTER_MANIFEST_NAME), "wb") as f:
        f.write(m1)
    with open(os.path.join(real, da.LEGACY_ALIAS_NAME), "wb") as f:
        f.write(b"[]")
    pub = real
    if layout == "symlinked_dir":
        pub = os.path.join(root, "pub")
        os.symlink(real, pub)
    elif layout == "escaping_link":
        out = os.path.join(root, "outside")
        os.makedirs(out)
        os.replace(os.path.join(real, v1[0]), os.path.join(out, v1[0]))
        os.symlink(os.path.join(out, v1[0]), os.path.join(real, v1[0]))
    return {"root": root, "pub": pub, "real": real, "v1": v1, "v2": v2, "m1": m1,
            "ptr": os.path.join(pub, da.POINTER_MANIFEST_NAME),
            "alias": os.path.join(pub, da.LEGACY_ALIAS_NAME),
            "ex": os.path.join(pub, v1[0])}


@pytest.fixture
def lay(tmp_path, monkeypatch):
    monkeypatch.setattr(da, "_utc_now_iso", lambda: "2026-12-19T00:00:00.000000Z")
    monkeypatch.setattr(da, "local_node_identity", lambda: "node-s447a")
    return _build(str(tmp_path))


def _inject(monkeypatch, fn_name, path, nth, exc):
    """Raise `exc` on the nth call of os.<fn_name> for exactly `path`; count every call."""
    real = getattr(os, fn_name)
    calls = []

    def wrapper(p, *a, **k):
        if isinstance(p, (str, bytes, os.PathLike)) and os.fspath(p) == path:
            calls.append(1)
            if len(calls) == nth:
                raise exc
        return real(p, *a, **k)
    monkeypatch.setattr(os, fn_name, wrapper)
    return calls


def _eio():
    return OSError(errno.EIO, "Input/output error (injected, s447a)")


def _resolve(lay, case, **kw):
    return da.resolve_dataset_path(lay["alias"] if case == "case1" else lay["ex"], **kw)


def _assert_check_error(lay, fr):
    assert fr.manifest_sha256 is None and fr.manifest_path is None
    assert fr.beside_pointer_sha256 == _sha(lay["m1"]), "the digest of the bytes read"
    assert fr.beside_pointer_status == da.BESIDE_POINTER_CHECK_ERROR
    assert fr.sha256 == lay["v1"][1]


# ============================================================ the stat calls, numbered
# Each `os.stat` call on that exact path during one resolve, in order (healthy tree):
#   case 2, v1:      #1 exists(abs_path)   resolve_dataset_path, explicit file exists
#                    #2 _stat_says_present(target)  _frozen_from_pointer_manifest (item 1)
#   case 2, pointer: #1 _stat_says_present(pointer)  resolve_dataset_path (item 2)
#   case 1, pointer: #1 exists(pointer)    resolve_dataset_path, alias branch
#                    #2 exists(pointer)    _read_pointer_manifest_once
#   case 1, v1:      #1 _stat_says_present(target)  (item 1, shared with case 2's #2)
STAT_CALLS = {("case2", "v1"): 2, ("case2", "ptr"): 1, ("case1", "ptr"): 2, ("case1", "v1"): 1}


@pytest.mark.parametrize("case,which", sorted(STAT_CALLS))
def test_stat_call_numbering_pinned(lay, monkeypatch, case, which):
    """The call numbers in STAT_ROWS below are these; a change in the count fails here."""
    calls = _inject(monkeypatch, "stat", lay["ex"] if which == "v1" else lay["ptr"],
                    10 ** 9, None)
    _resolve(lay, case)
    assert len(calls) == STAT_CALLS[(case, which)]


# (case, path, call number) -> what an injected OSError(EIO) gives now, and what it gave in
# round 2 (s442a), for the READY table. "unchanged" rows are outside the owner's items 1-2.
STAT_ROWS = {
    "case2 v1 #1 explicit exists (unchanged)": ("case2", "v1", 1, ("raise", da.PointerResolutionError, "does not exist")),
    "case2 v1 #2 named-file lookup (item 1)": ("case2", "v1", 2, ("status", "check_error")),
    "case2 ptr #1 beside-pointer lookup (item 2)": ("case2", "ptr", 1, ("raise", OSError, "injected")),
    "case1 ptr #1 alias pointer exists (unchanged)": ("case1", "ptr", 1, ("raise", da.PointerResolutionError, "refusing to dispatch")),
    "case1 ptr #2 read-once exists (unchanged)": ("case1", "ptr", 2, ("raise", da.PointerResolutionError, "not found")),
    "case1 v1 #1 named-file lookup (item 1, class unchanged)": ("case1", "v1", 1, ("raise", _LOOKUP_ERR, "looking up")),
}


@pytest.mark.parametrize("row", sorted(STAT_ROWS))
def test_injected_eio_at_each_stat_call(lay, monkeypatch, row):
    case, which, nth, want = STAT_ROWS[row]
    path = lay["ex"] if which == "v1" else lay["ptr"]
    calls = _inject(monkeypatch, "stat", path, nth, _eio())
    if want[0] == "status":
        fr = _resolve(lay, case)
        assert len(calls) >= nth, "the injected call was reached"
        _assert_check_error(lay, fr)
        return
    with pytest.raises(want[1], match=want[2]) as ei:
        _resolve(lay, case)
    assert len(calls) == nth, "raised at the injected call, not later"
    if want[1] is OSError:
        assert type(ei.value) is OSError and ei.value.errno == errno.EIO
        assert not isinstance(ei.value, da.DatasetAuthorityError)


def test_injected_eio_at_explicit_open(lay, monkeypatch):
    hits = []
    failure = _eio()

    def open_with_eio(path, mode):
        assert (path, mode) == (lay["ex"], "rb")
        hits.append(path)
        raise failure

    monkeypatch.setattr(da, "open", open_with_eio, raising=False)
    with pytest.raises(OSError, match="injected") as ei:
        _resolve(lay, "case2")
    assert hits == [lay["ex"]]
    assert ei.value is failure and ei.value.errno == errno.EIO


@pytest.mark.parametrize("case", ["case1", "case2"])
def test_injected_eio_at_named_file_size_probe(lay, monkeypatch, case):
    checked_fds = []
    hits = []
    failure = _eio()
    real_open = da._open_named_version
    real_fstat = os.fstat

    def remember_checked_open(path, pointer):
        assert path == lay["ex"]
        stream = real_open(path, pointer)
        checked_fds.append(stream.fileno())
        return stream

    def fstat_with_eio(fd):
        if fd in checked_fds:
            hits.append(fd)
            raise failure
        return real_fstat(fd)

    monkeypatch.setattr(da, "_open_named_version", remember_checked_open)
    monkeypatch.setattr(os, "fstat", fstat_with_eio)
    if case == "case2":
        _assert_check_error(lay, _resolve(lay, case))
    else:
        with pytest.raises(OSError, match="injected") as ei:
            _resolve(lay, case)
        assert ei.value is failure and ei.value.errno == errno.EIO
    assert len(hits) == 1 and hits == checked_fds


def test_item1_case1_keeps_its_class_and_chains_the_lookup_error(lay, monkeypatch):
    """Case 1's error contract (READY_s447a): still a PointerResolutionError (so every caller
    catching DatasetAuthorityError still catches it); the message says the lookup failed,
    not that the file is absent; the OSError is the cause."""
    _inject(monkeypatch, "stat", lay["ex"], 1, _eio())
    with pytest.raises(da.PointerResolutionError) as ei:
        da.resolve_pointer(lay["ptr"])
    assert isinstance(ei.value, da.NamedVersionLookupError)
    assert "does not exist" not in str(ei.value)
    assert isinstance(ei.value.__cause__, OSError) and ei.value.__cause__.errno == errno.EIO


def test_item1_and_item2_eio_beside_a_pointer_naming_another_version(lay, monkeypatch):
    """The pointer names v2: an EIO looking up v2 is check_error (was refused_as_manifest)."""
    m2 = json.dumps(lay["v2"][2]).encode()
    with open(lay["ptr"], "wb") as f:
        f.write(m2)
    _inject(monkeypatch, "stat", os.path.join(lay["pub"], lay["v2"][0]), 1, _eio())
    fr = _resolve(lay, "case2")
    assert fr.beside_pointer_status == "check_error"
    assert fr.beside_pointer_sha256 == _sha(m2) and fr.manifest_sha256 is None


# ============================================================ containment lookups (lstat)
LSTAT_ROWS = {
    # (layout, case, path key, call number, want)
    "plain case2 lstat(v1)": ("plain", "case2", "ex", 1, "check_error"),
    "plain case2 lstat(pub)": ("plain", "case2", "pub", 1, "check_error"),
    "plain case1 lstat(v1) (unchanged)": ("plain", "case1", "ex", 1, "manifest"),
    "symlinked_dir case2 lstat(pub link)": ("symlinked_dir", "case2", "pub", 1, "check_error"),
    "escaping_link case2 lstat(v1 link)": ("escaping_link", "case2", "ex", 1, "check_error"),
}


@pytest.mark.parametrize("row", sorted(LSTAT_ROWS))
def test_containment_lookup_error_is_check_error_in_case2(tmp_path, monkeypatch, row):
    """Non-strict realpath swallows an lstat error (posixpath._joinrealpath) and goes on as if
    that part were not a link. Round 2: refused_as_manifest for a symlinked folder, and the
    escaping link ACCEPTED as this file's manifest. Round 3 (case 2): check_error."""
    layout, case, key, nth, want = LSTAT_ROWS[row]
    monkeypatch.setattr(da, "_utc_now_iso", lambda: "2026-12-19T00:00:00.000000Z")
    monkeypatch.setattr(da, "local_node_identity", lambda: "node-s447a")
    lay = _build(str(tmp_path), layout)
    calls = _inject(monkeypatch, "lstat", lay[key], nth, _eio())
    fr = _resolve(lay, case)
    assert len(calls) >= nth, "the injected lstat was reached"
    if want == "manifest":
        assert fr.manifest_sha256 == _sha(lay["m1"])
    else:
        _assert_check_error(lay, fr)


@pytest.mark.parametrize("layout,want", [("plain", None), ("symlinked_dir", None),
                                         ("escaping_link", "refused_as_manifest")])
def test_containment_controls_without_errors(tmp_path, monkeypatch, layout, want):
    """Strict lookups change nothing on a healthy tree: own manifest in a plain or symlinked
    folder; a link out of the folder is still refused."""
    monkeypatch.setattr(da, "_utc_now_iso", lambda: "2026-12-19T00:00:00.000000Z")
    lay = _build(str(tmp_path), layout)
    fr = _resolve(lay, "case2")
    assert fr.beside_pointer_status == want
    assert (fr.manifest_sha256 == _sha(lay["m1"])) == (want is None)


# ============================================================ real errors, no injection
@ROOT_SKIP
def test_item1_real_permission_error_on_named_file_lookup(lay, monkeypatch):
    """A real PermissionError at the named-file stat: the publication folder loses its search
    bit after the pointer bytes were read and decoded (the explicit file was already hashed).
    Round 2: refused_as_manifest. Round 3: check_error."""
    real_decode = da._decode_pointer_bytes
    locked = []

    def decode_then_lock(b):
        out = real_decode(b)
        os.chmod(lay["pub"], 0o600)
        locked.append(1)
        return out
    os.chmod(lay["pub"], 0o600)
    try:
        with pytest.raises(PermissionError):
            os.stat(lay["ex"])              # the real error, shown directly first
    finally:
        os.chmod(lay["pub"], 0o755)
    monkeypatch.setattr(da, "_decode_pointer_bytes", decode_then_lock)
    try:
        fr = _resolve(lay, "case2")
    finally:
        os.chmod(lay["pub"], 0o755)
    assert locked
    _assert_check_error(lay, fr)


@ROOT_SKIP
def test_item1_real_permission_error_case1_keeps_its_class(lay, monkeypatch):
    real_decode = da._decode_pointer_bytes

    def decode_then_lock(b):
        out = real_decode(b)
        os.chmod(lay["pub"], 0o600)
        return out
    monkeypatch.setattr(da, "_decode_pointer_bytes", decode_then_lock)
    try:
        with pytest.raises(da.NamedVersionLookupError) as ei:
            _resolve(lay, "case1")
    finally:
        os.chmod(lay["pub"], 0o755)
    assert isinstance(ei.value.__cause__, PermissionError)


@ROOT_SKIP
def test_item2_real_permission_error_on_beside_pointer_lookup(lay):
    """Beta's reproduction without injection: a pointer override in a non-searchable
    synthetic folder. Round 2: returned with no pointer evidence. Round 3: raises (L9)."""
    locked = os.path.join(lay["root"], "locked")
    os.makedirs(locked)
    ptr = os.path.join(locked, da.POINTER_MANIFEST_NAME)
    with open(ptr, "wb") as f:
        f.write(lay["m1"])
    os.chmod(locked, 0o600)
    try:
        with pytest.raises(PermissionError):
            os.stat(ptr)                    # the real error, shown directly
        with pytest.raises(PermissionError):
            da.resolve_dataset_path(lay["ex"], pointer_manifest=ptr)
    finally:
        os.chmod(locked, 0o755)


def test_item2_symlink_loop_pointer_raises(lay):
    """A real ELOOP at the beside pointer (a self-referencing link): round 2 returned with no
    pointer evidence (exists() is False); round 3 raises, as L9 says."""
    os.remove(lay["ptr"])
    os.symlink(lay["ptr"], lay["ptr"])
    with pytest.raises(OSError) as ei:
        _resolve(lay, "case2")
    assert ei.value.errno == errno.ELOOP


def test_item1_symlink_loop_named_file_is_check_error(lay):
    """A real ELOOP at the named version file (pointer names v2, v2 is a self-loop link):
    round 2 refused_as_manifest; round 3 check_error."""
    v2p = os.path.join(lay["pub"], lay["v2"][0])
    m2 = json.dumps(lay["v2"][2]).encode()
    with open(lay["ptr"], "wb") as f:
        f.write(m2)
    os.remove(v2p)
    os.symlink(v2p, v2p)
    fr = _resolve(lay, "case2")
    assert fr.beside_pointer_status == "check_error" and fr.beside_pointer_sha256 == _sha(m2)


# ============================================================ absence controls (unchanged)
def test_absent_named_file_still_refused(lay):
    """Genuine absence at the named file: case 2 refused_as_manifest, case 1 the plain
    PointerResolutionError 'does not exist' (not the lookup-error subclass)."""
    os.remove(lay["ex"].replace(lay["pub"], lay["real"]))     # v1 gone; explicit arg is v2
    lay["ex"] = os.path.join(lay["pub"], lay["v2"][0])
    fr = _resolve(lay, "case2")
    assert fr.beside_pointer_status == "refused_as_manifest"
    assert fr.beside_pointer_sha256 == _sha(lay["m1"])
    with pytest.raises(da.PointerResolutionError, match="does not exist") as ei:
        da.resolve_pointer(lay["ptr"])
    assert not isinstance(ei.value, _LOOKUP_ONLY)


def test_dangling_link_named_file_still_refused(lay):
    """The existing dangling-link result is kept: refused_as_manifest / does not exist."""
    v2p = os.path.join(lay["pub"], lay["v2"][0])
    m2 = json.dumps(lay["v2"][2]).encode()
    with open(lay["ptr"], "wb") as f:
        f.write(m2)
    os.remove(v2p)
    os.symlink(os.path.join(lay["root"], "nowhere.json"), v2p)
    fr = _resolve(lay, "case2")
    assert fr.beside_pointer_status == "refused_as_manifest"
    with pytest.raises(da.PointerResolutionError, match="does not exist") as ei:
        da.resolve_pointer(lay["ptr"])
    assert not isinstance(ei.value, _LOOKUP_ONLY)


@pytest.mark.parametrize("how", ["no_pointer", "dangling_link", "override_missing_folder",
                                 "override_through_a_file"])
def test_absent_beside_pointer_still_no_evidence(lay, how):
    """Genuine absence at the beside pointer: the record carries no pointer evidence, as in
    round 2 and at f7546c4 (FileNotFoundError, a dangling link, NotADirectoryError)."""
    kw = {}
    if how == "no_pointer":
        os.remove(lay["ptr"])
    elif how == "dangling_link":
        os.remove(lay["ptr"])
        os.symlink(os.path.join(lay["root"], "nowhere.json"), lay["ptr"])
    elif how == "override_missing_folder":
        kw["pointer_manifest"] = os.path.join(lay["root"], "no_such_dir", da.POINTER_MANIFEST_NAME)
    else:
        kw["pointer_manifest"] = os.path.join(lay["ex"], da.POINTER_MANIFEST_NAME)  # ENOTDIR
    fr = _resolve(lay, "case2", **kw)
    assert fr.manifest_sha256 is None and fr.manifest_path is None
    assert fr.beside_pointer_sha256 is None and fr.beside_pointer_status is None
    assert fr.sha256 == lay["v1"][1]


def test_stat_says_present_unit(tmp_path):
    f = tmp_path / "f"
    f.write_bytes(b"x")
    assert da._stat_says_present(str(f)) is True
    assert da._stat_says_present(str(tmp_path / "absent")) is False
    assert da._stat_says_present(str(f / "under_a_file")) is False      # ENOTDIR
    assert da._stat_says_present(str(tmp_path) + "/nul\x00") is False   # as exists() did
    loop = tmp_path / "loop"
    os.symlink(str(loop), str(loop))
    with pytest.raises(OSError) as ei:
        da._stat_says_present(str(loop))
    assert ei.value.errno == errno.ELOOP


# ============================================================ item 6: independent open count
_CHILD = r'''
import importlib.util, io, json, os, sys
mod_file, arg, pointer, mutant = sys.argv[1:5]
spec = importlib.util.spec_from_file_location("da_child", mod_file)
da = importlib.util.module_from_spec(spec)
sys.modules["da_child"] = da
spec.loader.exec_module(da)
if mutant == "reopen_case1":          # Beta's mutant: reopen through io.open, read, discard
    real = da._read_pointer_manifest_once
    def wrapped(p):
        out = real(p)
        with io.open(p, "rb") as f:
            f.read()
        return out
    da._read_pointer_manifest_once = wrapped
elif mutant == "reopen_case2":        # the same, around the case-2 classifier
    real2 = da._classify_beside_pointer
    def wrapped2(p, *a, **k):
        out = real2(p, *a, **k)
        with io.open(p, "rb") as f:
            f.read()
        return out
    da._classify_beside_pointer = wrapped2
target = os.path.realpath(pointer)
state = {"on": False, "n": 0}
def hook(event, args):
    if state["on"] and event == "open" and isinstance(args[0], (str, bytes)):
        p = os.fsdecode(args[0])
        if os.path.realpath(p) == target:
            state["n"] += 1
sys.addaudithook(hook)
state["on"] = True
fr = da.resolve_dataset_path(arg)
state["on"] = False
print(json.dumps({"opens": state["n"], "manifest": fr.manifest_sha256}))
'''


def _child_open_count(lay, case, mutant="none"):
    arg = lay["alias"] if case == "case1" else lay["ex"]
    r = subprocess.run([sys.executable, "-I", "-c", _CHILD, da.__file__, arg, lay["ptr"], mutant],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("case", ["case1", "case2"])
def test_pointer_opened_once_by_audit_hook(lay, case):
    """Item 6: every open of the pointer, by any name (builtins.open, io.open, os.open,
    io.FileIO), counted by a scoped audit hook in a child process. Exactly one per resolve."""
    out = _child_open_count(lay, case)
    assert out["opens"] == 1, out
    assert out["manifest"] == _sha(lay["m1"])


@pytest.mark.parametrize("case,mutant", [("case1", "reopen_case1"), ("case2", "reopen_case2")])
def test_audit_hook_count_sees_a_discarded_io_open_reread(lay, case, mutant):
    """The count is not blind: with Beta's mutant (the helper reopens the pointer through
    io.open and discards the bytes) it reads 2. The module-local spy
    (test_f2_r1_beside_pointer.test_pointer_opened_once_per_resolve) misses this route."""
    out = _child_open_count(lay, case, mutant)
    assert out["opens"] == 2, out
