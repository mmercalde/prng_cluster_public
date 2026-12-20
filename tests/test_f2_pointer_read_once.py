"""F2: the pointer-read fix (G-POINTER-READ-ONCE; REV9 §11, §9.6).

Beta X-6P2-SCRAPER R1 Finding 2: `resolve_pointer` parsed the pointer once and
later hashed it again by path, so a writer that replaced the pointer in between
produced a dataset digest of v1 with a manifest digest of v2. The fix reads the
pointer bytes once and parses and hashes those same bytes. For an explicit
version-form file (F2 fix round 1, owner 2026-12-19 15:20), the beside pointer's
digest is recorded as the manifest digest only if the normal pointer check accepts
those bytes and they name this file; any other beside pointer is recorded with its
digest and a status in `beside_pointer_sha256` / `beside_pointer_status`.

Every draw here is synthetic and written by the test into its own tmp_path.
Nothing here measures hit rate.

Tests (a)-(d) are the brief's gate parts. Each wraps `sha256_file` in a spy that
passes through and records the paths it hashed; assertion messages carry that
log, so a mutant that hashes the pointer by path shows the mutated line ran.
"""
import hashlib
import json
import os

import pytest

import miner.dataset_authority as da

STAMPS = {"v1": "20261201T000000000000", "v2": "20261202T000000000000",
          "v3": "20261203T000000000000"}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _publish(pub_dir, label, n_records, predecessor=None):
    """Write one synthetic version file; return (filename, sha, manifest bytes)."""
    # Synthetic draws: a plain counter pattern, not a real draw.
    records = [{"draw_index": i, "value": (i * 7 + n_records) % 1000}
               for i in range(n_records)]
    data = json.dumps(records).encode()
    sha = _sha(data)
    version_id = f"daily3-{STAMPS[label]}Z-{sha[:12]}"
    filename = version_id + ".json"
    with open(os.path.join(pub_dir, filename), "wb") as f:
        f.write(data)
    manifest = {
        "manifest_schema_version": 1,
        "version_id": version_id,
        "filename": filename,
        "sha256": sha,
        "size_bytes": len(data),
        "record_count": n_records,
        "dataset_lineage_id": "synthetic-f2",
        "published_utc": f"{STAMPS[label]}Z",
        "predecessor_sha256": predecessor,
        "first_draw": None,
        "last_draw": None,
    }
    return filename, sha, json.dumps(manifest, indent=2).encode()


@pytest.fixture
def tree(tmp_path):
    pub = tmp_path / "pub"
    pub.mkdir()
    f1, sha1, m1 = _publish(str(pub), "v1", 5, predecessor=None)
    f2, sha2, m2 = _publish(str(pub), "v2", 6, predecessor=sha1)
    pointer = pub / da.POINTER_MANIFEST_NAME
    pointer.write_bytes(m1)
    staged_v2 = tmp_path / "staged_v2_pointer.json"   # same filesystem: os.replace is atomic
    staged_v2.write_bytes(m2)
    return {"pub": str(pub), "pointer": str(pointer), "staged_v2": str(staged_v2),
            "v1": (f1, sha1, m1), "v2": (f2, sha2, m2)}


@pytest.fixture
def hash_spy(monkeypatch):
    calls = []
    real = da.sha256_file

    def spy(path):
        calls.append(os.path.abspath(path))
        return real(path)

    monkeypatch.setattr(da, "sha256_file", spy)
    return calls


def _swap_after_parse(monkeypatch, tree):
    """Replace the pointer with v2's manifest once the first parse has returned.

    `validate_version_filename` is the first call `resolve_pointer` makes after
    the pointer is parsed, and it runs before the (old) hash-by-path site. The
    swap is deterministic: no timing is involved.
    """
    real = da.validate_version_filename
    fired = []

    def hook(*args, **kwargs):
        if not fired:
            os.replace(tree["staged_v2"], tree["pointer"])
            fired.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(da, "validate_version_filename", hook)
    return fired


# (a) control ---------------------------------------------------------------

def test_a_control_no_swap(tree, hash_spy):
    f1, sha1, m1 = tree["v1"]
    frozen = da.resolve_pointer(tree["pointer"])
    assert frozen.sha256 == sha1
    assert frozen.filename == f1
    assert frozen.manifest_sha256 == _sha(m1)
    assert frozen.manifest_sha256 == _sha(open(tree["pointer"], "rb").read())
    assert frozen.manifest_path == tree["pointer"]
    assert frozen.predecessor_sha256 is None


def test_a_read_pointer_manifest_unchanged_shape(tree):
    """Public `read_pointer_manifest` still returns the parsed dict only."""
    doc = da.read_pointer_manifest(tree["pointer"])
    assert isinstance(doc, dict)
    assert doc == json.loads(tree["v1"][2])


# (b) swap between parse and the old hash site -----------------------------

def test_b_swap_between_parse_and_hash_is_never_mixed(tree, hash_spy, monkeypatch):
    f1, sha1, m1 = tree["v1"]
    f2, sha2, m2 = tree["v2"]
    fired = _swap_after_parse(monkeypatch, tree)
    frozen = da.resolve_pointer(tree["pointer"])
    assert fired, "the swap hook did not run; the test proves nothing"
    # the pointer on disk is now v2's bytes
    assert open(tree["pointer"], "rb").read() == m2

    all_v1 = (frozen.sha256 == sha1 and frozen.manifest_sha256 == _sha(m1)
              and frozen.predecessor_sha256 is None)
    all_v2 = (frozen.sha256 == sha2 and frozen.manifest_sha256 == _sha(m2)
              and frozen.predecessor_sha256 == sha1)
    assert all_v1 or all_v2, (
        f"MIXED: dataset sha256 {frozen.sha256[:12]} (v1={sha1[:12]}, v2={sha2[:12]}), "
        f"manifest_sha256 {str(frozen.manifest_sha256)[:12]} "
        f"(v1 ptr={_sha(m1)[:12]}, v2 ptr={_sha(m2)[:12]}), "
        f"predecessor {str(frozen.predecessor_sha256)[:12]}; "
        f"sha256_file calls: {hash_spy}")
    # The module reads once, so this is the all-v1 outcome.
    assert all_v1, f"expected the single-read all-v1 outcome; sha256_file calls: {hash_spy}"
    assert tree["pointer"] not in hash_spy, (
        f"pointer hashed again by path; sha256_file calls: {hash_spy}")


# (c) beside pointer for an explicit version-form file ----------------------

def test_c_beside_pointer_naming_other_version_not_recorded(tree, hash_spy):
    f1, sha1, m1 = tree["v1"]
    f2, sha2, m2 = tree["v2"]
    # pointer names v2 (B); the explicit file is v1 (A)
    os.replace(tree["staged_v2"], tree["pointer"])
    frozen = da.resolve_dataset_path(os.path.join(tree["pub"], f1))
    assert frozen.resolution_source == "explicit_version"
    assert frozen.sha256 == sha1
    assert frozen.manifest_sha256 is None, (
        f"manifest digest of another version recorded for {f1}: "
        f"{frozen.manifest_sha256[:12]} (v2 ptr={_sha(m2)[:12]}); "
        f"sha256_file calls: {hash_spy}")
    assert frozen.manifest_path is None
    assert frozen.beside_pointer_sha256 == _sha(m2)
    assert frozen.beside_pointer_status == da.BESIDE_POINTER_NOT_THIS_VERSION


def test_c_beside_pointer_naming_this_version_recorded(tree, hash_spy):
    f1, sha1, m1 = tree["v1"]
    frozen = da.resolve_dataset_path(os.path.join(tree["pub"], f1))
    assert frozen.sha256 == sha1
    assert frozen.manifest_sha256 == _sha(m1)
    assert frozen.manifest_path == tree["pointer"]
    assert frozen.beside_pointer_sha256 is None and frozen.beside_pointer_status is None


def test_c_explicit_pointer_manifest_arg_same_rule(tree, tmp_path):
    """The `pointer_manifest=` argument takes the same path as the beside pointer.

    F2 fix round 1 (owner 2026-12-19 15:20 item 1): the pointer is this file's
    manifest only when the normal pointer check accepts it, and that check looks
    for the named version file beside the pointer. A pointer elsewhere naming v1
    with no v1 file beside it is refused as a manifest; with v1's bytes beside it,
    it is accepted and recorded."""
    f1, sha1, m1 = tree["v1"]
    f2, sha2, m2 = tree["v2"]
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other = other_dir / "other_pointer.json"
    other.write_bytes(m2)
    frozen = da.resolve_dataset_path(os.path.join(tree["pub"], f1),
                                     pointer_manifest=str(other))
    assert frozen.manifest_sha256 is None and frozen.manifest_path is None
    assert frozen.beside_pointer_sha256 == _sha(m2)
    assert frozen.beside_pointer_status == da.BESIDE_POINTER_REFUSED   # no v2 file beside it
    other.write_bytes(m1)
    frozen = da.resolve_dataset_path(os.path.join(tree["pub"], f1),
                                     pointer_manifest=str(other))
    assert frozen.manifest_sha256 is None and frozen.manifest_path is None
    assert frozen.beside_pointer_sha256 == _sha(m1)
    assert frozen.beside_pointer_status == da.BESIDE_POINTER_REFUSED   # no v1 file beside it
    with open(os.path.join(tree["pub"], f1), "rb") as src:
        (other_dir / f1).write_bytes(src.read())
    frozen = da.resolve_dataset_path(os.path.join(tree["pub"], f1),
                                     pointer_manifest=str(other))
    assert frozen.manifest_sha256 == _sha(m1)
    assert frozen.manifest_path == str(other)
    assert frozen.beside_pointer_sha256 is None and frozen.beside_pointer_status is None


def test_c_beside_pointer_unparseable_not_recorded_no_refusal(tree):
    """An unparseable beside pointer names nothing: not recorded, and no new refusal."""
    f1, sha1, _ = tree["v1"]
    with open(tree["pointer"], "wb") as f:
        f.write(b"{ not json")
    frozen = da.resolve_dataset_path(os.path.join(tree["pub"], f1))
    assert frozen.sha256 == sha1
    assert frozen.manifest_sha256 is None and frozen.manifest_path is None
    # owner 2026-12-19 14:31: the digest is still recorded, marked unparseable
    assert frozen.beside_pointer_sha256 == _sha(b"{ not json")
    assert frozen.beside_pointer_status == da.BESIDE_POINTER_UNPARSEABLE


def test_c_no_beside_pointer_unchanged(tree):
    f1, sha1, _ = tree["v1"]
    os.remove(tree["pointer"])
    frozen = da.resolve_dataset_path(os.path.join(tree["pub"], f1))
    assert frozen.manifest_sha256 is None and frozen.manifest_path is None
    assert frozen.beside_pointer_sha256 is None and frozen.beside_pointer_status is None


# (d) run provenance built from (b) ---------------------------------------

def test_d_run_provenance_from_swap_is_one_consistent_pair(tree, hash_spy, monkeypatch):
    f1, sha1, m1 = tree["v1"]
    f2, sha2, m2 = tree["v2"]
    _swap_after_parse(monkeypatch, tree)
    frozen = da.resolve_pointer(tree["pointer"])
    doc = da.run_provenance_record("f2-synthetic", frozen)
    fd = doc["frozen_dataset"]
    pairs = {(sha1, _sha(m1)), (sha2, _sha(m2))}
    assert (fd["sha256"], fd["manifest_sha256"]) in pairs, (
        f"provenance pair mixed: dataset {fd['sha256'][:12]}, manifest "
        f"{str(fd['manifest_sha256'])[:12]}; sha256_file calls: {hash_spy}")
    # the manifest digest names the bytes whose manifest names this dataset
    named = json.loads(m1 if fd["manifest_sha256"] == _sha(m1) else m2)
    assert named["sha256"] == fd["sha256"]
    assert fd["predecessor_sha256"] == named["predecessor_sha256"]


# existing refusals keep their types ---------------------------------------

def test_refusals_keep_types(tree):
    missing = os.path.join(tree["pub"], "absent_pointer.json")
    with pytest.raises(da.PointerResolutionError):
        da.read_pointer_manifest(missing)
    with open(tree["pointer"], "wb") as f:
        f.write(b"[1, 2")
    with pytest.raises(da.PointerResolutionError):
        da.resolve_pointer(tree["pointer"])
    with open(tree["pointer"], "wb") as f:
        f.write(b"[]")
    with pytest.raises(da.PointerResolutionError):
        da.read_pointer_manifest(tree["pointer"])


# (e) G-POINTER-READ-ONCE with a real writer process (F2 fix round 1) -------
# Beta X-6P2-SCRAPER R1 Finding 2: "gate a concurrent reader with a writer swap".
# Owner 2026-12-19 15:20 item 5: the attacker's (s433a) real-process swap harness
# joins this gate. Bounded: a fixed number of resolves (RESOLVES) and a 60 s cap.

RESOLVES = 300
FIRST_FLIPS = 3          # the reader starts only after the writer made this many flips (s442a)
WRITER_START_CAP_S = 30  # bound on that wait; outside the 60 s resolve bound


def _writer(pointer, blobs, mode, stop, flips):
    i, tmp = 0, pointer + ".swap.tmp"
    while not stop.is_set():
        b = blobs[i % 2]
        i += 1
        if mode == "replace":
            with open(tmp, "wb") as f:
                f.write(b)
            os.replace(tmp, pointer)
        else:                       # truncate + write in two halves: torn reads happen
            with open(pointer, "r+b") as f:
                f.truncate(0)
                f.write(b[: len(b) // 2])
                f.flush()
                f.write(b[len(b) // 2:])
        flips.value = i


@pytest.fixture
def big_tree(tmp_path):
    """Larger synthetic versions so each resolve takes long enough for swaps to land."""
    pub = tmp_path / "pub"
    pub.mkdir()
    f1, sha1, m1 = _publish(str(pub), "v1", 2000)
    f2, sha2, m2 = _publish(str(pub), "v2", 2001, predecessor=sha1)
    (pub / da.POINTER_MANIFEST_NAME).write_bytes(m1)
    (pub / da.LEGACY_ALIAS_NAME).write_bytes(b"[]")
    return {"pub": str(pub), "pointer": str(pub / da.POINTER_MANIFEST_NAME),
            "alias": str(pub / da.LEGACY_ALIAS_NAME), "v1": (f1, sha1, m1), "v2": (f2, sha2, m2)}


@pytest.mark.parametrize("target", ["alias_case1", "explicit_v1_case2"])
@pytest.mark.parametrize("mode", ["replace", "truncate_write"])
def test_e_real_writer_process_never_mixed(big_tree, mode, target, monkeypatch):
    """Gate (e): a real writer process swaps the pointer between v1 and v2 while this process
    resolves RESOLVES times.

    `replace` is the publisher's atomic swap (os.replace): every record is one consistent pair.
    `truncate_write` models a NON-atomic writer (a hand copy): torn reads are refused or
    recorded, never prevented. A torn pointer the normal check accepts is recorded as what it
    says (stated limit GAP-1, READY_s442a; owner 2026-12-19 7:06 PM).

    F2 fix round 2 (s442a; owner 2026-12-19 18:46 point 3): (i) case 2's oracle also accepts
    `refused_as_manifest`, and for both damaged statuses it requires the recorded digest to be
    the digest of the exact bytes the module decoded (a pass-through spy on
    `_decode_pointer_bytes`); (ii) the reader starts only after the writer made its first
    FIRST_FLIPS flips, instead of asserting a flip count afterwards.

    F2 fix round 3 (s447a; owner 2026-12-19 9:02 PM item 5; Beta X-F2-POINTER-READ R1 Q8):
    (iii) case 1 tracks the distinct manifest digests it returned and, on `replace`, requires
    both v1's and v2's (300 identical cached returns no longer pass); (iv) a
    PointerResolutionError is allowed only for the alias under `truncate_write` (a torn read
    of the pointer in case 1); anywhere else it is a leak.
    """
    import multiprocessing as mp
    import time
    decoded = []                      # the exact pointer bytes decoded, per resolve
    real_decode = getattr(da, "_decode_pointer_bytes", None)
    if real_decode is not None:       # absent at f7546c4: the gate then checks digests only
        def spy(b):
            decoded.append(bytes(b))
            return real_decode(b)
        monkeypatch.setattr(da, "_decode_pointer_bytes", spy)
    f1, sha1, m1 = big_tree["v1"]
    f2, sha2, m2 = big_tree["v2"]
    ptr_to_ds = {_sha(m1): sha1, _sha(m2): sha2}
    arg = big_tree["alias"] if target == "alias_case1" else os.path.join(big_tree["pub"], f1)
    stop, flips = mp.Event(), mp.Value("i", 0)
    w = mp.Process(target=_writer, args=(big_tree["pointer"], (m1, m2), mode.split("_")[0],
                                         stop, flips))
    w.start()
    mixed, other, outcomes = [], [], {}
    alias_digests = set()             # (iii) distinct manifest digests case 1 returned
    try:
        t_wait = time.monotonic()
        while flips.value < FIRST_FLIPS and time.monotonic() - t_wait < WRITER_START_CAP_S:
            time.sleep(0.001)
        assert flips.value >= FIRST_FLIPS, (
            f"writer made {flips.value} flips in {WRITER_START_CAP_S}s; the gate did not start")
        t0 = time.monotonic()
        for _ in range(RESOLVES):
            if time.monotonic() - t0 > 60:
                break
            decoded.clear()
            try:
                fr = da.resolve_dataset_path(arg)
            except da.PointerResolutionError:
                if target == "alias_case1" and mode == "truncate_write":   # (iv) torn read, case 1
                    outcomes["refused"] = outcomes.get("refused", 0) + 1
                else:
                    other.append("PointerResolutionError")
                continue
            except Exception as e:                 # anything else is a leak
                other.append(type(e).__name__)
                continue
            # getattr: the gate also runs against f7546c4 / f2.diff (no beside fields there)
            b_sha = getattr(fr, "beside_pointer_sha256", None)
            b_status = getattr(fr, "beside_pointer_status", None)
            if target == "alias_case1":
                key = "consistent"
                alias_digests.add(fr.manifest_sha256)
                if ptr_to_ds.get(fr.manifest_sha256) != fr.sha256 or b_status:
                    mixed.append((fr.sha256[:12], str(fr.manifest_sha256)[:12]))
            else:
                key = b_status or "manifest"
                # the bytes the module decoded for this resolve (one decode per resolve)
                read = decoded[-1] if len(decoded) == 1 else None
                same_read = real_decode is None or read is not None
                ok = fr.sha256 == sha1 and same_read and (
                    (key == "manifest" and fr.manifest_sha256 == _sha(m1)
                     and b_sha is None and (read is None or read == m1))
                    or (key == "not_this_version" and fr.manifest_sha256 is None
                        and b_sha == _sha(m2) and (read is None or read == m2))
                    or (key in ("unparseable", "refused_as_manifest")
                        and fr.manifest_sha256 is None
                        and b_sha not in (None, _sha(m1), _sha(m2))
                        and (read is None or b_sha == _sha(read))))
                if not ok:
                    mixed.append((key, str(fr.manifest_sha256)[:12], str(b_sha)[:12]))
            outcomes[key] = outcomes.get(key, 0) + 1
    finally:
        stop.set()
        w.join(10)
        if w.is_alive():
            w.terminate()
            w.join(5)
    elapsed = time.monotonic() - t0
    assert elapsed < 60, f"gate overran its bound: {elapsed:.1f}s"
    assert sum(outcomes.values()) + len(other) == RESOLVES, outcomes
    assert not other, f"unexpected exception types: {sorted(set(other))}"
    assert not mixed, f"{len(mixed)} mixed records, first {mixed[:3]}; outcomes {outcomes}"
    if mode == "replace":   # both versions must be seen, else the swap was not exercised
        seen = set(outcomes)
        want = {"consistent"} if target == "alias_case1" else {"manifest", "not_this_version"}
        assert want <= seen, outcomes
        if target == "alias_case1":
            assert "refused" not in outcomes, outcomes   # os.replace never tears a read
            want_digests = {_sha(m1), _sha(m2)}         # (iii) both versions, distinct
            assert want_digests <= alias_digests, (
                f"case 1 returned manifest digests {sorted(d[:12] for d in alias_digests if d)}; "
                f"replace mode must return both v1's and v2's; outcomes {outcomes}")
