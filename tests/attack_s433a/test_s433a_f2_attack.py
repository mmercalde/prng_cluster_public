"""s433a: attack tests on F2 (the pointer-read fix, miner/dataset_authority.py).

Every draw here is synthetic (a counter pattern) and is written into pytest's tmp_path.
No real dataset file, published pointer or draw value is opened.
Nothing here measures hit rate.

Three kinds of test:
  * gates (plain tests): pass on F2, and each kills at least one s433a mutant that
    survives the builder's own file (ATTACK_s433a.md, mutant table);
  * BREAK-1 / GAP-* : a measured behaviour of F2 that the report lists. They were strict
    xfails; F2 fix round 1 (s436a) fixes them and they are now plain tests (GAP-2 asserts
    the owner's 15:20 item 4 outcome: the child's fresh read stays);
  * RULING-* : the owner ruling of 2026-12-19 14:31 (an unparseable beside pointer's digest
    is still recorded, marked). Plain tests since s436a; they also pin where the mark is
    carried (FrozenDataset.beside_pointer_sha256 / beside_pointer_status).
"""
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys

import pytest

import miner.dataset_authority as da

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STAMPS = {"v1": "20261201T000000000000", "v2": "20261202T000000000000",
          "v1b": "20261205T000000000000"}


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _publish(pub, label, n, predecessor=None, write=True):
    data = json.dumps([{"draw_index": i, "value": (i * 7 + n) % 1000} for i in range(n)]).encode()
    sha = _sha(data)
    vid = f"daily3-{STAMPS[label]}Z-{sha[:12]}"
    fn = vid + ".json"
    if write:
        with open(os.path.join(pub, fn), "wb") as f:
            f.write(data)
    m = {"manifest_schema_version": 1, "version_id": vid, "filename": fn, "sha256": sha,
         "size_bytes": len(data), "record_count": n, "dataset_lineage_id": "synthetic-s433a",
         "published_utc": f"{STAMPS[label]}Z", "predecessor_sha256": predecessor,
         "first_draw": None, "last_draw": None}
    return fn, sha, m


@pytest.fixture
def tree(tmp_path):
    pub = tmp_path / "pub"
    pub.mkdir()
    f1, s1, m1 = _publish(str(pub), "v1", 2000)
    f2, s2, m2 = _publish(str(pub), "v2", 2001, predecessor=s1)
    ptr = pub / da.POINTER_MANIFEST_NAME
    j1, j2 = json.dumps(m1, indent=2).encode(), json.dumps(m2, indent=2).encode()
    ptr.write_bytes(j1)
    (pub / da.LEGACY_ALIAS_NAME).write_bytes(b"[]")
    return {"pub": str(pub), "ptr": str(ptr), "alias": str(pub / da.LEGACY_ALIAS_NAME),
            "v1": (f1, s1, m1, j1), "v2": (f2, s2, m2, j2), "tmp": str(tmp_path)}


def _explicit(t, label="v1"):
    return os.path.join(t["pub"], t[label][0])


# ----------------------------------------------------------------------------- gates
def _writer(pointer, blobs, mode, stop, flips):
    i, tmp = 0, pointer + ".s433a.tmp"
    while not stop.is_set():
        b = blobs[i % 2]
        i += 1
        if mode == "replace":
            with open(tmp, "wb") as f:
                f.write(b)
            os.replace(tmp, pointer)
        else:
            with open(pointer, "r+b") as f:
                f.truncate(0)
                f.write(b[: len(b) // 2])
                f.flush()
                f.write(b[len(b) // 2:])
        flips.value = i


@pytest.mark.parametrize("mode", ["replace", "truncate_write"])
def test_gate_real_second_process_swaps_pointer_alias_never_mixed(tree, mode):
    """Beta X-6P2-SCRAPER R1 Finding 2: 'gate a concurrent reader with a writer swap'.
    A real second process flips the pointer v1<->v2 while 300 alias resolves run. Every
    returned record pairs the dataset sha and the manifest digest of ONE version; a torn read
    is refused with PointerResolutionError, never returned. Both versions must be seen (else
    the writer did not run and the test proved nothing). f7546c4 fails this (ATTACK_s433a.md)."""
    j1, j2 = tree["v1"][3], tree["v2"][3]
    P = {_sha(j1): tree["v1"][1], _sha(j2): tree["v2"][1]}
    stop, flips = mp.Event(), mp.Value("i", 0)
    w = mp.Process(target=_writer, args=(tree["ptr"], (j1, j2), mode.split("_")[0], stop, flips))
    w.start()
    mixed, seen, other = [], set(), []
    try:
        for _ in range(300):
            try:
                fr = da.resolve_dataset_path(tree["alias"])
            except da.PointerResolutionError:
                continue
            except Exception as e:  # anything else: a torn read leaking past the refusal
                other.append(type(e).__name__)
                continue
            seen.add(fr.sha256)
            if P.get(fr.manifest_sha256) != fr.sha256:
                mixed.append((fr.sha256[:12], (fr.manifest_sha256 or "None")[:12]))
    finally:
        stop.set()
        w.join()
    assert flips.value > 10, f"writer flipped only {flips.value} times"
    assert not other, f"unexpected exception types on torn reads: {sorted(set(other))}"
    assert not mixed, f"{len(mixed)} mixed records, first {mixed[:3]}"
    if mode == "replace":
        assert len(seen) == 2, "only one version seen: the swap was not exercised"


def test_gate_case2_beside_pointer_swapped_after_parse_records_parsed_bytes(tree, monkeypatch):
    """Case 2 (explicit version): the pointer is replaced right after its bytes were parsed.
    The recorded digest is the parsed bytes' digest (v1's pointer) -- never v2's pointer
    re-read by path. Kills s433a M03 (beside helper re-hashes by path)."""
    real_load = json.load
    staged = os.path.join(tree["tmp"], "staged_v2.json")
    with open(staged, "wb") as f:
        f.write(tree["v2"][3])
    fired = []

    def load_then_swap(fp, *a, **k):
        out = real_load(fp, *a, **k)
        if not fired and isinstance(out, dict) and "sha256" in out:   # the pointer parse only
            fired.append(1)
            os.replace(staged, tree["ptr"])
        return out

    monkeypatch.setattr(da.json, "load", load_then_swap)
    fr = da.resolve_dataset_path(_explicit(tree))
    assert fired, "the swap did not run"
    assert fr.manifest_sha256 == _sha(tree["v1"][3]), \
        f"recorded {(fr.manifest_sha256 or 'None')[:12]}, v2 ptr is {_sha(tree['v2'][3])[:12]}"


@pytest.mark.parametrize("shape", ["crlf", "trailing_newline", "leading_spaces"])
def test_gate_digest_is_of_the_bytes_on_disk(tree, shape):
    """Both sites record sha256 of the exact pointer bytes, whatever the whitespace.
    Kills s433a M04 (CRLF-normalised hash) and M14 (stripped hash)."""
    j1 = tree["v1"][3]
    b = {"crlf": j1.replace(b"\n", b"\r\n") + b"\r\n", "trailing_newline": j1 + b"\n",
         "leading_spaces": b"  \n" + j1}[shape]
    with open(tree["ptr"], "wb") as f:
        f.write(b)
    assert da.resolve_pointer(tree["ptr"]).manifest_sha256 == _sha(b)
    assert da.resolve_dataset_path(_explicit(tree)).manifest_sha256 == _sha(b)


def test_gate_large_pointer_read_whole(tree):
    """A pointer over 64 KiB (whitespace padding) resolves and is hashed whole, as before.
    Kills s433a M09 (bounded read)."""
    b = b"{" + b" " * 200_000 + tree["v1"][3][1:]
    with open(tree["ptr"], "wb") as f:
        f.write(b)
    assert da.resolve_pointer(tree["ptr"]).manifest_sha256 == _sha(b)


def test_gate_resolve_pointer_refusal_types_as_at_f7546c4(tree):
    """READY: 'no exception type or message changed'. Pinned for the encoding cases:
    a BOM is refused as not-JSON (PointerResolutionError); invalid UTF-8 propagates as
    UnicodeDecodeError, as the text-mode open did at f7546c4. Kills s433a M05, M06, M11."""
    j1 = tree["v1"][3]
    with open(tree["ptr"], "wb") as f:
        f.write(b"\xef\xbb\xbf" + j1)
    with pytest.raises(da.PointerResolutionError, match="not parseable JSON"):
        da.resolve_pointer(tree["ptr"])
    with open(tree["ptr"], "wb") as f:
        f.write(j1.replace(b'"synthetic-s433a"', b'"synthetic\xff"'))
    with pytest.raises(UnicodeDecodeError):
        da.resolve_pointer(tree["ptr"])


@pytest.mark.parametrize("payload", ["invalid_utf8", "json_list", "json_string", "zero_bytes"])
def test_gate_case2_odd_beside_pointer_adds_no_refusal(tree, payload):
    """READY: the beside rule 'adds no refusal'. Kills s433a M01 (UnicodeDecodeError escapes),
    M02 (list/string pointer raises AttributeError) and M16 (unparseable raises)."""
    b = {"invalid_utf8": tree["v1"][3].replace(b'"synthetic-s433a"', b'"synthetic\xff"'),
         "json_list": json.dumps([tree["v1"][2]]).encode(),
         "json_string": json.dumps(tree["v1"][1]).encode(), "zero_bytes": b""}[payload]
    with open(tree["ptr"], "wb") as f:
        f.write(b)
    fr = da.resolve_dataset_path(_explicit(tree))
    assert fr.sha256 == tree["v1"][1]


def test_gate_case2_prefix_or_case_variant_sha_not_recorded(tree):
    """A beside pointer whose sha256 shares only the 12-hex prefix, or is the upper-case form,
    does not name this file (resolve_pointer refuses upper case). Kills s433a M08, M13."""
    s1 = tree["v1"][1]
    for bad in (s1[:12] + ("0" if s1[12] != "0" else "1") + s1[13:], s1.upper()):
        with open(tree["ptr"], "wb") as f:
            f.write(json.dumps(dict(tree["v1"][2], sha256=bad)).encode())
        fr = da.resolve_dataset_path(_explicit(tree))
        assert fr.manifest_sha256 is None and fr.manifest_path is None, bad[:16]


def test_gate_case2_directory_pointer_still_raises(tree):
    """READY 'Refusals': in case 2 a pointer that exists but cannot be opened raises OSError
    from open, as sha256_file did. A directory is such a pointer. Kills s433a M10 (isfile)."""
    os.remove(tree["ptr"])
    os.mkdir(tree["ptr"])
    with pytest.raises(IsADirectoryError):
        da.resolve_dataset_path(_explicit(tree))


# ----------------------------------------------------------------------------- BREAK / GAPs
def _other_version_same_content(t, lineage=None):
    """Version B: the same bytes as v1 published again under a later stamp. The schema allows it
    (docs/DATASET_PUBLICATION_SCHEMA_v1.md:52-55: 'two publications could in principle carry the
    same content (the timestamp separates them ...)'). B's file is written, so B is real."""
    f1, s1, m1, _ = t["v1"]
    vid = f"daily3-{STAMPS['v1b']}Z-{s1[:12]}"
    with open(os.path.join(t["pub"], f1), "rb") as f:
        data = f.read()
    with open(os.path.join(t["pub"], vid + ".json"), "wb") as f:
        f.write(data)
    m = dict(m1, version_id=vid, filename=vid + ".json", published_utc=f"{STAMPS['v1b']}Z",
             predecessor_sha256=s1)
    if lineage:
        m.update(dataset_lineage_id=lineage, predecessor_sha256=None)
    return m


# BREAK-1 (s433a), fixed in F2 fix round 1 (s436a): was a strict xfail.
@pytest.mark.parametrize("lineage", [None, "OTHER-LINEAGE-ROOT"])
def test_break1_case2_pointer_naming_another_version_same_content_not_recorded(tree, lineage):
    f1 = tree["v1"][0]
    mb = _other_version_same_content(tree, lineage)
    with open(tree["ptr"], "wb") as f:
        f.write(json.dumps(mb, indent=2).encode())
    named = da.resolve_pointer(tree["ptr"])          # a valid pointer: it names version B
    assert named.version_id != f1[:-5]
    fr = da.resolve_dataset_path(_explicit(tree))      # version A, explicit (case 2)
    assert fr.manifest_sha256 is None, (
        f"version {fr.version_id} recorded with the manifest digest "
        f"{fr.manifest_sha256[:12]} of version {named.version_id} "
        f"(lineage {named.dataset_lineage_id}), manifest_path={fr.manifest_path is not None}")
    assert fr.manifest_path is None
    assert fr.beside_pointer_sha256 == _sha(json.dumps(mb, indent=2).encode())
    assert fr.beside_pointer_status == da.BESIDE_POINTER_NOT_THIS_VERSION


# GAP-1 (s433a), fixed in F2 fix round 1 (s436a): was a strict xfail.
@pytest.mark.parametrize("variant", ["schema_2", "sha256_field_only", "filename_disagrees_version_id",
                                     "duplicate_key_last_wins"])
def test_gap1_case2_records_digest_only_of_a_valid_manifest(tree, variant):
    f1, s1, m1, _ = tree["v1"]
    b = {"schema_2": json.dumps(dict(m1, manifest_schema_version=2)).encode(),
         "sha256_field_only": json.dumps({"sha256": s1}).encode(),
         "filename_disagrees_version_id": json.dumps(dict(m1, version_id="daily3-x")).encode(),
         "duplicate_key_last_wins": (b'{"sha256": "' + tree["v2"][1].encode() + b'", "sha256": "'
                                     + s1.encode() + b'", "manifest_schema_version": 2}')}[variant]
    with open(tree["ptr"], "wb") as f:
        f.write(b)
    fr = da.resolve_dataset_path(_explicit(tree))
    if fr.manifest_sha256 is not None:
        try:
            da.resolve_pointer(tree["ptr"])
        except da.DatasetAuthorityError as e:
            raise AssertionError(f"recorded {fr.manifest_sha256[:12]} for a pointer "
                                 f"resolve_pointer refuses: {type(e).__name__}") from e
    assert fr.manifest_sha256 is None and fr.manifest_path is None
    assert fr.beside_pointer_sha256 == _sha(b)
    assert fr.beside_pointer_status == da.BESIDE_POINTER_REFUSED


_CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from miner import dataset_authority as da
fr = da.resolve_dataset_path(sys.argv[2])
print(json.dumps({"sha256": fr.sha256, "manifest_sha256": fr.manifest_sha256,
                  "manifest_path": fr.manifest_path,
                  "beside_pointer_sha256": fr.beside_pointer_sha256,
                  "beside_pointer_status": fr.beside_pointer_status}))
"""


def test_gap2_child_case2_record_after_pointer_move(tree):
    """WATCHER freezes through the alias (case 1) and hands the child the absolute version path
    (agents/watcher_agent.py:1322, :2723); the child's run_start_dataset_gate resolves it in
    case 2 and writes its own run provenance (window_optimizer.py:2618). A real subprocess.

    GAP-2 (s433a) was a strict xfail asking the child to carry the parent's manifest digest.
    Owner 2026-12-19 15:20 item 4: the child's fresh read stays this round; passing the
    parent's digest down is its own row (M1 list, WATCHER lane). So after the move the child
    records manifest None and the beside digest (v2's pointer) marked not_this_version."""
    parent = da.resolve_dataset_path(tree["alias"])
    with open(tree["ptr"], "wb") as f:      # the release moves the pointer mid-run
        f.write(tree["v2"][3])
    out = subprocess.run([sys.executable, "-c", _CHILD, ROOT, parent.path], check=True,
                         capture_output=True, text=True).stdout
    child = json.loads(out)
    assert parent.manifest_sha256 == _sha(tree["v1"][3])
    assert child["sha256"] == parent.sha256
    assert child["manifest_sha256"] is None and child["manifest_path"] is None, child
    assert child["beside_pointer_sha256"] == _sha(tree["v2"][3]), child
    assert child["beside_pointer_status"] == da.BESIDE_POINTER_NOT_THIS_VERSION, child


# ----------------------------------------------------------------------------- RULING
# RULING 2026-12-19 14:31, built in F2 fix round 1 (s436a): was a strict xfail.
@pytest.mark.parametrize("payload", ["cannot_be_decoded", "not_json", "zero_bytes",
                                     "torn_half_written"])
def test_ruling_unparseable_beside_pointer_digest_is_in_the_record(tree, payload):
    j1 = tree["v1"][3]
    b = {"cannot_be_decoded": j1.replace(b'"synthetic-s433a"', b'"synthetic\xff"'),
         "not_json": j1 + b"garbage", "zero_bytes": b"",
         "torn_half_written": j1[: len(j1) // 2]}[payload]
    with open(tree["ptr"], "wb") as f:
        f.write(b)
    fr = da.resolve_dataset_path(_explicit(tree))
    rec = da.run_provenance_record("s433a", fr)
    assert _sha(b) in json.dumps(rec), "the digest of the bytes read is nowhere in the record"
    fd = rec["frozen_dataset"]
    assert fd["manifest_sha256"] is None and fd["manifest_path"] is None
    assert fd["beside_pointer_sha256"] == _sha(b)
    assert fd["beside_pointer_status"] == da.BESIDE_POINTER_UNPARSEABLE
