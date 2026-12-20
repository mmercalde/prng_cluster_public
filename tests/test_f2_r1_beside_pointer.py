"""F2 fix round 1 (s436a): the pointer beside an explicit version file (case 2).

Owner rulings, word for word:
  2026-12-19 2:31 PM: "F2: when the beside-pointer cannot be parsed, still record its
  digest, marked as unparseable. Do not drop the record. Hashes are evidence, and a
  damaged file is when I need one."
  2026-12-19 3:20 PM, items 1-3 and 5: the beside pointer is this file's manifest only
  when the normal pointer check accepts it and its filename and version id equal the
  explicit file; every other beside pointer that exists is recorded with its digest and a
  status mark, never as the manifest digest; two new optional fields; "when nothing is
  damaged, the record is byte-identical to today's, so no existing hash or search identity
  changes. Show that in a test."; tests that kill the surviving mutants.

Every draw here is synthetic (a counter pattern) and is written by the test into its own
tmp_path. No real dataset file, published pointer or draw value is opened.
Nothing here measures hit rate.

The byte-identity pins (PINNED_F2) were produced by running this file as a script
against the module of f7546c4 + f2.diff (see `_main`), and checked against f7546c4 too:
    python tests/test_f2_r1_beside_pointer.py <path to dataset_authority.py> <scratch dir>
"""
import hashlib
import importlib.util
import json
import os
import sys

import pytest

if __name__ != "__main__":
    import miner.dataset_authority as da

STAMPS = {"v1": "20261201T000000000000", "v2": "20261202T000000000000",
          "v1b": "20261205T000000000000"}
FIXED_UTC = "2026-12-19T00:00:00.000000Z"
FIXED_NODE = "node-s436a-synthetic"


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _version(pub, label, n, predecessor=None):
    """Write one synthetic version file into `pub`; return (filename, sha, manifest dict)."""
    data = json.dumps([{"draw_index": i, "value": (i * 7 + n) % 1000} for i in range(n)]).encode()
    sha = _sha(data)
    vid = f"daily3-{STAMPS[label]}Z-{sha[:12]}"
    fn = vid + ".json"
    with open(os.path.join(pub, fn), "wb") as f:
        f.write(data)
    m = {"manifest_schema_version": 1, "version_id": vid, "filename": fn, "sha256": sha,
         "size_bytes": len(data), "record_count": n, "dataset_lineage_id": "synthetic-s436a",
         "published_utc": f"{STAMPS[label]}Z", "predecessor_sha256": predecessor,
         "first_draw": None, "last_draw": None}
    return fn, sha, m


def _build(root):
    """A deterministic synthetic layout. Every byte depends only on the constants above."""
    pub = os.path.join(root, "pub")            # pointer present, names v1
    nop = os.path.join(root, "nopointer")      # v1 only, no pointer
    oth = os.path.join(root, "other")          # a non-daily3 dataset (case 3)
    for d in (pub, nop, oth):
        os.makedirs(d, exist_ok=True)
    f1, s1, m1 = _version(pub, "v1", 40)
    f2, s2, m2 = _version(pub, "v2", 41, predecessor=s1)
    _version(nop, "v1", 40)
    j1, j2 = json.dumps(m1, indent=2).encode(), json.dumps(m2, indent=2).encode()
    with open(os.path.join(pub, "daily3_current.json"), "wb") as f:
        f.write(j1)
    with open(os.path.join(pub, "daily3.json"), "wb") as f:
        f.write(b"[]")
    with open(os.path.join(oth, "pa_pick3.json"), "wb") as f:
        f.write(json.dumps([{"draw_index": i, "value": i % 10} for i in range(12)]).encode())
    return {"root": root, "pub": pub, "nop": nop, "oth": oth,
            "v1": (f1, s1, m1, j1), "v2": (f2, s2, m2, j2)}


# The four cases with nothing damaged (brief item 3).
UNDAMAGED = ("case1_alias", "case2_no_pointer", "case2_own_manifest", "case3_other")


def _resolve(mod, lay, case):
    return {
        "case1_alias": lambda: mod.resolve_dataset_path(os.path.join(lay["pub"], "daily3.json")),
        "case2_no_pointer": lambda: mod.resolve_dataset_path(os.path.join(lay["nop"], lay["v1"][0])),
        "case2_own_manifest": lambda: mod.resolve_dataset_path(os.path.join(lay["pub"], lay["v1"][0])),
        "case3_other": lambda: mod.resolve_dataset_path(os.path.join(lay["oth"], "pa_pick3.json")),
    }[case]()


def _pin_clock(mod, setattr_):
    setattr_(mod, "_utc_now_iso", lambda: FIXED_UTC)
    setattr_(mod, "local_node_identity", lambda: FIXED_NODE)
    setattr_(mod, "_active_execution_set_provenance", lambda: None)


def _surfaces(mod, lay, case):
    """Everything a consumer reads from one resolve, as normalised bytes (paths -> <ROOT>)."""
    fr = _resolve(mod, lay, case)
    norm = lambda s: s.replace(lay["root"], "<ROOT>").encode()
    prov_root = os.path.join(lay["root"], "prov_" + case)
    out = mod.write_run_provenance("s436a-" + case, fr, repo_root=prov_root)
    with open(out, "rb") as f:
        written = f.read().decode()
    ledger_dataset = {"dataset_version_id": fr.version_id or "",          # watcher_agent.py:960-963
                      "dataset_sha256": fr.sha256 or "",
                      "input_manifest_sha256": fr.manifest_sha256 or "",
                      "dataset_lineage_id": fr.dataset_lineage_id or ""}
    return {
        "to_provenance": norm(json.dumps(fr.to_provenance(), indent=2, sort_keys=False)),
        "run_provenance_record": norm(json.dumps(
            mod.run_provenance_record("s436a-" + case, fr), indent=2, sort_keys=False)),
        "write_run_provenance": norm(written),
        "identity_key": norm(repr(fr.identity_key())),
        "ledger_dataset": norm(json.dumps(ledger_dataset, sort_keys=True)),
        "build_from_frozen_pointer_sha256": norm(repr(fr.manifest_sha256)),   # dataset_histories.py:182
    }


def _digests(mod, lay):
    return {case: {k: _sha(v) for k, v in _surfaces(mod, lay, case).items()} for case in UNDAMAGED}


# Produced by `_main` on the module of f7546c4 + f2.diff (sha256 6fab954d157e...). The same
# run on f7546c4 itself (365c8e3ee9ab...) gives the same digests (READY_s436a.md).
PINNED_F2 = {
    "case1_alias": {
        "build_from_frozen_pointer_sha256":
            "33bd510a77e5151675cec6fdd4c9ec69ecf19bb3f773d60e0278ced93c8770d2",
        "identity_key":
            "abe18994f36e0f2e21d3b83b4935fe2c488a67b2f68abd1dc209ddc61a2514e9",
        "ledger_dataset":
            "70083fb73add6e48b2c634b3cc0de80aef5a5c6c4fb3700c4290b38c0c6886ac",
        "run_provenance_record":
            "eb2a4788c6e16bcfc1f0e990a97fa47be6261e92f0efa9bea2aa9f7be02c34e6",
        "to_provenance":
            "37d91c4d3bbe8e924f86c91a15ddb59582019cbcc004246a0109c6c3d3a50196",
        "write_run_provenance":
            "eb2a4788c6e16bcfc1f0e990a97fa47be6261e92f0efa9bea2aa9f7be02c34e6",
    },
    "case2_no_pointer": {
        "build_from_frozen_pointer_sha256":
            "dc937b59892604f5a86ac96936cd7ff09e25f18ae6b758e8014a24c7fa039e91",
        "identity_key":
            "53444c2b97aad6877aae2ee7817bae1cdb5c5d0f67ba1e22a83b4a287e6ec8f4",
        "ledger_dataset":
            "618b22aaabc0af53ba4c257b12e7a77432f36023f99f7a5882c3f66be2c6f454",
        "run_provenance_record":
            "baefc10224b55c66182362a0b4c96a68c537ca32a58b274453dfe9034c4df732",
        "to_provenance":
            "540f925732ca8a05521e38fdf4809b63b49306dd947d4924c72b3221e0275ab5",
        "write_run_provenance":
            "baefc10224b55c66182362a0b4c96a68c537ca32a58b274453dfe9034c4df732",
    },
    "case2_own_manifest": {
        "build_from_frozen_pointer_sha256":
            "33bd510a77e5151675cec6fdd4c9ec69ecf19bb3f773d60e0278ced93c8770d2",
        "identity_key":
            "abe18994f36e0f2e21d3b83b4935fe2c488a67b2f68abd1dc209ddc61a2514e9",
        "ledger_dataset":
            "228aeb6768c05a1973e6e8196e98cd7b653563707ce1270baeac1809015c693a",
        "run_provenance_record":
            "4ca781e2602163ee3cdfdf695bda7b105bf9cbf3bd0b413447d9a955ae148bca",
        "to_provenance":
            "cc1480e1a5ea45732d3099f7b2fa7386c1c0834e3707701b89611585b03ba689",
        "write_run_provenance":
            "4ca781e2602163ee3cdfdf695bda7b105bf9cbf3bd0b413447d9a955ae148bca",
    },
    "case3_other": {
        "build_from_frozen_pointer_sha256":
            "dc937b59892604f5a86ac96936cd7ff09e25f18ae6b758e8014a24c7fa039e91",
        "identity_key":
            "c0832eddba890e416f8ec6060aa9b3303db1623e6a86a3e9937909b6e483ece4",
        "ledger_dataset":
            "3f9c6fb213af6b1aa5306e6eaa87ecbccdadb0e3b5f4a912017ead3bcfec1c64",
        "run_provenance_record":
            "9f061a120379ce4392b8ed792dbfaa9ac72f0580b94e9ab62806023b37b021dc",
        "to_provenance":
            "4c075001282191e0398d37dd72fd9cb78fbdf6bb7ddfed8f63b301c9305e26b8",
        "write_run_provenance":
            "9f061a120379ce4392b8ed792dbfaa9ac72f0580b94e9ab62806023b37b021dc",
    },
}


def _load_module(path):
    spec = importlib.util.spec_from_file_location("dataset_authority_ref_s436a", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _main(argv):
    mod = _load_module(argv[1])
    _pin_clock(mod, setattr)
    lay = _build(os.path.abspath(argv[2]))
    print(json.dumps(_digests(mod, lay), indent=4, sort_keys=True))


# ============================================================================ byte identity
@pytest.fixture
def lay(tmp_path, monkeypatch):
    _pin_clock(da, monkeypatch.setattr)
    return _build(str(tmp_path))


@pytest.mark.parametrize("case", UNDAMAGED)
def test_undamaged_record_byte_identical_to_f2(lay, case):
    """Owner 15:20 item 3: with nothing damaged, every consumer surface is byte-identical
    to f7546c4 + f2.diff (pinned digests; how they were made: module docstring)."""
    got = _digests(da, lay)[case]
    assert got == PINNED_F2[case], {k: (got[k][:12], PINNED_F2[case][k][:12])
                                    for k in got if got[k] != PINNED_F2[case][k]}


@pytest.mark.parametrize("case", UNDAMAGED)
def test_undamaged_record_has_no_new_keys(lay, case):
    fr = _resolve(da, lay, case)
    assert fr.beside_pointer_sha256 is None and fr.beside_pointer_status is None
    keys = list(fr.to_provenance())
    assert "beside_pointer_sha256" not in keys and "beside_pointer_status" not in keys
    assert keys[-2:] == ["frozen_utc", "frozen_on_node"]


def test_damaged_record_appends_exactly_two_keys(lay):
    with open(os.path.join(lay["pub"], "daily3_current.json"), "wb") as f:
        f.write(b"{torn")
    fr = da.resolve_dataset_path(os.path.join(lay["pub"], lay["v1"][0]))
    keys = list(fr.to_provenance())
    assert keys[-2:] == ["beside_pointer_sha256", "beside_pointer_status"]
    assert keys[:-2] == [k for k in da.FrozenDataset.__dataclass_fields__][:-2]
    assert fr.identity_key() == (fr.path, fr.sha256, fr.size_bytes, fr.record_count)


@pytest.mark.parametrize("damaged", [False, True])
def test_round_trip_frozen_dataset_from_record(lay, damaged):
    """tests/test_s172_resolved_execution_set.py:835, :866 rebuild FrozenDataset(**record)."""
    if damaged:
        with open(os.path.join(lay["pub"], "daily3_current.json"), "wb") as f:
            f.write(b"")
    fr = da.resolve_dataset_path(os.path.join(lay["pub"], lay["v1"][0]))
    again = da.FrozenDataset(**fr.to_provenance())
    assert again == fr
    assert again.to_provenance() == fr.to_provenance()
    if damaged:
        assert again.beside_pointer_status == da.BESIDE_POINTER_UNPARSEABLE
        assert again.beside_pointer_sha256 == _sha(b"")


def test_consumers_after_damage_get_what_f2_gave(lay, monkeypatch):
    """ATTACK 'Every consumer of manifest_sha256 / manifest_path': with a damaged pointer
    the attributes they read (manifest_sha256, manifest_path) are None, as under f2.diff;
    build_from_frozen passes pointer_sha256=None; the watcher's ledger dict carries ''."""
    import utils.dataset_histories as dh
    with open(os.path.join(lay["pub"], "daily3_current.json"), "wb") as f:
        f.write(b"\xff\xfe not text")
    fr = da.resolve_dataset_path(os.path.join(lay["pub"], lay["v1"][0]))
    seen = {}
    monkeypatch.setattr(dh, "build_histories", lambda *a, **k: seen.update(k) or {})
    dh.build_from_frozen(fr, str(lay["root"]))
    assert seen["pointer_sha256"] is None
    assert (fr.manifest_sha256 or "") == ""
    assert fr.manifest_path is None


# ============================================================================ the rule table
def _ptr_bytes(lay, case):
    f1, s1, m1, j1 = lay["v1"]
    f2, s2, m2, j2 = lay["v2"]
    same_vid = f"daily3-{STAMPS['v1b']}Z-{s1[:12]}"
    alt = s1[:12] + ("0" if s1[12] != "0" else "1") + s1[13:]
    return {
        # unparseable
        "cannot_be_decoded": j1.replace(b'"synthetic-s436a"', b'"synthetic\xff"'),
        "utf16": json.dumps(m1).encode("utf-16"),
        "bom": b"\xef\xbb\xbf" + j1,
        "not_json_trailing_garbage": j1 + b"garbage",
        "zero_bytes": b"",
        "torn_half": j1[: len(j1) // 2],
        "nul_inside": j1.replace(b'"synthetic-s436a"', b'"synth\x00"', 1)[:-3],
        "deeply_nested": b"[" * 200000,
        # JSON, refused by the normal check
        "json_list": json.dumps([m1]).encode(),
        "json_string": json.dumps(s1).encode(),
        "json_number": b"7",
        "object_no_sha256": json.dumps({k: v for k, v in m1.items() if k != "sha256"}).encode(),
        "this_sha_schema_2": json.dumps(dict(m1, manifest_schema_version=2)).encode(),
        "this_sha_only_field": json.dumps({"sha256": s1}).encode(),
        "this_sha_filename_disagrees_version_id": json.dumps(dict(m1, version_id="daily3-x")).encode(),
        "this_sha_size_bytes_not_int": json.dumps(dict(m1, size_bytes="abc")).encode(),
        "this_sha_size_bytes_wrong": json.dumps(dict(m1, size_bytes=m1["size_bytes"] + 1)).encode(),
        "this_sha_record_count_wrong": json.dumps(dict(m1, record_count=m1["record_count"] + 1)).encode(),
        "upper_case_sha": json.dumps(dict(m1, sha256=s1.upper())).encode(),
        "prefix_variant_sha": json.dumps(dict(m1, sha256=alt)).encode(),
        "other_sha_refused": json.dumps(dict(m2, manifest_schema_version=2)).encode(),
        "names_absent_version": json.dumps(dict(m2, filename=f"daily3-{STAMPS['v1b']}Z-{s2[:12]}.json",
                                                version_id=f"daily3-{STAMPS['v1b']}Z-{s2[:12]}")).encode(),
        # accepted by the normal check, another version
        "other_version": j2,
        "same_content_other_version_id": json.dumps(dict(m1, version_id=same_vid,
                                                         filename=same_vid + ".json")).encode(),
        # this file's manifest
        "own_manifest": j1,
        "own_manifest_crlf": j1.replace(b"\n", b"\r\n") + b"\r\n",
        "own_manifest_leading_spaces": b"  \n" + j1,
        "own_manifest_duplicate_key_last_wins": (b'{"sha256": "' + s2.encode() + b'", '
                                                 + json.dumps(m1).encode()[1:]),
    }[case]


U, R, N, M = (("unparseable",), ("refused_as_manifest",), ("not_this_version",), ("manifest",))
RULES = {
    "cannot_be_decoded": U, "utf16": U, "bom": U, "not_json_trailing_garbage": U,
    "zero_bytes": U, "torn_half": U, "nul_inside": U, "deeply_nested": U,
    "json_list": R, "json_string": R, "json_number": R, "object_no_sha256": R,
    "this_sha_schema_2": R, "this_sha_only_field": R, "this_sha_filename_disagrees_version_id": R,
    "this_sha_size_bytes_not_int": R, "this_sha_size_bytes_wrong": R,
    "this_sha_record_count_wrong": R, "upper_case_sha": R, "prefix_variant_sha": R,
    "other_sha_refused": R, "names_absent_version": R,
    "other_version": N, "same_content_other_version_id": N,
    "own_manifest": M, "own_manifest_crlf": M, "own_manifest_leading_spaces": M,
    "own_manifest_duplicate_key_last_wins": M,
}


@pytest.mark.parametrize("case", sorted(RULES))
def test_rule_table(lay, case):
    """Owner 15:20 items 1-2. One read: the digest recorded is sha256 of the exact bytes on
    disk, whichever field carries it. No case adds a refusal."""
    b = _ptr_bytes(lay, case)
    if case == "same_content_other_version_id":      # version B: v1's bytes under another stamp
        vid = json.loads(b)["version_id"]
        with open(os.path.join(lay["pub"], lay["v1"][0]), "rb") as src, \
                open(os.path.join(lay["pub"], vid + ".json"), "wb") as dst:
            dst.write(src.read())
    ptr = os.path.join(lay["pub"], "daily3_current.json")
    with open(ptr, "wb") as f:
        f.write(b)
    fr = da.resolve_dataset_path(os.path.join(lay["pub"], lay["v1"][0]))
    assert fr.sha256 == lay["v1"][1] and fr.version_id == lay["v1"][0][:-5]
    want = RULES[case][0]
    if want == "manifest":
        assert (fr.manifest_sha256, fr.manifest_path) == (_sha(b), ptr)
        assert (fr.beside_pointer_sha256, fr.beside_pointer_status) == (None, None)
        assert "beside_pointer_status" not in fr.to_provenance()
    else:
        assert (fr.manifest_sha256, fr.manifest_path) == (None, None), case
        assert fr.beside_pointer_status == want, (case, fr.beside_pointer_status)
        assert fr.beside_pointer_sha256 == _sha(b), case
        rec = da.run_provenance_record("s436a", fr)["frozen_dataset"]
        assert rec["beside_pointer_sha256"] == _sha(b) and rec["beside_pointer_status"] == want


def test_statuses_are_the_four_named():
    """Round 2 (s442a, owner 2026-12-19 16:38 item 4) adds check_error."""
    assert da.BESIDE_POINTER_STATUSES == ("unparseable", "refused_as_manifest", "not_this_version",
                                          "check_error")


def test_record_count_wrong_accepted_when_caller_skips_count(lay):
    """The normal check runs with the caller's verify_record_count: with False, resolve_pointer
    accepts a wrong record_count (it trusts the manifest), so case 2 records it as the manifest."""
    b = _ptr_bytes(lay, "this_sha_record_count_wrong")
    ptr = os.path.join(lay["pub"], "daily3_current.json")
    with open(ptr, "wb") as f:
        f.write(b)
    fr = da.resolve_dataset_path(os.path.join(lay["pub"], lay["v1"][0]), verify_record_count=False)
    assert fr.manifest_sha256 == _sha(b) and fr.beside_pointer_status is None


def test_case2_directory_pointer_still_raises(lay):
    ptr = os.path.join(lay["pub"], "daily3_current.json")
    os.remove(ptr)
    os.mkdir(ptr)
    with pytest.raises(IsADirectoryError):
        da.resolve_dataset_path(os.path.join(lay["pub"], lay["v1"][0]))


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads 0o000 files")
def test_case2_unreadable_pointer_still_raises(lay):
    ptr = os.path.join(lay["pub"], "daily3_current.json")
    os.chmod(ptr, 0)
    try:
        with pytest.raises(PermissionError):
            da.resolve_dataset_path(os.path.join(lay["pub"], lay["v1"][0]))
    finally:
        os.chmod(ptr, 0o644)


# ============================================================================ mutant killers
@pytest.mark.parametrize("case", ["alias", "own_manifest", "zero_bytes", "json_list", "other_version"])
def test_pointer_opened_once_per_resolve(lay, monkeypatch, case):
    """One read (REV9 §11 fix 1, owner 15:20 item 1): each resolve opens the pointer exactly
    once, whatever it holds. Deterministic counterpart of the real-writer gate (G-POINTER-
    READ-ONCE (e)) for a second read by path (hash by path, parse a second read)."""
    ptr = os.path.join(lay["pub"], "daily3_current.json")
    if case not in ("alias", "own_manifest"):
        with open(ptr, "wb") as f:
            f.write(_ptr_bytes(lay, case))
    opened = []
    real_open = open

    def counting_open(path, *a, **k):
        if os.path.abspath(str(path)) == ptr:
            opened.append(a[0] if a else k.get("mode", "r"))
        return real_open(path, *a, **k)

    monkeypatch.setattr(da, "open", counting_open, raising=False)
    arg = os.path.join(lay["pub"], "daily3.json" if case == "alias" else lay["v1"][0])
    da.resolve_dataset_path(arg)
    assert opened == ["rb"], opened


def test_case2_pointer_swapped_after_parse_records_parsed_bytes(lay, monkeypatch):
    """The pointer is replaced right after its bytes were parsed. Case 2 records the digest of
    the parsed bytes (v1's pointer, this file's manifest), never v2's re-read by path."""
    real = da.json.load
    staged = os.path.join(lay["root"], "staged_v2.json")
    with open(staged, "wb") as f:
        f.write(lay["v2"][3])
    fired = []

    def load_then_swap(fp, *a, **k):
        out = real(fp, *a, **k)
        if not fired and isinstance(out, dict) and "sha256" in out:
            fired.append(1)
            os.replace(staged, os.path.join(lay["pub"], "daily3_current.json"))
        return out

    monkeypatch.setattr(da.json, "load", load_then_swap)
    fr = da.resolve_dataset_path(os.path.join(lay["pub"], lay["v1"][0]))
    assert fired
    assert fr.manifest_sha256 == _sha(lay["v1"][3]) and fr.beside_pointer_sha256 is None


def test_case2_torn_pointer_swapped_after_read_records_read_bytes(lay, monkeypatch):
    """An unparseable pointer replaced after it was read: the beside digest is that of the
    bytes read (the torn ones), not of what is on disk afterwards."""
    torn = lay["v1"][3][:20]
    ptr = os.path.join(lay["pub"], "daily3_current.json")
    with open(ptr, "wb") as f:
        f.write(torn)
    real = da._decode_pointer_bytes

    def decode_then_swap(b):
        with open(ptr, "wb") as f:
            f.write(lay["v2"][3])
        return real(b)

    monkeypatch.setattr(da, "_decode_pointer_bytes", decode_then_swap)
    fr = da.resolve_dataset_path(os.path.join(lay["pub"], lay["v1"][0]))
    assert fr.beside_pointer_sha256 == _sha(torn)
    assert fr.beside_pointer_status == da.BESIDE_POINTER_UNPARSEABLE


@pytest.mark.parametrize("shape", ["crlf", "leading_spaces"])
def test_resolve_pointer_digest_is_of_bytes_on_disk(lay, shape):
    j1 = lay["v1"][3]
    b = {"crlf": j1.replace(b"\n", b"\r\n") + b"\r\n", "leading_spaces": b"  \n" + j1}[shape]
    ptr = os.path.join(lay["pub"], "daily3_current.json")
    with open(ptr, "wb") as f:
        f.write(b)
    assert da.resolve_pointer(ptr).manifest_sha256 == _sha(b)


def test_large_pointer_read_whole(lay):
    b = b"{" + b" " * 200_000 + lay["v1"][3][1:]
    ptr = os.path.join(lay["pub"], "daily3_current.json")
    with open(ptr, "wb") as f:
        f.write(b)
    assert da.resolve_pointer(ptr).manifest_sha256 == _sha(b)
    fr = da.resolve_dataset_path(os.path.join(lay["pub"], lay["v1"][0]))
    assert fr.manifest_sha256 == _sha(b)


def test_resolve_pointer_refusal_types_unchanged(lay):
    """As at f7546c4: a BOM is refused as not-JSON (PointerResolutionError); invalid UTF-8
    propagates as UnicodeDecodeError; a directory is 'unreadable' (PointerResolutionError)."""
    j1 = lay["v1"][3]
    ptr = os.path.join(lay["pub"], "daily3_current.json")
    with open(ptr, "wb") as f:
        f.write(b"\xef\xbb\xbf" + j1)
    with pytest.raises(da.PointerResolutionError, match="not parseable JSON"):
        da.resolve_pointer(ptr)
    with open(ptr, "wb") as f:
        f.write(j1.replace(b'"synthetic-s436a"', b'"synthetic\xff"'))
    with pytest.raises(UnicodeDecodeError):
        da.resolve_pointer(ptr)
    for not_object in (b"[]", b'"daily3"', b"7"):
        with open(ptr, "wb") as f:
            f.write(not_object)
        with pytest.raises(da.PointerResolutionError, match="must be a JSON object"):
            da.resolve_pointer(ptr)
    os.remove(ptr)
    os.mkdir(ptr)
    with pytest.raises(da.PointerResolutionError, match="unreadable"):
        da.resolve_pointer(ptr)


if __name__ == "__main__":
    _main(sys.argv)
