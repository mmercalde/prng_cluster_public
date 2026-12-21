"""s476a attack tests for U1 (utils/dataset_publication.py), synthetic fixtures only.

Tests marked xfail(strict=True) pin a finding of ATTACK_s476a.md: they state the
behaviour the finding asks for and fail on the package as built. A fix turns them
XPASS, which strict mode reports as a failure, so the marker is removed with the fix.
The plain tests kill mutants that survive the shipped suite.
Nothing here measures hit rate.
"""

import hashlib
import json
import os
import sys
from dataclasses import fields, replace
from pathlib import Path

import pytest

from miner import dataset_authority as authority
from utils import dataset_publication as publication


_D1, _D2, _D3 = "2040-01-01", "2040-01-02", "2040-01-03"
_LINEAGE = "daily3-combined-L001"
_STAMP = "20400104T000000000000"


def _rows():
    return [
        {"date": _D1, "session": "evening", "draw": 0},
        {"date": _D1, "session": "midday", "draw": 1},
        {"date": _D2, "session": "evening", "draw": 2},
    ]


def _version(directory, rows, *, stamp=_STAMP, raw=None, indent=None):
    data = raw if raw is not None else json.dumps(rows, indent=indent).encode()
    digest = hashlib.sha256(data).hexdigest()
    path = Path(directory) / f"daily3-{stamp}Z-{digest[:12]}.json"
    path.write_bytes(data)
    return path, digest, len(data)


def _key(row):
    if isinstance(row, dict):
        return {"date": row["date"], "session": row["session"]}
    return {"date": _D1, "session": "evening"}


def _manifest(path, digest, size, rows, **over):
    m = {
        "manifest_schema_version": 1,
        "version_id": path.stem,
        "filename": path.name,
        "sha256": digest,
        "size_bytes": size,
        "record_count": len(rows),
        "first_draw": _key(rows[0]),
        "last_draw": _key(rows[-1]),
        "published_utc": "2040-01-04T00:00:00Z",
        "dataset_lineage_id": _LINEAGE,
        "predecessor_sha256": None,
        "notes": {},
    }
    m.update(over)
    return m


def _publish(directory, rows=None, **over):
    rows = _rows() if rows is None else rows
    path, digest, size = _version(directory, rows)
    m = _manifest(path, digest, size, rows, **over)
    pointer = Path(directory) / authority.POINTER_MANIFEST_NAME
    pointer.write_text(json.dumps(m))
    return pointer, m, path


def _write(pointer, m):
    pointer.write_text(json.dumps(m))


def _code(exc_info):
    return exc_info.value.code


# ---------------------------------------------------------------------------
# Seam: U1 == resolve_pointer on every refusal path beyond REV4's fourteen
# ---------------------------------------------------------------------------

def _seam_bad(tmp, case):
    pointer, m, version = _publish(tmp)
    if case == "not-object":
        pointer.write_text("[]")
    elif case == "missing-required":
        del m["record_count"]
        _write(pointer, m)
    elif case == "bad-sha-grammar":
        m["sha256"] = m["sha256"].upper()
        _write(pointer, m)
    elif case == "filename-not-str":
        m["filename"] = 7
        _write(pointer, m)
    elif case == "filename-path":
        m["filename"] = "../" + m["filename"]
        _write(pointer, m)
    elif case == "bom-pointer":
        pointer.write_bytes(b"\xef\xbb\xbf" + json.dumps(m).encode())
    elif case == "utf16-pointer":
        pointer.write_bytes(json.dumps(m).encode("utf-16"))
    elif case == "target-outside":
        outside = Path(tmp) / "outside"
        outside.mkdir()
        moved = outside / version.name
        version.rename(moved)
        version.symlink_to(moved)
    elif case == "target-fifo":
        version.unlink()
        os.mkfifo(version)
    elif case == "target-not-array":
        data = json.dumps({"rows": _rows()}).encode()
        version.unlink()
        path, digest, size = _version(tmp, None, raw=data)
        m.update(version_id=path.stem, filename=path.name, sha256=digest, size_bytes=size)
        _write(pointer, m)
    elif case == "target-bad-utf8":
        data = b'["\xff"]'
        version.unlink()
        path, digest, size = _version(tmp, None, raw=data)
        m.update(version_id=path.stem, filename=path.name, sha256=digest, size_bytes=size,
                 record_count=1)
        _write(pointer, m)
    elif case == "size-bool":
        m["size_bytes"] = True
        _write(pointer, m)
    elif case == "count-float-ok-for-resolver":
        m["record_count"] = 3.0
        _write(pointer, m)
    return pointer, m


_SEAM_CASES = ("not-object", "missing-required", "bad-sha-grammar", "filename-not-str",
               "filename-path", "bom-pointer", "utf16-pointer", "target-outside",
               "target-fifo", "target-not-array", "target-bad-utf8", "size-bool")


@pytest.mark.parametrize("case", _SEAM_CASES)
def test_seam_refusal_parity_beyond_rev4(tmp_path, case):
    pointer, m = _seam_bad(tmp_path, case)
    with pytest.raises(BaseException) as lower:
        authority.resolve_pointer(pointer)
    with pytest.raises(BaseException) as checked:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert type(checked.value) is type(lower.value)
    assert checked.value.args == lower.value.args
    assert not isinstance(checked.value, publication.PublicationError)


def test_seam_resolver_accepts_float_count_u1_refuses_p1(tmp_path):
    pointer, m = _seam_bad(tmp_path, "count-float-ok-for-resolver")
    authority.resolve_pointer(pointer)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P1_FIELDS"


def test_seam_every_field_but_frozen_utc_with_predecessor(tmp_path):
    rows = _rows()
    retained = tmp_path / "ret"
    retained.mkdir()
    _, prior_sha, _ = _version(retained, rows[:2], stamp="20400103T000000000000")
    pointer, m, _ = _publish(tmp_path, rows, predecessor_sha256=prior_sha,
                             dataset_lineage_id="daily3-combined-L007")
    expected = authority.resolve_pointer(pointer)
    got = publication.check_publication(pointer, retained_dir=retained)
    for f in fields(expected):
        if f.name != "frozen_utc":
            assert getattr(got, f.name) == getattr(expected, f.name), f.name
    assert got.predecessor_sha256 == prior_sha


_ACTIVE = {"counts": None}


def _global_hook(event, args):
    c = _ACTIVE["counts"]
    if c is None or event != "open" or not args:
        return
    a = args[0]
    if isinstance(a, int):
        return
    try:
        key = os.fsdecode(a)
    except TypeError:
        return
    if key in c:
        c[key].append(args[1] if len(args) > 1 else "?")


sys.addaudithook(_global_hook)


def test_seam_relative_pointer_path_matches_resolver(tmp_path, monkeypatch):
    """Mutant: os.path.abspath(pointer_path) dropped from check_publication."""
    pointer, m, _ = _publish(tmp_path)
    monkeypatch.chdir(tmp_path)
    expected = authority.resolve_pointer(pointer.name)
    got = publication.check_publication(pointer.name, root_digests={m["sha256"]})
    assert replace(got, frozen_utc=expected.frozen_utc) == expected
    assert os.path.isabs(got.path) and os.path.isabs(got.manifest_path)


def test_seam_open_counts_by_audit_hook(tmp_path):
    rows = _rows()
    retained = tmp_path / "ret"
    retained.mkdir()
    prior, prior_sha, _ = _version(retained, rows[:2], stamp="20400103T000000000000")
    pointer, m, version = _publish(tmp_path, rows, predecessor_sha256=prior_sha)
    _ACTIVE["counts"] = {str(pointer): [], str(version): [], str(prior): []}
    try:
        publication.check_publication(pointer, retained_dir=retained)
    finally:
        counts, _ACTIVE["counts"] = _ACTIVE["counts"], None
    # Audit "open" events: io.open reports "r" for "rb"; os.open reports None. U1's
    # open(..., opener=os.open-wrapper) emits both for ONE open. So: pointer one
    # open (F2); version one os.open by the resolver plus one U1 open; prior one U1 open.
    assert counts == {str(pointer): ["r"], str(version): [None, "r", None],
                      str(prior): ["r", None]}


def test_seam_version_swapped_between_reads_is_refused_identity(tmp_path, monkeypatch):
    pointer, m, version = _publish(tmp_path)
    real = publication._read_regular_bytes

    def swap(path):
        if str(path) == str(version):
            rows = _rows()
            rows[2]["draw"] = 9
            version.write_bytes(json.dumps(rows).encode())
        return real(path)
    monkeypatch.setattr(publication, "_read_regular_bytes", swap)
    with pytest.raises(authority.DatasetIdentityError, match="digest changed"):
        publication.check_publication(pointer, root_digests={m["sha256"]})


def test_seam_frozen_match_passes_and_none_refused(tmp_path):
    pointer, m, _ = _publish(tmp_path)
    fz = authority.resolve_pointer(pointer)
    publication.check_publication(pointer, root_digests={m["sha256"]}, frozen=fz)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]},
                                      frozen=replace(fz, manifest_sha256=None))
    assert _code(e) == "PUB_MANIFEST_MISMATCH"


def test_seam_frozen_check_runs_before_predicates(tmp_path):
    """Mutant: frozen check moved after P1-P6; a P1-bad manifest must still name the mismatch."""
    pointer, m, _ = _publish(tmp_path)
    fz = authority.resolve_pointer(pointer)
    del m["notes"]
    _write(pointer, m)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]}, frozen=fz)
    assert _code(e) == "PUB_MANIFEST_MISMATCH"


@pytest.mark.xfail(strict=True, reason="s476a GAP-7: frozen compared by manifest digest only")
def test_gap_frozen_from_another_directory_is_refused(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    pa, m, _ = _publish(a)
    pb, _, _ = _publish(b)
    assert pa.read_bytes() == pb.read_bytes()
    fz_a = authority.resolve_pointer(pa)
    with pytest.raises(publication.PublicationError):
        publication.check_publication(pb, root_digests={m["sha256"]}, frozen=fz_a)


# ---------------------------------------------------------------------------
# P1
# ---------------------------------------------------------------------------

def test_p1_field_table_is_the_schema_twelve():
    assert set(publication._FIELD_TYPES) == {
        "manifest_schema_version", "version_id", "filename", "sha256", "size_bytes",
        "record_count", "first_draw", "last_draw", "published_utc", "dataset_lineage_id",
        "predecessor_sha256", "notes"}
    assert publication._FIELD_TYPES["predecessor_sha256"] == (str, type(None))
    for name, allowed in publication._FIELD_TYPES.items():
        if name != "predecessor_sha256":
            assert len(allowed) == 1, name


@pytest.mark.parametrize("field,value", [
    ("first_draw", None), ("last_draw", None), ("published_utc", 0),
    ("dataset_lineage_id", 1), ("notes", None), ("notes", "text"),
    ("size_bytes", 3.0), ("manifest_schema_version", 1.0)])
def test_p1_more_wrong_types(tmp_path, field, value):
    pointer, m, _ = _publish(tmp_path)
    if field == "size_bytes":
        value = float(m["size_bytes"])
    m[field] = value
    _write(pointer, m)
    authority.resolve_pointer(pointer)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P1_FIELDS"


@pytest.mark.parametrize("value", ["", "yesterday", "2040-01-04 00:00:00",
                                   "2040-02-30T00:00:00Z", "2040-01-04T00:00:00+00:00",
                                   "2040-1-04T00:00:00Z"])
def test_gap_p1_published_utc_format(tmp_path, value):
    pointer, m, _ = _publish(tmp_path, published_utc=value)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P1_FIELDS"


@pytest.mark.xfail(strict=True, reason="s476a NIT-1: predecessor_sha256 grammar refused only at P6, not P1")
def test_nit_p1_predecessor_grammar(tmp_path):
    pointer, m, _ = _publish(tmp_path, predecessor_sha256="not-a-digest")
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P1_FIELDS"


# ---------------------------------------------------------------------------
# P2
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("which,endpoint", [
    ("first_draw", {"date": _D1, "session": "evening", "draw": 0}),
    ("first_draw", {"date": _D1}),
    ("last_draw", {"date": "2040-1-02", "session": "evening"}),
    ("last_draw", {"date": _D2, "session": "Evening"}),
    ("first_draw", {"date": _D1, "session": None}),
])
def test_p2_endpoint_shape(tmp_path, which, endpoint):
    pointer, m, _ = _publish(tmp_path)
    m[which] = endpoint
    _write(pointer, m)
    authority.resolve_pointer(pointer)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P2_ENDPOINTS"


def test_p2_empty_dataset_refused(tmp_path):
    path, digest, size = _version(tmp_path, [])
    m = _manifest(path, digest, size, [{"date": _D1, "session": "evening"}], record_count=0)
    pointer = tmp_path / authority.POINTER_MANIFEST_NAME
    _write(pointer, m)
    authority.resolve_pointer(pointer)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={digest})
    assert _code(e) == "PUB_P2_ENDPOINTS"


@pytest.mark.parametrize("pos", [0, -1])
def test_p2_non_dict_endpoint_record_is_p2_not_raw(tmp_path, pos):
    """Mutant: `not _valid_key(row)` dropped; draw_key(list) would raise a raw TypeError."""
    rows = _rows()
    rows[pos] = [rows[pos]["date"], rows[pos]["session"], 0]
    pointer, m, _ = _publish(tmp_path, rows[:1] + rows[1:],
                             first_draw={"date": _D1, "session": "evening"},
                             last_draw={"date": _D2, "session": "evening"})
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P2_ENDPOINTS"


def test_p2_single_record_ok(tmp_path):
    rows = _rows()[:1]
    pointer, m, _ = _publish(tmp_path, rows)
    publication.check_publication(pointer, root_digests={m["sha256"]})


@pytest.mark.parametrize("which", ["first_draw", "last_draw"])
def test_p2_date_only_mismatch(tmp_path, which):
    """Mutant: draw_key compare replaced by session-only compare."""
    pointer, m, _ = _publish(tmp_path)
    m[which] = dict(m[which], date=_D3)
    _write(pointer, m)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P2_ENDPOINTS"


def test_p2_k3_style_first_draw_time_order(tmp_path):
    """GAP-2 fact (scripts/stage_release.py:323/327): K3 writes first_draw as the earliest key in
    real time. When the first date holds both sessions that is midday, not records[0]."""
    rows = _rows()
    pointer, m, _ = _publish(tmp_path, rows, first_draw={"date": _D1, "session": "midday"},
                             dataset_lineage_id="practice-s1-L001")
    authority.resolve_pointer(pointer)
    with pytest.raises(publication.PublicationError) as e:
        publication._require_endpoints(m, rows)
    assert _code(e) == "PUB_P2_ENDPOINTS"


def test_p2_loop_workspace_style_last_draw(tmp_path):
    """GAP-2 fact (scripts/make_loop_workspace.py:521,526): last_draw = latest_draw_key (evening
    of the last date), while the last stored record is that date's midday."""
    rows = _rows() + [{"date": _D2, "session": "midday", "draw": 3}]
    pointer, m, _ = _publish(tmp_path, rows, last_draw={"date": _D2, "session": "evening"})
    authority.resolve_pointer(pointer)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P2_ENDPOINTS"


# ---------------------------------------------------------------------------
# P3
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lineage", ["daily3-combined-L1234", "daily3-combined-L12",
                                     "Daily3-combined-L001", "daily3-combined-L001\n",
                                     "xdaily3-combined-L001", "daily3-combined-l001"])
def test_p3_real_grammar_refusals(tmp_path, lineage):
    """Kills fullmatch->match/search mutants."""
    pointer, m, _ = _publish(tmp_path, dataset_lineage_id=lineage)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P3_LINEAGE"


@pytest.mark.parametrize("lineage", ["practice--L001", "practice-Upper-L001", "practice-s1-L01",
                                     "practice-_s-L001", "practice-" + "a" * 65 + "-L001"])
def test_p3_practice_grammar_refusals(lineage):
    manifest = {"dataset_lineage_id": lineage}
    with pytest.raises(publication.PublicationError) as e:
        publication._require_lineage(manifest, practice_root=True)
    assert _code(e) == "PUB_P3_LINEAGE"


@pytest.mark.parametrize("lineage", ["practice-s1-L0011", "practice-s1-L001x", "practice-s1-L001-L002"])
def test_p3_practice_trailing_text_refused(lineage):
    """Mutant: _PRACTICE_LINEAGE.fullmatch -> match."""
    manifest = {"dataset_lineage_id": lineage}
    with pytest.raises(publication.PublicationError) as e:
        publication._require_lineage(manifest, practice_root=True)
    assert _code(e) == "PUB_P3_LINEAGE"


def test_p3_practice_grammar_max_stream_len_ok():
    manifest = {"dataset_lineage_id": "practice-" + "a" * 64 + "-L001"}
    publication._require_lineage(manifest, practice_root=True)


@pytest.mark.parametrize("practice", [False, True])
def test_break_p3_non_ascii_digits(practice):
    lineage = ("practice-s1-L" if practice else "daily3-combined-L") + "\u0661\u0662\u0663"
    manifest = {"dataset_lineage_id": lineage}
    with pytest.raises(publication.PublicationError) as e:
        publication._require_lineage(manifest, practice_root=practice)
    assert _code(e) == "PUB_P3_LINEAGE"


def test_gap_p3_practice_root_refuses_real_lineage():
    manifest = {"dataset_lineage_id": "daily3-combined-L001"}
    with pytest.raises(publication.PublicationError) as e:
        publication._require_lineage(manifest, practice_root=True)
    assert _code(e) == "PUB_P3_LINEAGE"


# ---------------------------------------------------------------------------
# P4
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("edit", [
    {"draw": 999}, {"draw": 0}, {"date": "2040-02-29"}])
def test_p4_boundaries_accepted(tmp_path, edit):
    rows = [dict(_rows()[0], **edit)]
    if "date" in edit:
        rows[0]["date"] = edit["date"]
    pointer, m, _ = _publish(tmp_path, rows)
    publication.check_publication(pointer, root_digests={m["sha256"]})


@pytest.mark.parametrize("row", [
    {"date": _D1, "session": "evening"},
    {"date": _D1, "draw": 0},
    {"session": "evening", "draw": 0},
    {"date": _D1, "session": "evening", "draw": None},
    {"date": "2041-02-29", "session": "evening", "draw": 0},
    {"date": "2040-01-01\n", "session": "evening", "draw": 0},
    {"date": "\u0662040-01-01", "session": "evening", "draw": 0},
    {"date": _D1, "session": "evening", "draw": 10 ** 20},
])
def test_p4_middle_record_refused(tmp_path, row):
    """Middle position, so P2's endpoint check cannot be the refuser."""
    rows = [_rows()[0], row, _rows()[2]]
    pointer, m, _ = _publish(tmp_path, rows)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P4_RECORDS"


@pytest.mark.parametrize("pos", [0, -1])
@pytest.mark.parametrize("draw", [1000, -1, True, 1.0, "7"])
def test_p4_endpoint_record_draw_checked(tmp_path, pos, draw):
    """Mutant: P4 skips the first/last record (P2 checks only their keys)."""
    rows = _rows()
    rows[pos]["draw"] = draw
    pointer, m, _ = _publish(tmp_path, rows)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P4_RECORDS"


def test_p4_non_dict_middle_record(tmp_path):
    rows = [_rows()[0], [_D1, "midday", 1], _rows()[2]]
    pointer, m, _ = _publish(tmp_path, rows)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P4_RECORDS"


# ---------------------------------------------------------------------------
# P5
# ---------------------------------------------------------------------------

def test_p5_date_regression_across_dates(tmp_path):
    rows = [{"date": _D1, "session": "evening", "draw": 1},
            {"date": _D3, "session": "evening", "draw": 2},
            {"date": _D2, "session": "midday", "draw": 3},
            {"date": _D3, "session": "midday", "draw": 4}]
    pointer, m, _ = _publish(tmp_path, rows)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P5_ORDER"


def test_p5_adjacent_exact_duplicate_in_middle(tmp_path):
    """Mutant: `<=` weakened to `<` (uniqueness lost)."""
    rows = [{"date": _D1, "session": "evening", "draw": 1},
            {"date": _D2, "session": "evening", "draw": 2},
            {"date": _D2, "session": "evening", "draw": 3},
            {"date": _D3, "session": "evening", "draw": 4}]
    pointer, m, _ = _publish(tmp_path, rows)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P5_ORDER"


def test_p5_k3_style_time_order_refused(tmp_path):
    """GAP-1 fact (scripts/stage_release.py:314, rows + [row]): K3 appends the next draw in real
    time, so a practice version holds a date's midday before its evening. U1 refuses it."""
    rows = [{"date": _D1, "session": "evening", "draw": 1},
            {"date": _D2, "session": "midday", "draw": 2},
            {"date": _D2, "session": "evening", "draw": 3}]
    pointer, m, _ = _publish(tmp_path, rows, dataset_lineage_id="practice-s1-L001")
    authority.resolve_pointer(pointer)
    with pytest.raises(publication.PublicationError) as e:
        publication._require_order(rows)
    assert _code(e) == "PUB_P5_ORDER"


# ---------------------------------------------------------------------------
# P6
# ---------------------------------------------------------------------------

def _with_prior(tmp, prior_rows=None, *, raw=None, where=None, stamp="20400103T000000000000"):
    rows = _rows()
    where = Path(where or tmp)
    where.mkdir(exist_ok=True)
    prior_rows = rows[:2] if prior_rows is None and raw is None else prior_rows
    prior, prior_sha, _ = _version(where, prior_rows, raw=raw, stamp=stamp)
    pointer, m, version = _publish(tmp, rows, predecessor_sha256=prior_sha)
    return pointer, m, version, prior


@pytest.mark.parametrize("published_utc", ["2040-01-04T00:00:00Z", "2040-01-04T00:00:00.123456Z"])
def test_p6_root_digest_present_and_predecessor_null_accepts(tmp_path, published_utc):
    pointer, m, _ = _publish(tmp_path, published_utc=published_utc)
    publication.check_publication(pointer, root_digests=[m["sha256"]])


def test_p6_root_digest_other_refused(tmp_path):
    pointer, m, _ = _publish(tmp_path)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={"0" * 64})
    assert _code(e) == "PUB_P6_PREDECESSOR"


def test_p6_symlink_to_outside_is_not_used(tmp_path):
    outside = tmp_path / "elsewhere"
    pointer, m, version, prior = _with_prior(tmp_path, where=outside)
    link = tmp_path / prior.name
    link.symlink_to(prior)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer)
    assert _code(e) == "PUB_P6_PREDECESSOR"
    publication.check_publication(pointer, retained_dir=outside)


def test_p6_symlinked_retained_dir_is_followed(tmp_path):
    real = tmp_path / "real"
    pointer, m, version, prior = _with_prior(tmp_path, where=real)
    link = tmp_path / "linkdir"
    link.symlink_to(real, target_is_directory=True)
    publication.check_publication(pointer, retained_dir=link)


def test_p6_fifo_in_retained_dir_does_not_block(tmp_path):
    """Mutant: O_NONBLOCK dropped from _read_regular_bytes (the open would block forever).
    The check runs in a daemon thread; on a hang the FIFOs are opened for writing to free it."""
    import threading
    # No retained file matches, so the search must visit every FIFO (iterdir order is free).
    pointer, m, version = _publish(tmp_path, predecessor_sha256="0" * 64)
    fifos = [tmp_path / f"daily3-2040010{i}T000000000000Z-aaaaaaaaaaa{i}.json" for i in range(4)]
    for f in fifos:
        os.mkfifo(f)
    outcome = []

    def run():
        try:
            publication.check_publication(pointer)
            outcome.append("accepted")
        except publication.PublicationError as exc:
            outcome.append(exc.code)
        except BaseException as exc:  # noqa: BLE001
            outcome.append(exc)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(10)
    hung = t.is_alive()
    while t.is_alive():
        for f in fifos:
            try:
                os.close(os.open(f, os.O_WRONLY | os.O_NONBLOCK))
            except OSError:
                pass
        t.join(0.2)
    assert not hung, "a FIFO in retained_dir blocked the predecessor search"
    assert outcome == ["PUB_P6_PREDECESSOR"]


def test_p6_directory_with_version_name_is_skipped(tmp_path):
    pointer, m, version, prior = _with_prior(tmp_path)
    (tmp_path / "daily3-20400102T000000000000Z-bbbbbbbbbbbb.json").mkdir()
    publication.check_publication(pointer)


def test_p6_missing_retained_dir_refused_with_code(tmp_path):
    pointer, m, version, prior = _with_prior(tmp_path)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, retained_dir=tmp_path / "nope")
    assert _code(e) == "PUB_P6_PREDECESSOR"


def test_p6_noncanonical_prior_order_refused(tmp_path):
    """REV4 G-AUTH-NONCANONICAL-PRIOR-ORDER read as the PRIOR version's order."""
    rows = _rows()
    pointer, m, version, prior = _with_prior(tmp_path, [rows[1], rows[0]])
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer)
    assert _code(e) == "PUB_P6_PREDECESSOR"


def test_p6_bool_draw_in_prior_refused(tmp_path):
    """Mutant: retained _valid_record check dropped (True == 1)."""
    rows = _rows()
    rows[1] = dict(rows[1], draw=1)
    prior_rows = [dict(rows[0], draw=False), dict(rows[1], draw=True)]
    pointer, m, version, prior = _with_prior(tmp_path, prior_rows)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer)
    assert _code(e) == "PUB_P6_PREDECESSOR"


def test_p6_prior_longer_than_current_refused(tmp_path):
    rows = _rows()
    longer = rows + [{"date": _D3, "session": "evening", "draw": 5}]
    pointer, m, version, prior = _with_prior(tmp_path, longer)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer)
    assert _code(e) == "PUB_P6_PREDECESSOR"


def test_p6_wrong_name_grammar_with_right_bytes_skipped(tmp_path):
    pointer, m, version, prior = _with_prior(tmp_path)
    prior.rename(tmp_path / ("x" + prior.name))
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer)
    assert _code(e) == "PUB_P6_PREDECESSOR"


def test_p6_second_candidate_after_a_bad_one(tmp_path, monkeypatch):
    """Mutant: `continue` after a non-matching candidate replaced by a refusal."""
    pointer, m, version, prior = _with_prior(tmp_path)
    decoy, _, _ = _version(tmp_path, [{"date": _D1, "session": "evening", "draw": 10}])
    monkeypatch.setattr(Path, "iterdir", lambda directory: iter((decoy, prior)))
    publication.check_publication(pointer)


def test_break_p6_hardlink_self_predecessor(tmp_path):
    pointer, m, version = _publish(tmp_path)
    alias = tmp_path / f"daily3-20400102T000000000000Z-{m['sha256'][:12]}.json"
    os.link(version, alias)
    m["predecessor_sha256"] = m["sha256"]
    _write(pointer, m)
    authority.resolve_pointer(pointer)
    with pytest.raises(publication.PublicationError, match="version cannot be its own predecessor") as e:
        publication.check_publication(pointer)
    assert _code(e) == "PUB_P6_PREDECESSOR"


def test_break_p6_copy_self_predecessor(tmp_path):
    pointer, m, version = _publish(tmp_path)
    retained = tmp_path / "ret"
    retained.mkdir()
    (retained / version.name).write_bytes(version.read_bytes())
    m["predecessor_sha256"] = m["sha256"]
    _write(pointer, m)
    with pytest.raises(publication.PublicationError, match="version cannot be its own predecessor") as e:
        publication.check_publication(pointer, retained_dir=retained)
    assert _code(e) == "PUB_P6_PREDECESSOR"


def test_gap_p6_empty_predecessor(tmp_path):
    pointer, m, version, prior = _with_prior(tmp_path, [])
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer)
    assert _code(e) == "PUB_P6_PREDECESSOR"


def test_gap_p6_equal_length_predecessor(tmp_path):
    rows = _rows()
    retained = tmp_path / "ret"
    retained.mkdir()
    _, prior_sha, _ = _version(retained, rows, indent=1, stamp="20400103T000000000000")
    pointer, m, _ = _publish(tmp_path, rows, predecessor_sha256=prior_sha)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, retained_dir=retained)
    assert _code(e) == "PUB_P6_PREDECESSOR"


@pytest.mark.parametrize("enc", ["bom", "utf-16"])
def test_gap_p6_predecessor_resolver_cannot_read(tmp_path, enc):
    rows = _rows()[:2]
    body = json.dumps(rows)
    raw = b"\xef\xbb\xbf" + body.encode() if enc == "bom" else body.encode("utf-16")
    # The resolver refuses this exact file as a version.
    side = tmp_path / "side"
    side.mkdir()
    _, sdig, ssize = _version(side, None, raw=raw)
    sp = next(side.glob("daily3-*.json"))
    _write(side / authority.POINTER_MANIFEST_NAME, _manifest(sp, sdig, ssize, rows))
    with pytest.raises(Exception):
        authority.resolve_pointer(side / authority.POINTER_MANIFEST_NAME)
    pointer, m, version, prior = _with_prior(tmp_path, raw=raw)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer)
    assert _code(e) == "PUB_P6_PREDECESSOR"


@pytest.mark.parametrize("invalid", ["substring", None, 42, b"digest"])
def test_gap_p6_root_digests_type(tmp_path, invalid):
    pointer, m, _ = _publish(tmp_path)
    roots = "x" + m["sha256"] + "y" if invalid == "substring" else invalid
    with pytest.raises(publication.PublicationError, match="root_digests") as e:
        publication.check_publication(pointer, root_digests=roots)
    assert _code(e) == "PUB_P6_PREDECESSOR"
