"""s483a's U1 attack tests and round 2 regressions using synthetic fixtures."""

import hashlib
import json
from collections import UserString
from pathlib import Path

import pytest

from miner import dataset_authority as authority
from utils import dataset_publication as publication


_ROWS = (
    {"date": "2040-01-01", "session": "evening", "draw": 0},
    {"date": "2040-01-01", "session": "midday", "draw": 1},
    {"date": "2040-01-02", "session": "evening", "draw": 2},
)
_STAMP = "20400104T000000000000"
_PRIOR_STAMP = "20400103T000000000000"
# Arabic-Indic digits: str.isdigit() is True, [0-9] does not match them.
_AR = str.maketrans("0123456789", "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669")


def _rows(n=3):
    return [dict(r) for r in _ROWS[:n]]


def _version(directory, rows, *, stamp=_STAMP, raw=None):
    data = raw if raw is not None else json.dumps(rows).encode()
    digest = hashlib.sha256(data).hexdigest()
    path = Path(directory) / f"daily3-{stamp}Z-{digest[:12]}.json"
    path.write_bytes(data)
    return path, digest, len(data)


def _publish(directory, rows=None, *, stamp=_STAMP, **over):
    rows = _rows() if rows is None else rows
    path, digest, size = _version(directory, rows, stamp=stamp)
    m = {
        "manifest_schema_version": 1,
        "version_id": path.stem,
        "filename": path.name,
        "sha256": digest,
        "size_bytes": size,
        "record_count": len(rows),
        "first_draw": {"date": rows[0]["date"], "session": rows[0]["session"]},
        "last_draw": {"date": rows[-1]["date"], "session": rows[-1]["session"]},
        "published_utc": "2040-01-04T00:00:00Z",
        "dataset_lineage_id": "daily3-combined-L001",
        "predecessor_sha256": None,
        "notes": {},
    }
    m.update(over)
    pointer = Path(directory) / authority.POINTER_MANIFEST_NAME
    pointer.write_text(json.dumps(m))
    return pointer, m


def _code(exc_info):
    return exc_info.value.code


# --- published_utc fraction (GAP-5 fix) -------------------------------------

@pytest.mark.parametrize("frac", [".123", ".123456"])
def test_s483a_utc_three_and_six_fraction_digits_accepted(tmp_path, frac):
    """Kills M-UTC6 (fraction narrowed to exactly six digits)."""
    pointer, m = _publish(tmp_path, published_utc=f"2040-01-04T00:00:00{frac}Z")
    publication.check_publication(pointer, root_digests={m["sha256"]})


@pytest.mark.parametrize("frac", [".5", ".12", ".1234", ".12345"])
def test_s483a_utc_unsupported_fraction_lengths_refused(tmp_path, monkeypatch, frac):
    prefix = "2040-01-04T00:00:00"
    value = f"{prefix}{frac}Z"
    pointer, m = _publish(tmp_path, published_utc=value)
    parse_utc = publication.pool_contract.parse_utc

    def parse_with_short_fractions(stamp):
        # Emulate a parser that accepts shorter fractions on Python 3.10.
        if stamp == value:
            stamp = f"{prefix}{frac.ljust(7, '0')}Z"
        return parse_utc(stamp)

    monkeypatch.setattr(publication.pool_contract, "parse_utc", parse_with_short_fractions)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P1_FIELDS"


def test_s483a_utc_one_fraction_digit_refused_with_native_parser(tmp_path):
    pointer, m = _publish(tmp_path, published_utc="2040-01-04T00:00:00.5Z")
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P1_FIELDS"


@pytest.mark.parametrize("value", ["2040-01-04T23:59:60Z", "2040-01-04T24:00:00Z",
                                   "0000-01-04T00:00:00Z", "2040-01-04T00:00:00z",
                                   "2040-01-04t00:00:00Z", "2040-01-04T00:00:00.1234567Z"])
def test_s483a_utc_edge_forms_refused(tmp_path, value):
    pointer, m = _publish(tmp_path, published_utc=value)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P1_FIELDS"


def test_s483a_utc_not_compared_with_version_stamp(tmp_path):
    """Pins NIT-F: schema §3 calls published_utc redundant with the version_id
    stamp; U1 checks its form only, so a different instant is accepted."""
    pointer, m = _publish(tmp_path, published_utc="1999-12-31T23:59:59Z")
    publication.check_publication(pointer, root_digests={m["sha256"]})


# --- root_digests type (GAP-8 fix) ------------------------------------------

def test_s483a_root_digests_userstring_substring(tmp_path):
    pointer, m = _publish(tmp_path)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests=UserString("x" + m["sha256"] + "y"))
    assert _code(e) == "PUB_P6_PREDECESSOR"


def test_s483a_root_digests_generator_accepted(tmp_path):
    """A plain iterable of digests still works (kills M-CONTAINER-ONLY)."""
    pointer, m = _publish(tmp_path)
    publication.check_publication(pointer, root_digests=(d for d in [m["sha256"]]))


def test_s483a_root_digests_none_refused_even_with_predecessor(tmp_path):
    """Pins NIT-C: the type check runs even when root evidence is not used.
    Kills M-ROOTS-LATE (type check moved into the predecessor-is-None branch)."""
    _, prior_sha, _ = _version(tmp_path, _rows(2), stamp=_PRIOR_STAMP)
    pointer, m = _publish(tmp_path, predecessor_sha256=prior_sha)
    publication.check_publication(pointer)
    with pytest.raises(publication.PublicationError, match="root_digests") as e:
        publication.check_publication(pointer, root_digests=None)
    assert _code(e) == "PUB_P6_PREDECESSOR"


# --- non-ASCII digits outside the lineage id (BREAK-2 class) -----------------

def test_s483a_retained_predecessor_name_non_ascii_digits(tmp_path):
    _, prior_sha, _ = _version(tmp_path, _rows(2), stamp=_PRIOR_STAMP.translate(_AR))
    pointer, m = _publish(tmp_path, predecessor_sha256=prior_sha)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer)
    assert _code(e) == "PUB_P6_PREDECESSOR"


def test_s483a_current_version_name_non_ascii_digits_parity(tmp_path):
    """Pins GAP-C (current version): the resolver's VERSION_FILENAME_RE uses \\d and
    accepts the name; U1 adds no check of its own, so U1 accepts it too."""
    pointer, m = _publish(tmp_path, stamp=_STAMP.translate(_AR))
    authority.resolve_pointer(pointer)
    publication.check_publication(pointer, root_digests={m["sha256"]})


def test_s483a_retained_name_digest_prefix_not_checked(tmp_path):
    """Pins NIT-D: a retained file whose 12-hex name prefix is not its digest is used."""
    data = json.dumps(_rows(2)).encode()
    prior_sha = hashlib.sha256(data).hexdigest()
    (tmp_path / f"daily3-{_PRIOR_STAMP}Z-000000000000.json").write_bytes(data)
    pointer, m = _publish(tmp_path, predecessor_sha256=prior_sha)
    publication.check_publication(pointer)


# --- practice root (GAP-1/2 ruling) -----------------------------------------

@pytest.mark.parametrize("flag", [1, "no", [0]])
def test_s483a_practice_flag_truthy_refused_first(tmp_path, flag):
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(tmp_path / "absent.json", practice_root=flag)
    assert _code(e) == "PUB_PRACTICE_ROOT"
    assert "real published versions only" in str(e.value)


def test_s483a_practice_tree_checked_as_real_code_depends_on_content(tmp_path):
    """Pins NIT-E: a practice tree passed with practice_root=False is refused, but
    the code is whichever predicate fails first, not PUB_PRACTICE_ROOT or P3."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    pa, ma = _publish(a, dataset_lineage_id="practice-s1-L001")
    pb, mb = _publish(b, dataset_lineage_id="practice-s1-L001",
                      first_draw={"date": "2040-01-01", "session": "midday"})
    with pytest.raises(publication.PublicationError) as ea:
        publication.check_publication(pa, root_digests={ma["sha256"]})
    with pytest.raises(publication.PublicationError) as eb:
        publication.check_publication(pb, root_digests={mb["sha256"]})
    assert _code(ea) == "PUB_P3_LINEAGE"
    assert _code(eb) == "PUB_P2_ENDPOINTS"


# --- predecessor prefix (GAP-4 fix) -----------------------------------------

def test_s483a_predecessor_two_versions_back_accepted(tmp_path):
    """0 < len(prior) < len(records) does not require the immediate predecessor."""
    _, prior_sha, _ = _version(tmp_path, _rows(1), stamp=_PRIOR_STAMP)
    pointer, m = _publish(tmp_path, predecessor_sha256=prior_sha)
    publication.check_publication(pointer)


def test_s483a_uppercase_self_predecessor_refused(tmp_path):
    pointer, m = _publish(tmp_path)
    m["predecessor_sha256"] = m["sha256"].upper()
    pointer.write_text(json.dumps(m))
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer)
    assert _code(e) == "PUB_P6_PREDECESSOR"


@pytest.mark.parametrize("tail", [b" \xed\xa0\x80", b"\n\x00", b" []"])
def test_s483a_prior_trailing_or_surrogate_bytes_refused(tmp_path, tail):
    raw = json.dumps(_rows(2)).encode() + tail
    _, prior_sha, _ = _version(tmp_path, None, raw=raw, stamp=_PRIOR_STAMP)
    pointer, m = _publish(tmp_path, predecessor_sha256=prior_sha)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer)
    assert _code(e) == "PUB_P6_PREDECESSOR"
