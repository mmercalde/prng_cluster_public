"""s489a attack tests for U1 fix round 2 (cx-u1d), synthetic fixtures only.

Plain tests pin a measured fact or kill a mutant that survives the shipped
suites. Nothing here measures hit rate. Nothing reads a real dataset.
"""

import hashlib
import json
import re
from collections import UserDict, UserString
from datetime import datetime, timezone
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
_PREFIX = "2040-01-04T00:00:00"
_AR = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def _rows(n=3):
    return [dict(r) for r in _ROWS[:n]]


def _version(directory, rows, *, stamp=_STAMP):
    data = json.dumps(rows).encode()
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


def _permissive_parse_utc(stamp):
    """Python 3.11+ fromisoformat semantics for the fraction: any length.
    Lets the GAP-A grammar be tested on 3.10 without the 3.10 parser's help."""
    m = re.fullmatch(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?Z", stamp)
    if not m:
        return None
    try:
        base = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return None
    return base.replace(tzinfo=timezone.utc)


# --- GAP-A: published_utc fraction --------------------------------------------

@pytest.mark.parametrize("digits", range(0, 10))
@pytest.mark.parametrize("parser", ["native", "permissive"])
def test_s489a_utc_fraction_exactly_none_three_or_six(tmp_path, monkeypatch, digits, parser):
    """Accepted iff the fraction is absent, 3 digits or 6 digits, with either parser.
    digits=0 is the bare '.' form, which must be refused."""
    if parser == "permissive":
        monkeypatch.setattr(publication.pool_contract, "parse_utc", _permissive_parse_utc)
    value = f"{_PREFIX}.{'7' * digits}Z"
    pointer, m = _publish(tmp_path, published_utc=value)
    if digits in (3, 6):
        publication.check_publication(pointer, root_digests={m["sha256"]})
    else:
        with pytest.raises(publication.PublicationError) as e:
            publication.check_publication(pointer, root_digests={m["sha256"]})
        assert _code(e) == "PUB_P1_FIELDS"


@pytest.mark.parametrize("parser", ["native", "permissive"])
def test_s489a_utc_no_fraction_still_accepted(tmp_path, monkeypatch, parser):
    if parser == "permissive":
        monkeypatch.setattr(publication.pool_contract, "parse_utc", _permissive_parse_utc)
    pointer, m = _publish(tmp_path, published_utc=f"{_PREFIX}Z")
    publication.check_publication(pointer, root_digests={m["sha256"]})


@pytest.mark.parametrize("value", [
    f"{_PREFIX}.123Z\n", f"{_PREFIX}Z\n", f"{_PREFIX}.123\nZ", f"\n{_PREFIX}Z",
    f"{_PREFIX}.123Z ", f"{_PREFIX}.{'123'.translate(_AR)}Z",
    f"{_PREFIX}.１２３Z",  # fullwidth digits
    f"{_PREFIX[:4].translate(_AR)}{_PREFIX[4:]}Z",
    f"{_PREFIX}.123+00:00", f"{_PREFIX}+00:00", f"{_PREFIX}.123", f"{_PREFIX}.123z",
    f"{_PREFIX},123Z", "2040-01-04T23:59:60.000Z", "2040-01-04T23:59:60.000000Z",
])
@pytest.mark.parametrize("parser", ["native", "permissive"])
def test_s489a_utc_form_refused(tmp_path, monkeypatch, value, parser):
    if parser == "permissive":
        monkeypatch.setattr(publication.pool_contract, "parse_utc", _permissive_parse_utc)
    pointer, m = _publish(tmp_path, published_utc=value)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests={m["sha256"]})
    assert _code(e) == "PUB_P1_FIELDS"


# --- GAP-B: root_digests conversion -------------------------------------------

class _FlipIter:
    """Yields the digest on the first pass only; __contains__ always says no."""

    def __init__(self, digest):
        self.digest = digest
        self.passes = 0

    def __iter__(self):
        self.passes += 1
        return iter([self.digest] if self.passes == 1 else [])

    def __contains__(self, item):
        return False


class _ContainsOnly:
    def __contains__(self, item):
        return True


class _IterRaisesValueError:
    def __iter__(self):
        raise ValueError("boom")


def test_s489a_root_digests_converted_once_before_membership(tmp_path):
    """The caller's __contains__ is never asked; one pass of __iter__ is used.
    Kills a mutant that tests membership on the caller's object."""
    pointer, m = _publish(tmp_path)
    roots = _FlipIter(m["sha256"])
    publication.check_publication(pointer, root_digests=roots)
    assert roots.passes == 1


def test_s489a_root_digests_container_without_iter_refused(tmp_path):
    """Round 2 behaviour: a pure membership oracle (Container, not Iterable) is now
    refused, though the guard at :158 still names Container."""
    pointer, _ = _publish(tmp_path)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests=_ContainsOnly())
    assert _code(e) == "PUB_P6_PREDECESSOR"


@pytest.mark.parametrize("make", [
    lambda s: {s: 1}, lambda s: UserDict({s: 1}), lambda s: {s: 1}.keys(),
    lambda s: [UserString(s)],
], ids=["dict", "UserDict", "dict_keys", "list_of_UserString_equal"])
def test_s489a_root_digests_key_and_equal_entries_accepted(tmp_path, make):
    """Pins: a mapping's keys count as digests, and an entry equal (and equal-hash)
    to the digest counts. Same as `in` before round 2."""
    pointer, m = _publish(tmp_path)
    publication.check_publication(pointer, root_digests=make(m["sha256"]))


@pytest.mark.parametrize("make", [
    lambda s: {"k": s}, lambda s: {s: 1}.items(), lambda s: [s.encode()],
    lambda s: [UserString("x" + s)], lambda s: memoryview(s.encode()),
    lambda s: [s.upper()], lambda s: [[s]],
], ids=["dict_value", "dict_items", "list_of_bytes", "list_of_UserString_super",
        "memoryview", "upper", "unhashable_entry"])
def test_s489a_root_digests_non_digest_shapes_refused(tmp_path, make):
    pointer, m = _publish(tmp_path)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests=make(m["sha256"]))
    assert _code(e) == "PUB_P6_PREDECESSOR"


def test_s489a_root_digests_iter_value_error_escapes_unwrapped(tmp_path):
    """Pins NIT-H: only TypeError is wrapped. A ValueError from the caller's
    __iter__ escapes raw, not as PublicationError. It still fails closed."""
    pointer, _ = _publish(tmp_path)
    with pytest.raises(ValueError, match="boom") as e:
        publication.check_publication(pointer, root_digests=_IterRaisesValueError())
    assert not isinstance(e.value, publication.PublicationError)


def test_s489a_unhashable_roots_refused_even_with_predecessor(tmp_path):
    """Pins NIT-I (widens NIT-C): conversion runs before the predecessor branch,
    so unused root evidence with an unhashable entry now refuses a valid
    successor. Round 1 accepted this manifest."""
    _, prior_sha, _ = _version(tmp_path, _rows(2), stamp=_PRIOR_STAMP)
    pointer, _ = _publish(tmp_path, predecessor_sha256=prior_sha)
    publication.check_publication(pointer, root_digests=[])
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer, root_digests=[["x"]])
    assert _code(e) == "PUB_P6_PREDECESSOR"


# --- GAP-C: filenames ---------------------------------------------------------

@pytest.mark.parametrize("which", ["date", "time"])
def test_s489a_retained_name_each_digit_run_ascii(tmp_path, which):
    """Each of the two digit runs must be ASCII. Kills a mutant that fixes only one."""
    stamp = (_PRIOR_STAMP[:8].translate(_AR) + _PRIOR_STAMP[8:] if which == "date"
             else _PRIOR_STAMP[:9] + _PRIOR_STAMP[9:].translate(_AR))
    _, prior_sha, _ = _version(tmp_path, _rows(2), stamp=stamp)
    pointer, _ = _publish(tmp_path, predecessor_sha256=prior_sha)
    with pytest.raises(publication.PublicationError) as e:
        publication.check_publication(pointer)
    assert _code(e) == "PUB_P6_PREDECESSOR"


def test_s489a_retained_name_ascii_control_found(tmp_path):
    """Control for the test above: the same prior with an ASCII stamp is found."""
    _, prior_sha, _ = _version(tmp_path, _rows(2), stamp=_PRIOR_STAMP)
    pointer, _ = _publish(tmp_path, predecessor_sha256=prior_sha)
    publication.check_publication(pointer)


def test_s489a_current_name_trailing_newline_refused_by_resolver(tmp_path):
    """VERSION_FILENAME_RE uses .match with '$', which accepts a trailing newline.
    The version_id + '.json' == filename check (miner/dataset_authority.py:577)
    is what refuses it. U1 relies on that; it has no current-name check of its own."""
    data = json.dumps(_rows()).encode()
    digest = hashlib.sha256(data).hexdigest()
    name = f"daily3-{_STAMP}Z-{digest[:12]}.json\n"
    assert authority.VERSION_FILENAME_RE.match(name)
    (tmp_path / name).write_bytes(data)
    pointer, m = _publish(tmp_path)
    m.update(filename=name, version_id=name[:-len(".json\n")])
    pointer.write_text(json.dumps(m))
    with pytest.raises(authority.DatasetAuthorityError):
        publication.check_publication(pointer, root_digests={m["sha256"]})
