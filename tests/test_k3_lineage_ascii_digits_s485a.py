"""s485a attack tests for the K3 ASCII-digit lineage row (cx-k3d).

Synthetic only: every pointer and version file is written under the pytest tmp dir.

  A1  every code point, in every suffix position: only ASCII '0'-'9' pass (the shipped test
      samples 40 of the 640 non-ASCII characters \\d accepts on BASE).
  A2  read_pointer (the only caller of _lineage_ok) refuses a pointer whose lineage carries a
      non-ASCII digit, written raw (UTF-8) and as a JSON \\u escape; it accepts the ASCII twin.
  A3  a trailing newline does not pass (fullmatch, not '$'); a fullwidth digit is not
      NFKC-folded to ASCII before the check.
"""

import hashlib
import json

import pytest

import scripts.stage_release as SR

STREAM = "k3t"
ASCII_DIGITS = {ord(c) for c in "0123456789"}


def _all_code_points():
    return (cp for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF)


@pytest.mark.parametrize("position", (0, 1, 2), ids=("first", "second", "third"))
def test_a1_only_ascii_digits_pass_any_position(position):
    passing = set()
    for cp in _all_code_points():
        s = list("123")
        s[position] = chr(cp)
        if SR._lineage_ok(f"practice-{STREAM}-L{''.join(s)}", STREAM):
            passing.add(cp)
    assert passing == ASCII_DIGITS, sorted(hex(c) for c in passing - ASCII_DIGITS)[:10]


def _publish(d, lineage, escape):
    rows = [{"date": "2000-01-01", "session": "midday", "draw": 1}]
    body = json.dumps(rows).encode()
    sha = hashlib.sha256(body).hexdigest()
    vid = f"daily3-20000101T000000000000Z-{sha[:12]}"
    (d / f"{vid}.json").write_bytes(body)
    ptr = {"manifest_schema_version": 1, "version_id": vid, "filename": f"{vid}.json",
           "sha256": sha, "size_bytes": len(body), "record_count": len(rows),
           "published_utc": "2000-01-01T00:00:00.000000Z", "dataset_lineage_id": lineage,
           "predecessor_sha256": None,
           "first_draw": {"date": "2000-01-01", "session": "midday"},
           "last_draw": {"date": "2000-01-01", "session": "midday"},
           "notes": "synthetic, s485a"}
    p = d / "daily3_current.json"
    p.write_bytes(json.dumps(ptr, ensure_ascii=escape).encode("utf-8"))
    return p


def test_a2_read_pointer_accepts_ascii_lineage(tmp_path):
    p = _publish(tmp_path, f"practice-{STREAM}-L001", escape=True)
    fd = SR.read_pointer(p, STREAM)
    assert fd.dataset_lineage_id == f"practice-{STREAM}-L001"


@pytest.mark.parametrize("escape", (True, False), ids=("json-u-escape", "raw-utf8"))
@pytest.mark.parametrize("digit", ("\u0661", "\u06f1", "\u0967", "\uff11", "\u0be7", "\U0001d7cf"),
                         ids=lambda c: f"U+{ord(c):04X}")
def test_a2_read_pointer_refuses_non_ascii_digit(tmp_path, digit, escape):
    p = _publish(tmp_path, f"practice-{STREAM}-L00{digit}", escape=escape)
    with pytest.raises(SR.Refused, match="lineage"):
        SR.read_pointer(p, STREAM)


@pytest.mark.parametrize("digit", ("\u0661", "\uff11"), ids=("arabic-indic", "fullwidth"))
def test_a3_trailing_newline_and_no_folding(digit):
    assert not SR._lineage_ok(f"practice-{STREAM}-L00{digit}\n", STREAM)
    assert not SR._lineage_ok(f"practice-{STREAM}-L001\n", STREAM)
    assert not SR._lineage_ok(f"practice-{STREAM}-L00{digit}", STREAM)


@pytest.mark.parametrize("suffix", ("", "1", "12", "1234", "0001"))
def test_a4_suffix_is_exactly_three_digits(suffix):
    assert not SR._lineage_ok(f"practice-{STREAM}-L{suffix}", STREAM)


def test_a5_guard_root_refuses_stream_id_with_trailing_newline(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(SR.Refused):
        SR.guard_root(root, f"{STREAM}\n")
