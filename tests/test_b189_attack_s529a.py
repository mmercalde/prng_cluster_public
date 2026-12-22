"""s529a attack tests for row B189 (stream id with a trailing newline; cx-b189, Codex-built).

Synthetic only: every root, pointer and version file is written under the pytest tmp dir.
Pass on the package as built (BASE + cx-b189, and on BASE + B193 + K3 digits + B189).

  T1  every single code point, in last, first and middle position: guard_root accepts it exactly
      when the printed pattern, read as a whole-string rule, accepts it (no line end slips through).
  T2  other line ends and invisible marks are refused (U+2028, U+2029, U+0085, \\v, \\f, NUL,
      LRM, RLO, ZWSP, BOM), at the end and at the start.
  T3  no folding before the check: fullwidth, Kelvin sign, dotless i, upper case are refused
      (kills an NFKC or casefold mutant on the changed line; the shipped tests do not).
  T4  a non-str id (None, bytes, int) is refused with Refused, not TypeError (kills dropping the
      isinstance guard; the shipped tests have no non-str case).
  T5  a str subclass is judged by its value: accepted when the value is good, refused with a newline.
  T6  very long ids: 10**6 characters, and 63 good characters plus a newline, are refused.
  T7  the command: main() with --stream-id ending in a newline returns exit 2 with the refusal on
      stderr, for --dry-run, --stage and --release, before any file is created under the root.
  T8  an id already on disk with a newline (a tree a BASE run could have written): read_pointer
      refuses it for the clean id; the guard refuses the newline id; the stream fails closed.
  T9  GAP (strict xfail): pool_contract.INTAKE_SOURCE_RE has the same '$' with .match form, so
      outcome_known_intake accepts source 'practice:k3t\\n' and 'fetch:x\\n'. Not reachable today
      from stage_release (guard first) nor make_loop_workspace (a constant). Row B197 holds it;
      drop the mark when B197 is fixed.
"""

import hashlib
import json
import re

import pytest

import pool_contract as PC
import scripts.stage_release as SR

PRINTED = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
MSG = "does not match ^[a-z0-9][a-z0-9_-]{0,63}$"


def _accepts(root, s):
    try:
        SR.guard_root(root, s)
        return True
    except SR.Refused as e:
        assert MSG in str(e)
        return False


def test_t1_every_code_point_agrees_with_printed_pattern(tmp_path):
    bad = []
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        c = chr(cp)
        for s in ("k3" + c, c + "k3", "k" + c + "3"):
            if _accepts(tmp_path, s) != bool(PRINTED.fullmatch(s)):
                bad.append(hex(cp))
    assert bad == []


@pytest.mark.parametrize("mark", [" ", " ", "\x85", "\v", "\f", "\x00", "‎",
                                  "‮", "​", "﻿", "\t", " ", "\r\n", "\n\r"],
                         ids=lambda m: "U+" + "-".join(f"{ord(c):04X}" for c in m))
@pytest.mark.parametrize("where", ["end", "start"])
def test_t2_other_line_ends_and_marks_refused(tmp_path, mark, where):
    s = "k3t" + mark if where == "end" else mark + "k3t"
    assert not _accepts(tmp_path, s)


@pytest.mark.parametrize("s", ["ｋ３ｔ", "K3t", "k3ı", "K3T", "k3T", "ǅ"],
                         ids=["fullwidth", "kelvin", "dotless-i", "upper", "mixed", "titlecase"])
def test_t3_no_folding_before_the_check(tmp_path, s):
    assert not _accepts(tmp_path, s)


@pytest.mark.parametrize("s", [None, b"k3t", 7, ["k3t"]], ids=["none", "bytes", "int", "list"])
def test_t4_non_str_refused_as_refused(tmp_path, s):
    with pytest.raises(SR.Refused):
        SR.guard_root(tmp_path, s)


class _Sub(str):
    pass


def test_t5_str_subclass_judged_by_value(tmp_path):
    assert _accepts(tmp_path, _Sub("k3t"))
    assert not _accepts(tmp_path, _Sub("k3t\n"))


@pytest.mark.parametrize("s", ["a" * 10**6, "a" * 63 + "\n", "a" * 64 + "\n", "a" * 10**6 + "\n"],
                         ids=["1e6", "63+lf", "64+lf", "1e6+lf"])
def test_t6_long_ids_refused(tmp_path, s):
    assert not _accepts(tmp_path, s)


@pytest.mark.parametrize("mode", [[], ["--dry-run"], ["--stage"], ["--release"]],
                         ids=["default", "dry-run", "stage", "release"])
@pytest.mark.parametrize("sid", ["k3t\n", "k3t\r\n", "k3t "], ids=["lf", "crlf", "u2028"])
def test_t7_command_refuses_before_writing(tmp_path, capsys, mode, sid):
    root = tmp_path / "root"
    root.mkdir()
    rc = SR.main(mode + ["--root", str(root), "--stream-id", sid])
    err = capsys.readouterr().err
    assert rc == SR.EXIT_REFUSED == 2
    assert f"REFUSED: --stream-id {sid!r} {MSG}" in err
    assert list(root.iterdir()) == []


def _publish(d, lineage):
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
           "notes": "synthetic, s529a"}
    p = d / SR.POINTER_MANIFEST_NAME
    p.write_bytes(json.dumps(ptr).encode("utf-8"))
    return p


def test_t8_newline_tree_on_disk_fails_closed(tmp_path, capsys):
    root = tmp_path / "root"
    root.mkdir()
    p = _publish(root, "practice-k3t\n-L001")
    with pytest.raises(SR.Refused, match="lineage"):
        SR.read_pointer(p, "k3t")
    assert SR.main(["--root", str(root), "--stream-id", "k3t"]) == 2
    assert "lineage 'practice-k3t\\n-L001' is not practice-k3t-L<nnn>" in capsys.readouterr().err
    assert SR.main(["--root", str(root), "--stream-id", "k3t\n"]) == 2
    assert MSG in capsys.readouterr().err


@pytest.mark.xfail(strict=True, reason="s529a GAP-1: pool_contract.INTAKE_SOURCE_RE uses '$' with "
                   ".match (pool_contract.py:707/:763 on BASE), so an intake source ending in a newline "
                   "passes the K3 intake boundary; recorded in s485a GAP-2, not in row B189; held by row B197")
@pytest.mark.parametrize("source", ["practice:k3t\n", "fetch:x\n"])
def test_t9_intake_source_refuses_trailing_newline(tmp_path, source):
    with pytest.raises(ValueError, match="intake source"):
        PC.outcome_known_intake(tmp_path / "k" / "known.jsonl", None, source=source)
