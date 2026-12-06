#!/usr/bin/env python3
"""scripts/make_run_cut.py - write a run-local cut of the daily3 dataset into a run tree.

WHAT THIS IS
------------
The reviewed form of the one-off P07a text in
`docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md` (s106p's `make_cut.py`,
sha256 7ba5afb8fa6f81ef3cec79597dea2cd014ffa0c043cb00238c47b3d7c019ea41; owner ruling
2026-12-05 18:18 item 4, `logs/e2e_session/OWNER_RULING_run1_window_20261205.txt`).
For the same source and the same arguments it writes the same bytes as the one-off: the
version file and the alias are `json.dumps(rows[start:])`, and the pointer manifest carries
the same fields in the same order (only the UTC stamp in the version name differs from run
to run, as with the one-off).

It reads the source pointer `<src>/daily3_current.json` and the version file it names,
and writes three new files into the run tree `<out>`:
    daily3-<UTC stamp>Z-<cut sha256[:12]>.json   the cut (rows [start, end) of the source)
    daily3.json                                  the alias, the same bytes
    daily3_current.json                          the pointer manifest for the cut
The cut is run-local; it is not a publication (owner 18:18 item 3).

REFUSALS (exit 2, nothing written; every check runs before the first write)
    - the source pointer is missing, is not a JSON object, or lacks a field the cut needs;
    - the pointer's `filename` is not a plain file name;
    - the pointer's `sha256` is not the expected source sha256 (--expect-source-sha256);
    - the source version file's sha256 is not the pointer's;
    - the source is not a JSON list of rows, or its row count is not the pointer's
      `record_count` or not the expected count (--expect-count);
    - --start is not inside [1, count - 1] (the row before the cut and the cut's first row
      must both exist);
    - the row before the cut is not --before-date/--before-session, or the cut's first row
      is not --first-date/--first-session;
    - --expect-cut-sha256 is given and the cut's sha256 differs;
    - the target is not an existing directory, or is the source directory;
    - any of the three output files already exists in the target.
Each written file is created exclusively (mode "xb") and fsynced; if a write fails, the
files this run created are removed and the error is raised.

It prints file names, counts, byte sizes and sha256 values only; no draw value.

Run (runbook P07a, run 1 and run 2):
    python3 -I scripts/make_run_cut.py --src "$MAIN" --out "$T" --start 14453 \\
        --expect-source-sha256 <64 hex> --expect-count 18068 \\
        --before-date 2021-03-16 --before-session midday \\
        --first-date 2021-03-17 --first-session evening \\
        --expect-cut-sha256 "$CUTSHA"
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

POINTER_NAME = "daily3_current.json"
ALIAS_NAME = "daily3.json"
DEFAULT_LINEAGE_TAG = "run06r1"
DEFAULT_RULING_NOTE = "owner ruling runs123 2026-12-05 item 2"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_POINTER_FIELDS = ("filename", "sha256", "record_count", "dataset_lineage_id")


class CutRefused(Exception):
    """A check failed; nothing was written."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utc_stamp(now: Optional[datetime.datetime] = None) -> str:
    now = now or datetime.datetime.now(datetime.timezone.utc)
    return now.strftime("%Y%m%dT%H%M%S%f")


def _row_key(rows: List[Any], i: int, label: str):
    row = rows[i]
    if not isinstance(row, dict) or "date" not in row or "session" not in row:
        raise CutRefused(f"{label}: row {i} has no date/session")
    return (row["date"], row["session"])


def read_source(src_dir: str, expect_source_sha256: str, expect_count: int):
    """Return (pointer dict, source rows, source sha256) after the source checks."""
    if not _HEX64.match(expect_source_sha256 or ""):
        raise CutRefused("expected source sha256 is not 64 lowercase hex characters")
    ptr_path = os.path.join(src_dir, POINTER_NAME)
    try:
        with open(ptr_path, "rb") as f:
            ptr = json.loads(f.read())
    except (OSError, ValueError) as e:
        raise CutRefused(f"source pointer {ptr_path} unreadable: {e}") from None
    if not isinstance(ptr, dict):
        raise CutRefused("source pointer is not a JSON object")
    missing = [k for k in _POINTER_FIELDS if k not in ptr]
    if missing:
        raise CutRefused(f"source pointer lacks {missing}")
    fname = ptr["filename"]
    if not isinstance(fname, str) or not fname or os.path.basename(fname) != fname or fname in (".", ".."):
        raise CutRefused("source pointer filename is not a plain file name")
    if ptr["sha256"] != expect_source_sha256:
        raise CutRefused("source pointer names another dataset (pointer sha256 != expected source sha256)")
    try:
        with open(os.path.join(src_dir, fname), "rb") as f:
            raw = f.read()
    except OSError as e:
        raise CutRefused(f"source version file unreadable: {e}") from None
    src_sha = _sha256(raw)
    if src_sha != ptr["sha256"]:
        raise CutRefused("source digest: version file sha256 != pointer sha256")
    try:
        rows = json.loads(raw)
    except ValueError as e:
        raise CutRefused(f"source version file is not JSON: {e}") from None
    if not isinstance(rows, list):
        raise CutRefused("source version file is not a JSON list")
    if len(rows) != ptr["record_count"]:
        raise CutRefused(f"source count {len(rows)} != pointer record_count {ptr['record_count']}")
    if len(rows) != expect_count:
        raise CutRefused(f"source count {len(rows)} != expected count {expect_count}")
    return ptr, rows, src_sha


def build_cut(rows: List[Any], start: int, before: tuple, first: tuple,
              expect_cut_sha256: Optional[str] = None):
    """Return (cut rows, cut bytes, cut sha256) after the boundary checks."""
    if isinstance(start, bool) or not isinstance(start, int) or not (1 <= start <= len(rows) - 1):
        raise CutRefused(f"start {start} out of range [1, {len(rows) - 1}]")
    if _row_key(rows, start - 1, "row before cut") != tuple(before):
        raise CutRefused(f"row before cut (row {start - 1}) is not {before[0]} {before[1]}")
    if _row_key(rows, start, "first row of cut") != tuple(first):
        raise CutRefused(f"first row of cut (row {start}) is not {first[0]} {first[1]}")
    cut = rows[start:]
    data = json.dumps(cut).encode()
    sha = _sha256(data)
    if expect_cut_sha256 is not None and sha != expect_cut_sha256:
        raise CutRefused(f"cut sha256 {sha} != expected {expect_cut_sha256}")
    return cut, data, sha


def build_manifest(ptr: Dict[str, Any], n_source: int, cut: List[Any], data: bytes, sha: str,
                   start: int, stamp: str, lineage_tag: str, ruling_note: str) -> Dict[str, Any]:
    ver = f"daily3-{stamp}Z-{sha[:12]}"
    return {"manifest_schema_version": 1, "version_id": ver, "filename": ver + ".json", "sha256": sha,
            "size_bytes": len(data), "record_count": len(cut),
            "first_draw": {"date": cut[0]["date"], "session": cut[0]["session"]},
            "last_draw": {"date": cut[-1]["date"], "session": cut[-1]["session"]},
            "published_utc": stamp,
            "dataset_lineage_id": f"{ptr['dataset_lineage_id']}-cut{start}-{lineage_tag}",
            "predecessor_sha256": None,
            "notes": {"derivative": f"rows [{start}, {n_source}) of {ptr['filename']} (sha256 {ptr['sha256']}); "
                      f"run-local, not a publication; {ruling_note}"}}


def _write_new(path: str, data: bytes) -> None:
    with open(path, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def make_cut(src_dir: str, out_dir: str, start: int, *, expect_source_sha256: str, expect_count: int,
             before: tuple, first: tuple, expect_cut_sha256: Optional[str] = None,
             lineage_tag: str = DEFAULT_LINEAGE_TAG, ruling_note: str = DEFAULT_RULING_NOTE,
             stamp: Optional[str] = None) -> Dict[str, Any]:
    """Check everything, then write the version file, the alias and the pointer into out_dir."""
    if expect_cut_sha256 is not None and not _HEX64.match(expect_cut_sha256):
        raise CutRefused("expected cut sha256 is not 64 lowercase hex characters")
    if not lineage_tag or not re.match(r"^[A-Za-z0-9._-]+$", lineage_tag):
        raise CutRefused("lineage tag must be non-empty [A-Za-z0-9._-]")
    if not os.path.isdir(out_dir):
        raise CutRefused(f"target {out_dir} is not an existing directory")
    if os.path.realpath(out_dir) == os.path.realpath(src_dir):
        raise CutRefused("target is the source directory")
    ptr, rows, src_sha = read_source(src_dir, expect_source_sha256, expect_count)
    cut, data, sha = build_cut(rows, start, before, first, expect_cut_sha256)
    stamp = stamp if stamp is not None else utc_stamp()
    man = build_manifest(ptr, len(rows), cut, data, sha, start, stamp, lineage_tag, ruling_note)
    man_bytes = json.dumps(man, indent=2).encode()
    outputs = ((man["filename"], data), (ALIAS_NAME, data), (POINTER_NAME, man_bytes))
    present = [n for n, _ in outputs if os.path.lexists(os.path.join(out_dir, n))]
    if present:
        raise CutRefused(f"target already holds {present}")
    written: List[str] = []
    try:
        for name, blob in outputs:
            p = os.path.join(out_dir, name)
            _write_new(p, blob)
            written.append(p)
    except BaseException:
        for p in written:
            try:
                os.unlink(p)
            except OSError:
                pass
        raise
    return {"source_filename": ptr["filename"], "source_sha256": src_sha, "source_rows": len(rows),
            "version_id": man["version_id"], "filename": man["filename"], "rows": len(cut),
            "bytes": len(data), "sha256": sha, "pointer_sha256": _sha256(man_bytes)}


def parse_args(argv):
    ap = argparse.ArgumentParser(description="Write a run-local cut of the daily3 dataset into a run tree.")
    ap.add_argument("--src", required=True, help="directory holding the source daily3_current.json")
    ap.add_argument("--out", required=True, help="run tree to write the cut into (must exist)")
    ap.add_argument("--start", required=True, type=int, help="first source row of the cut (0-based)")
    ap.add_argument("--expect-source-sha256", required=True)
    ap.add_argument("--expect-count", required=True, type=int, help="source row count")
    ap.add_argument("--before-date", required=True, help="date of row start-1")
    ap.add_argument("--before-session", required=True, help="session of row start-1")
    ap.add_argument("--first-date", required=True, help="date of row start")
    ap.add_argument("--first-session", required=True, help="session of row start")
    ap.add_argument("--expect-cut-sha256", default=None, help="refuse unless the cut has this sha256")
    ap.add_argument("--lineage-tag", default=DEFAULT_LINEAGE_TAG,
                    help=f"suffix of dataset_lineage_id <source>-cut<start>-<tag> (default {DEFAULT_LINEAGE_TAG})")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        r = make_cut(a.src, a.out, a.start, expect_source_sha256=a.expect_source_sha256,
                     expect_count=a.expect_count, before=(a.before_date, a.before_session),
                     first=(a.first_date, a.first_session), expect_cut_sha256=a.expect_cut_sha256,
                     lineage_tag=a.lineage_tag)
    except CutRefused as e:
        print(f"REFUSE: {e}", file=sys.stderr)
        return 2
    print("source", r["source_filename"], "rows", r["source_rows"], "sha256", r["source_sha256"])
    print("cut", r["version_id"], "rows", r["rows"], "bytes", r["bytes"], "sha256", r["sha256"])
    print("pointer", POINTER_NAME, "sha256", r["pointer_sha256"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
