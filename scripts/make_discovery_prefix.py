#!/usr/bin/env python3
"""scripts/make_discovery_prefix.py - cut the discovery prefix file [0, end_exclusive).

Task s95c (fix pass 1 on s95a). Owner 2026-12-04 04:02 "#4 i agree": discovery reads
[0, 4402) only. The lead's decision: discovery is given a prefix file and never the full
history (utils/discovery_boundary.py refuses a screen run on a history with more rows than
end_exclusive). This tool makes that prefix. It is the "trusted preparation step [that] supplies
a verified permitted derivative" (Beta X-SELFPLAY-DESIGN R1 Q4 point 1); the checks follow the
screen-trial runbook draft P03.

  python3 scripts/make_discovery_prefix.py OUT.json [--pointer daily3_current.json]
                                                    [--settings configs/discovery_boundary.json]

WHAT IT DOES
  * resolves the current canonical history through the repo's own pointer
    (miner.dataset_authority.resolve_pointer: sha256, size and record count re-derived);
  * reads end_exclusive and the boundary rows from the settings file (never a constant here);
  * checks: enough rows; rows 0, end-1 and end match the settings by (date, session); the prefix
    is in (date, session) order with no repeated key; every row has exactly date/session/draw;
  * serialises rows [0, end) as json.dumps(rows) (the runbook P03 bytes): the same source gives
    the same bytes and the same sha256 every time;
  * refuses unless the prefix's byte size equals the settings file's draw_history.size_bytes
    [s95g] and its sha256 equals draw_history.sha256 (nothing is written then; the computed
    size and sha256 are printed, so a new boundary's settings can be filled in from them);
  * writes atomically and never overwrites: a temp file in the target folder, fsync, round trip
    (bytes and rows), mode 0444, then os.link to OUT (fails if OUT exists), temp removed.
  * [s95e] attack s95x D1-D3: refuses an OUT whose folder is inside any git work tree (a
    folder or any parent holding .git, symlinks resolved), so real draws are never one
    `git add` away; the temp file is created mode 0600 in OUT's folder (outside any work tree
    too), and a temp file left by a killed earlier run (OUT.tmp.<pid>, that pid no longer
    running) is removed at the start of the next run.
  * prints sha256s, row counts and (date, session) keys. It never prints a draw value.

Never commits, pushes or launches anything.
"""
import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class PrefixError(RuntimeError):
    pass


def _key(row):
    return (row["date"], row["session"])


def _want(row_spec, what):
    if not isinstance(row_spec, dict) or not isinstance(row_spec.get("index"), int):
        raise PrefixError(f"settings: {what} needs index, date and session")
    return row_spec["index"], (row_spec.get("date"), row_spec.get("session"))


def build_prefix(pointer_path, settings_path):
    """Return (prefix_bytes, report). Raises PrefixError; no message carries a draw value."""
    from miner.dataset_authority import resolve_pointer
    from utils.discovery_boundary import load_settings
    s = load_settings(settings_path)
    end = s["end_exclusive"]
    dh, sh = s["draw_history"], s.get("source_history") or {}
    fd = resolve_pointer(pointer_path)
    with open(fd.path, "rb") as f:
        src_bytes = f.read()
    if hashlib.sha256(src_bytes).hexdigest() != fd.sha256:
        raise PrefixError(f"source {fd.path} changed between resolution and read")
    src = json.loads(src_bytes)
    if not isinstance(src, list) or len(src) != fd.record_count:
        raise PrefixError(f"source {fd.path}: not a list of {fd.record_count} rows")
    if len(src) <= end:
        raise PrefixError(f"source has {len(src)} rows, needs more than end_exclusive {end}")
    for i, r in enumerate(src[:end + 1]):
        if not isinstance(r, dict) or set(r) != {"date", "session", "draw"}:
            raise PrefixError(f"row {i}: keys must be exactly date, session, draw")
    for what, idx_expect in (("first_row", 0), ("last_row", end - 1)):
        idx, want = _want(dh.get(what), f"draw_history.{what}")
        if idx != idx_expect or _key(src[idx]) != want:
            raise PrefixError(f"row {idx_expect} is {_key(src[idx_expect])}, settings "
                              f"draw_history.{what} says index {idx} {want}")
    idx, want = _want(sh.get("first_row_outside"), "source_history.first_row_outside")
    if idx != end or _key(src[end]) != want:
        raise PrefixError(f"row {end} is {_key(src[end])}, settings "
                          f"source_history.first_row_outside says index {idx} {want}")
    pre = src[:end]
    keys = [_key(r) for r in pre]
    if len(set(keys)) != len(keys):
        raise PrefixError("prefix has a repeated (date, session)")
    if keys != sorted(keys):
        raise PrefixError("prefix is not in (date, session) order")
    if not keys[-1] < _key(src[end]):
        raise PrefixError("row end_exclusive does not follow the prefix in (date, session) order")
    data = json.dumps(pre).encode("utf-8")
    if json.loads(data) != pre:
        raise PrefixError("serialisation round trip differs")
    sha = hashlib.sha256(data).hexdigest()
    rep = {"source_file": fd.path, "source_sha256": fd.sha256, "source_rows": len(src),
           "source_matches_settings": sh.get("sha256") == fd.sha256,
           "prefix_rows": len(pre), "prefix_sha256": sha, "prefix_size_bytes": len(data),
           "first": list(keys[0]),
           "last": list(keys[-1]), "first_outside": list(_key(src[end])),
           "end_exclusive": end, "settings_file": s["_path"], "settings_sha256": s["_sha256"]}
    if len(data) != dh["size_bytes"]:                        # [s95g] Beta R3 Q1
        raise PrefixError(f"prefix size {len(data)} bytes is not the settings file's "
                          f"draw_history.size_bytes {dh['size_bytes']}; nothing written "
                          f"({json.dumps(rep, sort_keys=True)})")
    if sha != dh["sha256"].lower():
        raise PrefixError(f"prefix sha256 {sha} is not the settings file's draw_history.sha256 "
                          f"{dh['sha256']}; nothing written ({json.dumps(rep, sort_keys=True)})")
    return data, rep


def git_work_tree_of(out):
    """[s95e] The git work tree OUT's folder lies in (the folder holding .git), or None."""
    d = os.path.realpath(os.path.dirname(os.path.abspath(out)))
    while True:
        if os.path.lexists(os.path.join(d, ".git")):
            return d
        up = os.path.dirname(d)
        if up == d:
            return None
        d = up


def refuse_in_work_tree(out):
    wt = git_work_tree_of(out)
    if wt is not None:
        raise PrefixError(f"{os.path.abspath(out)} is inside the git work tree {wt}; the prefix "
                          f"holds real draws and is written outside any repository; refused")


def _clean_stale_tmp(out):
    """[s95e] Remove OUT.tmp.<pid> files whose writer is no longer running (a killed run)."""
    d, stem = os.path.dirname(out), os.path.basename(out) + ".tmp."
    for name in os.listdir(d):
        pid = name[len(stem):]
        if not (name.startswith(stem) and pid.isdigit()):
            continue
        try:
            if int(pid) != os.getpid():        # our own pid: left by an earlier process
                os.kill(int(pid), 0)
                continue                           # a live process owns it: not ours to remove
        except ProcessLookupError:
            pass
        except PermissionError:
            continue                           # a live process of another user
        os.unlink(os.path.join(d, name))


def write_new(out, data):
    """Atomic, never overwrites, read-only, round-trip checked."""
    out = os.path.abspath(out)
    refuse_in_work_tree(out)                   # [s95e] D1
    if os.path.lexists(out):
        raise PrefixError(f"{out} exists; refused (never overwritten)")
    _clean_stale_tmp(out)                      # [s95e] D3
    tmp = f"{out}.tmp.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o444)
        with open(tmp, "rb") as f:
            back = f.read()
        if back != data or json.loads(back) != json.loads(data):
            raise PrefixError("written file round trip differs")
        try:
            os.link(tmp, out)                  # fails if out exists: no overwrite, no race
        except FileExistsError:
            raise PrefixError(f"{out} exists; refused (never overwritten)") from None
    finally:
        if os.path.lexists(tmp):
            os.unlink(tmp)                     # never chmod here: after the link it is OUT's inode
    dfd = os.open(os.path.dirname(out), os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    return hashlib.sha256(open(out, "rb").read()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", help="path of the prefix file to create (must not exist)")
    ap.add_argument("--pointer", default=os.path.join(ROOT, "daily3_current.json"))
    ap.add_argument("--settings", default=os.path.join(ROOT, "configs",
                                                       "discovery_boundary.json"))
    a = ap.parse_args(argv)
    try:
        refuse_in_work_tree(a.out)             # [s95e] D1: before the source is read
        if os.path.lexists(a.out):
            raise PrefixError(f"{os.path.abspath(a.out)} exists; refused (never overwritten)")
        data, rep = build_prefix(a.pointer, a.settings)
        rep["written_sha256"] = write_new(a.out, data)
        rep["out"] = os.path.abspath(a.out)
    except Exception as exc:                                    # noqa: BLE001
        print(f"REFUSED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(rep, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
