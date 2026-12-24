#!/usr/bin/env python3
"""utils/scraper_evidence.py - scraper unit U4: what a run writes down.

- bind_rows: U2 gives keys, never values; the rows for U3 come from the same pages in memory.
- disagreement_record: REV9 section 3.3 with 10b: one record per draw, kept. Lines are only added:
  a site that later shows something else gets a new line, the old one stays.
- stage_report / run_report: built from a fixed list of fields. No draw value, no page content,
  no sha256 of a page or a staged file, no name of a staged version.
- step_record: the local record with the sha256 of every file read and written. It lies in the
  staging area, which no copy takes (REV9 3.3: page digests are for this record only).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from pathlib import Path

import pool_contract as PC
from utils import draw_source_decide as D
from utils.scraper_guards import dump, utc_text

UNSEEN = "CONTAINS_UNSEEN"


class EvidenceError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def private_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def new_file(path, data: bytes):
    """A new file, mode 0600, whole and durable or not there. False if the name exists."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
    finally:
        os.unlink(tmp)
    PC._fsync_dir_strict(path)
    return True


def append_durable(path, data: bytes):
    """Add whole lines to a file of mode 0600. A torn last line is closed first, never changed."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError("not a regular file")
        if st.st_size and os.pread(fd, 1, st.st_size - 1) != b"\n":
            data = b"\n" + data
        while data:
            data = data[os.write(fd, data):]
        os.fsync(fd)
    finally:
        os.close(fd)
    PC._fsync_dir_strict(Path(path))


def input_name(path, root):
    """The name a step record gives a file that was read: the real file, from the root on when it
    lies there, else its whole path."""
    p, r = Path(os.path.realpath(path)), Path(os.path.realpath(root))
    return str(p.relative_to(r)) if p.is_relative_to(r) else str(p)


def _live(fetched, outcomes, source, key=None):
    for f in fetched:
        if f.unit.source == source and outcomes.get(f.unit.unit_id) == "read":
            yield f, [s for s in f.unit.sightings if key is None or s.key == key]


def bind_rows(decision, fetched):
    """The rows to append, in stored order. The winner is the official site when it has the row,
    else lottery.net (rules 2 and 5). Two values for one key from the winner is an error."""
    out = []
    for k in decision.append_stored:
        kd = decision.key_decisions[k]
        src = D.SRC_O if kd.sources[D.SRC_O] == D.AGREES else D.SRC_NET
        values = {s.value for _f, ss in _live(fetched, decision.unit_outcomes, src, k) for s in ss}
        if kd.code != D.ACCEPTED or len(values) != 1:
            raise EvidenceError("ROW_BINDING_CONFLICT")
        v = values.pop()
        if not D.value_shape_ok(v):
            raise EvidenceError("ROW_BINDING_CONFLICT")
        out.append({"date": k[0], "session": k[1], "draw": v})
    return out


def _last_shown(raw):
    """{source: what it showed when it was last written down}, from the lines of a record."""
    last = {}
    for line in raw.split(b"\n"):
        try:
            o = json.loads(line)
            src, run, shown = o["source"], o["run_id"], json.dumps(o["shown"], sort_keys=True)
        except (ValueError, KeyError, TypeError, RecursionError):
            continue
        if last.get(src, (None,))[0] != run:
            last[src] = (run, [])
        last[src][1].append(shown)
    return {src: sorted(shown) for src, (_run, shown) in last.items()}


def record_path(folder, key):
    return Path(folder) / f"{key[0]}_{key[1]}_{UNSEEN}.jsonl"


def recorded_keys(folder):
    """The draws that have a record, by the names of the files. OSError when it cannot be told."""
    try:
        names = os.listdir(folder)
    except FileNotFoundError:
        return []
    keys = [tuple(n.split("_", 2)[:2]) for n in names]
    return sorted((k for k, n in zip(keys, names) if D.is_valid_key(k)
                   and n == record_path(folder, k).name), key=D.phys)


def words_now(key, fetched, outcomes):
    """What each site does with a draw that is not stored and not in this run's decisions. "no
    row" only when a page that was read lists the draw's session and covers its date; only the
    official page's oldest row is looked at. Never called for a stored draw (rule 1)."""
    out = {}
    for src in D.SOURCES:
        live = list(_live(fetched, outcomes, src, key))
        if any(ss for _f, ss in live):
            out[src] = D.ROW_SHOWN
        else:
            out[src] = D.NO_ROW if any(
                key[0] in f.unit.dates and f.page.session in (None, key[1])
                and (f.page.first is not None
                     or D.phys(key) > min(D.phys(s.key) for s in f.unit.sightings))
                for f, _ss in live) else D.NOT_READ
    return out


def disagreement_record(staging, folder, key, words, fetched, outcomes, run_id):
    """Write the record of one differing draw, or add a line for each site that now shows
    something else (REV9 3.3). Returns its path and its sha256, which goes into the local step
    record only; raises EvidenceError when it cannot be written."""
    path, last, lines = record_path(folder, key), {}, []
    try:
        private_dir(folder)
        if not Path(os.path.realpath(folder)).is_relative_to(os.path.realpath(staging)):
            raise EvidenceError("RECORD_NOT_WRITTEN")
        there = os.path.lexists(path)
        if there:
            if path.is_symlink() or not path.is_file():
                raise EvidenceError("RECORD_NOT_WRITTEN")
            last = _last_shown(path.read_bytes())
    except OSError:
        raise EvidenceError("RECORD_NOT_WRITTEN") from None
    for src in D.SOURCES:
        rows = [(f, s) for f, ss in _live(fetched, outcomes, src, key) for s in ss]
        base = {"date": key[0], "session": key[1], "code": D.BACKUP_DIFFERS, "run_id": run_id,
                "source": src, "did": words[src]}
        new = []
        for f, s in rows or [(None, None)]:
            shown = None if s is None else {"value": s.value, "number": s.draw_number,
                                            "session_label": s.session_label}
            new.append(dict(base, shown=shown, **({} if f is None else {
                "fetched_utc": utc_text(f.unit.request_time),
                "address": f.page.host + f.page.path, "page_sha256": f.sha256})))
        if src in last and (not rows and words[src] == D.NOT_READ       # nothing was learnt
                            or sorted(json.dumps(x["shown"], sort_keys=True) for x in new)
                            == last[src]):
            continue
        lines += new
    data = b"".join(json.dumps(x, sort_keys=True).encode("ascii") + b"\n" for x in lines)
    try:
        if there and data:
            append_durable(path, data)
        elif not there and not new_file(path, data):
            raise EvidenceError("RECORD_NOT_WRITTEN")
        return path, hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        raise EvidenceError("RECORD_NOT_WRITTEN") from None


def quarantine(decision, fetched):
    """The held draws with what each source showed. For a staging file only."""
    held = set(decision.lists["held_keys"]) | set(decision.lists["waiting_keys"])
    rows = [{"date": s.date, "session": s.session, "source": s.source, "value": s.value,
             "number": s.draw_number, "unit": f.unit.unit_id, "reason": decision.key_decisions[s.key].code}
            for f in fetched for s in f.unit.sightings
            if s.key in held and s.key in decision.key_decisions]
    return dump(rows) if rows else None


def request_log(records, allowed):
    """REV9 15.1: host, path, status, time, bytes. An address that is not in the settings (a
    redirect target, say) is not shown."""
    ok = set(allowed) | {(h, "/robots.txt") for h, _ in allowed}
    out = []
    for r in records:
        # a malformed entry is one line without its values: it never stops the report
        r = r if type(r) is dict else {}
        known = type(r.get("host")) is str and type(r.get("path")) is str \
            and (r["host"], r["path"]) in ok

        def num(k):
            v = r.get(k)
            whole = type(v) is int and v.bit_length() < 64
            return v if whole or type(v) is float and math.isfinite(v) else None
        out.append({"host": r["host"] if known else "OTHER", "path": r["path"] if known else "OTHER",
                    "status": num("status"), "time": num("time"), "bytes": num("bytes")})
    return out


def _k(k):
    return D.key_text(k)


def _keys(ks):
    return [_k(k) for k in ks]


def reach(decision, fetched):
    """REV9 3.6: how far back the official site reaches, its first key and the days from it to
    the request."""
    ok = [(f, min((s.key for s in ss), key=D.phys)) for f, ss in
          _live(fetched, decision.unit_outcomes, D.SRC_O) if ss]
    if not ok:
        return {"first_key": None, "days": None}
    f, first = min(ok, key=lambda x: D.phys(x[1]))
    return {"first_key": _k(first), "first": first, "request_time": f.unit.request_time}


def stage_report(*, mode, run_id, config_sha256, base, plan, fetched, decision, schedule, info):
    """Keys, counts and fixed words (REV9 section 8; 10b: O's depth, the source outcomes of new
    keys, backup pair counts, held keys with reasons)."""
    r = reach(decision, fetched)
    if r["first_key"] is not None:
        r["days"] = round((r.pop("request_time")
                           - D.scheduled_epoch(r.pop("first"), schedule)) / 86400, 2)
    kd = decision.key_decisions
    pairs, voted = {}, [D.SRC_NET, D.SRC_CORNER, D.SRC_EXTREME]
    for k, d in kd.items():
        for a in range(3):
            for b in range(a + 1, 3):
                w = (d.sources[voted[a]], d.sources[voted[b]])
                p = pairs.setdefault(f"{voted[a]}+{voted[b]}", {"both": 0, "agree": 0})
                if all(x in (D.AGREES, D.DIFFERS) for x in w):
                    # the two sites with each other, not each with the winner
                    va, vb = ({s.value for _f, ss in _live(
                        fetched, decision.unit_outcomes, voted[i], k) for s in ss} for i in (a, b))
                    p["both"] += 1
                    p["agree"] += va == vb
    return {
        "schema": "tfm.scraper_6p2.stage_report.v1", "mode": mode, "run_id": run_id,
        "config_sha256": config_sha256, "base_records": base["records"],
        "frontier": _k(base["frontier"]),
        "pages": [{"unit": f.unit.unit_id, "source": f.unit.source, "host": f.page.host,
                   "path": f.page.path, "outcome": decision.unit_outcomes.get(f.unit.unit_id),
                   "detail": f.detail, "request_time": f.unit.request_time,
                   "first_date": f.unit.dates[0], "last_date": f.unit.dates[-1],
                   "keys": len(f.unit.sightings)} for f in fetched],
        "page_count": len(plan), "official_reach": r,
        "key_decisions": [{"key": _k(k), "code": d.code, "sources": dict(d.sources)}
                          for k, d in kd.items()],
        "backup_pairs": pairs,
        "append": _keys(decision.append_stored),
        "held": [{"key": _k(k), "code": kd[k].code} for k in decision.lists["held_keys"]],
        "waiting": _keys(decision.lists["waiting_keys"]),
        "deferred": [{"key": _k(k), "code": c} for k, c in decision.deferred],
        "never_drawn": _keys(decision.lists["never_drawn"]),
        "ignored_before_anchor": decision.lists["ignored_before_anchor"],
        "self_conflicts": [{"source": s, "key": _k(k)}
                           for s, k in decision.lists["self_conflicts"]],
        "stop": {"reason": decision.walk.get("stop_reason"),
                 "key": decision.walk.get("stop_key") and _k(decision.walk["stop_key"])},
        "new_lineage": decision.new_lineage and _k(decision.new_lineage),
        "log": [{"code": x[0], "key": x[1] and _k(x[1]), "source": x[2]} for x in decision.log],
        "provenance": dict(decision.provenance),
        "independence_note": "Agreement counts do not show that sources are independent.",
        "known": {"known_utc": info["known_utc"], "keys_read": len(info["keys_read"]),
                  "keys_written": len(info["keys_written"]), "adopted": len(info["adopted"]),
                  "older_intent_kept_open": info.get("kept_open", False)},
    }


def accepted_then_skipped(reports):
    """U4_CHECKLIST_LINES U4-1: over runs in order, the draws an earlier run accepted, that were
    not appended, and that a later run passes as never drawn. Keys only. A count above zero goes
    to the owner before the first real stage."""
    accepted, lost = set(), []
    for r in reports:
        for k in r["never_drawn"]:
            if k in accepted and k not in lost:
                lost.append(k)
        # an appended draw lies before the next run's anchor, so it cannot be skipped later
        accepted |= {d["key"] for d in r["key_decisions"] if d["code"] == D.ACCEPTED}
    return {"runs": len(reports), "count": len(lost), "keys": lost}
