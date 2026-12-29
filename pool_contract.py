#!/usr/bin/env python3
"""
pool_contract.py - the one pool record and the one grade rule shared by Step 6 and Chapter 13.

Grading link, 2026-11-28 (plan: docs/drafts/grading_v1/PLAN_GRADING_LINK_W2_20261128.md §3.1-3.3;
owner rulings logs/e2e_session/OWNER_RULING_grading_link_20261128.txt).

Record schema: "tfm.e2e.pool.v1", the schema the landed grader reads
(scripts/diagnostics/e2e_grader.py INPUT FORMATS) and the vote harness H6 writes. Step 6 adds
identity fields the grader ignores (producer, generated_at_utc, dataset_version_id,
history_record_count, history_last, k_requested, k_distinct, settings, record_sha256, ...).

Hit rule (WP-3, the grader's, e2e_grader.py validate_pool_values / grade_draw):
  k = distinct values; one membership hit per draw; 000 is a valid value; baseline k/1000.
  The ~15 lines are repeated here on purpose, so the grader keeps its sha256 pin; a parity
  test checks the two against each other.

Grade states (plan §3.2):
  GRADED_HIT / GRADED_MISS   outcome of the target (date, session) is in / not in the pool
  PENDING                    the target is not yet in the grading version. Row B179: a record that
                             names a valid target is never given a final state before the
                             target's row is in the grading version; it is PENDING where a
                             final state was due (ERROR_STALE and ERROR_SEAL_DAMAGED, which
                             are not final, can still be given)
  ABSTAINED                  abstain: true (signal gate, empty pool)
  ERROR_MISSING              no record for a target that was due
  ERROR_MALFORMED            bad JSON, bad shape, bad record_sha256 / pool_sha256
  ERROR_VALUE                a pool value is not an int in [0, 999]; empty pool not marked abstain
  ERROR_STALE                producer rows are not, key for key and value for value, inside the
                             grading version; the producer history already held the target;
                             the producer dataset could not be found; or the grading version
                             itself is unusable (duplicate key, bad row, bad outcome value)
  ERROR_NOT_FROZEN           the pool was sealed at or after the publication of a dataset version
                             that already held the target: generated_at_utc >= the grading
                             version's published_utc, or (fix 1, B1) a version in the publication
                             records published at or before generated_at_utc holds the target
  ERROR_SEAL_UNPROVEN        (fix 1, B1 + N2) the publication records cannot show when the target
                             was first published: the grading version has no usable published_utc,
                             or it is not the producer's direct successor and the records are not
                             given, incomplete or unreadable. Not final: a later version regrades.
  ERROR_TARGET_MISMATCH      (fix 1, B2, live only) the declared target is not the draw that follows
                             the producer's history in the grading version: sorted by date and
                             session (midday before evening), the draws before the target must be
                             exactly the producer's rows[:data_cutoff_index]. Final.
  SUPERSEDED                 a later record for the same (arm_id, target): the EARLIEST sealed
                             record (first line in the append-only ledger) is graded, later ones
                             are superseded (owner ruling 2026-11-28 (2))
  ERROR_SEAL_DAMAGED         (row B133, live sealed route) a due target with no good sealed record
                             for the arm, where "not sealed" cannot be shown: a ledger line that
                             cannot be read, a readable line for the target with no receipt, a
                             receipt naming bytes the ledger does not hold (a tampered or lost
                             line), a lost or unreadable receipts file or ledger, a graded ledger
                             line whose bytes changed or vanished; or a receipted record that
                             fails its own check. Never ERROR_MISSING. Not final. Not counted.
                             An owner notice is written for it (owner_notices.jsonl). Owner
                             2026-12-10 18:59 and 19:33 (row B133).
Only GRADED_HIT and GRADED_MISS enter a hit rate.

Fix 4 (2026-11-29, Beta X-GRADING-LINK R1):
  F1  durable seal. Step 6 appends with append_sealed(): the record line is written and fsynced,
      then a receipt (tfm.e2e.pool_seal_receipt.v1, in <ledger stem>.receipts<suffix>) records
      durable_utc, the time after the fsync returned. A live grade compares durable_utc (never
      generated_at_utc alone) with (a) every publication of the target and (b) the time the
      outcome first became known to TFM (outcome-known log, tfm.e2e.outcome_known.v1). A record
      with no receipt, or a target with no outcome-known entry, is ERROR_SEAL_UNPROVEN (not final).
  F2  torn lines. An unterminated last line (no final newline) of the ledger or the receipt file
      is never accepted, whatever it holds. append_sealed() first closes such a tail with the
      bytes TORN_CLOSER, which keep the torn line invalid JSON forever. A record without a receipt
      claims no first slot. The first decision for (arm, target) is pinned by the grade file
      (first_for_key) and survives any later repair.
  F3  one lock (fcntl, <grades>.lock) around read / check / write of the grade file; one lock
      (<ledger>.lock) around each sealed append and around the grader's read of the seal set.
  F4  summaries per arm (summarize_by_arm); the counted summary is one primary arm; any total
      across arms is labelled arm-draw pairs.
  F8  miss_streak(): the consecutive-miss count in draw order from one arm's durable grades.

Lookup is by (date, session), never by row index: in canonical order (date asc, evening BEFORE
midday, docs/DAILY3_CONSUMER_CONTRACT_v1.md:445) an evening that arrives later sorts before the
midday already stored, so a row index can shift after release (plan §2 item 5).

No draw value is printed or written by this module; grade lines carry membership_hit only.
"""

import contextlib
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

SCHEMA_POOL = "tfm.e2e.pool.v1"
SCHEMA_GRADE = "tfm.e2e.pool_grade.v1"
SCHEMA_SEAL_RECEIPT = "tfm.e2e.pool_seal_receipt.v1"       # fix 4 (F1)
SCHEMA_OUTCOME_KNOWN = "tfm.e2e.outcome_known.v1"          # fix 4 (F1)
# fix 4 (F2): what closes a torn (unterminated) tail before the next append. The first byte is not
# JSON whitespace, so the torn line plus ANY prefix of these bytes is invalid JSON: a torn line can
# never later read as a record or a receipt, even if the closing write is itself cut short.
TORN_CLOSER = b"#TORN-TAIL-CLOSED\n"
OPEN_TAIL = "open tail: last line has no final newline (an append cut short or in progress)"
# B183 (owner 2026-12-19 7:28 PM, 8:54 PM): the approved setup header of the sealed ledger, written
# once by the setup command (row B176). Approved = exactly this template, one ASCII line of compact
# JSON in this key order, where only the time varies, as a valid UTC time in exactly the form
# YYYY-MM-DDTHH:MM:SSZ; then one LF. read_ledger skips it on physical line 1 only.
SETUP_HEADER_RE = re.compile(
    rb'\{"format_version":1,"created_by":"outcome-known-setup",'
    rb'"created_utc":"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})Z"\}')
SETUP_HEADER_LEN = 92                  # bytes of an approved header, its LF excluded
DRAW_SPACE = 1000
SESSIONS = ("midday", "evening")
SESSION_TIME_RANK = {"midday": 0, "evening": 1}   # real-time order within a date
POOL_ORDER_STEP6 = "step6_quality_desc"

GRADED_HIT = "GRADED_HIT"
GRADED_MISS = "GRADED_MISS"
PENDING = "PENDING"
ABSTAINED = "ABSTAINED"
ERROR_MISSING = "ERROR_MISSING"
ERROR_MALFORMED = "ERROR_MALFORMED"
ERROR_VALUE = "ERROR_VALUE"
ERROR_STALE = "ERROR_STALE"
ERROR_NOT_FROZEN = "ERROR_NOT_FROZEN"
SUPERSEDED = "SUPERSEDED"
ERROR_SEAL_UNPROVEN = "ERROR_SEAL_UNPROVEN"        # fix 1 (B1, N2)
ERROR_TARGET_MISMATCH = "ERROR_TARGET_MISMATCH"    # fix 1 (B2)
ERROR_SEAL_DAMAGED = "ERROR_SEAL_DAMAGED"          # row B133
STATES = (GRADED_HIT, GRADED_MISS, PENDING, ABSTAINED, ERROR_MISSING, ERROR_MALFORMED,
          ERROR_VALUE, ERROR_STALE, ERROR_NOT_FROZEN, SUPERSEDED, ERROR_SEAL_UNPROVEN,
          ERROR_TARGET_MISMATCH, ERROR_SEAL_DAMAGED)
IN_HIT_RATE = (GRADED_HIT, GRADED_MISS)
# A record with one of these grades is never graded again (any later grading version).
# PENDING and every other ERROR_* (ERROR_SEAL_UNPROVEN included) are graded again on each NEW
# grading version; the same version twice adds nothing (key: ledger line + line sha256 +
# grading dataset sha256). ERROR_TARGET_MISMATCH is final: once the grading version holds a
# draw before the target that the producer did not have, every later version (a superset)
# holds it too.
# Row B179 (owner 2026-12-19 11:08 PM, option (a); 2026-12-22 6:58 PM, no switch): a record that names
# a valid target gets none of these before the target's row is in the grading version. Where one was due
# it is PENDING until then (_hold_until_target); a state that is not final is left as it is.
FINAL_STATES = (GRADED_HIT, GRADED_MISS, ABSTAINED, SUPERSEDED, ERROR_MALFORMED, ERROR_VALUE,
                ERROR_NOT_FROZEN, ERROR_TARGET_MISMATCH)
GRADE_MODES = ("live", "replay")
# row B133: the owner notice record (no sender: one fsynced line per damaged (candidate, arm, key)
# in owner_notices.jsonl beside the sealed ledger, the file REV9 section 5.4.5 names)
SCHEMA_OWNER_NOTICE = "tfm.e2e.owner_notice.v1"
NOTICE_SEAL_DAMAGED = "SEAL_DAMAGED"
# B133 fix round 1 (owner 2026-12-19 answer 2): a final counted grade made while the seal still
# checked out stands and is counted; the damage found after it gets this notice, once
NOTICE_SEAL_DAMAGED_AFTER_GRADE = "SEAL_DAMAGED_AFTER_FINAL_GRADE"
# row B193 (Beta X-B133-SEAL-DAMAGE R3 Q2; owner 2026-12-21 1:12 PM block item 5): a loss of the seal
# under a checked final grade, seen while the release record cannot be read, so whether the draw
# counts is unsettled. The notice tells the loss and its evidence and makes no claim about counting
NOTICE_SEAL_LOSS_SEEN = "SEAL_LOSS_SEEN_COUNT_UNSETTLED"
# row B193 fix round 1 (owner 2026-12-21 3:57 PM block item 2, attack s514a G2): the durable record of
# a loss seen while the count is unsettled. One recorded-only line in the grade file (the form the
# grade file uses for recorded-only lines: recorded_only true, in_hit_rate false, recorded_only_why),
# marked record=LOSS_SEEN_RECORD, state null, no ledger line, no first slot, no draw value. It decides
# nothing and counts nothing (governing_grade and counted_view drop recorded_only lines, and the
# grader keeps it out of 'current' and 'all'); the SEAL_LOSS_SEEN notice is retried from it on every
# later run until it is on disk once
LOSS_SEEN_RECORD = "seal_loss_seen"
LOSS_SEEN_WHY = ("a seal loss seen while the release record could not be read; evidence for the owner "
                 "notice only, never a grade, never counted (row B193)")
# owner 2026-12-19 answer 3: K3's release record (scripts/stage_release.py SCHEMA_RELEASE,
# RELEASE_RECORD_REL), beside the grade file, names the keys released as seal damaged, not counted
SCHEMA_RELEASE_RECORD = "tfm.e2e.release_record.v1"
RELEASE_RECORD_NAME = "release_record.jsonl"
# B133 fix round 2 (A2): the release-record phases whose seal_damaged_not_counted holds a key
RELEASE_HOLD_PHASES = ("releasing", "released")
# B133 fix round 3 (Beta R1 Q2; owner 2026-12-20 8:19 AM): the release-record fields that hold a
# key. seal_damaged_not_counted (row B133) names the keys released with an owner notice;
# not_counted names EVERY key the release released as not counted, with its governing state
# (ERROR_MISSING included), so the hold does not depend on notice eligibility
RELEASE_HOLD_FIELDS = ("seal_damaged_not_counted", "not_counted")
OWNER_NOTICES_NAME = "owner_notices.jsonl"
# damage codes of an ERROR_SEAL_DAMAGED grade (grade["damage"]["evidence"][i]["code"])
DMG_LINE_UNREADABLE = "LINE_UNREADABLE"              # a ledger line that cannot be read (target unknown)
DMG_LINE_NO_RECEIPT = "LINE_NO_RECEIPT"              # a readable line naming this target, no receipt
DMG_RECEIPT_OTHER_BYTES = "RECEIPT_NAMES_OTHER_BYTES"  # a receipt whose line is gone or changed
DMG_RECEIPTS_LOST = "RECEIPTS_FILE_LOST"             # ledger lines, no receipts file
DMG_RECEIPTS_UNREADABLE = "RECEIPTS_FILE_UNREADABLE"
DMG_LEDGER_UNREADABLE = "LEDGER_UNREADABLE"
DMG_LEDGER_MISSING = "LEDGER_MISSING_SEAL_SHOWN"     # no ledger, but receipts or grades show a seal
DMG_GRADED_LINE_CHANGED = "GRADED_LINE_CHANGED"      # the grade file names line bytes the ledger lacks
DMG_RECORD_MALFORMED = "RECEIPTED_RECORD_MALFORMED"  # a receipted record that fails its own check
DMG_PINNED_LINE_LOST = "PINNED_LINE_LOST"            # the grade file's first decision for the key
                                                     # names a line that is gone, bad or unreceipted
DMG_MISSING_DISPROVED = "MISSING_DISPROVED_BY_CHECKED_GRADE"   # row B193: this version's 'missing'
                                                     # decision, while a checked final grade (another
                                                     # version) shows the key had a sealed record
DMG_CHECKED_GRADE_SEEN = "CHECKED_GRADE_SEEN"        # row B193: the checked grade whose seal was lost

IDENTITY_FIELDS = ("producer", "generated_at_utc", "history_record_count", "k_requested",
                   "k_distinct", "record_sha256", "pool_sha256")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class PoolValueError(ValueError):
    """A pool value is not an int in [0, draw_space - 1] (grader R4, R6)."""


# ------------------------------------------------------------------------------ hashing --
def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj):
    """Same canonical form as e2e_grader.canonical_json."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def pool_sha256(raw_pool):
    """sha256 of the raw pool exactly as written (order and repeats kept); = e2e_grader.pool_sha256."""
    return sha256_bytes(canonical_json(raw_pool).encode("ascii"))


def record_sha256(record):
    """sha256 of the canonical JSON of the record without its own 'record_sha256' key."""
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    return sha256_bytes(canonical_json(body).encode("ascii"))


def config_id_for(settings):
    return sha256_bytes(canonical_json(settings).encode("ascii"))


# --------------------------------------------------------------------------- hit rule ----
def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def validate_pool_values(raw_pool, draw_space=DRAW_SPACE):
    """Mirror of e2e_grader.validate_pool_values. Returns (distinct sorted tuple, n_raw, n_dup)."""
    if not isinstance(raw_pool, list):
        raise PoolValueError(f"'pool' must be a list, got {type(raw_pool).__name__}")
    for v in raw_pool:
        if not _is_int(v):
            raise PoolValueError(f"pool value {v!r} is not an integer (wrong type)")
        if v < 0 or v > draw_space - 1:
            raise PoolValueError(f"pool value {v} outside [0, {draw_space - 1}]")
    distinct = tuple(sorted(set(raw_pool)))
    return distinct, len(raw_pool), len(raw_pool) - len(distinct)


def grade_draw(distinct_values, outcome):
    """Mirror of e2e_grader.grade_draw: one membership hit per draw; outcome 0 is valid."""
    return 1 if outcome in distinct_values else 0


# ------------------------------------------------------------------------------- keys ----
def draw_key(row):
    return (row["date"], row["session"])


def time_order_key(key):
    """(date, session) in real-time order: midday before evening on the same date."""
    return (key[0], SESSION_TIME_RANK.get(key[1], 99))


def latest_draw_key(rows):
    """The latest draw of a version in real time (not the last row: canonical order stores
    evening before midday)."""
    if not rows:
        return None
    return max((draw_key(r) for r in rows), key=time_order_key)


def next_draw_key(key, sessions=SESSIONS):
    """(fix 1, B2) The draw slot after `key` on the two-session schedule: midday -> the same
    date's evening; evening -> the next date's midday. A practice stream of one session names it in
    `sessions` (utils/sequence_alignment.py); then it is the next date's draw of that session. Step 6
    uses it to refuse a declared target that does not follow its history. The grader does not use it: it checks the target against
    the grading version's own draws (_target_follows)."""
    if key is None:
        return None
    d, s = key
    if s == "midday" and "evening" in sessions:
        return (d, "evening")
    nd = datetime.strptime(d, "%Y-%m-%d").date().toordinal() + 1
    return (datetime.fromordinal(nd).strftime("%Y-%m-%d"), "midday" if "midday" in sessions else "evening")


def valid_target(date, session):
    if not isinstance(date, str) or not _DATE_RE.match(date):
        return False
    try:
        datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        return False
    return session in SESSIONS


def utc_now_z():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_utc(s):
    """'YYYY-MM-DDThh:mm:ss[.ffffff]Z' (or +00:00) -> aware datetime; None if unparseable."""
    if not isinstance(s, str) or not s:
        return None
    t = s.strip()
    if t.endswith("Z"):
        t = t[:-1] + "+00:00"
    try:
        d = datetime.fromisoformat(t)
    except ValueError:
        return None
    if d.tzinfo is None:
        return None
    return d.astimezone(timezone.utc)


# ---------------------------------------------------------------------------- records ----
def build_pool_record(*, arm_id, settings, dataset_sha256, history_rows, target_date,
                      target_session, pool, abstain=False, abstain_reason=None, k_requested,
                      dataset_version_id=None, producer="prediction_generator.py",
                      generated_at_utc=None, pool_order=POOL_ORDER_STEP6, extra=None):
    """One sealed tfm.e2e.pool.v1 record (plan §3.1). history_rows: the {date, session, ...}
    rows the producer read, in file order; data_cutoff_index = target.combined_index =
    len(history_rows) (Step 6 votes seq[len(history)], prediction_generator.py _build_prediction_pool)."""
    if not valid_target(target_date, target_session):
        raise ValueError(f"target ({target_date!r}, {target_session!r}) is not a valid "
                         f"(YYYY-MM-DD, {'|'.join(SESSIONS)}) key")
    pool = [] if abstain else [int(v) for v in pool]
    if not abstain:
        validate_pool_values(pool)
        if not pool:
            raise ValueError("an empty pool must be written as abstain_reason 'empty_pool'")
    elif not isinstance(abstain_reason, str) or not abstain_reason:
        raise ValueError("abstain needs a non-empty abstain_reason")
    n = len(history_rows)
    last = history_rows[-1] if history_rows else None
    rec = {
        "schema": SCHEMA_POOL,
        "arm_id": arm_id,
        "config_id": config_id_for(settings),
        "dataset_sha256": dataset_sha256,
        "data_cutoff_index": n,
        "target": {"combined_index": n, "date": target_date, "session": target_session},
        "pool": pool,
        "pool_sha256": pool_sha256(pool),
        "abstain": bool(abstain),
        "abstain_reason": abstain_reason if abstain else None,
        "pool_order": pool_order,
        "producer": producer,
        "generated_at_utc": generated_at_utc or utc_now_z(),
        "dataset_version_id": dataset_version_id,
        "history_record_count": n,
        "history_last": ({"date": last.get("date"), "session": last.get("session")}
                         if isinstance(last, dict) else None),
        "k_requested": int(k_requested),
        "k_distinct": len(set(pool)),
        "settings": settings,
    }
    if extra:
        for k, v in extra.items():
            if k in rec:
                raise ValueError(f"extra key {k!r} would overwrite a contract field")
            rec[k] = v
    rec["record_sha256"] = record_sha256(rec)
    return rec


def append_records(path, records):
    """Append-only: one JSON line per record, one write, flush + fsync. Never rewrites."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
                   for r in records)
    with open(p, "a", encoding="ascii") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return len(records)


def lock_path(path):
    """fix 4 (F3): the advisory lock file beside `path`."""
    return Path(str(path) + ".lock")


@contextlib.contextmanager
def file_lock(path):
    """fix 4 (F3): exclusive fcntl lock on <path>.lock, held for the block. Separate open()s
    conflict, so it serialises threads of one process as well as separate processes."""
    lp = lock_path(path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lp), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _fsync_dir(p):
    try:
        fd = os.open(str(Path(p).parent), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def close_open_tail(path):
    """fix 4 (F2): if the file does not end with a newline, append TORN_CLOSER (fsynced), so the
    torn line stays invalid and the next line starts clean. Returns True if a tail was closed."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return False
    with open(p, "rb") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return False
    with open(p, "ab") as f:
        f.write(TORN_CLOSER)
        f.flush()
        os.fsync(f.fileno())
    return True


def receipts_path(ledger_path):
    """fix 4 (F1): sealed_pools.jsonl -> sealed_pools.receipts.jsonl (same directory)."""
    p = Path(ledger_path)
    return p.with_name(p.stem + ".receipts" + (p.suffix or ".jsonl"))


def _count_lines(p):
    if not p.is_file():
        return 0
    n = 0
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            n += chunk.count(b"\n")
    return n


def append_sealed(ledger_path, records, *, _now=None):
    """fix 4 (F1, F2, F3): the Step 6 seal. Under the ledger lock: close a torn tail of the ledger,
    append the record lines in one write and fsync them (and the directory), THEN take the time
    (durable_utc) and append one receipt per record to receipts_path(ledger), fsynced. A record
    counts only through its receipt, so a stall or crash before the receipt leaves an unsealed
    record that claims nothing. Returns the receipts."""
    lp = Path(ledger_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    rp = receipts_path(lp)
    lines = [json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
             for r in records]
    with file_lock(lp):
        close_open_tail(lp)
        n0 = _count_lines(lp)
        new_file = not lp.exists()
        with open(lp, "ab") as f:
            f.write(b"".join(x + b"\n" for x in lines))
            f.flush()
            os.fsync(f.fileno())
        if new_file:
            _fsync_dir(lp)
        durable = (_now or utc_now_z)()
        receipts = [{"schema": SCHEMA_SEAL_RECEIPT, "ledger_line": n0 + i + 1,
                     "line_sha256": sha256_bytes(x),
                     "record_sha256": (r.get("record_sha256") if isinstance(r, dict) else None),
                     "durable_utc": durable}
                    for i, (x, r) in enumerate(zip(lines, records))]
        close_open_tail(rp)
        new_r = not rp.exists()
        append_records(rp, receipts)
        if new_r:
            _fsync_dir(rp)
    return receipts


def _jsonl_closed_lines(path):
    """[(lineno, raw line without newline)] of the newline-terminated lines; the open tail (if
    any) is returned separately as (lineno, raw) or None."""
    p = Path(path)
    if not p.is_file():
        return [], None
    raw = p.read_bytes()
    parts = raw.split(b"\n")
    tail = parts.pop()                       # b"" when the file ends with a newline
    closed = list(enumerate(parts, 1))
    return closed, ((len(parts) + 1, tail) if tail else None)


def read_receipts(path):
    """fix 4 (F1): {(ledger_line, line_sha256): earliest durable_utc} from a receipt file. The open
    tail and every line that is not a well-formed receipt are not receipts (they are ignored)."""
    closed, _tail = _jsonl_closed_lines(path)
    return _receipt_times(closed)


def _receipt_times(closed):
    out = {}
    for _n, line in closed:
        try:
            o = json.loads(line.decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(o, dict) or o.get("schema") != SCHEMA_SEAL_RECEIPT:
            continue
        ln, ls, du = o.get("ledger_line"), o.get("line_sha256"), o.get("durable_utc")
        if not _is_int(ln) or not isinstance(ls, str) or not _SHA_RE.match(ls) or parse_utc(du) is None:
            continue
        k = (ln, ls)
        if k not in out or parse_utc(du) < parse_utc(out[k]):
            out[k] = du
    return out


def _effective_seal_time(sealed, generated):
    return max(sealed, generated)


# ------------------------------------------------------------ owner notice (row B133) ----
def owner_notices_path(ledger_path):
    """row B133: predictions/sealed_pools.jsonl -> predictions/owner_notices.jsonl (REV9 §5.4.5)."""
    return Path(ledger_path).with_name(OWNER_NOTICES_NAME)


def owner_notice_for_grade(g, *, written_by, code=NOTICE_SEAL_DAMAGED):
    """row B133: the notice for one damaged (candidate, arm, key). notice_key is the sha256 of the
    code, the grading version, arm, key and state, so the grader and the release write ONE notice
    per damaged key on a version (B133 fix round 1, attack F10: the evidence is not in the key, so
    evidence that grows on a later run adds no second notice; the grade file keeps the newest
    evidence, the notice the evidence first seen). Keys, line numbers and digests only; never a
    draw value. code NOTICE_SEAL_DAMAGED_AFTER_GRADE: the seal was damaged after a final counted
    grade that the grade line shows was made under a checked seal; that grade stands."""
    tgt = g.get("target") or {}
    damage = g.get("damage")
    if not isinstance(damage, dict):
        damage = {"evidence": [{"code": DMG_RECORD_MALFORMED, "ledger_line": g.get("ledger_line"),
                                "line_sha256": g.get("line_sha256")}]}
    core = {"code": code,
            "grading_version_id": g.get("grading_version_id"),
            "grading_dataset_sha256": g.get("grading_dataset_sha256"),
            "arm_id": g.get("arm_id"),
            "target": {"date": tgt.get("date"), "session": tgt.get("session")},
            "state": g.get("state")}
    if code == NOTICE_SEAL_DAMAGED_AFTER_GRADE:
        msg = ("The sealed pool record for this draw, or its receipt, was damaged AFTER its final "
               f"grade ({g.get('state')}) was made while the seal still checked out (the grade "
               "line's line_sha256, grade_key and seal_durable_utc show it). That grade stands "
               "and is counted "
               "(owner 2026-12-19 answer 2, row B133).")
    elif code == NOTICE_SEAL_LOSS_SEEN:
        msg = ("The sealed pool record for this draw, or its receipt, was found damaged or lost "
               "after a final grade made while the seal still checked out (the damage evidence "
               "names that grade). The release record could not be read on this run, so whether "
               "the draw counts is unsettled; this notice makes no claim about counting. The run "
               "that reads the release record again decides (row B193; owner 2026-12-10 18:59).")
    else:
        msg = ("A sealed pool record for this draw is damaged, or its receipt or seal file is "
               "lost, so 'not sealed' cannot be shown. The draw is recorded as seal damaged and "
               "is not counted; its release does not wait for the seal, and once it is released "
               "as not counted it is never counted later (owner 2026-12-10 18:59 and 19:33, "
               "2026-12-19 answers 1 and 3, row B133).")
    return dict(core, damage=damage, schema=SCHEMA_OWNER_NOTICE,
                notice_key=sha256_bytes(canonical_json(core).encode("ascii")),
                noted_at_utc=utc_now_z(), written_by=written_by, message=msg)


def read_owner_notice_keys(path):
    """The notice_key of every well-formed notice line (the open tail and bad lines are not)."""
    closed, _tail = _jsonl_closed_lines(path)
    keys = set()
    for _n, line in closed:
        try:
            o = json.loads(line.decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(o, dict) and o.get("schema") == SCHEMA_OWNER_NOTICE \
                and isinstance(o.get("notice_key"), str):
            keys.add(o["notice_key"])
    return keys


@lru_cache(maxsize=None)
def _release_helper(name):
    """Load the stdlib-only release utilities without the survivor loader in utils.__init__."""
    path = Path(__file__).with_name("utils") / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def append_owner_notice(path, notice, *, strict=False, require_existing=False):
    """row B133: append one notice line, fsynced, unless a line with its notice_key is already on
    disk. Under <path>.lock. A record, not a sender: mail or another channel is not built here.
    Returns True if a line was written. Strict callers use a verifiable, durable identity."""
    p = Path(path)
    with file_lock(p):
        if strict and p.exists() and not p.is_file():
            raise OSError("owner notice destination is not a regular file")
        found = notice["notice_key"] in read_owner_notice_keys(p)
        if strict:
            close_open_tail(p)
            closed, _tail = _jsonl_closed_lines(p)
            matches = []
            for _n, line in closed:
                try:
                    obj = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if isinstance(obj, dict) and obj.get("notice_key") == notice["notice_key"]:
                    matches.append(obj)
            fields = ("code", "stream_id", "dataset_lineage_id", "target", "schema", "reason_code", "file_role")
            if found != bool(matches) or len(matches) > 1 or any(
                    any(obj.get(f) != notice.get(f) for f in fields)
                    or parse_utc(obj.get("noted_at_utc")) is None for obj in matches):
                raise OSError("owner notice log has conflicting notice evidence")
        if found:
            if strict:
                _fsync_file_strict(p)
                _fsync_dir_strict(p)
            return False
        if require_existing:
            raise FileNotFoundError(2, "required owner notice is missing", str(p))
        close_open_tail(p)
        new = not p.exists()
        append_records(p, [notice])
        if strict:
            _fsync_dir_strict(p)
        elif new:
            _fsync_dir(p)
    return True


class OutcomeKnown:
    """fix 4 (F1): when each outcome first became known to TFM (before or without its release).
    Built from an append-only JSONL log of {"schema": tfm.e2e.outcome_known.v1, "date", "session",
    "known_utc"} lines (the intake writes one when it first reads a draw), or from a dict
    {(date, session): known_utc}. The earliest entry per draw counts. The open tail and bad lines
    are not entries. A log that cannot be read sets .error (every live grade is then unproven)."""

    def __init__(self, source=None):
        self.first = {}
        self.error = None
        self.source = None
        if source is None:
            return
        if isinstance(source, dict):
            items = list(source.items())
            self.source = "dict"
        else:
            self.source = str(source)
            items = []
            try:
                closed, _tail = _jsonl_closed_lines(source)
            except OSError as e:
                self.error = f"{type(e).__name__}: {e}"
                return
            for _n, line in closed:
                try:
                    o = json.loads(line.decode("ascii"))
                except (ValueError, UnicodeDecodeError):
                    continue
                if isinstance(o, dict) and o.get("schema") == SCHEMA_OUTCOME_KNOWN:
                    items.append(((o.get("date"), o.get("session")), o.get("known_utc")))
        for key, ku in items:
            try:
                key = (key[0], key[1])
                hash(key)
            except (TypeError, IndexError):
                continue
            t = parse_utc(ku)
            if t is None or not valid_target(*key):
                continue
            if key not in self.first or t < self.first[key]:
                self.first[key] = t

    def known(self, key):
        return self.first.get(key)


def outcome_known_line(date, session, known_utc=None):
    """fix 4 (F1): one outcome-known log line (for the intake; the grader only reads them)."""
    if not valid_target(date, session):
        raise ValueError(f"({date!r}, {session!r}) is not a valid draw key")
    return {"schema": SCHEMA_OUTCOME_KNOWN, "date": date, "session": session,
            "known_utc": known_utc or utc_now_z()}


# K1 (outcome-known log plan, docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md §2-§3;
# owner ruling 2026-11-30 10:52 "build K1 + K2 + K5 before item 6"): the one writer.
OUTCOME_KNOWN_FIELDS = ("schema", "date", "session", "known_utc", "source", "run_id")


def append_outcome_known(log_path, keys, known_utc, *, source, run_id):
    """K1: append one outcome-known line per draw key not yet in the log, durably.

    keys       iterable of (date, session); each must be a valid draw key
    known_utc  the time the intake took BEFORE it asked for (or opened) the draws (write-ahead
               rule, plan §2: t_req); a UTC stamp parse_utc reads. No default: the caller takes it.
    source     non-empty string (plan §2: "<fetcher id>", "backfill_floor", "practice:<id>")
    run_id     non-empty string

    Every argument is checked before anything is written. Under file_lock(log): close a torn tail
    (close_open_tail), read the keys already in the log as the grader reads them (OutcomeKnown:
    closed, well-formed lines only), then append the new keys' lines in one write, flush, fsync,
    and fsync the directory when the file is new. A key already in the log is not written again
    (the earliest line counts for the grader anyway). Lines carry only OUTCOME_KNOWN_FIELDS,
    sorted keys, ASCII: never a draw value. Returns the keys written, in input order."""
    if not isinstance(source, str) or not source:
        raise ValueError("source must be a non-empty string")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a non-empty string")
    if parse_utc(known_utc) is None:
        raise ValueError(f"known_utc {known_utc!r} is not a UTC time stamp")
    want = []
    for k in keys:
        try:
            d, s = k
        except (TypeError, ValueError):
            raise ValueError(f"{k!r} is not a (date, session) key")
        if not valid_target(d, s):
            raise ValueError(f"({d!r}, {s!r}) is not a valid draw key")
        if (d, s) not in want:
            want.append((d, s))
    lp = Path(log_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(lp):
        close_open_tail(lp)
        have = OutcomeKnown(lp)
        if have.error:
            raise OSError(f"outcome-known log {lp} cannot be read: {have.error}")
        new = [k for k in want if have.known(k) is None]
        if not new and not lp.exists():
            return []
        if new:
            data = b"".join(json.dumps(dict(outcome_known_line(d, s, known_utc), source=source,
                                            run_id=run_id),
                                       sort_keys=True, separators=(",", ":"),
                                       ensure_ascii=True).encode("ascii") + b"\n"
                            for d, s in new)
            with open(lp, "ab") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        else:
            # K3 (Beta X-OUTCOME-K125 R1 Finding 2): nothing new can mean a retry after a failed
            # fsync; the lines already read are made durable before success is returned
            _fsync_file_strict(lp)
        # Finding 2: the directory entry on every call (a retry after a failed directory fsync
        # sees an existing file), and its errors are raised, not swallowed
        _fsync_dir_strict(lp)
    return new


def _fsync_file_strict(p):
    """K3 (Finding 2): fsync an existing file; an error is raised."""
    fd = os.open(str(p), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir_strict(p):
    """K3 (Finding 2): fsync the directory that holds p; unlike _fsync_dir, errors are raised."""
    fd = os.open(str(Path(p).parent), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


# K3 (outcome-known plan §2 write-ahead; Beta X-OUTCOME-K125 R1 Q5, Finding 4): the controlled
# intake boundary. The caller never supplies known_utc or run_id.
SCHEMA_OUTCOME_KNOWN_INTENT = "tfm.e2e.outcome_known_intent.v1"
SCHEMA_OUTCOME_KNOWN_DONE = "tfm.e2e.outcome_known_intent_done.v1"
INTAKE_SOURCE_RE = re.compile(r"^(practice:[a-z0-9][a-z0-9_-]{0,63}|fetch:[a-z0-9][a-z0-9_.-]{0,63})$")


def intake_lock_path(log_path):
    """The lock held over a whole intake (intent, read, known lines, done)."""
    return Path(str(log_path) + ".intake")


def _append_meta_line(lp, obj):
    """One intent/done line, under the log lock: close a torn tail, one write, fsync, strict
    directory fsync. The grader's reader skips these lines (their schema is not the known one)."""
    line = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    with file_lock(lp):
        close_open_tail(lp)
        with open(lp, "ab") as f:
            f.write(line + b"\n")
            f.flush()
            os.fsync(f.fileno())
        _fsync_dir_strict(lp)


def open_intake_intents(log_path):
    """[(run_id, t_req)] of intent lines that no done line resolves: an intake that may have read
    draws and stopped before its known lines were durable. Closed, well-formed lines only."""
    closed, _tail = _jsonl_closed_lines(log_path)
    intents, done = [], set()
    for _n, line in closed:
        try:
            o = json.loads(line.decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(o, dict):
            continue
        if o.get("schema") == SCHEMA_OUTCOME_KNOWN_INTENT and isinstance(o.get("run_id"), str) \
                and parse_utc(o.get("t_req")) is not None:
            intents.append((o["run_id"], o["t_req"]))
        elif o.get("schema") == SCHEMA_OUTCOME_KNOWN_DONE and isinstance(o.get("resolves"), list):
            done.update(x for x in o["resolves"] if isinstance(x, str))
    return [(r, t) for r, t in intents if r not in done]


def outcome_known_intake(log_path, read_keys, *, source, _now=None):
    """K3: the one intake boundary that writes the outcome-known log.

    Under the intake lock (one intake at a time on this log and this clock):
      1. t_req = now, taken here, BEFORE anything is read (Q5: the caller cannot supply it);
      2. an intent line {run_id, t_req} is appended and fsynced;
      3. read_keys() is called: it opens the vault (or sends the request) and returns
         (keys, payload); payload stays in memory and is handed back to the caller;
      4. the known lines are appended through append_outcome_known with
         known_utc = the earliest t_req among this intake and every OPEN intent (an earlier
         intake that stopped after it may have read draws: its cutoff is kept, Finding 4);
      5. a done line resolves this intent and the adopted ones.
    Only after this returns may a value-bearing byte reach disk (write-ahead). source must match
    INTAKE_SOURCE_RE; run_id is made here. Returns (info, payload); info holds run_id, t_req,
    known_utc, keys_read, keys_written, adopted (the open intents adopted). No value is written."""
    if not isinstance(source, str) or not INTAKE_SOURCE_RE.match(source):
        raise ValueError(f"intake source {source!r} does not match {INTAKE_SOURCE_RE.pattern}")
    if not callable(read_keys):
        raise ValueError("read_keys must be callable")
    lp = Path(log_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    clock = _now or utc_now_z
    with file_lock(intake_lock_path(lp)):
        t_req = clock()
        if parse_utc(t_req) is None:
            raise ValueError(f"clock gave {t_req!r}, not a UTC time stamp")
        run_id = "intake-" + parse_utc(t_req).strftime("%Y%m%dT%H%M%S%fZ") + \
            f"-{os.getpid()}-{os.urandom(6).hex()}"
        adopted = open_intake_intents(lp)
        _append_meta_line(lp, {"schema": SCHEMA_OUTCOME_KNOWN_INTENT, "run_id": run_id,
                               "source": source, "t_req": t_req})
        keys, payload = read_keys()
        keys = [tuple(k) if isinstance(k, (list, tuple)) else k for k in keys]
        cutoff = min([t_req] + [t for _r, t in adopted], key=parse_utc)
        written = append_outcome_known(lp, keys, cutoff, source=source, run_id=run_id)
        _append_meta_line(lp, {"schema": SCHEMA_OUTCOME_KNOWN_DONE, "run_id": run_id,
                               "resolves": [run_id] + [r for r, _t in adopted],
                               "keys_read": len(keys), "keys_written": len(written)})
    return ({"run_id": run_id, "t_req": t_req, "known_utc": cutoff, "keys_read": keys,
             "keys_written": written, "adopted": adopted}, payload)


def is_setup_header(line):
    """B183: True only when `line` (the bytes of one physical line, its LF excluded) is exactly an
    approved setup header (SETUP_HEADER_RE, and the time is a valid UTC time). Anything else,
    however close (other key order, spaces, a CR, another value, an invalid time), is False."""
    if not isinstance(line, (bytes, bytearray)) or len(line) != SETUP_HEADER_LEN:
        return False
    m = SETUP_HEADER_RE.fullmatch(line)
    if m is None:
        return False
    try:
        datetime(*(int(g) for g in m.groups()), tzinfo=timezone.utc)
    except ValueError:
        return False
    return True


def ledger_is_header_only(path):
    """B183 ruling (b), owner 2026-12-19 8:54 PM: a ledger whose whole content is one approved
    header line and its LF is the empty state. Missing, 0-byte, or anything more or less is not."""
    p = Path(path)
    try:
        if not p.is_file() or p.stat().st_size != SETUP_HEADER_LEN + 1:
            return False
        raw = p.read_bytes()
    except OSError:
        return False
    return raw.endswith(b"\n") and raw.count(b"\n") == 1 and is_setup_header(raw[:-1])


def read_ledger(path):
    """[(lineno, line_sha256, obj_or_None, parse_error_or_None)]. A missing file is []. Blank
    lines and bad JSON are kept as entries (graded ERROR_MALFORMED), not skipped.
    fix 4 (F2): the last line without a final newline is returned with error OPEN_TAIL whatever it
    holds (a complete JSON object too): it is never a record, never graded and claims nothing.
    B183 (owner 2026-12-19 7:28 PM): a closed physical line 1 that is exactly an approved setup
    header (is_setup_header) yields no entry; every other line, and line 1 when it is anything
    else, is read as before, and every line keeps its physical number."""
    p = Path(path)
    if not p.is_file():
        return []
    closed, tail = _jsonl_closed_lines(p)
    out = []
    for lineno, line in closed + ([tail] if tail else []):
        if tail is not None and lineno == tail[0]:
            out.append((lineno, sha256_bytes(line), None, OPEN_TAIL))
            continue
        if lineno == 1 and is_setup_header(line):
            continue
        lsha = sha256_bytes(line)
        if not line.strip():
            out.append((lineno, lsha, None, "blank line"))
            continue
        try:
            obj = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            out.append((lineno, lsha, None, f"bad JSON: {e}"))
            continue
        if not isinstance(obj, dict):
            out.append((lineno, lsha, None, "not a JSON object"))
            continue
        out.append((lineno, lsha, obj, None))
    return out


# --------------------------------------------------------------------------- datasets ----
def load_rows(path):
    """A dataset version: a JSON list of {date, session, draw}."""
    with open(path, "r") as f:
        data = json.load(f)
    if isinstance(data, dict) and isinstance(data.get("draws"), list):
        data = data["draws"]
    if not isinstance(data, list):
        raise ValueError(f"dataset {path}: expected a list of {{date, session, draw}} rows")
    return data


def find_dataset_by_sha256(sha, search_dirs):
    """The producer's dataset file, found by its sha256. Pointer-named versions
    (daily3-<stamp>Z-<sha[:12]>.json) are tried first, then every other *.json in the dirs.
    Every candidate is hashed; a name match alone is never trusted. None if not found."""
    if not isinstance(sha, str) or not _SHA_RE.match(sha):
        return None
    first, rest = [], []
    for d in search_dirs or ():
        dp = Path(d)
        if not dp.is_dir():
            continue
        for p in sorted(dp.glob("*.json")):
            (first if p.name.endswith(f"-{sha[:12]}.json") else rest).append(p)
    for p in first + rest:
        try:
            if p.is_file() and sha256_file(p) == sha:
                return str(p)
        except OSError:
            continue
    return None


def _ident(identity, name):
    if identity is None:
        return None
    if isinstance(identity, dict):
        return identity.get(name)
    return getattr(identity, name, None)


class _RowIndex:
    """(date, session) -> (draw, row index). Built once per dataset."""

    def __init__(self, rows):
        self.rows = rows
        self.by_key = {}
        self.dup_key = None
        self.bad_row = None
        for i, r in enumerate(rows):
            if not isinstance(r, dict) or not {"date", "session", "draw"} <= set(r):
                if self.bad_row is None:
                    self.bad_row = i
                continue
            k = (r["date"], r["session"])
            if k in self.by_key and self.dup_key is None:
                self.dup_key = k
            self.by_key.setdefault(k, (r["draw"], i))
        self._time_pos = None

    def time_position(self, key):
        """(fix 1, B2) Position of key among the version's draws sorted by date and session
        (midday before evening), not by row index. None if the key is absent."""
        if self._time_pos is None:
            order = sorted(self.by_key, key=time_order_key)
            self._time_pos = {k: i for i, k in enumerate(order)}
        return self._time_pos.get(key)


def _target_follows(prod_keys, prod_last, tkey, gidx):
    """(fix 1, B2) None if the declared target is the draw that follows the producer's history in
    the grading version, else a reason. prod_keys: the keys of producer rows[:data_cutoff_index]
    (already checked to lie inside the grading version); prod_last: the latest of them in real
    time. The draws before the target, by date and session, must be exactly those keys: every
    producer key is before the target, and the target sits at position len(prod_keys)."""
    if prod_last is not None and time_order_key(prod_last) >= time_order_key(tkey):
        return (f"declared target {tkey} is not after the producer's latest draw {prod_last} "
                "(the pool was voted on later draws than its target)")
    pos = gidx.time_position(tkey)
    if pos != len(prod_keys):
        return (f"declared target {tkey} is draw {pos} of the grading version by date and session; "
                f"the producer's history has {len(prod_keys)} draws, so its pool was voted for "
                f"draw {len(prod_keys)}, another draw")
    return None


# ---------------------------------------------------------------- publication records ----
def _stamp_utc(stamp):
    """'YYYYMMDDThhmmssffffff' (the version filename stamp) -> aware UTC datetime, or None."""
    try:
        return datetime.strptime(stamp, "%Y%m%dT%H%M%S%f").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


class Publications:
    """(fix 1, B1) The publication records: every immutable version file
    daily3-<UTC>Z-<sha256[:12]>.json in the given directories (docs/DATASET_PUBLICATION_SCHEMA_v1.md
    §2; the <UTC> stamp is the publication time, "redundant with published_utc by construction",
    §3). Files are hashed and read only when asked, once each."""

    def __init__(self, dirs):
        from miner.dataset_authority import VERSION_FILENAME_RE
        self.entries = []          # dicts: path, filename, published (datetime), digest12
        seen = set()
        for d in dirs or ():
            dp = Path(d)
            if not dp.is_dir():
                continue
            for p in sorted(dp.glob("*.json")):
                m = VERSION_FILENAME_RE.match(p.name)
                rp = str(p.resolve())
                if not m or rp in seen:
                    continue
                seen.add(rp)
                self.entries.append({"path": rp, "filename": p.name,
                                     "published": _stamp_utc(m.group("stamp")),
                                     "digest12": m.group("digest12")})
        self._info = {}

    def info(self, entry):
        """{"sha256", "keys": frozenset of (date, session)} or {"error": reason}."""
        p = entry["path"]
        if p not in self._info:
            try:
                sha = sha256_file(p)
                if entry["published"] is None:
                    raise ValueError("filename stamp is not a UTC time")
                if sha[:12] != entry["digest12"]:
                    raise ValueError("content sha256 does not match the filename digest")
                keys = set()
                for r in load_rows(p):
                    if not isinstance(r, dict) or not {"date", "session"} <= set(r):
                        raise ValueError("a row has no date/session")
                    # K3 (Beta X-OUTCOME-K125 R1 Finding 3): a key that is not two strings is a
                    # per-target error, never a TypeError out of the scan
                    if not isinstance(r["date"], str) or not isinstance(r["session"], str):
                        raise ValueError("a row's date/session is not a string")
                    keys.add((r["date"], r["session"]))
                self._info[p] = {"sha256": sha, "keys": frozenset(keys)}
            except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError) as e:
                self._info[p] = {"error": f"{type(e).__name__}: {e}"}
        return self._info[p]

    def find_sha(self, sha):
        """Entries whose content sha256 is `sha` (only same-digest12 files are hashed)."""
        out = []
        for e in self.entries:
            if isinstance(sha, str) and e["digest12"] == sha[:12] and self.info(e).get("sha256") == sha:
                out.append(e)
        return out


def _frozen_by_publications(tkey, gen, pub, identity, publications):
    """(fix 1, B1; fix 2, B5) The grading version's own published_utc is only a bound, even for
    the producer's direct successor (another lineage may have published the target first). The
    seal counts only if no version published at or before generated_at_utc held the target.
    Returns (state or None, reason, detail)."""
    if publications is None:
        return (ERROR_SEAL_UNPROVEN, "no publication records were given; the first version "
                "holding the target (in any lineage) cannot be established", {})
    gsha = _ident(identity, "sha256")
    if not any(e["published"] == pub for e in publications.find_sha(gsha)):
        return (ERROR_SEAL_UNPROVEN, "the grading version is not in the publication records at "
                "its published_utc", {})
    pred = _ident(identity, "predecessor_sha256")
    if pred is not None and not publications.find_sha(pred):
        return (ERROR_SEAL_UNPROVEN, "the grading version's predecessor is not in the "
                "publication records (the record is incomplete)", {})
    checked = 0
    for e in publications.entries:
        if e["published"] is None:
            return (ERROR_SEAL_UNPROVEN, f"publication record {e['filename']}: filename stamp "
                    "is not a UTC time", {})
        if e["published"] > gen:
            continue
        inf = publications.info(e)
        if "error" in inf:
            return (ERROR_SEAL_UNPROVEN, f"publication record {e['filename']}, published before "
                    f"the seal, cannot be read ({inf['error'][:120]})", {})
        checked += 1
        if tkey in inf["keys"]:
            return (ERROR_NOT_FROZEN, f"version {e['filename'][:-len('.json')]}, published at or "
                    "before generated_at_utc, already held the target", {})
    return None, None, {"frozen_versions_checked": checked}


def _published_before_known(tkey, known_t, publications):
    """K5 (outcome-known plan §2 "(d)"): None if the first version holding the target was
    published at or after the target's known time; else a reason ("intake order not shown").
    Only versions published before known_t can break the order: one that holds the target, or
    one that cannot be read. The grading version holds the target and is in the records at its
    published_utc (_frozen_by_publications checked it), so it is covered by the same scan."""
    for e in publications.entries:
        if e["published"] is None or e["published"] >= known_t:
            continue
        inf = publications.info(e)
        if "error" in inf:
            return (f"intake order not shown: publication record {e['filename']}, published "
                    f"before the outcome-known time, cannot be read ({inf['error'][:120]})")
        if tkey in inf["keys"]:
            return (f"intake order not shown: version {e['filename'][:-len('.json')]} holds the "
                    "target and was published before the target's outcome-known time")
    return None


def _producer_inside(prod_rows, cutoff, gidx):
    """None if rows[:cutoff] of the producer lie inside the grading version key for key and
    value for value; else a reason (no draw values in it)."""
    if cutoff > len(prod_rows):
        return f"data_cutoff_index {cutoff} > producer dataset length {len(prod_rows)}"
    for i in range(cutoff):
        r = prod_rows[i]
        if not isinstance(r, dict) or not {"date", "session", "draw"} <= set(r):
            return f"producer row {i} has no date/session/draw"
        g = gidx.by_key.get((r["date"], r["session"]))
        if g is None:
            return f"producer row {i} ({r['date']}, {r['session']}) is not in the grading version"
        if g[0] != r["draw"]:
            return (f"producer row {i} ({r['date']}, {r['session']}) has a different value in "
                    f"the grading version")
    return None


# ------------------------------------------------------------------------------ grade ----
def _grade(state, reason, record, identity, **kw):
    tgt = record.get("target") if isinstance(record, dict) else None
    tgt = tgt if isinstance(tgt, dict) else {}
    g = {
        "schema": SCHEMA_GRADE,
        "state": state,
        "reason": reason,
        "in_hit_rate": state in IN_HIT_RATE,
        "record_sha256": record.get("record_sha256") if isinstance(record, dict) else None,
        "arm_id": record.get("arm_id") if isinstance(record, dict) else None,
        "target": {"date": tgt.get("date"), "session": tgt.get("session"),
                   "combined_index": tgt.get("combined_index")},
        "grading_dataset_sha256": _ident(identity, "sha256"),
        "grading_version_id": _ident(identity, "version_id"),
        "membership_hit": None,
        "k_distinct": None,
        "baseline_p": None,
    }
    g.update(kw)
    return g


def _check_shape(r, mode):
    """None or a reason for ERROR_MALFORMED."""
    if r.get("schema") != SCHEMA_POOL:
        return f"schema must be {SCHEMA_POOL!r}"
    if not isinstance(r.get("arm_id"), str) or not r["arm_id"]:
        return "arm_id must be a non-empty string"
    if not isinstance(r.get("config_id"), str):
        return "config_id must be a string"
    if not isinstance(r.get("dataset_sha256"), str) or not _SHA_RE.match(r["dataset_sha256"]):
        return "dataset_sha256 must be 64 lowercase hex characters"
    if not _is_int(r.get("data_cutoff_index")) or r["data_cutoff_index"] < 0:
        return "data_cutoff_index must be a non-negative integer"
    tgt = r.get("target")
    if not isinstance(tgt, dict):
        return "missing 'target' object"
    if not _is_int(tgt.get("combined_index")) or tgt["combined_index"] < 0:
        return "target.combined_index must be a non-negative integer"
    if not valid_target(tgt.get("date"), tgt.get("session")):
        return "target needs date YYYY-MM-DD and session midday|evening"
    if r["data_cutoff_index"] > tgt["combined_index"]:
        return "data_cutoff_index > target.combined_index (forecast used the target or later)"
    if not isinstance(r.get("pool"), list):
        return "'pool' must be a list"
    if not isinstance(r.get("abstain", False), bool):
        return "'abstain' must be a boolean"
    if r.get("abstain", False):
        if not isinstance(r.get("abstain_reason"), str) or not r["abstain_reason"]:
            return "abstention needs a non-empty abstain_reason"
        if r["pool"]:
            return "an abstained record must carry an empty pool"
    elif r.get("abstain_reason") is not None:
        return "abstain_reason set on a record that does not abstain"
    if mode == "live":
        missing = [k for k in IDENTITY_FIELDS if k not in r]
        if missing:
            return f"missing identity fields {missing}"
        if r["record_sha256"] != record_sha256(r):
            return "record_sha256 does not match the record"
        if parse_utc(r["generated_at_utc"]) is None:
            return "generated_at_utc is not a UTC time stamp"
        if not _is_int(r["history_record_count"]) or r["history_record_count"] != r["data_cutoff_index"]:
            return "history_record_count must equal data_cutoff_index"
        if not _is_int(r["k_requested"]) or r["k_requested"] < 1:
            return "k_requested must be a positive integer"
    elif "record_sha256" in r and r["record_sha256"] != record_sha256(r):
        return "record_sha256 does not match the record"
    if "pool_sha256" in r and r["pool_sha256"] != pool_sha256(r["pool"]):
        return "pool_sha256 does not match the pool as written"
    return None


# U8 package A. Callers take the seal lock before building the snapshot.
@dataclass(frozen=True)
class FirstSealBinding:
    stream_id: str
    role: str
    workspace: Path
    lineage: str

    def identity(self):
        return {"stream_id": self.stream_id, "role": self.role,
                "workspace": str(self.workspace), "lineage": self.lineage}


@dataclass(frozen=True)
class FirstSealContext:
    """Verified stream identity and target-specific entry-close times from the caller."""
    binding: FirstSealBinding
    entry_close: Mapping
    enabled: bool = False


@dataclass(frozen=True)
class FirstSealAttempt:
    """Verified child, cycle journal and its stream, draw, arms and argv digest.

    The caller verifies the journal path and starting boundary and that argv
    names the ledger and pointer. Use journal=None for an unavailable journal.
    """
    binding: FirstSealBinding
    cycle: str
    target: tuple
    arms: tuple
    child: str
    argv_sha256: str
    journal: bytes | None


@dataclass(frozen=True)
class FirstSealDecision:
    backlog: str
    finding: str
    target: tuple | None = None
    arm: str | None = None
    faults: tuple = ()
    ledger_targets: tuple = ()
    known: OutcomeKnown | None = None
    evidence: str | None = None


def _seal_strict_object(raw):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    def invalid_constant(value):
        raise ValueError(f"invalid JSON constant {value}")

    obj = json.loads(raw.decode("ascii"), object_pairs_hook=unique,
                     parse_constant=invalid_constant)
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    return obj


def _seal_closed_rows(raw, *, header=False, floor=False, cuts=None):
    """Keep physical line numbers and retain faults alongside still-readable rows."""
    if not raw:
        return [], "missing"
    *lines, tail = raw.split(b"\n")
    fault = "torn" if tail else None
    if header and (not lines or not is_setup_header(lines[0])):
        fault = "setup"
    rows = []
    for number, line in enumerate(lines, 1):
        if header and number == 1 and is_setup_header(line):
            continue
        prefix, marker, remainder = line.partition(TORN_CLOSER[:-1])
        if marker and not remainder and prefix.startswith(b"{") and prefix.isascii():
            if cuts is not None and number > 1:
                cuts[number] = (prefix, line)
            elif not floor:
                fault = "malformed"
            continue
        try:
            rows.append((number, line, _seal_strict_object(line)))
        except (ValueError, RecursionError):
            fault = "malformed"
    if cuts is not None and tail.startswith(b"{") and tail.isascii() and fault == "torn":
        cuts[len(lines) + 1] = (tail,)
        fault = None
    return rows, fault


def _seal_target(value):
    if isinstance(value, (list, tuple)) and len(value) == 2 and valid_target(*value):
        return tuple(value)
    return None


def _seal_digest(value):
    return isinstance(value, str) and _SHA_RE.fullmatch(value) is not None


def _seal_time(value):
    try:
        return parse_utc(value)
    except OverflowError:
        return None


def _seal_receipt_time(row):
    if (isinstance(row, dict) and row.get("schema") == SCHEMA_SEAL_RECEIPT
            and type(row.get("ledger_line")) is int and row["ledger_line"] >= 1
            and _seal_digest(row.get("line_sha256")) and _seal_digest(row.get("record_sha256"))):
        return _seal_time(row.get("durable_utc"))
    return None


def _seal_receipt_prefix(prefix, number, digest, pool):
    # append_records writes canonical JSON. The clock is the first field and
    # may itself be cut before the receipt identifies its pool.
    start = b'{"durable_utc":"'
    if len(prefix) <= len(start):
        return start.startswith(prefix)
    if not prefix.startswith(start):
        return False
    stamp, quote, _ = prefix[len(start):].partition(b'"')
    if not quote:
        shape = re.sub(rb"[0-9]", b"0", stamp)
        return any(form.startswith(shape) for form in
                   (b"0000-00-00T00:00:00Z", b"0000-00-00T00:00:00.000000Z"))
    when = stamp.decode("ascii")
    if _seal_time(when) is None:
        return False
    row = dict(schema=SCHEMA_SEAL_RECEIPT, ledger_line=number, line_sha256=digest,
               record_sha256=pool["record_sha256"], durable_utc=when)
    return canonical_json(row).encode("ascii").startswith(prefix)


def _seal_pool(row, binding):
    try:
        if (_check_shape(row, "live")
                or ("first_seal_binding" in row and row["first_seal_binding"] != binding)):
            return None
        if not row.get("abstain"):
            values, _, _ = validate_pool_values(row["pool"])
            if not values or row.get("k_distinct", len(values)) != len(values):
                return None
        return row["target"]["date"], row["target"]["session"]
    except (PoolValueError, ValueError, TypeError, OverflowError, RecursionError):
        return None


def _seal_child_end(events, cutoff, *, expected_digest=None):
    intent = events[0]
    argv = intent.get("argv")
    digest = intent.get("argv_sha256")
    if (intent.get("event") != "intent"
            or intent.get("kind") != "step" or intent.get("step") != 6
            or not isinstance(argv, list) or not argv
            or not all(isinstance(arg, str) for arg in argv)
            or (expected_digest is not None and digest != expected_digest)
            or sha256_bytes(json.dumps(argv, sort_keys=True, separators=(",", ":"),
                                       ensure_ascii=True).encode("ascii")) != digest
            or type(intent.get("parent_pid")) is not int or intent["parent_pid"] <= 0):
        return None
    times = [_seal_time(row.get("time_utc")) for row in events]
    if any(stamp is None for stamp in times) or times != sorted(times):
        return None
    sequence = [row.get("event") for row in events]
    if sequence == ["intent", "launch_failed"]:
        return "launch_failed"
    if sequence != ["intent", "started", "ended"]:
        return None
    _, start, end = events
    if (any(type(start.get(field)) is not int or start[field] <= 0
            for field in ("pid", "pgid"))
            or not isinstance(start.get("start"), str) or not start["start"].isdigit()
            or type(end.get("rc")) is not int):
        return None
    if end["rc"] == 5:
        return 5
    if end["rc"] in (0, 3) and times[-1] < cutoff:
        return end["rc"]
    return None


def _seal_attempt_end(attempt, cutoff):
    rows, fault = _seal_closed_rows(attempt.journal)
    if fault or any(row.get("schema") != "tfm.loop.child.v1"
                    or not isinstance(row.get("key"), str) for _, _, row in rows):
        return None
    children = {}
    for _, _, row in rows:
        children.setdefault(row["key"], []).append(row)
    if attempt.child not in children:
        return None

    return {child: _seal_child_end(events, cutoff, expected_digest=(
                attempt.argv_sha256 if child == attempt.child else None))
            for child, events in children.items()
            if child == attempt.child or events[0].get("event") != "intent"
            or (events[0].get("kind"), events[0].get("step")) == ("step", 6)}


_ATTEMPT_UNAVAILABLE = object()


def classify_first_seal(context, *, ledger, receipts, floor, attempt=_ATTEMPT_UNAVAILABLE):
    """Classify a consistent snapshot without file I/O.

    Pass a tuple of references, one per Step 6 child in every cycle journal.
    A single reference describes a journal whose children share a draw and arms.
    Pass attempt=None only when a working reader verifies no attempt exists.
    Omit attempt when the reader is absent or unable to read its evidence.
    """
    if (not isinstance(context, FirstSealContext) or context.enabled is not True
            or not isinstance(context.entry_close, Mapping)
            or any(not _seal_target(key) or not _seal_time(stamp)
                   for key, stamp in context.entry_close.items())):
        return FirstSealDecision("unknown", "none", faults=("context",))
    if not isinstance(context.binding, FirstSealBinding):
        return FirstSealDecision("unknown", "first_seal_unknown", faults=("stream_binding_missing",))
    identity = context.binding.identity()
    cuts = {}
    ledger_rows, ledger_fault = _seal_closed_rows(ledger, header=True, cuts=cuts)
    pools = {}
    for number, raw, row in ledger_rows:
        target = _seal_pool(row, identity)
        if target is None:
            ledger_fault = "malformed"
        else:
            pools[number] = (sha256_bytes(raw), row, target)

    floor_rows, floor_fault = _seal_closed_rows(floor, header=True, floor=True)
    known_stamps = {}
    intents, resolved = set(), set()
    for _, _, row in floor_rows:
        schema = row.get("schema")
        if schema == SCHEMA_OUTCOME_KNOWN_INTENT:
            run_id, source = row.get("run_id"), row.get("source")
            if (isinstance(run_id, str) and run_id and _seal_time(row.get("t_req"))
                    and isinstance(source, str) and INTAKE_SOURCE_RE.fullmatch(source)):
                intents.add(run_id)
            else:
                floor_fault = "malformed"
            continue
        if schema == SCHEMA_OUTCOME_KNOWN_DONE:
            run_id, resolves = row.get("run_id"), row.get("resolves")
            if (isinstance(run_id, str) and run_id and isinstance(resolves, list)
                    and all(isinstance(item, str) and item for item in resolves)
                    and run_id in resolves and all(type(row.get(field)) is int and row[field] >= 0
                                                   for field in ("keys_read", "keys_written"))):
                resolved.update(resolves)
            else:
                floor_fault = "malformed"
            continue
        key = _seal_target((row.get("date"), row.get("session")))
        when = _seal_time(row.get("known_utc"))
        if (row.get("schema") != SCHEMA_OUTCOME_KNOWN or not key or not when
                or row.keys() - OUTCOME_KNOWN_FIELDS
                or any(not isinstance(row[field], str) or not row[field]
                       for field in ("source", "run_id") if field in row)):
            floor_fault = "malformed"
        elif key not in known_stamps or when < _seal_time(known_stamps[key]):
            known_stamps[key] = row["known_utc"]
    if intents - resolved:
        floor_fault = "malformed"
    known = OutcomeKnown(known_stamps)

    receipt_cuts = {}
    receipt_rows, receipts_fault = _seal_closed_rows(receipts, header=True, cuts=receipt_cuts)
    matched_rows = []
    for line_number, raw, row in receipt_rows:
        if _seal_receipt_time(row) is None:
            receipts_fault = "malformed"
            continue
        pool_line = pools.get(row["ledger_line"])
        if pool_line is None or (pool_line[0], pool_line[1]["record_sha256"]) != (
                row["line_sha256"], row["record_sha256"]):
            receipts_fault = "unmatched"
        else:
            matched_rows.append((line_number, raw))

    intact = {}
    for (number, _), durable in _receipt_times(matched_rows).items():
        _, pool, target = pools[number]
        stamp = _effective_seal_time(_seal_time(durable), _seal_time(pool["generated_at_utc"]))
        cutoff, floor_bound = _seal_time(context.entry_close.get(target)), known.known(target)
        finding = "proved"
        if (cutoff and stamp >= cutoff) or (floor_bound and stamp >= floor_bound):
            finding = "late"
        elif floor_fault:
            finding = "backlog_unreadable"
        elif not cutoff:
            finding = "missing_entry_close"
        intact[number] = (finding, target, pool["arm_id"])

    unreceipted = Counter((target, pool["arm_id"]) for number, (_, pool, target) in pools.items()
                          if number not in intact)
    if any("first_seal_binding" not in pool for number, (_, pool, _) in pools.items()
           if number not in intact):
        ledger_fault = "malformed"
    faults = [name for name, fault in (("ledger", ledger_fault), ("receipts", receipts_fault),
                                       ("floor", floor_fault)) if fault]
    targets = {target for _, _, target in pools.values()}
    refs = attempt if isinstance(attempt, tuple) else (() if attempt is None else (attempt,))
    cycles, capacity = {}, Counter()
    interrupted = 0
    completed = key = None
    for ref in refs:
        if not isinstance(ref, FirstSealAttempt) or ref.binding is None:
            faults.append("attempt_binding_missing")
            continue
        if ref.binding != context.binding:
            faults.append("attempt_binding_mismatch")
            continue
        if not isinstance(ref.arms, tuple) or not ref.arms or any(
                not isinstance(arm, str) or not arm for arm in ref.arms):
            faults.append("attempt_arms")
            continue
        target = _seal_target(ref.target)
        key = target
        cutoff = _seal_time(context.entry_close.get(target))
        ends = None
        if (cutoff and isinstance(ref.cycle, str) and ref.cycle
                and isinstance(ref.child, str) and ref.child and _seal_digest(ref.argv_sha256)
                and isinstance(ref.journal, bytes)):
            ends = _seal_attempt_end(ref, cutoff)
        if ends is None:
            faults.append("attempt_journal")
            continue
        if isinstance(attempt, tuple):
            journal, children, supplied = cycles.setdefault(ref.cycle, (ref.journal, ends.keys(), set()))
            if journal != ref.journal or ref.child in supplied:
                faults.append("attempt_journal")
            supplied.add(ref.child)
            ends = {ref.child: ends[ref.child]}
        for rc in ends.values():
            if rc == "launch_failed":
                continue
            targets.add(target)
            if rc in (0, 3):
                completed = target
            elif rc == 5:
                interrupted += 1
                capacity.update((target, arm) for arm in set(ref.arms))
            else:
                faults.append("attempt_journal")
    incomplete = any(children != supplied for _, children, supplied in cycles.values())
    if incomplete:
        faults.append("attempt_journal")

    def result(backlog, finding, target=None, arm=None, evidence=None):
        return FirstSealDecision(backlog, finding, target, arm, tuple(faults),
                                 tuple(sorted(targets)), known, evidence)

    # A start can write whole lines before its cut. Writing behind that
    # cut takes another start.
    unmatched_cut = bool(cuts) and len(cuts) + (max(pools, default=0) > max(cuts)) > interrupted
    if unmatched_cut and "ledger" not in faults:
        faults.append("ledger")
    if receipt_cuts and "receipts" not in faults:
        # Each interrupted append can leave a cut in one file. Receipt
        # prefixes must follow ledger order and name distinct unsealed pools.
        candidates = ((n, digest, pool) for n, (digest, pool, _) in pools.items()
                      if n not in intact)
        if (len(cuts) + len(receipt_cuts) > interrupted
                or not all(any(_seal_receipt_prefix(variants[0], n, digest, pool)
                               for n, digest, pool in candidates)
                           for variants in receipt_cuts.values())):
            faults.append("receipts")
    if intact:
        first = next((item for item in intact.values() if item[0] == "proved"), next(iter(intact.values())))
        return result("closed", *first, "receipt")
    if completed is not None and not incomplete:
        return result("closed", "damaged", completed, evidence="step6_end")
    excess = [pair for pair, count in unreceipted.items() if count > capacity[pair]]
    if excess:
        target, arm = excess[0] if len(excess) == 1 else (None, None)
        return result("unknown", "first_seal_unknown", target, arm, "unreceipted_pool")
    if interrupted and "attempt_journal" not in faults:
        return result("unknown" if faults else "open", "interrupted", key, evidence="step6_end")
    if not faults and not unmatched_cut:
        return result("open", "none", evidence="no_attempt")
    return result("unknown", "backlog_unreadable" if key is None and
                  (ledger_fault or receipts_fault or floor_fault) else "first_seal_unknown",
                  key, evidence="step6_attempt")


def _grade_one(record, gidx, identity, prod_rows, prod_idx_cache, mode, publications=None,
               sealed_utc=None, outcome_known=None, draw_times=None):
    if mode not in GRADE_MODES:
        raise ValueError(f"mode {mode!r} not in {GRADE_MODES}")
    if not isinstance(record, dict):
        return _grade(ERROR_MALFORMED, "record is not a JSON object", {}, identity)
    why = _check_shape(record, mode)
    if why:
        return _grade(ERROR_MALFORMED, why, record, identity)
    abstain = record.get("abstain", False)
    distinct = ()
    if not abstain:
        try:
            distinct, _n, _d = validate_pool_values(record["pool"])
        except PoolValueError as e:
            return _grade(ERROR_VALUE, str(e), record, identity)
        if not distinct:
            return _grade(ERROR_VALUE, "empty pool not marked abstain", record, identity)
        if "k_distinct" in record and record["k_distinct"] != len(distinct):
            return _grade(ERROR_MALFORMED, "k_distinct does not match the pool", record, identity)
    if gidx.bad_row is not None:
        return _grade(ERROR_STALE, f"grading version row {gidx.bad_row} has no date/session/draw",
                      record, identity)
    if gidx.dup_key is not None:
        return _grade(ERROR_STALE, f"grading version holds {gidx.dup_key} twice", record, identity)
    # ---- stale: the producer's rows must sit inside the grading version ------------------
    if prod_rows is None:
        return _grade(ERROR_STALE, "producer dataset not found", record, identity)
    cutoff = record["data_cutoff_index"]
    ck = (id(prod_rows), cutoff)
    if ck not in prod_idx_cache:
        why = _producer_inside(prod_rows, cutoff, gidx)
        held = held_all = last = None
        if why is None:
            held = [(r["date"], r["session"]) for r in prod_rows[:cutoff]]
            last = max(held, key=time_order_key) if held else None
            # fix 1 (B1): the whole producer dataset, not only rows[:cutoff]
            held_all = {(r["date"], r["session"]) for r in prod_rows
                        if isinstance(r, dict) and "date" in r and "session" in r}
        prod_idx_cache[ck] = (why, held, held_all, last)
    why, held, held_all, last = prod_idx_cache[ck]
    if why:
        return _grade(ERROR_STALE, why, record, identity)
    tkey = (record["target"]["date"], record["target"]["session"])
    if tkey in (held_all if mode == "live" else set(held)):
        return _grade(ERROR_STALE, "producer history already held the target (not a forecast)"
                      if tkey in set(held) else "the producer's dataset already held the target "
                      "(after data_cutoff_index; not a forecast)", record, identity)
    if abstain:
        return _grade(ABSTAINED, record["abstain_reason"], record, identity)
    k = len(distinct)
    base = {"k_distinct": k, "baseline_p": k / DRAW_SPACE}
    hit = gidx.by_key.get(tkey)
    if hit is None:
        return _grade(PENDING, "target not yet in the grading version", record, identity, **base)
    frozen_check = "not_applied:replay"
    extra = {}
    if mode == "live":
        # ---- fix 1 (B2): the target must be the draw that follows the producer's history ----
        why = _target_follows(held, last, tkey, gidx)
        if why:
            return _grade(ERROR_TARGET_MISMATCH, why, record, identity, **base)
        # ---- frozen: the pool must predate the first version that holds the target ----------
        pub = parse_utc(_ident(identity, "published_utc"))
        if pub is None:
            # fix 1 (N2): not final; a later version with a published_utc regrades it
            return _grade(ERROR_SEAL_UNPROVEN, "grading version has no usable published_utc; the "
                          "seal cannot be shown to predate the outcome", record, identity, **base)
        gen = parse_utc(record["generated_at_utc"])
        # fix 4 (F1): the time compared is the DURABLE append time (the seal receipt, taken after
        # the fsync), never the build time alone; a record with no receipt is not sealed
        sealed = parse_utc(sealed_utc) if sealed_utc is not None else None
        if sealed is None:
            return _grade(ERROR_SEAL_UNPROVEN, "no durable seal receipt for this ledger line (the "
                          "append was not shown to have reached disk)", record, identity, **base)
        seal_t = _effective_seal_time(sealed, gen)
        if seal_t >= pub:
            return _grade(ERROR_NOT_FROZEN, "the durable seal time is not before the grading "
                          "version's published_utc", record, identity, **base)
        # items 52/53 (owner 2026-12-27 2:16 PM): given the draw times (target key -> aware UTC
        # datetime; it raises when it has none), a seal at or after the draw's time never counts
        draw_t = draw_times(tkey) if draw_times is not None else None
        if draw_t is not None and seal_t >= draw_t:
            return _grade(ERROR_NOT_FROZEN, f"the durable seal time is not before the draw time "
                          f"{draw_t.strftime('%Y-%m-%dT%H:%M:%SZ')} (sealed at or after the draw)",
                          record, identity, **base)
        # fix 2 (B5): the publication records are read in every case. A direct successor
        # ('exact') is the first version of ITS lineage to hold the target, but a correction
        # lineage (schema §4, predecessor null) can start behind an older lineage that already
        # published it. A pool counts only if no version published at or before its seal, in
        # any lineage, held the target; without records that cannot be shown (retryable).
        state, why, extra = _frozen_by_publications(tkey, seal_t, pub, identity, publications)
        if state:
            return _grade(state, why, record, identity, **base)
        # fix 4 (F1): known before released. The seal must also predate the time the outcome
        # first became known to TFM (the intake's outcome-known log), not only its publication
        if outcome_known is None:
            return _grade(ERROR_SEAL_UNPROVEN, "no outcome-known records were given; the time the "
                          "outcome first became known cannot be established", record, identity,
                          **base)
        if getattr(outcome_known, "error", None):
            return _grade(ERROR_SEAL_UNPROVEN, f"the outcome-known log cannot be read "
                          f"({outcome_known.error[:120]})", record, identity, **base)
        known_t = outcome_known.known(tkey)
        if known_t is None:
            return _grade(ERROR_SEAL_UNPROVEN, "no outcome-known record for the target; the time "
                          "the outcome first became known cannot be established", record,
                          identity, **base)
        if seal_t >= known_t:
            return _grade(ERROR_NOT_FROZEN, "the durable seal time is not before the time the "
                          "outcome first became known (known before released)", record, identity,
                          **base)
        # K5 (outcome-known plan §2 "(d)", §3): intake order. The first version that holds the
        # target must be published at or after the target's known time; else the intake broke
        # the write-ahead rule and the known time cannot be trusted
        why = _published_before_known(tkey, known_t, publications)
        if why:
            return _grade(ERROR_SEAL_UNPROVEN, why, record, identity, **base)
        extra = dict(extra, seal_durable_utc=seal_t.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                     outcome_known_utc=known_t.strftime("%Y-%m-%dT%H:%M:%S.%fZ"))
        if draw_t is not None:
            extra["draw_time_utc"] = draw_t.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        frozen_check = ("exact" if _ident(identity, "predecessor_sha256") == record["dataset_sha256"]
                        else "publication_records")
    outcome = hit[0]
    if not _is_int(outcome) or not (0 <= outcome < DRAW_SPACE):
        # a fault of the grading version, not of the record: not final, a later version regrades
        return _grade(ERROR_STALE, "grading version outcome is not an int in [0, 999]",
                      record, identity, **base)
    m = grade_draw(distinct, outcome)
    return _grade(GRADED_HIT if m else GRADED_MISS, None, record, identity,
                  membership_hit=bool(m), frozen_check=frozen_check,
                  grading_row_index=hit[1], **base, **extra)


def _hold_until_target(g, record, gidx, identity):
    """Row B179: g, or PENDING in its place when g is final, the record names a valid target and that
    target is not in the grading version. A final line is never graded again on any version, so one
    made this early would leave the target's own version with no grade line and its release waiting
    for ever. ERROR_SEAL_DAMAGED is not final and is never held."""
    if g["state"] not in FINAL_STATES or not isinstance(record, dict):
        return g
    tgt = record.get("target")
    if not isinstance(tgt, dict) or not valid_target(tgt.get("date"), tgt.get("session")) \
            or (tgt["date"], tgt["session"]) in gidx.by_key:
        return g
    return _grade(PENDING, f"target not yet in the grading version; {g['state']} is held until it is "
                  f"({g['reason']})", record, identity)


def grade_record(record, grading_rows, grading_identity, producer_rows, *, mode="live",
                 publications=None, sealed_utc=None, outcome_known=None):
    """Grade one tfm.e2e.pool.v1 record (plan §3.2).

    record            the parsed record (dict)
    grading_rows      the grading version: list of {date, session, draw}
    grading_identity  dict or FrozenDataset-like with sha256, version_id, published_utc,
                      predecessor_sha256
    producer_rows     the rows of the dataset the record names by dataset_sha256 (the caller
                      finds it by sha256), or None if it cannot be found -> ERROR_STALE
    mode              "live" (default): identity fields and the frozen check are required.
                      "replay": for H6 records graded on one fixed dataset; identity fields
                      optional, frozen check not applied (the replay seal is H6's own).
    publications      (fix 1, B1) a Publications object (the version files of the publication
                      directory). Needed for every live grade (fix 2, B5: the direct successor
                      too); without it a live grade is ERROR_SEAL_UNPROVEN.
    sealed_utc        (fix 4, F1) the durable append time of the record (its seal receipt). Live:
                      without it the grade is ERROR_SEAL_UNPROVEN.
    outcome_known     (fix 4, F1) an OutcomeKnown (or a {(date, session): utc} dict). Live: the
                      seal must predate the target's known time; without an entry for the target
                      the grade is ERROR_SEAL_UNPROVEN.
    Returns a grade dict (schema tfm.e2e.pool_grade.v1). SUPERSEDED and ERROR_MISSING are
    set-level states: see grade_ledger.
    """
    if isinstance(outcome_known, dict):
        outcome_known = OutcomeKnown(outcome_known)
    gidx = _RowIndex(grading_rows)
    g = _grade_one(record, gidx, grading_identity, producer_rows, {}, mode,
                   publications, sealed_utc, outcome_known)
    return _hold_until_target(g, record, gidx, grading_identity)


def _line_key(obj):
    """(arm_id, target date, target session) of a ledger object, or None when a part is not
    hashable (fix 2, attack-2 n2: a hand-written line with a list as its date is graded
    ERROR_MALFORMED by _check_shape; it must not stop the grading of the other lines)."""
    tgt = obj.get("target") if isinstance(obj.get("target"), dict) else {}
    key = (obj.get("arm_id"), tgt.get("date"), tgt.get("session"))
    try:
        hash(key)
    except TypeError:
        return None
    return key


def grade_ledger(entries, grading_rows, grading_identity, producer_rows_for, *,
                 due_targets=(), arms=None, mode="live", grade_lines=None, publications=None,
                 seal_times=None, outcome_known=None, pinned_first=None, seal_damage=None,
                 pinned_sha=None, standing_final=None, after_final=None, missing_disproved=None,
                 draw_times=None):
    """Grade a whole ledger. entries: read_ledger() output, or a list of plain dict records.
    producer_rows_for(dataset_sha256) -> rows or None. due_targets: (date, session) keys that
    must have a record per arm (else ERROR_MISSING). arms: declared arm ids (default: the arm
    ids seen in the ledger). grade_lines: if given, only these ledger line numbers are graded
    (the earliest-record rule and the missing check still read every entry). Returns grades in
    ledger order, then the missing ones; each grade carries 'ledger_line' and 'line_sha256'
    (None for missing).

    Earliest rule (owner ruling 2026-11-28 (2)): per (arm_id, target date, target session) the
    first ledger line is graded and every later line is SUPERSEDED, whatever the first line's
    own grade (an ERROR_* first record is not replaced by a better later one).

    fix 4: seal_times {ledger line: durable_utc} (from the receipts, already matched by line
    sha256). In live mode a line with no durable time is not sealed: it claims no first slot and
    is graded ERROR_SEAL_UNPROVEN. A line with error OPEN_TAIL is skipped (no grade, no claim).
    pinned_first {(arm, date, session): line}: the first decision already in the grade file; it
    wins over the ledger order, so no repair can move it. outcome_known: see grade_record.

    row B133: seal_damage (live mode only; None keeps the behaviour above byte for byte) is the
    file-level damage evidence the caller found ([{code, ...}], may be empty). Given it, a due
    target with no first slot for an arm is ERROR_MISSING only when nothing could be a lost seal
    for it: no file-level evidence, no ledger line that cannot be read (its target is unknown: no
    segment of the ledger has a proved target order, REV9 section 5.4.5 item 4, so it could be
    about any due target), and no readable line naming that arm and target without a receipt.
    Otherwise the target is ERROR_SEAL_DAMAGED with grade["damage"]["evidence"]. A receipted
    first record that fails its own check (ERROR_MALFORMED) is ERROR_SEAL_DAMAGED too.

    B133 fix round 1 (attack F1, F2, F3; owner 2026-12-19 answers 1 and 2), live with seal_damage:
    - a pin is damaged when its line is gone, unreadable or unreceipted now (a rewritten line has
      no receipt for its new bytes). The line at a damaged pin is still graded (the evidence is
      kept) but claims no slot (first_for_key False), and the target-level ERROR_SEAL_DAMAGED
      governs (governing_grade); the pin still stops any later line from claiming the key.
      pinned_sha {(arm, date, session): line_sha256} names the pinned bytes in the evidence.
    - standing_final: keys whose pinned first decision is a final counted grade whose own line
      shows the seal checked out when it was made (grade_shows_checked_seal). For such a key a
      damaged pin writes no ERROR_SEAL_DAMAGED: the grade stands; {arm_id, target, damage} is
      appended to after_final (a list the caller passes) for the one owner notice. The grade
      file format is unchanged (no new field on a grade line).

    B133 fix round 2 (owner 2026-12-19 10:41 PM item 5; attack F7, s443a A1): a pin is damaged
    also when the line at the pinned number holds other bytes than pinned_sha names (with or
    without a receipt for them). Those bytes are another record than the first decision: they are
    graded SUPERSEDED (final; never counted, never govern), and the target is graded as for any
    damaged pin (seal damaged, or the standing final grade stays with one notice).

    Row B193 (Beta R3 Q2.1): missing_disproved (live with seal_damage; None keeps the behaviour above)
    is a function (arm_id, date, session) -> the checked grade that disproves this version's
    ERROR_MISSING for a due target (pool_contract.missing_disproved), or None. For such a target the
    grade is ERROR_SEAL_DAMAGED with that grade named in the evidence (DMG_MISSING_DISPROVED), whether
    or not its pin is damaged now, and no after_final entry is made for it (this version's own
    decision is seal damaged, told by its SEAL_DAMAGED notice).

    Items 52/53: draw_times (live only; None keeps every grade byte for byte) maps a target key to
    its draw time (see _grade_one); a seal at or after it is ERROR_NOT_FROZEN."""
    norm = []
    for i, e in enumerate(entries, 1):
        if isinstance(e, tuple):
            norm.append(e)
        else:
            norm.append((i, sha256_bytes(canonical_json(e).encode("ascii")), e, None))
    if isinstance(outcome_known, dict):
        outcome_known = OutcomeKnown(outcome_known)
    seal_times = seal_times or {}
    gidx = _RowIndex(grading_rows)
    prod_cache, idx_cache = {}, {}
    first_line = dict(pinned_first or {})
    seen_arms = []
    for lineno, _lsha, obj, err in norm:
        if err is None and isinstance(obj, dict):
            tgt = obj.get("target")
            aid = obj.get("arm_id")
            if isinstance(aid, str) and aid and isinstance(tgt, dict):
                key = _line_key(obj)
                # fix 2: an unhashable date/session claims no target; fix 4 (F1/F2): nor does a
                # live line with no durable seal receipt
                if key is not None and (mode != "live" or lineno in seal_times):
                    first_line.setdefault(key, lineno)
                if aid not in seen_arms:
                    seen_arms.append(aid)
    damage_on = seal_damage is not None and mode == "live"
    ambiguous, unreceipted, damaged_pins = [], {}, {}
    if damage_on:
        good = {ln for ln, _ls, o, er in norm if er is None and isinstance(o, dict) and ln in seal_times}
        # a first decision pinned by the grade file whose line is gone, unreadable or unreceipted
        # now: that target has lost its seal (the pin still stops any later line claiming it).
        # fix round 2 (attack F7, s443a A1; owner 2026-12-19 10:41 PM item 5): the pin is by line
        # number AND line_sha256: a pinned line whose bytes changed (even with a receipt for the
        # new bytes) is a damaged pin too
        psha = pinned_sha or {}
        line_sha = {ln: ls for ln, ls, _o, _er in norm}
        damaged_pins = {k: ln for k, ln in (pinned_first or {}).items()
                        if ln not in good or (psha.get(k) is not None and line_sha.get(ln) != psha[k])}
        ambiguous = [dict(e) for e in seal_damage]
        for lineno, lsha, obj, err in norm:
            if err is not None or not isinstance(obj, dict):
                ambiguous.append({"code": DMG_LINE_UNREADABLE, "ledger_line": lineno,
                                  "line_sha256": lsha})
            else:
                key = _line_key(obj)
                aid, tgt = obj.get("arm_id"), obj.get("target")
                named = key is not None and isinstance(aid, str) and aid and isinstance(tgt, dict)
                if lineno not in seal_times:
                    ev = {"code": DMG_LINE_NO_RECEIPT, "ledger_line": lineno, "line_sha256": lsha}
                    if named:
                        unreceipted.setdefault(key, []).append(ev)
                    else:
                        ambiguous.append(ev)
                elif not named:
                    # a sealed (receipted) record that names no arm and target it can claim
                    ambiguous.append({"code": DMG_RECORD_MALFORMED, "ledger_line": lineno,
                                      "line_sha256": lsha})
    out = []
    for lineno, lsha, obj, err in norm:
        if err == OPEN_TAIL:
            continue                                   # fix 4 (F2): never graded
        if grade_lines is not None and lineno not in grade_lines:
            continue
        first_for_key = False
        if err is not None:
            g = _grade(ERROR_MALFORMED, err, {}, grading_identity)
        else:
            key = _line_key(obj)
            first = first_line.get(key) if key is not None else None
            if first is not None and first != lineno:
                g = _grade(SUPERSEDED, f"the first sealed record (or the first recorded decision) "
                           f"for the same arm and target is at ledger line {first}", obj,
                           grading_identity)
            elif first == lineno and key in damaged_pins and psha.get(key) is not None \
                    and lsha != psha[key]:
                # fix round 2 (F7, A1): other bytes at the pinned line are another record than the
                # first decision; the first decision holds the key, so they are superseded (a
                # final grade: they are never counted, never graded again, never govern)
                g = _grade(SUPERSEDED, f"the first recorded decision for the same arm and target "
                           f"is ledger line {lineno} with line_sha256 {psha[key]}; this line now "
                           f"holds other bytes", obj, grading_identity)
            else:
                # fix round 1 (F1): the line at a damaged pin claims no slot
                first_for_key = first == lineno and key not in damaged_pins
                dsha = obj.get("dataset_sha256")
                dsha = dsha if isinstance(dsha, str) else None   # fix 2: never a dict key if unhashable
                if dsha not in prod_cache:
                    prod_cache[dsha] = producer_rows_for(dsha) if isinstance(dsha, str) else None
                g = _grade_one(obj, gidx, grading_identity, prod_cache[dsha], idx_cache, mode,
                               publications, seal_times.get(lineno), outcome_known, draw_times)
                if damage_on and first_for_key and g["state"] == ERROR_MALFORMED:
                    # row B133: a receipted record that fails its own check must not leave the
                    # hit count as a final ERROR_MALFORMED unnoticed
                    g = _grade(ERROR_SEAL_DAMAGED, f"{DMG_RECORD_MALFORMED}: {g['reason']}", obj,
                               grading_identity,
                               damage={"evidence": [{"code": DMG_RECORD_MALFORMED,
                                                     "ledger_line": lineno, "line_sha256": lsha}]})
        g = _hold_until_target(g, obj, gidx, grading_identity)       # row B179
        g["ledger_line"] = lineno
        g["line_sha256"] = lsha
        g["first_for_key"] = first_for_key
        out.append(g)
    for aid in (list(arms) if arms is not None else seen_arms) or [None]:
        for (d, s) in due_targets:
            # row B193 (Beta R3 Q2.1): a checked grade on another version disproves this version's
            # ERROR_MISSING for the target
            md = missing_disproved(aid, d, s) if (damage_on and missing_disproved is not None) else None
            if (aid, d, s) not in first_line or (aid, d, s) in damaged_pins or md is not None:
                ev = (ambiguous + unreceipted.get((aid, d, s), [])) if damage_on else []
                if (aid, d, s) in damaged_pins:
                    ev = ev + [{"code": DMG_PINNED_LINE_LOST,
                                "ledger_line": damaged_pins[(aid, d, s)],
                                "line_sha256": psha.get((aid, d, s))}]
                    if md is None and after_final is not None and (aid, d, s) in (standing_final or ()):
                        # owner 2026-12-19 answer 2: the final counted grade made under a checked
                        # seal stands; the damage after it is told once, not graded
                        after_final.append({"arm_id": aid, "target": {"date": d, "session": s},
                                            "damage": {"evidence": ev}})
                        continue
                if md is not None:
                    ev = ev + [_checked_grade_evidence(DMG_MISSING_DISPROVED, md)]
                if ev:
                    codes = sorted({e["code"] for e in ev})
                    g = _grade(ERROR_SEAL_DAMAGED, "no good sealed record for a target that was "
                               "due, and 'not sealed' cannot be shown: " + ", ".join(codes),
                               {"arm_id": aid, "target": {"date": d, "session": s}},
                               grading_identity, damage={"evidence": ev})
                else:
                    g = _grade(ERROR_MISSING, "no sealed record for a target that was due",
                               {"arm_id": aid, "target": {"date": d, "session": s}},
                               grading_identity)
                g["ledger_line"] = None
                g["line_sha256"] = None
                out.append(g)
    return out


def grade_key(g):
    """Idempotence key: (ledger line, line sha256, grading dataset sha256); missing grades by
    (arm, target, grading dataset sha256)."""
    if g.get("ledger_line") is None:
        t = g.get("target") or {}
        return ("missing", g.get("arm_id"), t.get("date"), t.get("session"),
                g.get("grading_dataset_sha256"))
    return ("line", g["ledger_line"], g["line_sha256"], g.get("grading_dataset_sha256"))


SCHEMA_GRADE_TORN = "tfm.e2e.pool_grade_torn.v1"   # fix 2: marks a torn line, kept in place


def _read_grades_ex(path, warn=True):
    """(grades, torn). fix 2 (attack-2 n1): a torn LAST line (bad JSON, no final newline: a
    write cut short) is skipped with a warning and kept in the file for inspection; torn is
    {"line", "sha256"} for it, else None. A bad line that a later torn-line marker names (by
    line number and sha256) is skipped the same way. Any other bad line still raises: the
    grade file is append-only and must not be hand-edited. Marker lines are not grades.

    fix 6 (attack-5 X1): a crash inside _close_torn_line leaves a byte prefix of its one write
    (newline + markers): the torn line ended by its newline with no marker yet, or followed by a
    cut marker. So the unnamed bad lines are taken as torn (and closed again by the next writer)
    when nothing but bad lines and torn-line markers follows the first of them; torn then names
    that first line, and torn["more"] lists the later ones. A bad line with any grade after it
    still raises."""
    p = Path(path)
    if not p.is_file():
        return [], None
    raw = p.read_bytes()
    lines = raw.split(b"\n")
    tail_open = not raw.endswith(b"\n")
    if not tail_open:
        lines = lines[:-1]
    parsed, bad = [], {}
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line.decode("ascii"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            bad[n] = (sha256_bytes(line), e)
            continue
        parsed.append((n, obj))
    is_marker = lambda o: isinstance(o, dict) and o.get("schema") == SCHEMA_GRADE_TORN
    known = {(o.get("torn_line"), o.get("torn_line_sha256")) for _n, o in parsed if is_marker(o)}
    unnamed = [n for n in sorted(bad) if (n, bad[n][0]) not in known]
    torn = None
    for n in unnamed[:1]:
        lsha, e = bad[n]
        later = [m for m, o in parsed if m > n and not is_marker(o)]
        if not later:
            torn = {"line": n, "sha256": lsha}
            if len(unnamed) > 1:
                torn["more"] = [{"line": m, "sha256": bad[m][0]} for m in unnamed[1:]]
            if warn:
                print(f"WARNING: {path} line {n} is torn (bad JSON at the end of the file: a write "
                      f"cut short); skipped and kept in the file for inspection "
                      f"(sha256 {lsha[:12]}...)"
                      + (f"; {len(unnamed) - 1} later torn line(s)" if len(unnamed) > 1 else ""),
                      file=sys.stderr, flush=True)
            continue
        raise ValueError(f"{path} line {n}: bad JSON ({e}); the grade file is append-only "
                         "and must not be hand-edited")
    out = [o for _n, o in parsed if not is_marker(o)]
    return out, torn


def _read_grades(path):
    return _read_grades_ex(path)[0]


def _close_torn_line(path, torn, stamp):
    """End the torn line with a newline (its bytes stay) and append a marker naming it, so
    later reads skip it by line number and sha256. Append-only: nothing is rewritten.

    fix 6 (attack-5 X1): one write, fsynced: the newline (only if the file does not already end
    with one: a cut earlier closing left it) and one marker per torn line (torn, then
    torn["more"]). Every byte prefix of that write is a state _read_grades_ex reads as torn
    again, so the next run closes it again and no counted grade is lost."""
    p = Path(path)
    with open(p, "rb") as f:
        f.seek(0, os.SEEK_END)
        ended = f.tell() == 0
        if not ended:
            f.seek(-1, os.SEEK_END)
            ended = f.read(1) == b"\n"
    data = b"" if ended else b"\n"
    for t in [torn] + list(torn.get("more") or ()):
        data += json.dumps({"schema": SCHEMA_GRADE_TORN, "torn_line": t["line"],
                            "torn_line_sha256": t["sha256"], "noted_at_utc": stamp,
                            "note": "torn line (a write cut short) kept for inspection; skipped "
                                    "by readers"},
                           sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii") + b"\n"
    with open(p, "ab") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _end_whole_grade_tail(path):
    """fix 5 (attack-3 B1): the grade file's last line is a whole JSON object (the reader kept it
    as a grade) but has no final newline: a write cut just after its closing brace. End it with a
    bare newline (fsynced) so the grade and its F2 first_for_key pin stay, and the next append
    starts on its own line. Nothing is rewritten. Returns the line number ended, or None.
    Call under the grade-file lock, only when _read_grades_ex found no torn line."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return None
    raw = p.read_bytes()
    if raw.endswith(b"\n"):
        return None
    with open(p, "ab") as f:
        f.write(b"\n")
        f.flush()
        os.fsync(f.fileno())
    return raw.count(b"\n") + 1


def _second_try(read, path):
    """One failed read of a file is a passing fault; what the second one says stands."""
    try:
        return read(path)
    except OSError:
        return read(path)


def _read_seal_files(ledger_path, rpath, existing_grades):
    """row B133: (ledger entries, receipts, file-level damage evidence). A ledger or receipts file
    that cannot be read is evidence, not a crash; so is a receipt naming a line the ledger does not
    hold with those bytes, a lost receipts file beside ledger lines, and a graded line (grade file)
    whose bytes the ledger no longer holds. Call under the ledger lock."""
    damage = []
    lp = Path(ledger_path)
    try:
        if lp.exists() and not lp.is_file():
            raise IsADirectoryError(f"{lp.name} is not a regular file")
        entries = _second_try(read_ledger, lp)
    except OSError as e:
        entries = []
        damage.append({"code": DMG_LEDGER_UNREADABLE, "file": lp.name, "error": type(e).__name__})
    rc = {}
    try:
        if rpath.exists() and not rpath.is_file():
            raise IsADirectoryError(f"{rpath.name} is not a regular file")
        rc = _second_try(read_receipts, rpath)
    except OSError as e:
        damage.append({"code": DMG_RECEIPTS_UNREADABLE, "file": rpath.name,
                       "error": type(e).__name__})
    have = {(ln, ls) for ln, ls, _o, err in entries if err != OPEN_TAIL}
    if any(err != OPEN_TAIL for _ln, _ls, _o, err in entries) and not rpath.exists():
        damage.append({"code": DMG_RECEIPTS_LOST, "file": rpath.name})
    for (ln, ls) in sorted(rc):
        if (ln, ls) not in have:
            damage.append({"code": DMG_RECEIPT_OTHER_BYTES, "ledger_line": ln, "line_sha256": ls})
    graded = sorted({(g.get("ledger_line"), g.get("line_sha256")) for g in existing_grades
                     if _is_int(g.get("ledger_line")) and isinstance(g.get("line_sha256"), str)})
    for (ln, ls) in graded:
        if (ln, ls) not in have:
            damage.append({"code": DMG_GRADED_LINE_CHANGED, "ledger_line": ln, "line_sha256": ls})
    if not lp.exists() and (rc or graded):
        damage.append({"code": DMG_LEDGER_MISSING, "file": lp.name})
    return entries, rc, damage


def grade_sealed_ledger(ledger_path, grades_path, grading_identity, grading_rows, *,
                        search_dirs=(), due_targets=(), arms=None, publications=None,
                        write=True, outcome_known=None, receipts=None, notices=None,
                        release_record=None, warn_torn=True, draw_times=None):
    """Chapter 13 'sealed' driver. Grades every ledger line with no final grade yet, appends
    each new grade to grades_path (append-only), and adds nothing when run twice on the same
    grading version. Returns {"new": [...], "current": [...], "written": bool,
    "torn_grade_line": {...} or None, "ledger_open_tail": line or None} where current holds, per
    ledger line (and per missing target), the latest grade known after this run.

    write=False (fix 2, B4: Chapter 13 --dry-run) computes the same grades and writes nothing:
    no grade line, no torn-line marker, no lock file. A later real run then writes them as new.

    fix 4: receipts (default receipts_path(ledger_path)) give each line its durable seal time
    (F1); outcome_known an OutcomeKnown or a path to the outcome-known log (F1). The read of the
    grade file, the grading and the append happen under one lock on grades_path (F3), and the
    seal set (ledger + receipts) is read under the ledger lock, so every caller (Chapter 13
    diagnostics or the orchestrator, any process) sees and writes one consistent state. The first
    decision per (arm, target) recorded in the grade file is pinned (F2).

    row B133: the seal files are checked for damage (seal_file_damage) and a due target that
    has lost its seal is ERROR_SEAL_DAMAGED (grade_ledger, seal_damage), never ERROR_MISSING.
    For each ERROR_SEAL_DAMAGED grade of this run an owner notice is on disk after the call
    (notices, default owner_notices_path(ledger_path); one per damage, write=True only).
    s218a item 12: a record (or missing target) whose newest grade on this grading version is
    not final is graded again on the same version; a different state or reason is appended as a
    new line ("regrade_of_state"), the same one adds nothing. Final grades are never regraded.

    B133 fix round 2 (owner 2026-12-19 10:41 PM): item 3, with the release record unreadable no
    line grade is written for a key graded seal damaged that the readable part of the record does
    not name ("release_record_held"); item 9, the notice of every ERROR_SEAL_DAMAGED line already in
    the grade file is retried when it is not on disk; item 8, "current" is in file order and "all"
    returns every grade line (file order, then this run's) for governing_grade.

    B133 fix round 3 (owner 2026-12-20 8:19 AM; Beta R1 Q2, Q5): a regrade with the same state and
    reason is written again when the side that governs its key changed (_side_changed), so a fresh
    decision follows every genuine change and an unchanged retry adds nothing; and the release
    record's hold applies to the grades already in the file (returned recorded_only in 'all' and
    'current', HELD_WHY_EXISTING; the file is not changed).

    B133 fix round 4 (owner 2026-12-20 1:05 PM, item 1; attack s474a F2, F3): an unusable release
    record line holds only the damaged keys it could name or confirm (_could_be_named, bound from
    _read_release_record); and `standing` is read from the held view, so a key the release record
    holds as not counted never gets a SEAL_DAMAGED_AFTER_FINAL_GRADE notice (nor does a key held by
    the record error, that run).

    B133 fix round 5 (owner 2026-12-20 3:16 PM block, item 3; Beta R2 Q1, Q6): Q1, while the release
    record cannot be read (any OSError, or a line that gives an error), every key it could govern is
    unsettled ("release_record_unsettled"): every key with a grade line of any state on any version
    stamped no later than the error bound (_could_be_named), missing releases included, apart from the
    keys the readable part confirms (`locked`, held as before). For those keys no line grade is written
    this run, and the counted grades already in the file are returned recorded_only
    (HELD_WHY_UNREADABLE) in 'all' and 'current', so no summary, streak or due grade counts them. The
    grade file is not changed; the next run that reads the record decides. Q6, `standing` (a final
    counted grade that stands against later damage, with its after-final notice) is only a grade on
    THIS grading version that is that version's governing grade, so the notice's claim and its
    identity are the governing decision of the version it names.

    Row B193 (Beta X-B133-SEAL-DAMAGE R3 Q2; owner 2026-12-21 1:12 PM block item 5; owner 2026-12-10
    18:59): (1) a due target whose governing grade on this version is an old target-level
    ERROR_MISSING, while a checked final grade of another version shows the key had a sealed record
    (missing_disproved), is graded ERROR_SEAL_DAMAGED on this version with that grade in the evidence
    and its SEAL_DAMAGED notice, whether or not the seal is lost again now; (2) a seal loss under a
    standing checked grade, seen while the release record cannot be read (err_held), is returned in
    'seal_loss_seen' and told by a SEAL_LOSS_SEEN_COUNT_UNSETTLED notice signed with this run's
    version, which claims nothing about counting. Neither changes a count: no counted line is
    written, held or freed by them.

    Items 52/53: draw_times is handed to grade_ledger (None: as before). A draw-times fault raises
    before anything is appended, so nothing is graded."""
    gsha = _ident(grading_identity, "sha256")
    if outcome_known is not None and not isinstance(outcome_known, OutcomeKnown):
        outcome_known = OutcomeKnown(outcome_known)

    def producer_rows_for(dsha):
        if dsha == gsha:
            return grading_rows
        path = find_dataset_by_sha256(dsha, search_dirs)
        return load_rows(path) if path else None

    lock = file_lock(grades_path) if write else contextlib.nullcontext()
    with lock:
        existing, torn = _read_grades_ex(grades_path, warn=warn_torn)
        # row B193 fix round 1 (owner 2026-12-21 3:57 PM block item 2): the loss-seen evidence lines
        # are kept apart from the grades; nothing below that grades, pins, holds or counts reads them
        loss_lines = [g for g in existing if is_loss_seen_line(g)]
        existing = [g for g in existing if not is_loss_seen_line(g)]
        loss_keys = {tuple(g["grade_key"]) for g in loss_lines if isinstance(g.get("grade_key"), list)}
        done_keys = {}                     # grade key -> its newest grade (s218a item 12)
        for g in existing:
            if isinstance(g.get("grade_key"), list):
                done_keys[tuple(g["grade_key"])] = g
        final_lines = {(g.get("ledger_line"), g.get("line_sha256")) for g in existing
                       if g.get("state") in FINAL_STATES and g.get("ledger_line") is not None}
        pinned = {}
        pinned_sha = {}                    # fix round 1: the pinned decision's bytes (evidence,
                                           # standing check; the pin itself stays by line, F7)
        for g in existing:
            if g.get("first_for_key") is True and g.get("ledger_line") is not None:
                t = g.get("target") or {}
                k = (g.get("arm_id"), t.get("date"), t.get("session"))
                try:
                    hash(k)
                except TypeError:
                    continue
                if k not in pinned_sha:
                    pinned_sha[k] = g.get("line_sha256")
                pinned.setdefault(k, g["ledger_line"])
        # fix round 1 (owner 2026-12-19 answer 3): a key the release (K3) released as seal
        # damaged, not counted, is never counted later; a later line grade for it is recorded only.
        # If the release record cannot be read, every key with a target-level ERROR_SEAL_DAMAGED
        # grade is held the same way (it may have been released so)
        rrp = Path(grades_path).with_name(RELEASE_RECORD_NAME) if release_record is None \
            else Path(release_record)
        # row B193 fix round 1 (owner 2026-12-21 3:57 PM block item 1): the keys K3 released as seal
        # damaged on a disproved ERROR_MISSING with no grade call (its missing_disproved evidence).
        # row B193 fix round 3 (owner 2026-12-22 10:05 AM block, B2; Beta R1 Q3): ONE read of the
        # record gives the holds and that evidence together. Each valid line gives both, also when
        # another line gives an error (the error still leaves the keys a bad line could name
        # unsettled, below); a line that gives the error gives its good holds but no evidence; a
        # file that cannot be read gives neither
        rr_disproved = {}
        timed_out, confirmed = set(), set()
        locked, release_record_error, err_bound = _read_release_record(
            rrp, rr_disproved, timed_out=timed_out, confirmed=confirmed)
        # fix round 3 (owner 2026-12-20 8:19 AM; Beta R1 Q2, owner rule 2026-12-19 3:31 PM "released
        # as not counted is never counted later"): the hold applies to the grades ALREADY in the
        # file too, on every grading version, not only to this run's new lines. A counted line grade
        # (GRADED_*) of a key the release record holds is returned recorded_only (evidence only) in
        # 'all' and 'current', so governing_grade, the due grade, counted_view, every summary and
        # the miss streak skip it. The grade file itself is not changed (the original line stays as
        # evidence). Fix round 4 (F3): built here, before `standing`, which reads it.
        existing_v = [dict(g, recorded_only=True, in_hit_rate=False, recorded_only_why=HELD_WHY_EXISTING)
                      if (g.get("ledger_line") is not None and g.get("state") in IN_HIT_RATE
                          and not g.get("recorded_only") and _grade_target_key(g) in locked)
                      else g for g in existing]
        # fix round 1 (owner 2026-12-19 answer 2): a pinned final counted grade whose own line
        # shows the seal checked out when it was made stands against later damage.
        # fix round 4 (owner 2026-12-20 1:05 PM, item 1, attack s474a F3): read from the held view
        # (existing_v), not the raw file: a grade the release record holds as not counted is
        # recorded_only there, so grade_shows_checked_seal is False for it and it never "stands"
        # (no SEAL_DAMAGED_AFTER_FINAL_GRADE notice for it; its damage is graded as damage, which
        # agrees with the summaries that hold it)
        standing = {}
        for g in existing_v:
            k = _grade_target_key(g)
            if k is not None and k in pinned and g.get("ledger_line") == pinned[k] \
                    and g.get("line_sha256") == pinned_sha.get(k) and grade_shows_checked_seal(g):
                standing.setdefault(k, g)
        # fix round 2 (owner 2026-12-19 10:41 PM item 3, attack s443a A5): with the release record
        # unreadable, a key graded seal damaged (target level) that the readable part of the record
        # does not name may or may not have been released as not counted; this run writes NO line
        # grade for it (so nothing final is decided on a transient fault), reports the error, and
        # the next run that reads the record decides.
        # fix round 4 (owner 2026-12-20 1:05 PM, item 1, attack s474a F2): only for a key the bad
        # line(s) could name or confirm: one with a grade line (any version, any state) stamped at
        # or before err_bound (_read_release_record). A key whose every grade line is stamped after
        # it was graded after every bad line was written, so no bad line names it; it is graded as
        # usual. An unreadable stamp, or no bound, counts as "could name"
        # fix round 5 (owner 2026-12-20 3:16 PM block, item 3, Q1; Beta R2 Q1): not only damaged keys.
        # The record names keys released as not counted for any governing state (ERROR_MISSING too,
        # not_counted), and K3 names a key only after it read a grade line of it; so while the record
        # gives an error, every key with a grade line of ANY state that a bad line could name is
        # unsettled (err_held): no line grade of it is written this run, and its counted grades
        # already in the file are held below (existing_r). Keys the readable part confirms (`locked`)
        # stay held as released not counted; a key with no grade line before the bound (a later
        # draw) is graded as usual
        err_held = set()
        if release_record_error:
            err_keys = {_grade_target_key(g) for g in existing} - locked - confirmed - {None}
            err_held = {k for k in err_keys
                        if _could_be_named(k, existing, err_bound)}
        # fix round 5 (Q1): the counted grades already in the file of an unsettled key are returned
        # recorded_only (HELD_WHY_UNREADABLE) in 'all' and 'current', so governing_grade, the due
        # grade, counted_view, every summary and the miss streak skip them while the record cannot
        # be read. The file is not changed (the original grades stay); `standing` above is read from
        # existing_v, so a transient read error neither frees nor condemns a key
        existing_r = [dict(g, recorded_only=True, in_hit_rate=False, recorded_only_why=HELD_WHY_UNREADABLE)
                      if (g.get("ledger_line") is not None and g.get("state") in IN_HIT_RATE
                          and not g.get("recorded_only") and _grade_target_key(g) in err_held)
                      else g for g in existing_v]
        rpath = receipts_path(ledger_path) if receipts is None else Path(receipts)
        seal_lock = file_lock(ledger_path) if (write and Path(ledger_path).is_file()) \
            else contextlib.nullcontext()
        with seal_lock:
            entries, rc, file_damage = _read_seal_files(ledger_path, rpath, existing)
        seal_times = {}
        for lineno, lsha, _obj, _err in entries:
            if (lineno, lsha) in rc:
                seal_times[lineno] = rc[(lineno, lsha)]
        open_tail = next((e[0] for e in entries if e[3] == OPEN_TAIL), None)
        todo = {e[0] for e in entries if (e[0], e[1]) not in final_lines}
        after_final = []
        # row B193 (Beta R3 Q2.1): this version's old ERROR_MISSING for a due target, disproved by a
        # checked grade of another version (read from the held view, as `standing` is), is graded
        # seal damaged with its notice (grade_ledger missing_disproved)
        _md_vid = _ident(grading_identity, "version_id")

        def md_for(aid, d, s):
            md = missing_disproved(existing_v, d, s, aid, _md_vid, gsha)
            if md is None and (aid, d, s, _md_vid, gsha) in rr_disproved:
                # row B193 fix round 1 (item 1): K3 released this version's disproved ERROR_MISSING as
                # seal damaged and told the owner; the held view now masks the checked grade, so the
                # release record's evidence is read instead, and this version's governing ERROR_MISSING
                # is graded seal damaged as K3 released it (same notice_key: no second notice)
                own = governing_grade(key_grade_lines(existing_v, d, s, aid, _md_vid, gsha))
                if _missing_or_disproved(own):
                    md = rr_disproved[(aid, d, s, _md_vid, gsha)]
            return md

        grades = grade_ledger(entries, grading_rows, grading_identity, producer_rows_for,
                              due_targets=due_targets, arms=arms, grade_lines=todo,
                              publications=publications, seal_times=seal_times,
                              outcome_known=outcome_known, pinned_first=pinned,
                              seal_damage=file_damage, pinned_sha=pinned_sha,
                              standing_final=standing, after_final=after_final,
                              missing_disproved=md_for, draw_times=draw_times)
        # fix round 4 (F3): while the record cannot say whether a key was released as not counted
        # (err_held), no notice says its final counted grade stands; the next run that reads the
        # record decides (with `standing` from the held view, a key in `locked` never gets here)
        # row B193 (Beta R3 Q2.2): the loss itself is kept apart from that claim. Each entry dropped
        # here is kept in loss_seen and told by a SEAL_LOSS_SEEN_COUNT_UNSETTLED notice signed with
        # this run's grading version, naming the checked grade in its evidence and claiming nothing
        # about counting, so a loss seen while the count is unsettled is never told nowhere
        loss_seen = [af for af in after_final
                     if (af["arm_id"], af["target"]["date"], af["target"]["session"]) in err_held]
        after_final[:] = [af for af in after_final
                          if (af["arm_id"], af["target"]["date"], af["target"]["session"]) not in err_held]
        # fix round 5 (owner 2026-12-20 3:16 PM block, item 3, Q6; Beta R2 Q6): a notice's claim and
        # identity must match the governing decision of the version it names. The pin, and so
        # `standing`, is by ledger line across grading versions; the notice is stamped with THIS
        # version's identity. So the notice that a final counted grade stands is written only when
        # that grade is on this grading version and is this version's governing grade
        # (_stands_on_this_version); else no such notice (no grade is changed by this: the version's
        # own decision stands, e.g. its seal-damaged line, or K3 waits for one)
        # fix round 5b (owner 2026-12-20 4:55 PM block, item 2, attack s490a F2): the notice is
        # signed with the identity of the version that HOLDS the standing grade (V3 in A07), not
        # this run's, and is kept when that grade is that version's governing grade. So A07's
        # damage is told (round 5 dropped it) and the notice's claim matches the version it names.
        # When the standing grade is on another version, the notice is kept only while THIS
        # version has no governing grade of its own for the key (_after_final_told); e.g. SD48
        # 'before' (this version governs ERROR_SEAL_DAMAGED) stays as round 5: no notice
        # fix round 5c (owner 2026-12-20 6:48 PM block, item 1; attack s495a F1): a non-final
        # line-level grade of this version does not count as its own decision (Y05); see the helper
        gvid = _ident(grading_identity, "version_id")
        after_final[:] = [af for af in after_final
                          if _after_final_told(standing[(af["arm_id"], af["target"]["date"],
                                                         af["target"]["session"])],
                                               existing_v, gvid, gsha)]
        loss_seen_out = []
        for af in loss_seen:
            sg = standing[(af["arm_id"], af["target"]["date"], af["target"]["session"])]
            loss_seen_out.append({
                "arm_id": af["arm_id"], "target": dict(af["target"]),
                "grading_version_id": gvid, "grading_dataset_sha256": gsha,
                "count": "unsettled: the release record cannot be read",
                "damage": {"evidence": list((af.get("damage") or {}).get("evidence") or [])
                           + [_checked_grade_evidence(DMG_CHECKED_GRADE_SEEN, sg)]}})
        # row B193 fix round 1 (owner 2026-12-21 3:57 PM block item 2, attack s514a G2): each loss seen
        # gets one durable recorded-only evidence line (LOSS_SEEN_RECORD), written once per grading
        # version and key, before its notice is tried; the notice is retried from it on later runs.
        # fix round 2 (owner 2026-12-21 5:23 PM item 1, attack s519a G2-1): the key carries the grading
        # version id, as the notice key does, so two versions with the same dataset bytes each get
        # their own line and their own retried notice
        loss_new = []
        for ls in loss_seen_out:
            lk = [LOSS_SEEN_RECORD, ls["arm_id"], ls["target"].get("date"), ls["target"].get("session"), gsha,
                  gvid]
            if tuple(lk) in loss_keys:
                continue
            loss_keys.add(tuple(lk))
            loss_new.append({"schema": SCHEMA_GRADE, "record": LOSS_SEEN_RECORD, "state": None,
                             "recorded_only": True, "in_hit_rate": False,
                             "recorded_only_why": LOSS_SEEN_WHY, "arm_id": ls["arm_id"],
                             "target": dict(ls["target"]), "grading_version_id": gvid,
                             "grading_dataset_sha256": gsha, "ledger_line": None, "line_sha256": None,
                             "first_for_key": False, "count": ls["count"],
                             "damage": {"evidence": list(ls["damage"]["evidence"])},
                             "grade_key": lk})
        held_back = sorted({_grade_target_key(g) for g in grades if g.get("ledger_line") is not None
                            and _grade_target_key(g) in err_held}, key=repr)
        grades = [g for g in grades
                  if not (g.get("ledger_line") is not None and _grade_target_key(g) in err_held)]
        for g in grades:
            if g.get("ledger_line") is not None and g.get("state") != SUPERSEDED \
                    and _grade_target_key(g) in locked:
                g["recorded_only"] = True      # kept as evidence; governs nothing, counts nothing
                g["in_hit_rate"] = False
                g["recorded_only_why"] = (HELD_WHY_EXISTING if _grade_target_key(g) in timed_out
                                          else "released as seal damaged, not counted")
        new, notices_written, notice_failures = [], [], []
        tail_closed = None
        stamp = utc_now_z()
        for g in grades:
            k = grade_key(g)
            prev = done_keys.get(k)
            if prev is not None:
                if prev.get("state") in FINAL_STATES:
                    continue
                if (prev.get("state"), prev.get("reason")) == (g.get("state"), g.get("reason")) \
                        and not _side_changed(existing, prev, g):
                    continue
                g["regrade_of_state"] = prev.get("state")     # s218a item 12
            g["grade_key"] = list(k)
            g["graded_at_utc"] = stamp
            new.append(g)
            done_keys[k] = g
        if write:
            if torn is not None:
                _close_torn_line(grades_path, torn, stamp)
            else:
                # fix 5 (attack-3 B1): a last line the reader took as a whole grade but with no
                # final newline is ended first, so the grades below never glue onto it
                tail_closed = _end_whole_grade_tail(grades_path)
            for x in loss_new:
                x["graded_at_utc"] = stamp
            if new or loss_new:
                append_records(grades_path, new + loss_new)
            # row B133: the owner is told of every damaged target of this run (one notice per
            # damaged key; a crash after the grade line is repaired here, on every later run, or
            # by the release). fix round 1 (attack F6; owner 2026-12-19 answer 4): a notice that
            # cannot be written does not stop the grading; the failure is returned (and Chapter
            # 13 puts it in its summary record) and the next run tries again
            npath = owner_notices_path(ledger_path) if notices is None else Path(notices)
            todo_n = [(owner_notice_for_grade(g, written_by="grader"), g) for g in grades
                      if g.get("state") == ERROR_SEAL_DAMAGED]
            # fix round 2 (owner 2026-12-19 10:41 PM item 9, attack s443a A4): every run also retries
            # the notice of every ERROR_SEAL_DAMAGED line already in the grade file whose notice is
            # not on disk, not only the due target's, so a failed notice is written (or its failure
            # reported) on every later run until it is on disk
            try:
                on_disk = read_owner_notice_keys(npath) if npath.is_file() else set()
            except OSError:
                on_disk = set()
            queued = {n["notice_key"] for n, _g in todo_n}
            for g in existing:
                if g.get("state") == ERROR_SEAL_DAMAGED:
                    n = owner_notice_for_grade(g, written_by="grader")
                    if n["notice_key"] not in on_disk and n["notice_key"] not in queued:
                        queued.add(n["notice_key"])
                        todo_n.append((n, g))
            for af in after_final:
                sg = standing[(af["arm_id"], af["target"]["date"], af["target"]["session"])]
                # fix round 5b (F2): signed with the standing grade's own version (see above)
                pseudo = dict(af, state=sg.get("state"), ledger_line=sg.get("ledger_line"),
                              line_sha256=sg.get("line_sha256"),
                              grading_version_id=sg.get("grading_version_id"),
                              grading_dataset_sha256=sg.get("grading_dataset_sha256"))
                todo_n.append((owner_notice_for_grade(pseudo, written_by="grader",
                                                      code=NOTICE_SEAL_DAMAGED_AFTER_GRADE), pseudo))
            for ls in loss_seen_out:
                # row B193 (Q2.2): no state (no claim about counting); this run's identity
                pseudo = dict(ls, state=None, ledger_line=None, line_sha256=None)
                n = owner_notice_for_grade(pseudo, written_by="grader", code=NOTICE_SEAL_LOSS_SEEN)
                if n["notice_key"] not in queued:
                    queued.add(n["notice_key"])
                    todo_n.append((n, pseudo))
            for ln in loss_lines:
                # row B193 fix round 1 (item 2): the notice of every loss-seen line already in the grade
                # file whose notice is not on disk is retried, as the damage notices are (item 9 above)
                pseudo = dict(ln, state=None, ledger_line=None, line_sha256=None)
                n = owner_notice_for_grade(pseudo, written_by="grader", code=NOTICE_SEAL_LOSS_SEEN)
                if n["notice_key"] not in on_disk and n["notice_key"] not in queued:
                    queued.add(n["notice_key"])
                    todo_n.append((n, pseudo))
            for n, g in todo_n:
                try:
                    if append_owner_notice(npath, n):
                        notices_written.append(g)
                except OSError as e:
                    notice_failures.append({"notice_key": n["notice_key"], "code": n["code"],
                                            "arm_id": n["arm_id"], "target": n["target"],
                                            "state": n["state"], "notices_path": str(npath),
                                            "error": f"{type(e).__name__}: {str(e)[:200]}"})
    # fix round 3 (Q2): existing_v, the held view, is built above (under the lock, before standing);
    # fix round 5 (Q1): existing_r adds the keys the unreadable record leaves unsettled
    latest = {}
    for i, g in enumerate(existing_r + new):
        lk = (("line", g.get("ledger_line"), g.get("line_sha256")) if g.get("ledger_line") is not None
              else ("missing", g.get("arm_id"), (g.get("target") or {}).get("date"),
                    (g.get("target") or {}).get("session")))
        latest[lk] = (i, g)
    # fix round 2 (item 8): 'current' in file order of each latest line (counted_view reads the
    # order); 'all' is every grade line, file order, then this run's: the list governing_grade reads
    return {"new": new, "current": [g for _i, g in sorted(latest.values(), key=lambda t: t[0])],
            "all": existing_r + new, "written": bool(write),
            "torn_grade_line": torn, "ledger_open_tail": open_tail,
            # (arm, date, session) of every whole line of the ledger, as it was read for these grades
            "sealed_targets": {(o.get("arm_id"), *draw_key(o["target"])) for _n, _s, o, bad in entries
                               if bad is None and isinstance(o.get("arm_id"), str) and isinstance(o.get("target"), dict)
                               and valid_target(o["target"].get("date"), o["target"].get("session"))},
            "grade_tail_closed": tail_closed, "seal_file_damage": file_damage,
            "owner_notices_written": len(notices_written),
            "owner_notice_failures": notice_failures,
            "release_record_error": release_record_error,
            "release_record_held": [list(k) for k in held_back],
            # fix round 5 (Q1): every key the unreadable record leaves unsettled this run
            "release_record_unsettled": [list(k) for k in sorted(err_held, key=repr)],
            # row B193 (Q2.2): every seal loss under a checked grade seen while the count is unsettled
            "seal_loss_seen": loss_seen_out,
            # fix round 5b (F2): each entry names the version its notice is signed with
            "seal_damaged_after_final": [dict(af, state=sg.get("state"),
                                              grading_version_id=sg.get("grading_version_id"),
                                              grading_dataset_sha256=sg.get("grading_dataset_sha256"))
                                         for af in after_final
                                         for sg in [standing[(af["arm_id"], af["target"]["date"],
                                                              af["target"]["session"])]]]}


def released_not_counted(path):
    """(keys, error) of the release record: _read_release_record without its error bound."""
    out, err, _bound = _read_release_record(path)
    return out, err


def _release_line_stamp(o):
    """B133 fix round 4 (owner 2026-12-20 1:05 PM, item 1, F2): the latest readable time a release
    record line carries (at_utc of a 'releasing' line, released_utc of a 'released' line; a
    recovered 'released' line carries both, the copied at_utc being older), or None."""
    ts = [parse_utc(o.get(f)) for f in ("at_utc", "released_utc")]
    ts = [t for t in ts if t is not None]
    return max(ts) if ts else None


def _read_release_record(path, evidence=None, *, timed_out=None, confirmed=None):
    """B133 fix round 1 (owner 2026-12-19 answer 3): ({(arm_id, date, session)} the release record
    names as seal_damaged_not_counted, error or None). A missing file is no release (empty, no
    error); a file that cannot be read gives the error text. Bad lines and the open tail are
    skipped (the record is append-only, one fsynced line per step).

    Fix round 2 (owner 2026-12-19 10:41 PM items 7 and 11; attack s443a A2, A7): the 'releasing'
    line is read as well as the 'released' line (it names the same keys and is written before the
    pointer moves, so a crash that loses or tears the 'released' line cannot let the draw be
    counted later); and a release line whose seal_damaged_not_counted is present but not a list
    is an error, handled like an unreadable record (never an uncaught TypeError). The keys read
    from the other lines are still returned with the error.

    Fix round 3 (owner 2026-12-20 8:19 AM; Beta R1 Q2, Q7): both RELEASE_HOLD_FIELDS are read
    (not_counted names every key released as not counted, ERROR_MISSING included). A field that is
    absent holds nothing; a field that is PRESENT and null, a list member that is not a dict naming
    a str arm_id, date and session, and a closed line that cannot be decoded are errors (reported
    like an unreadable record; the good keys of every line are still returned). The open tail (a
    write cut before its newline) is still skipped, as before, and so is a torn tail that a later
    append closed with TORN_CLOSER (close_open_tail: K3's _append_line does this).

    Fix round 4 (owner 2026-12-20 1:05 PM, item 1, attack s474a F2): returns (keys, error, bound).
    bound is the latest time at which any line that gave the error can have been written: for each
    such line, the earliest stamp (_release_line_stamp) of a readable release line at or after it,
    else the file's modification time; the largest of these over the bad lines. None means
    unbounded (the file could not be read, or no time is known): the error may concern any key.
    Basis: every release line is appended under the stage lock in time order, and K3 names a key in
    it only after reading a grade line of that key under the grade file's lock, before the line is
    written (scripts/stage_release.py _release_checks, do_release). So a key whose every grade line
    is stamped after bound cannot be named or confirmed by a bad line.

    Row B193 fix round 3 (owner 2026-12-22 10:05 AM block, B2; Beta R1 Q3): when `evidence` is a
    dict, the same read fills it with K3's missing_disproved evidence ({(arm_id, date, session,
    version_id, sha256): evidence}, _release_line_evidence) from every release line that gave no
    error, also when another line gave one. A line that gave the error gives none (its good keys
    are still held). A file that cannot be read fills nothing. Before this round the grader read
    the file a second time for the evidence, skipped that read on any error, and the second read
    hid an I/O error of its own (Q3)."""
    p = Path(path)
    out = set()
    try:
        if p.exists() and not p.is_file():
            raise IsADirectoryError(f"{p.name} is not a regular file")
        closed, _tail = _jsonl_closed_lines(p)
    except OSError as e:
        return out, f"{type(e).__name__}: {str(e)[:160]}", None
    err = None
    bad_at = []                            # fix round 4 (F2): index in `closed` of each line that gave the error
    stamps = []                            # stamp of each readable release line, by index (None if none)
    for i, (n, line) in enumerate(closed):
        stamps.append(None)
        try:
            o = json.loads(line.decode("ascii"))
        except (ValueError, UnicodeDecodeError) as e:
            if line.endswith(TORN_CLOSER.rstrip(b"\n")):
                continue                   # a torn tail closed by close_open_tail (K3's append)
            err = err or f"ValueError: release record line {n} cannot be decoded ({type(e).__name__})"
            bad_at.append(i)
            continue
        if not isinstance(o, dict) or o.get("schema") != SCHEMA_RELEASE_RECORD \
                or o.get("phase") not in RELEASE_HOLD_PHASES:
            continue
        stamps[i] = _release_line_stamp(o)
        line_bad = False                   # row B193 fix round 3: this line gave the error
        for field in RELEASE_HOLD_FIELDS:
            if field not in o:
                continue
            nc = o[field]
            if not isinstance(nc, list):
                err = err or (f"ValueError: release record line {n}: {field} is "
                              f"{type(nc).__name__}, not a list")
                bad_at.append(i)
                line_bad = True
                continue
            for x in nc:
                k = (x.get("arm_id"), x.get("date"), x.get("session")) if isinstance(x, dict) else None
                if k is None or not all(isinstance(v, str) for v in k):
                    err = err or (f"ValueError: release record line {n}: a {field} member does "
                                  f"not name a str arm_id, date and session")
                    bad_at.append(i)
                    line_bad = True
                    continue
                out.add(k)
                if timed_out is not None and field == "not_counted" and x.get("state") == "WAIT_TIMEOUT":
                    timed_out.add(k)
        if confirmed is not None and not line_bad and o.get("wait_policy_sha256"):
            # A readable timeout transaction also records the dispositions that stood.
            arm, keys = o.get("primary_arm"), o.get("keys")
            if isinstance(arm, str) and isinstance(keys, list):
                confirmed.update((arm, k["date"], k["session"]) for k in keys
                                 if isinstance(k, dict) and valid_target(k.get("date"), k.get("session")))
        if evidence is not None and not line_bad:
            for ek, ev in _release_line_evidence(o).items():
                evidence.setdefault(ek, ev)
    bound = None
    if err is not None:
        try:
            mtime = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)
        except OSError:
            mtime = None
        per_line = []
        for i in sorted(set(bad_at)):
            later = [t for t in stamps[i:] if t is not None]
            b = min(later) if later else mtime
            if b is None:
                per_line = None
                break
            per_line.append(b)
        bound = max(per_line) if per_line else None
    return out, err, bound


def _could_be_named(k, existing, bound):
    """B133 fix round 4 (owner 2026-12-20 1:05 PM, item 1, F2): True when a release record line
    written no later than `bound` could name or confirm key k: bound is None, or some grade line of
    k (any grading version, any state) has a graded_at_utc at or before bound, or one cannot be read
    (taken as early). K3 names a key only after it read a grade line of it (_read_release_record)."""
    if bound is None:
        return True
    for g in existing:
        if _grade_target_key(g) != k:
            continue
        t = parse_utc(g.get("graded_at_utc"))
        if t is None or t <= bound:
            return True
    return False


def _grade_target_key(g):
    """(arm_id, date, session) of a grade line, or None when a part is not hashable."""
    t = g.get("target") if isinstance(g.get("target"), dict) else {}
    k = (g.get("arm_id"), t.get("date"), t.get("session"))
    try:
        hash(k)
    except TypeError:
        return None
    return k


def grade_shows_checked_seal(g):
    """B133 fix round 1 (owner 2026-12-19 answer 2): True only when the stored grade line itself
    shows it is a final counted grade made while the seal still checked out. The fields:
      state             GRADED_HIT or GRADED_MISS (final, counted); not recorded_only
      first_for_key     true (the line held the key's first slot when graded)
      ledger_line, line_sha256   the line number and the sha256 of the exact bytes graded (the
                        key a seal receipt is matched on, read_receipts)
      grade_key         ["line", ledger_line, line_sha256, grading_dataset_sha256]: the same line
                        and bytes, bound to the grading version
      seal_durable_utc  a readable time. The live grader writes it only after it matched a seal
                        receipt to exactly that (ledger_line, line_sha256) (_grade_one: no receipt
                        -> ERROR_SEAL_UNPROVEN, never GRADED_*); it is the receipt's durable time
                        (or the record's build time if later).
    A counted line without seal_durable_utc (replay mode, a grader before fix 4, a hand-made line)
    cannot show it: seal damage governs. No field is added to grade lines (main's format)."""
    ln, ls = g.get("ledger_line"), g.get("line_sha256")
    return (g.get("state") in IN_HIT_RATE and g.get("first_for_key") is True
            and not g.get("recorded_only")
            and _is_int(ln) and isinstance(ls, str) and bool(_SHA_RE.match(ls))
            and g.get("grade_key") == ["line", ln, ls, g.get("grading_dataset_sha256")]
            and parse_utc(g.get("seal_durable_utc")) is not None)


def key_grade_lines(grades, date, session, arm_id, version_id, dataset_sha256):
    """B133 fix round 2 (owner 2026-12-19 10:41 PM item 8): the one list governing_grade reads,
    for both Chapter 13's due grade and the release (K3): every grade line of the grade file (file
    order, as read, plus this run's new lines after them) for one key and arm on one grading
    version (version id AND dataset sha256)."""
    return [g for g in grades
            if (g.get("target") or {}).get("date") == date
            and (g.get("target") or {}).get("session") == session
            and g.get("arm_id") == arm_id
            and g.get("grading_version_id") == version_id
            and g.get("grading_dataset_sha256") == dataset_sha256]


def _is_target_damage(g):
    return g.get("ledger_line") is None and g.get("state") == ERROR_SEAL_DAMAGED


def _first_slot_positions(gs):
    """Positions (in gs) of the lines that hold the first slot now: per ledger line (line number,
    line sha256) only its newest grade in gs counts, and only when that grade has first_for_key
    true and is not SUPERSEDED. Fix round 2: a line whose newest grade lost the slot (its pin was
    damaged again after a restore) holds nothing, although an older grade of it did, so a damage
    graded before that older grade (and not written again: same state and reason) still governs."""
    newest = {}
    for i, g in enumerate(gs):
        if g.get("ledger_line") is not None:
            newest[(repr(g.get("ledger_line")), repr(g.get("line_sha256")))] = i
    return sorted(i for i in newest.values()
                  if gs[i].get("first_for_key") is True and gs[i].get("state") != SUPERSEDED)


def governing_grade(gs):
    """row B133: of one key's and one arm's grade lines on one grading version, IN FILE ORDER (the
    grade file is append-only; key_grade_lines), the line that decides: the newest line of the
    record that holds the first slot (first_for_key), else the newest grade of the target itself
    (no ledger line: ERROR_MISSING or ERROR_SEAL_DAMAGED). SUPERSEDED lines and lines that claim no
    slot (an unreceipted or unreadable line) decide nothing. None if no line decides. Used by the
    release (K3) and by Chapter 13's due grade, so both read one outcome per key and arm.

    B133 fix round 1 (owner 2026-12-19 answers 1 and 2): a target-level ERROR_SEAL_DAMAGED
    governs over a first-slot line written before it; a first-slot line written after it governs
    (a good seal that took the slot later on the same version). The grader writes no
    ERROR_SEAL_DAMAGED while a final counted grade made under a checked seal stands (grade_ledger
    standing_final). A recorded_only line decides nothing (answer 3).
    Fix round 2: a ledger line counts on the first-slot side only through its newest grade in the
    list (_first_slot_positions).
    Fix round 2 (10:41 PM item 8, attack s443a A3): "before" and "after" are positions in the
    list (the file), not graded_at_utc; the stamp is reported only, so a clock set back or a
    missing stamp changes nothing. One live run cannot write a first-slot line and a target-level
    grade for the same key and arm, so no two deciding lines share a position."""
    gs = [g for g in gs if not g.get("recorded_only")]
    dmg = [i for i, g in enumerate(gs) if _is_target_damage(g)]
    first = _first_slot_positions(gs)
    if dmg and (not first or dmg[-1] > first[-1]):
        return gs[dmg[-1]]
    if first:
        return gs[first[-1]]
    tl = [g for g in gs if g.get("ledger_line") is None]
    return tl[-1] if tl else None


HELD_WHY_UNREADABLE = ("the release record cannot be read; this key may have been released as not "
                       "counted, so it is unsettled until the record reads again (B133 fix round 5)")


def _stands_on_this_version(g, gs, version_id, dataset_sha256):
    """B133 fix round 5 (owner 2026-12-20 3:16 PM block, item 3; Beta R2 Q6): True when grade g is on
    the grading version (version_id AND dataset sha256) and is that version's governing grade over
    the lines gs (governing_grade of key_grade_lines). Only then may it stand against later damage
    and be named in a SEAL_DAMAGED_AFTER_FINAL_GRADE notice stamped with that version's identity."""
    if g.get("grading_version_id") != version_id or g.get("grading_dataset_sha256") != dataset_sha256:
        return False
    t = g.get("target") or {}
    return governing_grade(key_grade_lines(gs, t.get("date"), t.get("session"), g.get("arm_id"),
                                           version_id, dataset_sha256)) is g


def _after_final_told(g, gs, version_id, dataset_sha256):
    """B133 fix round 5b (owner 2026-12-20 4:55 PM block, item 2; attack s490a F2): True when the
    SEAL_DAMAGED_AFTER_FINAL_GRADE notice for standing grade g is written, signed with g's OWN
    version identity. g must be its own version's governing grade (_stands_on_this_version over
    g's version). If g is on another version than this run's (version_id, dataset_sha256), this
    version must have no governing grade for the key (A07: a final line on g's version is not
    regraded, so this version never gets one). A version with its own governing decision states it
    itself: e.g. one that governs ERROR_SEAL_DAMAGED is released by K3 as not counted, and a notice
    beside it saying a hit stands is what Q6 forbids (SD48 'before'; round 5 kept no notice there).
    Fix round 5c (owner 2026-12-20 6:48 PM block, item 1; attack s495a F1, MZ12): a line-level grade of
    this version that is not final (e.g. ERROR_SEAL_UNPROVEN, graded before g was final) is no decision
    of its own: it is never regraded (final_lines is across versions), so the notice is kept (Y05, Y06).
    A target-level grade (ERROR_MISSING, ERROR_SEAL_DAMAGED) still blocks it (SD48 'before' tests the
    ERROR_SEAL_DAMAGED case; no test reaches a target-level ERROR_MISSING here: READY_s498a, limits).
    F3: a standing grade with no version id gets no notice (never one signed with None)."""
    gvid, gsha = g.get("grading_version_id"), g.get("grading_dataset_sha256")
    if gvid is None or not _stands_on_this_version(g, gs, gvid, gsha):
        return False
    if (gvid, gsha) == (version_id, dataset_sha256):
        return True
    t = g.get("target") or {}
    own = governing_grade(key_grade_lines(gs, t.get("date"), t.get("session"), g.get("arm_id"),
                                          version_id, dataset_sha256))
    return own is None or (own.get("ledger_line") is not None and own.get("state") not in FINAL_STATES)


def _missing_or_disproved(own):
    """Row B193: True when a version's governing grade `own` is a target-level ERROR_MISSING, or (fix
    round 1) the target-level ERROR_SEAL_DAMAGED that a disproval already wrote for it (evidence
    DMG_MISSING_DISPROVED). The second keeps the disproval on every later call: an unchanged repeated
    grade call adds no line (L07). Row B193 fix round 3 (Beta R1 Q10.1): the evidence beside the
    disproval can change (a receipt lost, then put back), and a changed set of evidence codes changes
    the reason and so lets another line be written; the notice stays one (same notice_key) and the
    counts do not change. Only an unchanged repeat is stable."""
    if own is None or own.get("ledger_line") is not None:
        return False
    if own.get("state") == ERROR_MISSING:
        return True
    ev = (own.get("damage") or {}).get("evidence") if isinstance(own.get("damage"), dict) else None
    return own.get("state") == ERROR_SEAL_DAMAGED and isinstance(ev, list) \
        and any(isinstance(e, dict) and e.get("code") == DMG_MISSING_DISPROVED for e in ev)


def missing_disproved(gs, date, session, arm_id, version_id, dataset_sha256):
    """Row B193 (Beta X-B133-SEAL-DAMAGE R3 Q2.1; owner 2026-12-21 1:12 PM block item 5; owner
    2026-12-10 18:59 "A damaged seal or a lost receipt must never pass as not sealed"): the checked
    grade that disproves this version's 'missing' decision for the key and arm, or None.

    Not None only when (1) this version's governing grade over gs (governing_grade of
    key_grade_lines) is a target-level ERROR_MISSING (fix round 1: or the target-level
    ERROR_SEAL_DAMAGED a disproval already wrote, _missing_or_disproved), and (2) gs holds, on another grading version,
    a final counted grade of the same key and arm whose own line shows the seal checked out
    (grade_shows_checked_seal: not recorded_only), with a version id. It need not still govern its
    own version: the line proves the key had a sealed record when it was graded, whatever was found
    later (a later damage on that version is told by that version's own notice). So
    'missing' was decided while the seal files did not show it. The grader then records this version
    as seal damaged (target-level ERROR_SEAL_DAMAGED, evidence DMG_MISSING_DISPROVED, with its owner
    notice), and K3 releases it as seal damaged, not counted, without waiting for that grade
    (missing_disproved_release_grade). Both call this one function, so both decide on the same rule.
    gs is the grade file as the caller sees it: the grader's held view (a key the release record holds
    as not counted has no checked grade there); K3 passes every grade line, loss-seen lines left out."""
    own = governing_grade(key_grade_lines(gs, date, session, arm_id, version_id, dataset_sha256))
    if not _missing_or_disproved(own):
        return None
    for g in gs:
        t = g.get("target") or {}
        if not (isinstance(t, dict) and t.get("date") == date and t.get("session") == session
                and g.get("arm_id") == arm_id and grade_shows_checked_seal(g)):
            continue
        gvid, gsha = g.get("grading_version_id"), g.get("grading_dataset_sha256")
        if gvid is None or (gvid, gsha) == (version_id, dataset_sha256):
            continue
        return g
    return None


def missing_disproved_release_grade(md, date, session, arm_id, version_id, dataset_sha256):
    """Row B193 fix round 1 (owner 2026-12-21 3:57 PM block item 1, attack s514a G1; owner 2026-12-10
    19:33 "The release does not wait"): the seal-damaged decision K3 releases for a governing
    target-level ERROR_MISSING that missing_disproved disproves (md, the checked grade), with no grade
    call first. The same shape as the grader's target-level ERROR_SEAL_DAMAGED for the key (grade_ledger
    missing_disproved), so owner_notice_for_grade gives the same notice_key from either side: one
    notice per version and key. It is a release fact, not a grade line (K3 writes no grade); the grader's
    next call on this version writes the matching grade line (grade_sealed_ledger reads the release
    record's missing_disproved entry), and its notice is then already on disk."""
    ev = _checked_grade_evidence(DMG_MISSING_DISPROVED, md)
    return {"schema": SCHEMA_GRADE, "state": ERROR_SEAL_DAMAGED,
            "reason": ("no good sealed record for a target that was due, and 'not sealed' cannot be "
                       "shown: " + DMG_MISSING_DISPROVED + " (released by K3 with no grade call, row B193)"),
            "in_hit_rate": False, "arm_id": arm_id, "target": {"date": date, "session": session},
            "grading_version_id": version_id, "grading_dataset_sha256": dataset_sha256,
            "ledger_line": None, "line_sha256": None, "damage": {"evidence": [ev]},
            "missing_disproved": ev}


def _release_line_evidence(o):
    """Row B193 fix round 3 (Beta R1 Q3): {(arm_id, date, session, version_id, sha256): evidence} of
    one decoded release record line (a dict of SCHEMA_RELEASE_RECORD, phase in RELEASE_HOLD_PHASES):
    every seal_damaged_not_counted entry that carries K3's missing_disproved evidence (a checked grade
    naming the key, DMG_MISSING_DISPROVED). The checks are those of fix round 1's own read."""
    out = {}
    vid, sha = o.get("version_id"), o.get("sha256")
    nc = o.get("seal_damaged_not_counted")
    if not isinstance(vid, str) or not isinstance(sha, str) or not isinstance(nc, list):
        return out
    for x in nc:
        if not isinstance(x, dict) or x.get("state") != ERROR_SEAL_DAMAGED:
            continue
        ev = x.get("missing_disproved")
        k = (x.get("arm_id"), x.get("date"), x.get("session"))
        if isinstance(ev, dict) and ev.get("code") == DMG_MISSING_DISPROVED \
                and all(isinstance(v, str) for v in k):
            out.setdefault(k + (vid, sha), dict(ev))
    return out


def released_missing_disproved(path):
    """Row B193 fix round 1 (owner 2026-12-21 3:57 PM block item 1): {(arm_id, date, session,
    version_id, sha256): evidence} for every seal_damaged_not_counted entry of a release record line
    (RELEASE_HOLD_PHASES) that carries K3's missing_disproved evidence (a checked grade naming the key,
    DMG_MISSING_DISPROVED). Read so the grader's next call on that version records what K3 released.

    Fix round 3 (Beta R1 Q3): the grader no longer calls this; it takes the evidence from its one
    read of the record (_read_release_record's `evidence`). This is that read's evidence alone: lines
    that gave no error give theirs, a line that gave an error gives none, a file that cannot be read
    gives nothing (the error itself is _read_release_record's to report)."""
    out = {}
    _read_release_record(path, out)
    return out


def is_loss_seen_line(g):
    """Row B193 fix round 1: True for the recorded-only loss-seen evidence line (LOSS_SEEN_RECORD)."""
    return isinstance(g, dict) and g.get("record") == LOSS_SEEN_RECORD


def _checked_grade_evidence(code, g):
    """Row B193: one evidence item naming a checked grade (line, bytes, grading version, state)."""
    return {"code": code, "ledger_line": g.get("ledger_line"), "line_sha256": g.get("line_sha256"),
            "grading_version_id": g.get("grading_version_id"),
            "grading_dataset_sha256": g.get("grading_dataset_sha256"), "state": g.get("state")}


HELD_WHY_EXISTING = ("released as not counted (release record); a grade written before the hold "
                     "is evidence only")


def _side_changed(existing, prev, g):
    """B133 fix round 3 (owner 2026-12-20 8:19 AM; Beta R1 Q5, E2): True when a regrade g with the
    same state and reason as prev (the newest grade of its grade key) must still be written,
    because the side that governs its key changed since prev: the last governing decision before
    this run (governing_grade over the grade file's lines for g's key, arm and grading version)
    is not prev, and g would govern if appended. An unchanged retry (prev still governs) and a
    line that cannot govern (no first slot, recorded only) still add nothing."""
    t = g.get("target") or {}
    gs = key_grade_lines(existing, t.get("date"), t.get("session"), g.get("arm_id"),
                         g.get("grading_version_id"), g.get("grading_dataset_sha256"))
    return governing_grade(gs) is not prev and governing_grade(gs + [g]) is g


def counted_view(grades, decided=None):
    """B133 fix round 1 (attack F3, F4): one outcome per (arm, key) for the summaries, the one
    governing_grade picks. Drops recorded_only lines. For a key with a target-level
    ERROR_SEAL_DAMAGED: if no first-slot line comes after it, every line grade of the key is
    dropped (its one outcome is seal damaged, never also a hit or a miss); else its
    ERROR_SEAL_DAMAGED grades are dropped. Lists with neither are returned unchanged. Fix round 3
    (Beta R1 Q8), what that does and does not say: on an ordinary run (no seal damage, no release
    record naming the key, and no retryable decision that changed) the summaries equal main's apart
    from the two zero keys s423a added (ERROR_SEAL_DAMAGED and seal_damaged); a run in which a
    retryable decision changed can differ from main by design (SD5: a retryable grade followed by a
    final one on the same candidate is two lines and one counted, where main kept one line).
    Fix round 2: "after" is the position in the list, which is file order (grade_sealed_ledger
    'current' is in file order; item 8); decided {(arm, date, session): grade} (owner 2026-12-19
    10:41 PM item 6, X16): for those keys the governing grade Chapter 13 used for its due grade
    decides instead (seal damaged when it is a target-level ERROR_SEAL_DAMAGED, else the line
    side), so a key gets one answer across grading versions."""
    kept = [g for g in grades if not g.get("recorded_only")]
    dmg_t, first_t = {}, {}
    for i, g in enumerate(kept):
        if _is_target_damage(g):
            dmg_t[_grade_target_key(g)] = i
    for i in _first_slot_positions(kept):
        first_t[_grade_target_key(kept[i])] = i
    dmg_wins = {k for k, i in dmg_t.items() if k not in first_t or i > first_t[k]}
    extra = []
    for k, gv in (decided or {}).items():
        if gv is None:
            continue
        if _is_target_damage(gv):
            dmg_wins.add(k)
            if k not in dmg_t:
                dmg_t[k] = None
                extra.append(gv)
        elif k in dmg_t:
            dmg_wins.discard(k)
    out = []
    for g in kept:
        k = _grade_target_key(g)
        if k in dmg_t:
            if k in dmg_wins and g.get("ledger_line") is not None:
                continue
            if k not in dmg_wins and _is_target_damage(g):
                continue
        out.append(g)
    return out + extra


def summarize(grades):
    """Counts by state; hit rate over GRADED_* only, with the k/1000 baseline sum. B133 fix round
    1: over counted_view(grades), one outcome per (arm, key)."""
    counts = {s: 0 for s in STATES}
    hits = graded = 0
    expected = 0.0
    for g in counted_view(grades):
        counts[g["state"]] = counts.get(g["state"], 0) + 1
        if g["state"] in IN_HIT_RATE:
            graded += 1
            hits += 1 if g["state"] == GRADED_HIT else 0
            expected += g["baseline_p"]
    # row B133: draws that lost their seal are reported as their own number, zero included; they
    # are in no hit-rate denominator (graded, expected_hits) and are never read as "not sealed"
    return {"counts": counts, "graded": graded, "hits": hits, "expected_hits": expected,
            "seal_damaged": counts[ERROR_SEAL_DAMAGED]}


def summarize_by_arm(grades):
    """fix 4 (F4): {arm_id: summarize(that arm's grades)}; arms are never pooled here."""
    by = {}
    for g in grades:
        a = g.get("arm_id")
        a = a if (a is None or isinstance(a, str)) else repr(a)   # a malformed line's arm_id
        by.setdefault(a, []).append(g)
    return {a: summarize(gs) for a, gs in sorted(by.items(), key=lambda kv: str(kv[0]))}


def summarize_arm_draw_pairs(grades):
    """fix 4 (F4): a total across arms, labelled for what it counts: one observation per
    (arm, draw) pair, NOT per draw. Not a counted one-draw-per-observation result."""
    sm = summarize(grades)
    sm["unit"] = "arm-draw pairs"
    sm["arms"] = sorted({str(g.get("arm_id")) for g in grades})
    sm["note"] = ("one observation per (arm, draw) pair; not a per-draw hit rate; the counted "
                  "summary is the primary arm's")
    return sm


def miss_streak(grades, arm_id):
    """fix 4 (F8): the consecutive-miss count, in draw order, from one arm's grades (the latest
    grade per ledger line, as grade_sealed_ledger 'current'). Only GRADED_HIT / GRADED_MISS count;
    PENDING, ABSTAINED, SUPERSEDED, ERROR_* are skipped (not misses, not hits). Counting back from
    the latest counted draw: +1 per miss until the first hit. Returns {"consecutive_misses",
    "counted", "hits", "last_counted_target"}; derived from the durable grades only, so a crash
    after a grade write, a restart, or several new draws in one release give the same count."""
    rows = [g for g in counted_view(grades)            # B133 fix round 1: one outcome per key
            if g.get("arm_id") == arm_id and g.get("state") in IN_HIT_RATE]

    def tk(g):
        t = g.get("target") or {}
        return time_order_key((t.get("date") or "", t.get("session")))
    rows.sort(key=tk)
    streak = 0
    for g in reversed(rows):
        if g["state"] == GRADED_HIT:
            break
        streak += 1
    last = (rows[-1].get("target") or {}) if rows else None
    return {"consecutive_misses": streak, "counted": len(rows),
            "hits": sum(1 for g in rows if g["state"] == GRADED_HIT),
            "last_counted_target": ({"date": last.get("date"), "session": last.get("session")}
                                    if last else None)}
