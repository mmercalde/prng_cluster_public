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
  PENDING                    the target is not yet in the grading version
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
import json
import os
import re
import sys
from datetime import datetime, timezone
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
STATES = (GRADED_HIT, GRADED_MISS, PENDING, ABSTAINED, ERROR_MISSING, ERROR_MALFORMED,
          ERROR_VALUE, ERROR_STALE, ERROR_NOT_FROZEN, SUPERSEDED, ERROR_SEAL_UNPROVEN,
          ERROR_TARGET_MISMATCH)
IN_HIT_RATE = (GRADED_HIT, GRADED_MISS)
# A record with one of these grades is never graded again (any later grading version).
# PENDING and every other ERROR_* (ERROR_SEAL_UNPROVEN included) are graded again on each NEW
# grading version; the same version twice adds nothing (key: ledger line + line sha256 +
# grading dataset sha256). ERROR_TARGET_MISMATCH is final: once the grading version holds a
# draw before the target that the producer did not have, every later version (a superset)
# holds it too.
FINAL_STATES = (GRADED_HIT, GRADED_MISS, ABSTAINED, SUPERSEDED, ERROR_MALFORMED, ERROR_VALUE,
                ERROR_NOT_FROZEN, ERROR_TARGET_MISMATCH)
GRADE_MODES = ("live", "replay")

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


def next_draw_key(key):
    """(fix 1, B2) The draw slot after `key` on the two-session schedule: midday -> the same
    date's evening; evening -> the next date's midday. Step 6 uses it to refuse a declared target
    that does not follow its history. The grader does not use it: it checks the target against
    the grading version's own draws (_target_follows)."""
    if key is None:
        return None
    d, s = key
    if s == "midday":
        return (d, "evening")
    nd = datetime.strptime(d, "%Y-%m-%d").date().toordinal() + 1
    return (datetime.fromordinal(nd).strftime("%Y-%m-%d"), "midday")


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


def read_ledger(path):
    """[(lineno, line_sha256, obj_or_None, parse_error_or_None)]. A missing file is []. Blank
    lines and bad JSON are kept as entries (graded ERROR_MALFORMED), not skipped.
    fix 4 (F2): the last line without a final newline is returned with error OPEN_TAIL whatever it
    holds (a complete JSON object too): it is never a record, never graded and claims nothing."""
    p = Path(path)
    if not p.is_file():
        return []
    closed, tail = _jsonl_closed_lines(p)
    out = []
    for lineno, line in closed + ([tail] if tail else []):
        lsha = sha256_bytes(line)
        if tail is not None and lineno == tail[0]:
            out.append((lineno, lsha, None, OPEN_TAIL))
            continue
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


def _grade_one(record, gidx, identity, prod_rows, prod_idx_cache, mode, publications=None,
               sealed_utc=None, outcome_known=None):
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
        seal_t = max(sealed, gen)
        if seal_t >= pub:
            return _grade(ERROR_NOT_FROZEN, "the durable seal time is not before the grading "
                          "version's published_utc", record, identity, **base)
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
    return _grade_one(record, _RowIndex(grading_rows), grading_identity, producer_rows, {}, mode,
                      publications, sealed_utc, outcome_known)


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
                 seal_times=None, outcome_known=None, pinned_first=None):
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
    wins over the ledger order, so no repair can move it. outcome_known: see grade_record."""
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
            else:
                first_for_key = first == lineno
                dsha = obj.get("dataset_sha256")
                dsha = dsha if isinstance(dsha, str) else None   # fix 2: never a dict key if unhashable
                if dsha not in prod_cache:
                    prod_cache[dsha] = producer_rows_for(dsha) if isinstance(dsha, str) else None
                g = _grade_one(obj, gidx, grading_identity, prod_cache[dsha], idx_cache, mode,
                               publications, seal_times.get(lineno), outcome_known)
        g["ledger_line"] = lineno
        g["line_sha256"] = lsha
        g["first_for_key"] = first_for_key
        out.append(g)
    for aid in (list(arms) if arms is not None else seen_arms) or [None]:
        for (d, s) in due_targets:
            if (aid, d, s) not in first_line:
                g = _grade(ERROR_MISSING, "no sealed record for a target that was due",
                           {"arm_id": aid, "target": {"date": d, "session": s}}, grading_identity)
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


def grade_sealed_ledger(ledger_path, grades_path, grading_identity, grading_rows, *,
                        search_dirs=(), due_targets=(), arms=None, publications=None,
                        write=True, outcome_known=None, receipts=None):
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
    decision per (arm, target) recorded in the grade file is pinned (F2)."""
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
        existing, torn = _read_grades_ex(grades_path)
        done_keys = {tuple(g["grade_key"]) for g in existing if isinstance(g.get("grade_key"), list)}
        final_lines = {(g.get("ledger_line"), g.get("line_sha256")) for g in existing
                       if g.get("state") in FINAL_STATES and g.get("ledger_line") is not None}
        pinned = {}
        for g in existing:
            if g.get("first_for_key") is True and g.get("ledger_line") is not None:
                t = g.get("target") or {}
                k = (g.get("arm_id"), t.get("date"), t.get("session"))
                try:
                    hash(k)
                except TypeError:
                    continue
                pinned.setdefault(k, g["ledger_line"])
        rpath = receipts_path(ledger_path) if receipts is None else Path(receipts)
        seal_lock = file_lock(ledger_path) if (write and Path(ledger_path).is_file()) \
            else contextlib.nullcontext()
        with seal_lock:
            entries = read_ledger(ledger_path)
            rc = read_receipts(rpath)
        seal_times = {}
        for lineno, lsha, _obj, _err in entries:
            if (lineno, lsha) in rc:
                seal_times[lineno] = rc[(lineno, lsha)]
        open_tail = next((e[0] for e in entries if e[3] == OPEN_TAIL), None)
        todo = {e[0] for e in entries if (e[0], e[1]) not in final_lines}
        grades = grade_ledger(entries, grading_rows, grading_identity, producer_rows_for,
                              due_targets=due_targets, arms=arms, grade_lines=todo,
                              publications=publications, seal_times=seal_times,
                              outcome_known=outcome_known, pinned_first=pinned)
        new = []
        tail_closed = None
        stamp = utc_now_z()
        for g in grades:
            k = grade_key(g)
            if k in done_keys:
                continue
            g["grade_key"] = list(k)
            g["graded_at_utc"] = stamp
            new.append(g)
            done_keys.add(k)
        if write:
            if torn is not None:
                _close_torn_line(grades_path, torn, stamp)
            else:
                # fix 5 (attack-3 B1): a last line the reader took as a whole grade but with no
                # final newline is ended first, so the grades below never glue onto it
                tail_closed = _end_whole_grade_tail(grades_path)
            if new:
                append_records(grades_path, new)
    latest = {}
    for g in existing + new:
        lk = (("line", g.get("ledger_line"), g.get("line_sha256")) if g.get("ledger_line") is not None
              else ("missing", g.get("arm_id"), (g.get("target") or {}).get("date"),
                    (g.get("target") or {}).get("session")))
        latest[lk] = g
    return {"new": new, "current": list(latest.values()), "written": bool(write),
            "torn_grade_line": torn, "ledger_open_tail": open_tail,
            "grade_tail_closed": tail_closed}


def summarize(grades):
    """Counts by state; hit rate over GRADED_* only, with the k/1000 baseline sum."""
    counts = {s: 0 for s in STATES}
    hits = graded = 0
    expected = 0.0
    for g in grades:
        counts[g["state"]] = counts.get(g["state"], 0) + 1
        if g["state"] in IN_HIT_RATE:
            graded += 1
            hits += 1 if g["state"] == GRADED_HIT else 0
            expected += g["baseline_p"]
    return {"counts": counts, "graded": graded, "hits": hits, "expected_hits": expected}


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
    rows = [g for g in grades if g.get("arm_id") == arm_id and g.get("state") in IN_HIT_RATE]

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
