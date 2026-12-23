"""B183 refit (s538a), item 2: every reader of the sealed ledger, the receipts file and the floor log
(the outcome-known log) on main after B133 (34caccf), given an approved setup header.

CPU only, synthetic files only, no network, no GPU. Nothing here measures hit rate.

For each reader two questions are asked:
  header-only file        reads the same as the same file without the header (0 bytes)?
  header + records        reads the same as the records without the header (ledger and receipts
                          lines one physical line later, as the 7:28 PM ruling keeps them)?

Readers that already answer "same" are pinned by ordinary tests here (B133's new seal-file reader and
the floor-log readers), or by tests/test_b183_ledger_header.py (read_ledger, read_receipts,
grade_sealed_ledger and Chapter 13, bind_stream, the pre-seal boundary, seal_class, the loop).

Readers that answer "different" are findings. Each has a strict xfail test and is NOT fixed here:
  K4 part 1, scripts/outcome_known_backfill.py: _ledger_targets, _has_receipts and _read_floor_log
  read a header line as a malformed record. Its hook for the header, _is_known_empty (:149-151), is a
  stub that says "Part 2 supplies the approved header contract (B176 and B183)".

Run: pytest tests/test_b183_reader_survey.py
"""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import pool_contract as PC  # noqa: E402
from scripts import outcome_known_backfill as K4  # noqa: E402

HDR = b'{"format_version":1,"created_by":"outcome-known-setup","created_utc":"2026-12-19T00:00:00Z"}\n'
TARGETS = (("2025-06-11", "midday"), ("2025-06-11", "evening"), ("2025-06-12", "midday"))


def _record(day, session):
    return PC.build_pool_record(
        arm_id="b183-survey", settings={}, dataset_sha256="a" * 64,
        history_rows=[{"date": "2025-06-10", "session": "midday", "draw": 827}],
        target_date=day, target_session=session, pool=[827], k_requested=1,
        generated_at_utc="2025-06-10T23:00:00Z")


def _sealed(d, *, ledger_hdr, receipts_hdr, n=len(TARGETS)):
    """A ledger dir with n sealed, receipted records, each file started with the header or not."""
    d.mkdir(parents=True, exist_ok=True)
    lp = d / "sealed_pools.jsonl"
    rp = PC.receipts_path(lp)
    if ledger_hdr:
        lp.write_bytes(HDR)
    if receipts_hdr:
        rp.write_bytes(HDR)
    for t in TARGETS[:n]:
        PC.append_sealed(lp, [_record(*t)], _now=lambda: "2025-06-10T23:30:00.000000Z")
    return lp, rp


def _codes(damage):
    return sorted(x["code"] for x in damage)


def _shift(rc, k):
    return {(ln - k, ls): du for (ln, ls), du in rc.items()}


# ----------------------------------------------------------------- B133: _read_seal_files ----------

@pytest.mark.parametrize("ledger,receipts", [
    ("header", "missing"), ("header", "header"), ("missing", "header"), ("header", "zero")])
def test_S01_seal_files_header_only_is_empty(tmp_path, ledger, receipts):
    """B133's file-level damage check sees a header-only file as it sees a 0-byte one."""
    out = {}
    for side, start in (("hdr", HDR), ("plain", b"")):
        d = tmp_path / side
        d.mkdir()
        lp, rp = d / "sealed_pools.jsonl", PC.receipts_path(d / "sealed_pools.jsonl")
        if ledger == "header":
            lp.write_bytes(start)
        if receipts == "header":
            rp.write_bytes(start)
        elif receipts == "zero":
            rp.write_bytes(b"")
        entries, rc, damage = PC._read_seal_files(lp, rp, [])
        out[side] = (entries, rc, _codes(damage))
    assert out["hdr"] == out["plain"] == ([], {}, [])


@pytest.mark.parametrize("lost", [False, True], ids=["receipts-kept", "receipts-lost"])
def test_S02_seal_files_header_plus_records(tmp_path, lost):
    """Header + records: the same objects, the same receipts and the same damage codes as the records
    alone, every ledger line one later. A lost receipts file is RECEIPTS_FILE_LOST in both."""
    a_lp, a_rp = _sealed(tmp_path / "plain", ledger_hdr=False, receipts_hdr=False)
    b_lp, b_rp = _sealed(tmp_path / "hdr", ledger_hdr=True, receipts_hdr=True)
    if lost:
        a_rp.unlink()
        b_rp.unlink()
    a = PC._read_seal_files(a_lp, a_rp, [])
    b = PC._read_seal_files(b_lp, b_rp, [])
    assert [(n + 1, s, o, e) for n, s, o, e in a[0]] == b[0]
    assert _shift(b[1], 1) == a[1]
    assert _codes(a[2]) == _codes(b[2]) == (["RECEIPTS_FILE_LOST"] if lost else [])


def test_S03_seal_files_receipt_on_header_line_is_damage(tmp_path):
    """A receipt naming physical line 1 (the header) names bytes the ledger does not hold as a
    record: RECEIPT_NAMES_OTHER_BYTES, as for any receipt whose line is not a record."""
    lp, rp = _sealed(tmp_path / "hdr", ledger_hdr=True, receipts_hdr=True, n=1)
    with open(rp, "ab") as f:
        f.write((json.dumps({"schema": PC.SCHEMA_SEAL_RECEIPT, "ledger_line": 1,
                             "line_sha256": PC.sha256_bytes(HDR[:-1]),
                             "durable_utc": "2025-06-10T23:31:00.000000Z"}) + "\n").encode())
    assert "RECEIPT_NAMES_OTHER_BYTES" in _codes(PC._read_seal_files(lp, rp, [])[2])


# ----------------------------------------------------------------- floor log (outcome-known log) ---

def _known_lines():
    return b"".join((json.dumps(PC.outcome_known_line(d, s, f"{d}T00:00:00Z")) + "\n").encode()
                    for d, s in TARGETS)


@pytest.mark.parametrize("body", [b"", None], ids=["header-only", "header-plus-lines"])
def test_S04_floor_log_readers(tmp_path, body):
    """OutcomeKnown (Chapter 13, K3, K4) and open_intake_intents read a header line as no entry."""
    rest = _known_lines() if body is None else body
    a, b = tmp_path / "plain.jsonl", tmp_path / "hdr.jsonl"
    a.write_bytes(rest)
    b.write_bytes(HDR + rest)
    ka, kb = PC.OutcomeKnown(str(a)), PC.OutcomeKnown(str(b))
    assert (ka.first, ka.error) == (kb.first, kb.error)
    assert kb.error is None
    assert PC.open_intake_intents(a) == PC.open_intake_intents(b)


def test_S05_floor_log_intake_after_header(tmp_path):
    """outcome_known_intake (K3 stage_release:323, make_loop_workspace:499) on a header-only log
    writes the same known lines as on a 0-byte log, and keeps the header on line 1."""
    keys = [("2025-06-11", "midday")]
    res = {}
    for side, start in (("plain", b""), ("hdr", HDR)):
        p = tmp_path / f"{side}.jsonl"
        p.write_bytes(start)
        info, _payload = PC.outcome_known_intake(
            p, lambda: (keys, None), source="practice:b183-survey",
            _now=lambda: "2025-06-11T20:00:00.000000Z")
        res[side] = (info.get("keys_written"), PC.OutcomeKnown(str(p)).first)
        if side == "hdr":
            assert p.read_bytes().startswith(HDR)
    assert res["plain"] == res["hdr"]


# ----------------------------------------------------------------- K4 part 1: findings (xfail) ----

def _k4_refuses(fn, path):
    try:
        return ("ok", fn(path))
    except K4.Refusal as e:
        return ("refused", e.code)


def test_S06_k4_header_only_same_as_zero_byte(tmp_path):
    """Today K4 refuses a 0-byte ledger, receipts file or floor log as unknown, and a header-only one
    the same way. Measured here, not ruled: B176 decides what K4 does with a header-only file."""
    for fn in (K4._ledger_targets, K4._has_receipts, K4._read_floor_log):
        z, h = tmp_path / f"{fn.__name__}_zero", tmp_path / f"{fn.__name__}_hdr"
        z.write_bytes(b"")
        h.write_bytes(HDR)
        assert _k4_refuses(fn, z) == _k4_refuses(fn, h) == ("refused", K4.ERROR_BACKLOG_STATE_UNKNOWN)


@pytest.mark.xfail(strict=True, reason="FINDING (s538a item 2): K4 _ledger_targets reads the header "
                   "as a malformed record (scripts/outcome_known_backfill.py:132-146, stub :149-151); "
                   "B176's to fix, not B183's")
def test_S07_k4_ledger_header_plus_records(tmp_path):
    a_lp, _ = _sealed(tmp_path / "plain", ledger_hdr=False, receipts_hdr=False)
    b_lp, _ = _sealed(tmp_path / "hdr", ledger_hdr=True, receipts_hdr=False)
    assert _k4_refuses(K4._ledger_targets, a_lp)[0] == "ok"
    assert _k4_refuses(K4._ledger_targets, b_lp) == _k4_refuses(K4._ledger_targets, a_lp)


@pytest.mark.xfail(strict=True, reason="FINDING (s538a item 2): K4 _has_receipts reads the header as a "
                   "malformed receipt (scripts/outcome_known_backfill.py:181-195); B176's to fix")
def test_S08_k4_receipts_header_plus_receipts(tmp_path):
    _, a_rp = _sealed(tmp_path / "plain", ledger_hdr=False, receipts_hdr=False)
    _, b_rp = _sealed(tmp_path / "hdr", ledger_hdr=False, receipts_hdr=True)
    assert _k4_refuses(K4._has_receipts, a_rp) == ("ok", True)
    assert _k4_refuses(K4._has_receipts, b_rp) == ("ok", True)


@pytest.mark.xfail(strict=True, reason="FINDING (s538a item 2): K4 _read_floor_log reads the header as "
                   "a malformed floor-log line (scripts/outcome_known_backfill.py:198-215); B176's to fix")
def test_S09_k4_floor_log_header_plus_lines(tmp_path):
    a, b = tmp_path / "plain.jsonl", tmp_path / "hdr.jsonl"
    a.write_bytes(_known_lines())
    b.write_bytes(HDR + _known_lines())
    ra, rb = _k4_refuses(K4._read_floor_log, a), _k4_refuses(K4._read_floor_log, b)
    assert ra[0] == "ok"
    assert rb[0] == "ok" and rb[1].first == ra[1].first
