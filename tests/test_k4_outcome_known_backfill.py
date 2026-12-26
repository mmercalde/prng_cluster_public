"""Synthetic proof for G-K4-STOPS, G-K4 no values and G-K6 backfill floor.

Pending (part 2): closing lines, retained evidence when seal files are gone,
the rest of G-BACKLOG-HANDOFF (including open exit 5 and both closing lines),
notice persistence on unknown state, and the release that follows a refusal.
The floor-log mark is pending (part 2); release independence belongs to U3.
"""

import builtins
import fcntl
import hashlib
import io
import json
import os
import select
import stat
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pool_contract as PC
from scripts import outcome_known_backfill as K4

FRONTIER = "2025-06-10"
FIRST = "2025-06-11"
END = "2025-06-12"
NEXT = "2025-06-13"
UTC_TOMORROW = "2025-06-14"
NOW = datetime(2025, 6, 14, 2, 30, tzinfo=timezone.utc)
SYNTHETIC_VALUE = 827
SETUP_HEADER = (b'{"format_version":1,"created_by":"outcome-known-setup",'
                b'"created_utc":"2025-06-10T23:00:00Z"}\n')
TORN_PREFIX = b'{"schema":"interrupted'
RECOVERED_TAIL = TORN_PREFIX + PC.TORN_CLOSER
FLOOR_START = RECOVERED_TAIL + (json.dumps(
    PC.outcome_known_line(FRONTIER, "midday", f"{FRONTIER}T00:00:00Z")
) + "\n").encode("ascii")


def _row(day, session, draw=SYNTHETIC_VALUE):
    return {"date": day, "session": session, "draw": draw}


def _publish(directory, rows, stamp, predecessor=None):
    body = json.dumps(rows).encode()
    digest = PC.sha256_bytes(body)
    compact = datetime.fromisoformat(stamp[:-1]).strftime("%Y%m%dT%H%M%S%f")
    version = f"daily3-{compact}Z-{digest[:12]}"
    (directory / f"{version}.json").write_bytes(body)
    return {"manifest_schema_version": 1, "version_id": version, "filename": f"{version}.json",
            "sha256": digest, "size_bytes": len(body), "record_count": len(rows),
            "first_draw": dict(zip(("date", "session"), PC.draw_key(rows[0]))),
            "last_draw": dict(zip(("date", "session"), PC.draw_key(rows[-1]))),
            "published_utc": stamp, "dataset_lineage_id": "k4-synthetic-L001",
            "predecessor_sha256": predecessor, "notes": {}}


def _pointer(path, rows):
    manifest = _publish(path.parent, rows, "2025-06-10T23:30:00Z")
    path.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture
def stream(tmp_path):
    root = tmp_path / "synthetic"
    predictions = root / "predictions"
    predictions.mkdir(parents=True)
    ledger = predictions / "sealed_pools.jsonl"
    receipts = PC.receipts_path(ledger)
    log = predictions / "outcome_known.jsonl"
    lock = PC.lock_path(ledger)
    for path in (ledger, receipts, lock):
        path.write_bytes(SETUP_HEADER)
    log.write_bytes(FLOOR_START)
    pointer = root / "daily3_current.json"
    _pointer(pointer, [_row(FRONTIER, "midday")])
    return SimpleNamespace(root=root, pointer=pointer, ledger=ledger, receipts=receipts,
                           log=log, lock=lock)


def _args(stream, end=END):
    return ["--root", str(stream.root), "--to-date", end, "--sealed-ledger", str(stream.ledger)]


def _run(stream, end=END, *, write=True, extra=()):
    return K4.main(_args(stream, end) + (["--write"] if write else []) + list(extra),
                   clock=lambda: NOW)


def _hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def _refuse(stream, capsys, code, subject, *, end=END, extra=()):
    before = _hashes(stream.root)
    assert _run(stream, end, extra=extra) == 2, f"Expected refusal {code}"
    assert _hashes(stream.root) == before, "Refusal changed the fixture"
    out, err = capsys.readouterr()
    assert not out
    assert err.startswith(code + " ") and subject in err
    assert err.count("\n") == 1 and err.rstrip().endswith(".")


def _record(target, generated="2025-06-11T00:30:00Z", *, rows=None, identity=None):
    rows = [_row(FRONTIER, "midday")] if rows is None else rows
    return PC.build_pool_record(
        arm_id="k4-synthetic", settings={}, dataset_sha256=identity["sha256"] if identity else "a" * 64,
        history_rows=rows, target_date=target, target_session="midday",
        pool=[SYNTHETIC_VALUE], k_requested=1, generated_at_utc=generated,
    )


@pytest.mark.parametrize("end", [NEXT, UTC_TOMORROW], ids=["today-in-Pacific", "future"])
def test_refuses_today_or_future(stream, capsys, end):
    _refuse(stream, capsys, "K4_END_NOT_PAST", "--to-date", end=end)


def test_yesterday_in_pacific_is_accepted(stream, capsys):
    assert _run(stream, END, write=False) == 0
    assert "count=4" in capsys.readouterr().out


@pytest.mark.parametrize("end", ["2025-06-12T12:00:00Z", "20250612", "2025-6-12", "2025-02-30"])
def test_refuses_end_inside_date_or_invalid_date(stream, capsys, end):
    _refuse(stream, capsys, "K4_END_NOT_WHOLE_DATE", "--to-date", end=end)


@pytest.mark.parametrize("target", [END, FIRST], ids=["on-target", "after-target"])
def test_refuses_end_reaching_ledger_target(stream, capsys, target):
    PC.append_records(stream.ledger, [_record(target)])
    _refuse(stream, capsys, "K4_END_AT_OR_AFTER_SEAL", stream.ledger.name)


def test_end_before_unreceipted_target_is_allowed(stream, capsys):
    PC.append_records(stream.ledger, [_record(NEXT)])
    assert _run(stream) == 0
    assert "count=4" in capsys.readouterr().out


@pytest.mark.parametrize("durable", ["2025-06-11T01:00:00Z", "2025-06-14T01:00:00Z"],
                         ids=["receipt", "late-receipt"])
def test_refuses_any_receipt_even_for_later_target(stream, capsys, durable):
    PC.append_sealed(stream.ledger, [_record(NEXT)], _now=lambda: durable)
    _refuse(stream, capsys, "BACKLOG_CLOSED", stream.receipts.name)


@pytest.mark.parametrize("member", ["ledger", "receipts", "log", "pointer"])
@pytest.mark.parametrize("damage", ["missing", "unreadable", "malformed", "wrong-type"])
def test_refuses_unknown_input(stream, capsys, monkeypatch, member, damage):
    path = getattr(stream, member)
    if damage == "missing":
        path.unlink()
    elif damage == "malformed":
        path.write_bytes(b'{broken-json-with-private-content\n')
    elif damage == "wrong-type":
        path.unlink()
        path.mkdir()
    else:
        real_open = Path.open

        def deny_input(file, *args, **kwargs):
            if file == path:
                raise PermissionError("private OS detail")
            return real_open(file, *args, **kwargs)

        # Snapshot first, then scope the injected read failure to K4.
        before = _hashes(stream.root)
        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", deny_input)
            status = _run(stream)
        assert status == 2
        assert _hashes(stream.root) == before
        out, err = capsys.readouterr()
        code = "K4_FRONTIER_UNKNOWN" if member == "pointer" else "ERROR_BACKLOG_STATE_UNKNOWN"
        assert not out and err.startswith(code) and path.name in err
        assert "private OS detail" not in err and err.count("\n") == 1
        return
    code = "K4_FRONTIER_UNKNOWN" if member == "pointer" else "ERROR_BACKLOG_STATE_UNKNOWN"
    _refuse(stream, capsys, code, path.name)


def test_missing_receipts_with_ledger_lines(stream, capsys):
    PC.append_records(stream.ledger, [_record(NEXT)])
    stream.receipts.unlink()
    _refuse(stream, capsys, "ERROR_BACKLOG_STATE_UNKNOWN", stream.receipts.name)


@pytest.mark.parametrize("member,body", [
    ("ledger", b'{"target":{"date":"2025-06-13","session":"midday"}}\n'),
    ("receipts", b'{"schema":"tfm.e2e.pool_seal_receipt.v1"}\n'),
    ("log", b'{"schema":"tfm.e2e.outcome_known.v1","session":"midday"}\n'),
    ("log", b'{"schema":"tfm.e2e.outcome_known.v1","date":"2025-06-11","session":"midday",'
            b'"known_utc":"2025-06-11T00:00:00Z"}'),
    ("pointer", b'{"last_draw":{"date":"2025-06-31","session":"midday"}}'),
])
def test_refuses_semantically_bad_or_torn_input(stream, capsys, member, body):
    path = getattr(stream, member)
    path.write_bytes(body)
    code = "K4_FRONTIER_UNKNOWN" if member == "pointer" else "ERROR_BACKLOG_STATE_UNKNOWN"
    _refuse(stream, capsys, code, path.name)


@pytest.mark.parametrize("member", ["ledger", "receipts", "log"])
@pytest.mark.parametrize("body", [
    PC.TORN_CLOSER,
    b'{"schema":"interrupted\n' + PC.TORN_CLOSER,
    b'  ' + PC.TORN_CLOSER,
    TORN_PREFIX + PC.TORN_CLOSER.replace(b"CLOSED", b"CLOSE"),
    TORN_PREFIX + PC.TORN_CLOSER.replace(b"\n", b"\r\n"),
    RECOVERED_TAIL + b'{"broken"\n',
], ids=["standalone", "following-line", "indented", "near-match", "crlf", "other-malformed"])
def test_refuses_misplaced_or_inexact_torn_closer(stream, capsys, member, body):
    path = getattr(stream, member)
    path.write_bytes(body)
    subject = "closed torn seal line" if member != "log" and body.startswith(RECOVERED_TAIL) else path.name
    _refuse(stream, capsys, "ERROR_BACKLOG_STATE_UNKNOWN", subject)


@pytest.mark.parametrize("member", ["ledger", "receipts", "log"])
@pytest.mark.parametrize("body", [
    SETUP_HEADER + SETUP_HEADER,
    SETUP_HEADER.replace(b"06-10", b"06-31"),
    SETUP_HEADER.replace(b"\n", b"\r\n"),
    SETUP_HEADER.rstrip(b"\n"),
    SETUP_HEADER + b'{"broken"\n',
    SETUP_HEADER + b"{}",
    SETUP_HEADER + RECOVERED_TAIL,
], ids=["duplicate", "invalid-date", "crlf", "missing-lf", "bad-row", "open-tail", "torn-only"])
def test_refuses_damaged_header_or_remainder(stream, capsys, member, body):
    stream.log.write_bytes(SETUP_HEADER)
    assert _run(stream, write=False) == 0
    capsys.readouterr()
    path = getattr(stream, member)
    path.write_bytes(body)
    subject = "closed torn seal line" if member != "log" and body.endswith(RECOVERED_TAIL) else path.name
    _refuse(stream, capsys, "ERROR_BACKLOG_STATE_UNKNOWN", subject)


def test_refuses_header_after_valid_floor_row(stream, capsys):
    stream.log.write_bytes(SETUP_HEADER + FLOOR_START)
    assert _run(stream, write=False) == 0
    capsys.readouterr()
    stream.log.write_bytes(FLOOR_START.removeprefix(RECOVERED_TAIL) + SETUP_HEADER)
    _refuse(stream, capsys, "ERROR_BACKLOG_STATE_UNKNOWN", stream.log.name)


def test_refuses_missing_lock_without_creating_it(stream, capsys):
    stream.lock.unlink()
    _refuse(stream, capsys, "ERROR_BACKLOG_STATE_UNKNOWN", stream.lock.name)


def test_floor_reader_error_stops_before_calling_writer(stream, capsys, monkeypatch):
    reader = PC.OutcomeKnown
    reader_calls = []
    writer_calls = []

    def fail_first_read(path):
        reader_calls.append(path)
        if len(reader_calls) == 1:
            return SimpleNamespace(error="private reader detail", known=lambda key: None)
        return reader(path)

    writer = PC.append_outcome_known

    def track_writer(*args, **kwargs):
        writer_calls.append(args[1])
        return writer(*args, **kwargs)

    monkeypatch.setattr(PC, "OutcomeKnown", fail_first_read)
    monkeypatch.setattr(PC, "append_outcome_known", track_writer)
    _refuse(stream, capsys, "ERROR_BACKLOG_STATE_UNKNOWN", stream.log.name)
    assert reader_calls == [stream.log]
    assert not writer_calls


@pytest.mark.parametrize("frontier_sessions", [("evening", "midday"), ("midday",)],
                         ids=["both-stored", "one-stored"])
def test_frontier_date_is_excluded_and_floor_is_ordered(stream, frontier_sessions, capsys):
    _pointer(stream.pointer, [_row(FRONTIER, session) for session in frontier_sessions])
    before = _hashes(stream.root)
    assert _run(stream, write=False) == 0
    assert _hashes(stream.root) == before
    summary = f"count=4 first={FIRST} midday last={END} evening"
    assert summary in capsys.readouterr().out
    assert _run(stream, extra=["--run-id", "fixture-run"]) == 0
    assert summary in capsys.readouterr().out
    rows = [json.loads(line) for line in stream.log.read_bytes()[len(FLOOR_START):].splitlines()]
    assert [(row["date"], row["session"]) for row in rows] == [
        (FIRST, "midday"), (FIRST, "evening"), (END, "midday"), (END, "evening"),
    ]
    assert all(row["known_utc"] == f"{row['date']}T00:00:00Z" for row in rows)
    assert all(row["source"] == "backfill_floor" and row["run_id"] == "fixture-run" for row in rows)
    before = _hashes(stream.root)
    assert _run(stream) == 0
    assert "count=0" in capsys.readouterr().out
    assert _hashes(stream.root) == before


@pytest.mark.parametrize("with_known_key", [False, True], ids=["header-only", "with-known-key"])
def test_cli_defaults_to_dry_run_and_reports_only_new_keys(stream, with_known_key):
    stream.log.write_bytes(SETUP_HEADER)
    expected = [(FIRST, "midday"), (FIRST, "evening"), (END, "midday"), (END, "evening")]
    if with_known_key:
        PC.append_outcome_known(stream.log, expected[:1], "2025-06-11T01:00:00Z",
                                source="intake", run_id="fixture-intake")
    pending = expected[1:] if with_known_key else expected
    start = stream.log.read_bytes()
    before = _hashes(stream.root)
    cmd = [sys.executable, "-B", "-m", "scripts.outcome_known_backfill", *_args(stream)]
    result = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    summary = f"count={len(pending)} first={' '.join(pending[0])} last={END} evening"
    assert f"DRY RUN {summary}" in result.stdout
    assert _hashes(stream.root) == before

    result = subprocess.run(cmd + ["--write", "--run-id", "fixture-run"], cwd=REPO,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    assert f"WRITE {summary}" in result.stdout
    written = stream.log.read_bytes()
    assert written.startswith(start)
    rows = [json.loads(line) for line in written[len(start):].splitlines()]
    assert [(row["date"], row["session"]) for row in rows] == pending
    assert all(row["source"] == "backfill_floor" and row["run_id"] == "fixture-run" for row in rows)
    assert stream.ledger.read_bytes() == stream.receipts.read_bytes() == stream.lock.read_bytes() == SETUP_HEADER


def test_no_floor_if_end_does_not_follow_frontier(stream, capsys):
    before = _hashes(stream.root)
    assert _run(stream, end=FRONTIER) == 0
    assert "count=0" in capsys.readouterr().out
    assert _hashes(stream.root) == before


def _tree_snapshot(root):
    snapshot = {}
    for path in (root, *root.rglob("*")):
        info = path.lstat()
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if stat.S_ISREG(info.st_mode) else None
        target = os.readlink(path) if stat.S_ISLNK(info.st_mode) else None
        snapshot[path.relative_to(root)] = (
            info.st_mode, info.st_size, info.st_mtime_ns, info.st_ino, info.st_nlink, digest, target,
        )
    return snapshot


def _assert_limit_refusal(stream, capsys, *, write, code, reason):
    before = _tree_snapshot(stream.root.parent)
    assert _run(stream, write=write) == 2
    assert capsys.readouterr() == ("", f"{code} {reason}\n")
    assert _tree_snapshot(stream.root.parent) == before


@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
@pytest.mark.parametrize("days", [400, 401], ids=["at-limit", "over-limit"])
def test_date_cap_uses_whole_dates(stream, capsys, write, days):
    frontier = (date.fromisoformat(END) - timedelta(days=days)).isoformat()
    _pointer(stream.pointer, [_row(frontier, "midday")])
    if days == 401:
        _assert_limit_refusal(stream, capsys, write=write, code="K4_DATE_LIMIT_EXCEEDED",
                              reason="The requested date range exceeds the K4 date limit.")
    else:
        assert _run(stream, write=write) == 0
        # The fixture already holds one midday key inside the interval.
        assert f"count={days * 2 - 1} " in capsys.readouterr().out


@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_date_cap_reads_registered_setting(stream, capsys, monkeypatch, tmp_path, write):
    settings = json.loads(K4._SETTINGS_PATH.read_text(encoding="utf-8"))
    assert settings["max_backfill_dates"] == {"default": 400, "min": 1, "max": 400}
    settings["max_backfill_dates"]["default"] = 1
    updated = tmp_path / "settings.json"
    updated.write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setattr(K4, "_SETTINGS_PATH", updated)
    _assert_limit_refusal(stream, capsys, write=write, code="K4_DATE_LIMIT_EXCEEDED",
                          reason="The requested date range exceeds the K4 date limit.")


@pytest.mark.parametrize("value", [0, 401, True], ids=["below-min", "above-max", "boolean"])
@pytest.mark.parametrize("write", [False, True], ids=["dry", "write"])
def test_date_cap_invalid_setting_refuses(stream, capsys, monkeypatch, tmp_path, value, write):
    settings = json.loads(K4._SETTINGS_PATH.read_text(encoding="utf-8"))
    settings["max_backfill_dates"]["default"] = value
    updated = tmp_path / "settings.json"
    updated.write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setattr(K4, "_SETTINGS_PATH", updated)
    _assert_limit_refusal(stream, capsys, write=write, code="K4_INVALID_ARGUMENT",
                          reason="The registered K4 date limit is invalid.")


def test_retry_makes_visible_lines_durable(stream, capsys, monkeypatch):
    fsync = PC.os.fsync
    with monkeypatch.context() as patch:
        def fail_fsync(fd):
            raise OSError("synthetic EIO")

        patch.setattr(PC.os, "fsync", fail_fsync)
        assert _run(stream) == 1
    assert "K4_WRITE_FAILED" in capsys.readouterr().err
    assert len(stream.log.read_bytes()[len(FLOOR_START):].splitlines()) == 2
    synced = []

    def track_file_sync(path):
        synced.append(path)
        with path.open("rb") as handle:
            fsync(handle.fileno())

    monkeypatch.setattr(PC, "_fsync_file_strict", track_file_sync)
    assert _run(stream) == 0
    assert synced == [stream.log]
    assert len(stream.log.read_bytes()[len(FLOOR_START):].splitlines()) == 4
    assert f"count=2 first={END} midday" in capsys.readouterr().out


def test_k4_opens_only_contract_data_and_writes_no_values(stream, capsys, monkeypatch):
    stream.log.write_bytes(SETUP_HEADER)
    PC.append_records(stream.ledger, [_record(NEXT)])
    allowed = {stream.pointer, stream.log, stream.ledger, stream.receipts}
    locks = {stream.lock, PC.lock_path(stream.log)}
    seen = set()

    def guard(opener, infrastructure=()):
        def checked(file, *args, **kwargs):
            path = Path(os.fsdecode(file))
            assert path in allowed or path in infrastructure, "K4 opened an unexpected path"
            if path in allowed:
                seen.add(path)
            return opener(file, *args, **kwargs)
        return checked

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", guard(builtins.open))
        patch.setattr(io, "open", guard(io.open))
        patch.setattr(Path, "open", guard(Path.open, {K4._SETTINGS_PATH}))
        patch.setattr(os, "open", guard(os.open, locks | {stream.log.parent}))
        assert _run(stream) == 0

    assert seen == allowed
    out, err = capsys.readouterr()
    raw = stream.log.read_bytes()[len(SETUP_HEADER):].decode("ascii")
    for channel in (out, err, raw):
        if str(SYNTHETIC_VALUE) in channel:
            pytest.fail("A fixture value leaked", pytrace=False)
    allowed_fields = {"schema", "date", "session", "known_utc", "source", "run_id"}
    if any(not json.loads(line).keys() <= allowed_fields for line in raw.splitlines()):
        pytest.fail("An outcome-known row carried an unexpected field", pytrace=False)


def _grade_after_k4(stream, day, seal, publication):
    path = stream.root / "synthetic_publications"
    path.mkdir()
    history = [_row(FRONTIER, "midday")]
    if day == NEXT:
        history.extend([_row(END, "evening"), _row(END, "midday")])
    producer = _publish(path, history, "2025-06-10T23:30:00Z")
    record = _record(day, generated=seal, rows=history, identity=producer)
    receipt, = PC.append_sealed(stream.ledger, [record], _now=lambda: seal)
    grading = history + [_row(day, "midday")]
    identity = _publish(path, grading, publication, predecessor=producer["sha256"])
    return PC.grade_record(record, grading, identity, history,
                           publications=PC.Publications([path]), sealed_utc=receipt["durable_utc"],
                           outcome_known=PC.OutcomeKnown(stream.log))


def test_late_first_backlog_seal_is_final(stream):
    assert _run(stream) == 0
    grade = _grade_after_k4(stream, FIRST, "2025-06-14T02:00:00Z", "2025-06-14T04:00:00Z")
    assert grade["state"] == PC.ERROR_NOT_FROZEN
    assert grade["state"] in PC.FINAL_STATES


def test_day_after_last_floor_grades_normally(stream):
    assert _run(stream) == 0
    known = "2025-06-13T20:00:00Z"
    PC.append_outcome_known(stream.log, [(NEXT, "midday")], known,
                            source="synthetic_intake", run_id="next-day")
    grade = _grade_after_k4(stream, NEXT, "2025-06-13T09:00:00Z", "2025-06-13T21:00:00Z")
    assert grade["state"] in (PC.GRADED_HIT, PC.GRADED_MISS)
    assert grade["outcome_known_utc"] == "2025-06-13T20:00:00.000000Z"


def test_ledger_lock_blocks_real_sealer_through_all_writes(stream, monkeypatch):
    # Start the competing append_sealed at the first K4 state check. Its flock wrapper
    # reports a nonblocking probe before calling the ordinary blocking flock.
    child_code = """
import fcntl
import json
import sys
import pool_contract as pc

real_flock = fcntl.flock

def observed_flock(fd, operation):
    if operation == fcntl.LOCK_EX:
        try:
            real_flock(fd, operation | fcntl.LOCK_NB)
        except BlockingIOError:
            print("blocked", flush=True)
        else:
            print("acquired early", flush=True)
    return real_flock(fd, operation)

fcntl.flock = observed_flock
pc.append_sealed(sys.argv[1], [json.loads(sys.argv[2])])
print("done", flush=True)
"""
    child = None
    writes = []
    writer = PC.append_outcome_known

    def closing_line(root):
        nonlocal child
        child = subprocess.Popen(
            [sys.executable, "-B", "-c", child_code, str(stream.ledger), json.dumps(_record(NEXT))],
            cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        ready, _, _ = select.select([child.stdout], [], [], 10)
        assert ready and child.stdout.readline().strip() == "blocked"
        return "absent"

    def checked_writer(*args, **kwargs):
        result = writer(*args, **kwargs)
        assert child.poll() is None
        assert stream.ledger.read_bytes() == SETUP_HEADER
        assert stream.receipts.read_bytes() == SETUP_HEADER
        # Probe independently after each durable K1 write as well.
        with stream.lock.open("rb") as lock:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        writes.extend(result)
        return result

    monkeypatch.setattr(K4, "_closing_line_state", closing_line)
    monkeypatch.setattr(PC, "append_outcome_known", checked_writer)
    try:
        assert _run(stream) == 0
        assert len(writes) == 4
        assert child.communicate(timeout=10) == ("done\n", "")
        assert child.returncode == 0
        assert len(PC.read_receipts(stream.receipts)) == 1
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.communicate(timeout=10)


@pytest.fixture
def completed_setup(stream):
    from utils.outcome_known_setup_state import publish_initial_files

    for path in (stream.ledger, stream.receipts, stream.log, stream.lock):
        path.unlink()
    publish_initial_files(stream.root, "k4-synthetic", revision="a" * 40,
                          owner_reference="synthetic operator", now=NOW)
    return stream


@pytest.mark.parametrize("members", ["ledger", "receipts", "log", "lock", "all"])
@pytest.mark.parametrize("damage", ["missing", "empty", "short"])
def test_setup_record_names_each_damaged_member(completed_setup, capsys, members, damage):
    stream = completed_setup
    names = ("ledger", "receipts", "log", "lock") if members == "all" else (members,)
    paths = [getattr(stream, name) for name in names]
    for path in paths:
        if damage == "missing":
            path.unlink()
        else:
            path.write_bytes(b"" if damage == "empty" else path.read_bytes()[:-1])
    before = _hashes(stream.root)
    assert _run(stream) == 2
    err = capsys.readouterr().err
    assert err.startswith(K4.ERROR_BACKLOG_STATE_UNKNOWN)
    for path in paths:
        assert f"{path.name} ({damage})" in err
    assert _hashes(stream.root) == before


def test_setup_record_accepts_later_rows(completed_setup, capsys):
    stream = completed_setup
    PC.append_records(stream.ledger, [_record(NEXT)])
    PC.append_outcome_known(stream.log, [(FIRST, "midday")], f"{FIRST}T00:00:00Z",
                            source="backfill_floor", run_id="synthetic")
    assert _run(stream, write=False) == 0
    assert "count=3" in capsys.readouterr().out
    PC.append_sealed(stream.ledger, [_record(NEXT)])
    _refuse(stream, capsys, K4.BACKLOG_CLOSED, "contains a seal receipt")


@pytest.mark.parametrize("record_removed", [False, True])
def test_setup_record_refuses_unfinished_publication(completed_setup, capsys, record_removed):
    predictions = completed_setup.log.parent
    record = predictions / "outcome_known_setup.json"
    if record_removed:
        record.unlink()
    else:
        (predictions / "outcome_known_setup.pending.json").hardlink_to(record)
    _refuse(completed_setup, capsys, K4.ERROR_BACKLOG_STATE_UNKNOWN,
            "outcome_known_setup")


def test_item19_starts_without_site_packages(stream):
    stream.log.write_bytes(SETUP_HEADER)
    before = _hashes(stream.root)
    for script, args in (
        ("outcome_known_backfill.py", _args(stream)),
        ("outcome_known_setup.py", [str(stream.root), "Synthetic Operator"]),
    ):
        command = [str(REPO / "scripts" / script), *args]
        normal = subprocess.run([sys.executable, *command], capture_output=True, check=False)
        plain = subprocess.run(["/usr/bin/python3", "-S", *command],
                               capture_output=True, check=False)
        assert normal.returncode == (0 if script == "outcome_known_backfill.py" else 2)
        assert (plain.returncode, plain.stdout, plain.stderr) == (
            normal.returncode, normal.stdout, normal.stderr)
        assert _hashes(stream.root) == before
