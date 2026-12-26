"""Package A synthetic evidence and K4 entry-point checks."""

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import count, product

import pytest

import pool_contract as PC
from scripts import outcome_known_backfill as K4
from utils import owner_notice as ON

HEADER = b'{"format_version":1,"created_by":"outcome-known-setup","created_utc":"2025-06-10T00:00:00Z"}\n'
TARGET = ("2025-06-13", "midday")
EARLY = "2025-06-13T01:00:00Z"
CLOSE = "2025-06-13T02:00:00Z"


def line(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"


@pytest.fixture
def evidence(tmp_path):
    root = tmp_path / "local"
    paths = K4.stream_paths(root)
    ledger = paths["known"].with_name("sealed_pools.jsonl")
    ledger.parent.mkdir(parents=True)
    binding = PC.FirstSealBinding("practice-local", "practice", root, "synthetic-lineage")
    context = PC.FirstSealContext(binding, {TARGET: CLOSE}, enabled=True)
    snapshot = dict(ledger=HEADER, receipts=HEADER, floor=HEADER)
    return context, snapshot, paths, ledger


def attempt(context, rc, *, end=EARLY, conflict=False, arms=("primary",)):
    argv = ["prediction_generator.py", "--sealed-ledger",
            str(context.binding.workspace / "predictions/sealed_pools.jsonl")]
    digest = PC.sha256_bytes(line(argv).rstrip(b"\n"))
    common = dict(schema="tfm.loop.child.v1", key="child")
    events = [
        dict(common, event="intent", kind="step", step=6, argv=argv, argv_sha256=digest,
             parent_pid=1, time_utc="2025-06-13T00:00:00Z"),
        dict(common, event="started", pid=2, pgid=2, start="1",
             time_utc="2025-06-13T00:01:00Z"),
    ]
    if rc is not None:
        events.append(dict(common, event="ended", rc=rc, time_utc=end))
    if conflict:
        events.append(dict(events[-1], rc=5))
    return PC.FirstSealAttempt(context.binding, "cycle-1", TARGET, arms, "child",
                               digest, b"".join(map(line, events)))


def sealed(context, *, durable=EARLY, abstain=False, arm="primary", ledger_line=2,
           target=TARGET, generated="2025-06-13T00:10:00Z"):
    record = PC.build_pool_record(
        arm_id=arm, settings={}, dataset_sha256="a" * 64, history_rows=[],
        target_date=target[0], target_session=target[1], pool=[] if abstain else [123],
        abstain=abstain, abstain_reason="synthetic" if abstain else None, k_requested=1,
        generated_at_utc=generated,
        extra={"first_seal_binding": context.binding.identity()},
    )
    raw = line(record)
    receipt = dict(schema=PC.SCHEMA_SEAL_RECEIPT, ledger_line=ledger_line,
                   line_sha256=PC.sha256_bytes(raw[:-1]),
                   record_sha256=record["record_sha256"], durable_utc=durable)
    return HEADER + raw, HEADER + line(receipt), receipt


@pytest.mark.parametrize("rc,end,conflict,expected", [
    (0, EARLY, False, ("closed", "damaged")),
    (3, EARLY, False, ("closed", "damaged")),
    (5, EARLY, False, ("open", "interrupted")),
    (5, "2025-06-13T03:00:00Z", False, ("open", "interrupted")),
    (0, CLOSE, False, ("unknown", "first_seal_unknown")),
    (3, EARLY, True, ("unknown", "first_seal_unknown")),
    (None, EARLY, False, ("unknown", "first_seal_unknown")),
    (1, EARLY, False, ("unknown", "first_seal_unknown")),
])
def test_exit_matrix(evidence, rc, end, conflict, expected):
    ctx, snapshot, _, _ = evidence
    result = PC.classify_first_seal(ctx, **dict(snapshot, ledger=HEADER + b'{"cut"'),
                                    attempt=attempt(ctx, rc, end=end, conflict=conflict))
    assert (result.backlog, result.finding) == expected
    assert result.target == TARGET and result.arm is None


@pytest.mark.parametrize("durable,abstain,expected", [
    (EARLY, False, ("closed", "proved")),
    (EARLY, True, ("closed", "proved")),
    (CLOSE, False, ("closed", "late")),
])
def test_receipt_cutoff(evidence, durable, abstain, expected):
    ctx, snapshot, _, _ = evidence
    ledger, receipts, _ = sealed(ctx, durable=durable, abstain=abstain)
    result = PC.classify_first_seal(ctx, **dict(snapshot, ledger=ledger, receipts=receipts))
    assert (result.backlog, result.finding) == expected


def test_foreign_binding(evidence):
    ctx, snapshot, _, _ = evidence
    foreign = replace(ctx, binding=replace(ctx.binding, lineage="other-lineage"))
    ledger, receipts, _ = sealed(foreign)
    assert PC.classify_first_seal(
        ctx, **dict(snapshot, ledger=ledger, receipts=receipts),
        attempt=attempt(ctx, 5),
    ).backlog == "unknown"
    result = PC.classify_first_seal(ctx, **snapshot, attempt=attempt(foreign, 0))
    assert (result.backlog, result.faults) == ("unknown", ("attempt_binding_mismatch",))


@pytest.mark.parametrize("name,raw", [("ledger", b""), ("receipts", HEADER + b"{}\n"),
                                       ("floor", HEADER + HEADER), ("floor", None)])
def test_initialized_files(evidence, name, raw):
    ctx, snapshot, _, _ = evidence
    assert PC.classify_first_seal(ctx, **snapshot, attempt=attempt(ctx, 5)).backlog == "open"
    result = PC.classify_first_seal(ctx, **dict(snapshot, **{name: raw}), attempt=attempt(ctx, 5))
    assert result.backlog == "unknown" and name in result.faults


def test_k4_activation_boundary(evidence, capsys, monkeypatch):
    ctx, snapshot, paths, ledger = evidence
    ledger.write_bytes(snapshot["ledger"])
    PC.receipts_path(ledger).write_bytes(snapshot["receipts"])
    paths["known"].write_bytes(snapshot["floor"])
    PC.lock_path(ledger).touch()
    monkeypatch.setattr(K4, "_frontier_date", lambda *_, **__: datetime(2025, 6, 11).date())
    args = ["--root", str(ctx.binding.workspace), "--to-date", "2025-06-12",
            "--sealed-ledger", str(ledger)]
    clock = lambda: datetime(2025, 6, 14, tzinfo=timezone.utc)
    assert K4.main(args, clock=clock) == 0
    assert "DRY RUN count=2" in capsys.readouterr().out
    assert K4.main(args, clock=clock, first_seal_context=ctx) == 2
    assert "attempt reader is missing" in capsys.readouterr().err
    assert K4.main(args, clock=clock, first_seal_context=ctx,
                   first_seal_attempt=lambda: attempt(ctx, 5)) == 0
    assert "DRY RUN count=2" in capsys.readouterr().out
    ledger.write_bytes(HEADER + b'{"cut"')
    assert K4.main(args, clock=clock, first_seal_context=ctx,
                   first_seal_attempt=lambda: attempt(ctx, 5)) == 0
    assert K4.main(args, clock=clock, first_seal_context=ctx,
                   first_seal_attempt=lambda: attempt(ctx, 0)) == 2
    assert capsys.readouterr().err.startswith("BACKLOG_CLOSED ")
    assert paths["known"].read_bytes() == HEADER


def test_unreceipted_local_pool(evidence):
    ctx, snapshot, _, _ = evidence
    ledger, _, _ = sealed(ctx)
    result = PC.classify_first_seal(ctx, **dict(snapshot, ledger=ledger))
    assert (result.backlog, result.finding, result.target, result.arm) == (
        "unknown", "first_seal_unknown", TARGET, "primary")


def test_floor_timing_and_partial_batch(evidence):
    ctx, snapshot, _, _ = evidence
    ledger, receipts, _ = sealed(ctx)
    floor = HEADER + line(PC.outcome_known_line(*TARGET, EARLY))
    result = PC.classify_first_seal(ctx, **dict(snapshot, ledger=ledger, receipts=receipts,
                                               floor=floor))
    assert (result.backlog, result.finding) == ("closed", "late")
    result = PC.classify_first_seal(ctx, **dict(snapshot, ledger=ledger + b'{"cut"',
                                               receipts=receipts), attempt=attempt(ctx, 5))
    assert result.backlog == "closed" and result.finding == "proved"


@pytest.mark.parametrize("primary_durable", [None, CLOSE, "2025-06-13T01:30:00Z"])
def test_first_receipted_arm_closes_batch(evidence, primary_durable):
    ctx, snapshot, _, _ = evidence
    primary, _, primary_receipt = sealed(ctx, durable=primary_durable)
    secondary, receipts, _ = sealed(ctx, arm="secondary", ledger_line=3, abstain=True)
    if primary_durable is not None:
        receipts += line(primary_receipt)
    result = PC.classify_first_seal(
        ctx, **dict(snapshot, ledger=primary + secondary[len(HEADER):], receipts=receipts),
        attempt=attempt(ctx, 5, arms=("primary", "secondary")),
    )
    assert (result.backlog, result.finding, result.target, result.arm, result.evidence) == (
        "closed", "proved", TARGET, "secondary", "receipt")


@pytest.mark.parametrize("has_receipt", [True, False])
@pytest.mark.parametrize("error", [OSError, KeyError])
def test_k4_unreadable_cycle_reference(evidence, capsys, has_receipt, error):
    ctx, snapshot, paths, ledger = evidence
    if has_receipt:
        pool_bytes, receipt_bytes, _ = sealed(ctx, abstain=True)
        snapshot.update(ledger=pool_bytes, receipts=receipt_bytes)
    ledger.write_bytes(snapshot["ledger"])
    PC.receipts_path(ledger).write_bytes(snapshot["receipts"])
    paths["known"].write_bytes(snapshot["floor"])
    PC.lock_path(ledger).touch()

    def unreadable_cycle():
        raise error("synthetic read failure")

    args = ["--root", str(ctx.binding.workspace), "--to-date", "2025-06-12",
            "--sealed-ledger", str(ledger)]
    clock = lambda: datetime(2025, 6, 14, tzinfo=timezone.utc)
    assert K4.main(args, clock=clock, first_seal_context=ctx,
                   first_seal_attempt=unreadable_cycle) == 2
    refusal = "BACKLOG_CLOSED " if has_receipt else "ERROR_BACKLOG_STATE_UNKNOWN "
    assert capsys.readouterr().err.startswith(refusal)
    assert paths["known"].read_bytes() == HEADER


def test_k4_requires_cutoff_and_keeps_target_bound(evidence, capsys, monkeypatch):
    ctx, snapshot, paths, ledger = evidence
    ledger.write_bytes(HEADER + b'{"cut"')
    PC.receipts_path(ledger).write_bytes(snapshot["receipts"])
    paths["known"].write_bytes(snapshot["floor"])
    PC.lock_path(ledger).touch()
    monkeypatch.setattr(K4, "_frontier_date", lambda *_, **__: datetime(2025, 6, 11).date())
    args = ["--root", str(ctx.binding.workspace), "--to-date", TARGET[0],
            "--sealed-ledger", str(ledger)]
    clock = lambda: datetime(2025, 6, 15, tzinfo=timezone.utc)
    reader = lambda: attempt(ctx, 5)
    assert K4.main(args, clock=clock, first_seal_context=ctx, first_seal_attempt=reader) == 2
    assert capsys.readouterr().err.startswith("K4_END_AT_OR_AFTER_SEAL ")
    assert K4.main(args, clock=clock, first_seal_context=ctx) == 2
    assert capsys.readouterr().err.startswith("ERROR_BACKLOG_STATE_UNKNOWN ")
    missing = PC.FirstSealContext(ctx.binding, {}, enabled=True)
    assert K4.main(args, clock=clock, first_seal_context=missing, first_seal_attempt=reader) == 2
    assert capsys.readouterr().err.startswith("ERROR_BACKLOG_STATE_UNKNOWN ")


NEXT = ("2025-06-13", "evening")


@pytest.mark.parametrize("target,arm", [(NEXT, "primary"), (TARGET, "other")])
@pytest.mark.parametrize("tail", [b"", b'{"cut"'])
def test_other_unreceipted_pool_stays_unknown(evidence, target, arm, tail):
    ctx, snapshot, _, _ = evidence
    ledger, _, _ = sealed(ctx, target=target, arm=arm)
    result = PC.classify_first_seal(ctx, **dict(snapshot, ledger=ledger + tail),
                                    attempt=attempt(ctx, 5))
    assert (result.backlog, result.finding, result.target, result.arm) == (
        "unknown", "first_seal_unknown", target, arm)


def test_successful_retry(evidence):
    ctx, snapshot, _, _ = evidence
    interrupted = attempt(ctx, 5)
    retry = attempt(ctx, 0).journal.replace(b'"child"', b'"retry"')
    ledger, _, _ = sealed(ctx)
    result = PC.classify_first_seal(
        ctx, **dict(snapshot, ledger=ledger),
        attempt=replace(interrupted, journal=interrupted.journal + retry),
    )
    assert (result.backlog, result.finding, result.target) == ("closed", "damaged", TARGET)


def test_surviving_receipt_takes_priority(evidence):
    ctx, snapshot, _, _ = evidence
    ledger, _, _ = sealed(ctx)
    next_ledger, receipts, _ = sealed(ctx, target=NEXT, ledger_line=3)
    result = PC.classify_first_seal(
        replace(ctx, entry_close={TARGET: CLOSE, NEXT: CLOSE}),
        **dict(snapshot, ledger=ledger + next_ledger[len(HEADER):], receipts=receipts),
        attempt=attempt(ctx, 0),
    )
    assert (result.finding, result.target, result.evidence) == ("proved", NEXT, "receipt")


@pytest.mark.parametrize("rc,floor,finding", [
    (0, b"", "backlog_unreadable"),
    (5, b"", "backlog_unreadable"),
    (None, b"", "backlog_unreadable"),
    (0, HEADER + b"{}\n", "backlog_unreadable"),
    (0, HEADER + line(PC.outcome_known_line(*TARGET, EARLY)), "late"),
    (5, HEADER + line(PC.outcome_known_line(*TARGET, EARLY)), "late"),
])
def test_present_receipt_is_never_damaged(evidence, rc, floor, finding):
    ctx, snapshot, _, _ = evidence
    ledger, receipts, _ = sealed(ctx)
    result = PC.classify_first_seal(
        ctx, **dict(snapshot, ledger=ledger, receipts=receipts, floor=floor),
        attempt=attempt(ctx, rc),
    )
    assert (result.backlog, result.finding, result.target) == ("closed", finding, TARGET)


@pytest.mark.parametrize("entry_close", [{}, {NEXT: CLOSE}])
def test_receipt_without_target_close(evidence, entry_close):
    ctx, snapshot, _, _ = evidence
    ledger, receipts, _ = sealed(ctx)
    result = PC.classify_first_seal(replace(ctx, entry_close=entry_close),
                                    **dict(snapshot, ledger=ledger, receipts=receipts))
    assert (result.backlog, result.finding, result.target) == (
        "closed", "missing_entry_close", TARGET)


@pytest.mark.parametrize("case", ["repeat", "earlier_duplicate", "clock_rollback", "build_late"])
def test_grader_receipt_rules(evidence, case):
    ctx, snapshot, _, _ = evidence
    generated = CLOSE if case == "build_late" else EARLY
    stamp = "2025-06-13T00:59:59Z" if case in ("clock_rollback", "build_late") else EARLY
    ledger, receipts, receipt = sealed(ctx, durable=stamp, generated=generated)
    if case == "repeat":
        receipts += line(receipt)
    if case == "earlier_duplicate":
        receipts = HEADER + line(dict(receipt, durable_utc=CLOSE)) + line(receipt)
    result = PC.classify_first_seal(ctx, **dict(snapshot, ledger=ledger, receipts=receipts),
                                    attempt=attempt(ctx, 5))
    expected = "late" if case == "build_late" else "proved"
    assert (result.backlog, result.finding, result.faults) == ("closed", expected, ())


def test_receipt_other_bytes(evidence):
    ctx, snapshot, _, _ = evidence
    ledger, _, receipt = sealed(ctx)
    receipt["line_sha256"] = "f" * 64
    result = PC.classify_first_seal(ctx, **dict(snapshot, ledger=ledger,
                                               receipts=HEADER + line(receipt)),
                                    attempt=attempt(ctx, 0))
    assert (result.backlog, result.finding, result.faults) == ("closed", "damaged", ("receipts",))


@pytest.mark.parametrize("change", [
    lambda raw: raw.replace(EARLY.encode(), b"2025-06-13T00:00:30Z"),
    lambda raw: raw.replace(b'"argv_sha256":"', b'"argv_sha256":"0'),
    lambda raw: raw + b'{"cut"',
    lambda raw: raw.replace(b'"step":6', b'"step":5'),
])
def test_invalid_attempt_journal(evidence, change):
    ctx, snapshot, _, _ = evidence
    first = attempt(ctx, 5)
    result = PC.classify_first_seal(ctx, **snapshot,
                                    attempt=replace(first, journal=change(first.journal)))
    assert (result.backlog, result.finding) == ("unknown", "first_seal_unknown")


def test_exit_five_with_cut_receipt(evidence):
    ctx, snapshot, _, _ = evidence
    ledger, receipts, _ = sealed(ctx)
    result = PC.classify_first_seal(ctx, **dict(snapshot, ledger=ledger, receipts=receipts[:-1]),
                                    attempt=attempt(ctx, 5))
    assert (result.backlog, result.finding, result.faults) == (
        "open", "interrupted", ())


@pytest.mark.parametrize("case,diagnostic", [
    ("missing", "attempt reader is missing"),
    ("missing_reference", "attempt binding is missing"),
    ("foreign", "attempt binding contradicts"),
    ("unreceipted", "ERROR_BACKLOG_STATE_UNKNOWN"),
    ("unreceipted_no_reader", "attempt reader is missing"),
    ("unknown_end", "ERROR_BACKLOG_STATE_UNKNOWN"),
    ("missing_stream", "stream binding is invalid"),
    ("missing_attempt_binding", "attempt binding is missing"),
    ("role", "stream binding is invalid"),
    ("lineage", "K4_FRONTIER_UNKNOWN"),
    ("integer", "enabled must be a boolean"),
    ("string", "enabled must be a boolean"),
])
def test_k4_refuses_write(evidence, capsys, case, diagnostic):
    from tests.test_k4_outcome_known_backfill import _pointer, _row

    ctx, snapshot, paths, ledger = evidence
    _pointer(paths["current"], [_row("2025-06-11", "midday")])
    pointer = json.loads(paths["current"].read_text())
    ctx = replace(ctx, binding=replace(ctx.binding, lineage=pointer["dataset_lineage_id"]))
    reader = lambda: attempt(ctx, 5)
    if case in ("missing", "unreceipted_no_reader"):
        reader = None
    if case == "missing_reference":
        reader = lambda: {}
    if case == "foreign":
        foreign = replace(ctx, binding=replace(ctx.binding, lineage="other-lineage"))
        reader = lambda: attempt(foreign, 0)
    if case.startswith("unreceipted"):
        snapshot["ledger"], _, _ = sealed(ctx, target=NEXT)
    if case == "unknown_end":
        reader = lambda: attempt(ctx, None)
    if case == "missing_stream":
        ctx = replace(ctx, binding=None)
    if case == "missing_attempt_binding":
        reader = lambda: replace(attempt(ctx, 5), binding=None)
    if case == "role":
        ctx = replace(ctx, binding=replace(ctx.binding, role="live"))
    if case == "lineage":
        ctx = replace(ctx, binding=replace(ctx.binding, lineage="other-lineage"))
    if case in ("integer", "string"):
        ctx = replace(ctx, enabled=1 if case == "integer" else "true")
    ledger.write_bytes(snapshot["ledger"])
    PC.receipts_path(ledger).write_bytes(snapshot["receipts"])
    paths["known"].write_bytes(snapshot["floor"])
    PC.lock_path(ledger).touch()
    args = ["--root", str(paths["root"]), "--to-date", "2025-06-12",
            "--sealed-ledger", str(ledger), "--write"]
    assert K4.main(args, clock=lambda: datetime(2025, 6, 14, tzinfo=timezone.utc),
                   first_seal_context=ctx, first_seal_attempt=reader) == 2
    assert diagnostic in capsys.readouterr().err
    assert paths["known"].read_bytes() == HEADER


@pytest.mark.parametrize("method", ["hardlink_to", "symlink_to"])
def test_snapshot_rejects_link(evidence, method):
    _, _, _, ledger = evidence
    ledger.write_bytes(HEADER)
    alias = ledger.with_name("alias")
    getattr(alias, method)(ledger)
    assert K4._seal_snapshot_file(alias) == b""


def journal_child(ctx, rc, name, *, end=EARLY, launch_failed=False, other_argv=False):
    rows = [json.loads(raw) for raw in attempt(ctx, rc, end=end).journal.splitlines()]
    if launch_failed:
        rows = [rows[0], dict(rows[1], event="launch_failed", error_type="OSError")]
        for field in ("pid", "pgid", "start"):
            del rows[1][field]
    if other_argv:
        rows[0]["argv"].append("--other-setting")
        rows[0]["argv_sha256"] = PC.sha256_bytes(line(rows[0]["argv"])[:-1])
    return b"".join(line(dict(row, key=name)) for row in rows)


@pytest.fixture
def k4_write(evidence, capsys, monkeypatch):
    _, _, paths, ledger = evidence
    monkeypatch.setattr(K4, "_frontier_date", lambda *_, **__: datetime(2025, 6, 11).date())

    def run(ctx, snapshot, reader, *, to_date="2025-06-12"):
        for key, path in (("ledger", ledger), ("receipts", PC.receipts_path(ledger)),
                          ("floor", paths["known"])):
            if snapshot[key] is not None:
                path.write_bytes(snapshot[key])
        PC.lock_path(ledger).touch()
        args = ["--root", str(paths["root"]), "--to-date", to_date,
                "--sealed-ledger", str(ledger), "--write"]
        code = K4.main(args, clock=lambda: datetime(2025, 6, 14, 12, tzinfo=timezone.utc),
                       first_seal_context=ctx, first_seal_attempt=reader)
        floor = paths["known"]
        return code, capsys.readouterr(), floor.read_bytes() if floor.is_file() else None

    return run


@pytest.mark.parametrize("rc,end,other_argv,finding", [
    (0, EARLY, False, "damaged"),
    (3, EARLY, False, "damaged"),
    (1, EARLY, False, "first_seal_unknown"),
    (None, EARLY, False, "first_seal_unknown"),
    (0, CLOSE, False, "first_seal_unknown"),
    (5, "2025-06-13T03:00:00Z", False, "interrupted"),
    (0, EARLY, True, "damaged"),
])
@pytest.mark.parametrize("pool_state", ["missing", "cut", "whole"])
def test_retry_end_applies_with_or_without_pool(evidence, k4_write, rc, end, other_argv,
                                                finding, pool_state):
    ctx, snapshot, _, _ = evidence
    first = attempt(ctx, 5)
    retry = journal_child(ctx, rc, "retry", end=end, other_argv=other_argv)
    ref = replace(first, journal=first.journal + retry)
    pool, _, _ = sealed(ctx)
    snapshot["ledger"] = {"missing": HEADER, "cut": pool[:-10], "whole": pool}[pool_state]
    decision = PC.classify_first_seal(ctx, **snapshot, attempt=ref)
    assert (decision.backlog, decision.finding) == (
        {"interrupted": "open", "damaged": "closed"}.get(finding, "unknown"), finding)
    code, output, floor = k4_write(ctx, snapshot, lambda: ref)
    if finding == "interrupted":
        assert code == 0 and floor != HEADER
    else:
        assert (code, floor) == (2, HEADER)
        refusal = K4.BACKLOG_CLOSED if finding == "damaged" else K4.ERROR_BACKLOG_STATE_UNKNOWN
        assert output.err.startswith(refusal + " ")


def test_completed_child_before_reference(evidence):
    ctx, snapshot, _, _ = evidence
    first = attempt(ctx, 5)
    ref = replace(first, journal=journal_child(ctx, 0, "earlier") + first.journal)
    decision = PC.classify_first_seal(ctx, **snapshot, attempt=ref)
    assert (decision.backlog, decision.finding, decision.target) == (
        "closed", "damaged", TARGET)


@pytest.mark.parametrize("children,target,arm,expected", [
    (1, TARGET, "primary", "unknown"),
    (2, TARGET, "primary", "open"),
    (2, NEXT, "primary", "unknown"),
    (2, TARGET, "other", "unknown"),
])
def test_pool_lines_fit_recorded_children(evidence, k4_write, children, target, arm, expected):
    ctx, snapshot, _, _ = evidence
    first = attempt(ctx, 5)
    ref = first if children == 1 else replace(
        first, journal=first.journal + journal_child(ctx, 5, "retry"))
    pool, _, _ = sealed(ctx)
    second, _, _ = sealed(ctx, target=target, arm=arm, generated=EARLY)
    snapshot["ledger"] = pool + second[len(HEADER):]
    assert PC.classify_first_seal(ctx, **snapshot, attempt=ref).backlog == expected
    code, _, floor = k4_write(ctx, snapshot, lambda: ref)
    assert (code, floor != HEADER) == ((0, True) if expected == "open" else (2, False))


@pytest.mark.parametrize("retry,expected", [(None, "open"), (5, "open"), (1, "unknown")])
def test_launch_failed_is_not_an_attempt(evidence, retry, expected):
    ctx, snapshot, _, _ = evidence
    first = attempt(ctx, 5)
    journal = journal_child(ctx, None, "child", launch_failed=True)
    if retry is not None:
        journal += journal_child(ctx, retry, "retry")
    ref = replace(first, journal=journal)
    assert PC.classify_first_seal(ctx, **snapshot, attempt=ref).backlog == expected


@pytest.mark.parametrize("file,raw", [
    (None, None), ("ledger", b"{"), ("ledger", b"{}\n"),
    ("receipts", b"{"), ("receipts", b"{}\n"), ("ledger", b""), ("floor", b""),
])
def test_working_reader_reports_no_attempt(evidence, k4_write, file, raw):
    ctx, snapshot, _, _ = evidence
    if file is not None:
        snapshot[file] = snapshot[file] + raw if raw else raw
    expected = "open" if file is None else "unknown"
    assert PC.classify_first_seal(ctx, **snapshot, attempt=None).backlog == expected
    assert PC.classify_first_seal(ctx, **snapshot).backlog == "unknown"
    code, output, floor = k4_write(ctx, snapshot, lambda: None)
    if file is None:
        assert code == 0 and floor != HEADER
    else:
        assert (code, floor) == (2, snapshot["floor"])
        assert output.err.startswith(K4.ERROR_BACKLOG_STATE_UNKNOWN + " ")
        assert K4._owner_notice_preview() in output.err


@pytest.mark.parametrize("header,bound", [(False, True), (True, False), (False, False)])
def test_legacy_receipt_is_proved(evidence, header, bound):
    ctx, snapshot, _, _ = evidence
    pool, _, receipt = sealed(ctx)
    if not bound:
        pool = HEADER + line(PC.build_pool_record(
            arm_id="primary", settings={}, dataset_sha256="a" * 64, history_rows=[],
            target_date=TARGET[0], target_session=TARGET[1], pool=[123],
            k_requested=1, generated_at_utc=EARLY,
        ))
        receipt.update(line_sha256=PC.sha256_bytes(pool[len(HEADER):-1]),
                       record_sha256=json.loads(pool[len(HEADER):])["record_sha256"])
    if not header:
        pool = pool[len(HEADER):]
        receipt["ledger_line"] = 1
    snapshot.update(ledger=pool, receipts=(HEADER if header else b"") + line(receipt))
    decision = PC.classify_first_seal(ctx, **snapshot, attempt=attempt(ctx, 0))
    assert (decision.finding, decision.target, decision.evidence) == ("proved", TARGET, "receipt")


@pytest.mark.parametrize("change", [
    (b'"start":"1"', b'"start":null'), (b'"pid":2', b'"pid":0'),
    (b'"pgid":2', b'"pgid":false'), (b'"parent_pid":1', b'"parent_pid":0'),
    (b'"--sealed-ledger"', b'"--changed-ledger"'),
    (b"2025-06-13T00:01:00Z", b"2025-06-12T23:59:00Z"),
])
def test_child_identity_and_clock(evidence, change):
    ctx, snapshot, _, _ = evidence
    first = attempt(ctx, 5)
    ref = replace(first, journal=first.journal.replace(*change))
    decision = PC.classify_first_seal(ctx, **snapshot, attempt=ref)
    assert (decision.backlog, decision.finding) == ("unknown", "first_seal_unknown")


def test_reference_digest_must_match_the_child(evidence):
    ctx, snapshot, _, _ = evidence
    ref = replace(attempt(ctx, 5), argv_sha256="b" * 64)
    choice = PC.classify_first_seal(ctx, **snapshot, attempt=ref)
    assert (choice.backlog, choice.finding) == ("unknown", "first_seal_unknown")


def test_receipt_record_digest(evidence):
    ctx, snapshot, _, _ = evidence
    pool, _, receipt = sealed(ctx)
    snapshot.update(ledger=pool, receipts=HEADER + line(dict(receipt, record_sha256="f" * 64)))
    decision = PC.classify_first_seal(ctx, **snapshot, attempt=attempt(ctx, 0))
    assert (decision.finding, decision.faults) == ("damaged", ("receipts",))


@pytest.mark.parametrize("case,diagnostic", [
    ("arms", "attempt arms"), ("journal", "attempt journal"),
    ("context", "context"), ("workspace", "stream binding is invalid"),
    ("stream_id", "stream binding is invalid"), ("lineage", "stream binding is invalid"),
    ("unknown", "ERROR_BACKLOG_STATE_UNKNOWN"),
    (TypeError, "cycle reference cannot be read"),
    (AttributeError, "cycle reference cannot be read"),
    (IndexError, "cycle reference cannot be read"),
    (ValueError, "cycle reference cannot be read"),
])
def test_k4_refuses_bad_inputs_and_unknown_snapshot(evidence, k4_write, case, diagnostic):
    ctx, snapshot, paths, _ = evidence
    ref = attempt(ctx, 5)
    if case == "arms":
        ref = replace(ref, arms=None)
    elif case == "journal":
        ref = replace(ref, journal=ref.journal.decode())
    elif case == "context":
        ctx = {"enabled": True}
    elif case in ("workspace", "stream_id", "lineage"):
        value = paths["root"] / "other" if case == "workspace" else ""
        binding = replace(ctx.binding, **{case: value})
        ctx, ref = replace(ctx, binding=binding), replace(ref, binding=binding)
    elif case == "unknown":
        snapshot["receipts"] += b'{"cut"'
        assert PC.classify_first_seal(ctx, **snapshot, attempt=ref).backlog == "unknown"

    def read():
        if isinstance(case, type):
            raise case("synthetic failure")
        return ref

    code, output, floor = k4_write(ctx, snapshot, read)
    assert code == 2 and diagnostic in output.err and floor == HEADER


def test_choose_first_timely_receipt_after_late_receipt(evidence):
    ctx, snapshot, _, _ = evidence
    pool, receipts, _ = sealed(ctx, durable=CLOSE)
    second, second_receipts, _ = sealed(ctx, arm="secondary", ledger_line=3)
    snapshot.update(ledger=pool + second[len(HEADER):],
                    receipts=receipts + second_receipts[len(HEADER):])
    decision = PC.classify_first_seal(ctx, **snapshot)
    assert (decision.finding, decision.arm) == ("proved", "secondary")


@pytest.mark.parametrize("fault", ["distinct_count", "duplicate_key"])
def test_receipt_requires_valid_pool_and_receipt_rows(evidence, fault):
    ctx, snapshot, _, _ = evidence
    pool, receipts, receipt = sealed(ctx)
    if fault == "distinct_count":
        row = json.loads(pool[len(HEADER):])
        row["k_distinct"] = 2
        row["record_sha256"] = PC.record_sha256(row)
        raw = line(row)
        pool = HEADER + raw
        receipts = HEADER + line(dict(receipt, line_sha256=PC.sha256_bytes(raw[:-1]),
                                     record_sha256=row["record_sha256"]))
    else:
        receipts = receipts.replace(b'{"durable_utc":', b'{"ledger_line":99,"durable_utc":')
    decision = PC.classify_first_seal(ctx, **dict(snapshot, ledger=pool, receipts=receipts),
                                    attempt=attempt(ctx, 0))
    assert decision.finding == "damaged"


@pytest.mark.parametrize("stamps", [(EARLY, CLOSE), (CLOSE, EARLY)])
def test_first_outcome_known_time_applies(evidence, stamps):
    ctx, snapshot, _, _ = evidence
    pool, receipts, _ = sealed(ctx)
    floor = HEADER + b"".join(line(PC.outcome_known_line(*TARGET, stamp)) for stamp in stamps)
    decision = PC.classify_first_seal(ctx, **dict(snapshot, ledger=pool, receipts=receipts,
                                               floor=floor))
    assert decision.finding == "late"


def test_unknown_attempt_cannot_override_unreadable_files(evidence):
    ctx, snapshot, _, _ = evidence
    decision = PC.classify_first_seal(ctx, **dict(snapshot, ledger=b""))
    assert (decision.backlog, decision.finding) == ("unknown", "backlog_unreadable")


def test_empty_cycle_reference_cannot_open(evidence):
    ctx, snapshot, _, _ = evidence
    decision = PC.classify_first_seal(ctx, **snapshot, attempt=replace(attempt(ctx, 5), cycle=""))
    assert (decision.backlog, decision.finding) == ("unknown", "first_seal_unknown")


@pytest.mark.parametrize("state,expected", [
    ("resolved", "open"), ("unresolved", "unknown"),
    ("malformed_intent", "unknown"), ("malformed_done", "unknown"),
])
def test_completed_intake_floor(evidence, k4_write, state, expected):
    ctx, snapshot, paths, _ = evidence
    paths["known"].write_bytes(HEADER)
    PC.outcome_known_intake(paths["known"], lambda: ([("2025-06-11", "midday")], None),
                            source="practice:synthetic", _now=lambda: EARLY)
    rows = paths["known"].read_bytes().splitlines(keepends=True)
    if state == "unresolved":
        rows.pop()
    elif state == "malformed_intent":
        rows[1] = line(dict(json.loads(rows[1]), t_req="bad"))
    elif state == "malformed_done":
        done = json.loads(rows[-1])
        rows[-1] = line(dict(done, resolves=done["resolves"] + [7]))
    snapshot["floor"] = b"".join(rows)
    ref = attempt(ctx, 5)
    assert PC.classify_first_seal(ctx, **snapshot, attempt=ref).backlog == expected
    code, output, floor = k4_write(ctx, snapshot, lambda: ref)
    if expected == "open":
        assert code == 0 and floor.startswith(snapshot["floor"]) and floor != snapshot["floor"]
        ledger, receipts, _ = sealed(ctx)
        assert PC.classify_first_seal(
            ctx, **dict(snapshot, ledger=ledger, receipts=receipts), attempt=None,
        ).finding == "proved"
    else:
        assert code == 2 and floor == snapshot["floor"]
        assert output.err.startswith(K4.ERROR_BACKLOG_STATE_UNKNOWN + " ")


@pytest.mark.parametrize("sibling,kind,opens", [
    ("grades", "seal", False), ("notices", "seal", False), ("release", "seal", False),
    ("grades", "malformed", False), ("notices", "linked", False),
    ("release", "directory", False), ("grades", "empty", True),
    ("notices", "header", True), ("notices", "unrelated", True),
    ("release", "unrelated", True), ("grades", "unrelated", True),
])
@pytest.mark.parametrize("never_launched", [False, True])
def test_sibling_evidence_blocks_empty_seals(evidence, k4_write, sibling, kind, opens,
                                             never_launched):
    ctx, snapshot, paths, _ = evidence
    path = paths[sibling]
    records = {
        "grades": dict(schema=PC.SCHEMA_GRADE, state=PC.GRADED_HIT,
                       ledger_line=2, line_sha256="a" * 64),
        "notices": dict(schema=PC.SCHEMA_OWNER_NOTICE, code=PC.NOTICE_SEAL_DAMAGED,
                        notice_key="synthetic"),
        "release": dict(schema=PC.SCHEMA_RELEASE_RECORD, phase="released",
                        stream_id=ctx.binding.stream_id, grade_refs=[{"state": PC.GRADED_HIT}]),
    }
    row = records[sibling]
    row["target"] = dict(zip(("date", "session"), TARGET))
    if kind == "seal":
        path.write_bytes(line(row))
    elif kind == "unrelated":
        row.update(code="FEED_DISAGREES", stream_id="other-stream", state=PC.ERROR_MISSING,
                   ledger_line=None, line_sha256=None)
        path.write_bytes(line(row))
    elif kind == "linked":
        path.symlink_to(path.with_name("absent"))
    elif kind == "directory":
        path.mkdir()
    else:
        path.write_bytes({"malformed": b"{", "empty": b"", "header": HEADER}[kind])
    ref = (replace(attempt(ctx, 5), journal=journal_child(ctx, None, "child", launch_failed=True))
           if never_launched else None)
    code, output, floor = k4_write(ctx, snapshot, lambda: ref, to_date=TARGET[0])
    assert (code, floor != HEADER) == ((0, True) if opens else (2, False))
    if not opens:
        assert output.err.startswith(K4.ERROR_BACKLOG_STATE_UNKNOWN + " ")
        assert K4._owner_notice_preview() in output.err


@pytest.mark.parametrize("member,prefix,later,expected", [
    ("ledger", b"", b"", "unknown"),
    ("ledger", b'{"\xff', b"", "unknown"),
    ("ledger", b'{"cut"', b"", "open"),
    ("ledger", b'{"cut"', b"pool", "unknown"),
    ("receipts", b'{"cut"', b"receipt", "unknown"),
    ("floor", b'{"cut"', b"known", "open"),
    ("floor", b"", b"known", "unknown"),
])
def test_closed_torn_line(evidence, member, prefix, later, expected):
    ctx, snapshot, _, _ = evidence
    pool, receipts, _ = sealed(ctx)
    rows = {b"": b"", b"pool": pool[len(HEADER):], b"receipt": receipts[len(HEADER):],
            b"known": line(PC.outcome_known_line("2025-06-11", "midday", EARLY))}
    if later == b"receipt":
        snapshot["ledger"] = pool
        receipt = json.loads(rows[later])
        rows[later] = line(dict(receipt, line_sha256="f" * 64))
    snapshot[member] += prefix + PC.TORN_CLOSER + rows[later]
    result = PC.classify_first_seal(ctx, **snapshot, attempt=attempt(ctx, 5))
    assert result.backlog == expected
    if later == b"known":
        assert result.known.known(("2025-06-11", "midday")) == PC.parse_utc(EARLY)


@pytest.mark.parametrize("case", ["H03", "H04", "H05", "H08", "H15", "H23"])
def test_review_journal_and_snapshot_faults(evidence, case):
    ctx, snapshot, _, _ = evidence
    ref = attempt(ctx, 5)
    if case == "H03":
        journal = ref.journal.splitlines(keepends=True)[0]
    elif case == "H04":
        journal = ref.journal + b"".join(journal_child(ctx, 5, "retry").splitlines(keepends=True)[1:])
    elif case == "H05":
        journal = journal_child(ctx, 5, "other").replace(b'"step":6', b'"step":7')
    elif case == "H08":
        journal = journal_child(ctx, 1, "earlier") + ref.journal
    elif case == "H15":
        journal = journal_child(ctx, None, "child", launch_failed=True)
        snapshot["ledger"] = sealed(ctx)[0]
    else:
        journal = ref.journal
        snapshot["ledger"] = sealed(ctx)[0][len(HEADER):]
    decision = PC.classify_first_seal(ctx, **snapshot, attempt=replace(ref, journal=journal))
    assert decision.backlog == "unknown"


def test_one_interrupted_child_can_append_each_arm(evidence):
    ctx, snapshot, _, _ = evidence
    pool, _, _ = sealed(ctx)
    other, _, _ = sealed(ctx, arm="other")
    snapshot["ledger"] = pool + other[len(HEADER):]
    ref = attempt(ctx, 5, arms=("primary", "other"))
    assert PC.classify_first_seal(ctx, **snapshot, attempt=ref).backlog == "open"


@pytest.mark.parametrize("member,kind,receipt_survives", [
    ("ledger", "missing", False), ("receipts", "missing", False),
    ("floor", "missing", False), ("ledger", "symlink", False),
    ("receipts", "symlink", False), ("floor", "symlink", False),
    ("floor", "hardlink", False), ("floor", "hardlink", True),
    ("floor", "missing", True),
])
def test_unreadable_stream_notice_and_receipt_priority(evidence, k4_write, member, kind,
                                                       receipt_survives):
    ctx, snapshot, paths, ledger = evidence
    if receipt_survives:
        snapshot["ledger"], snapshot["receipts"], _ = sealed(ctx)
    path = {"ledger": ledger, "receipts": PC.receipts_path(ledger), "floor": paths["known"]}[member]
    if kind != "missing":
        alias = path.with_name("made-up-file")
        alias.write_bytes(snapshot[member])
        if kind == "hardlink":
            path.hardlink_to(alias)
        else:
            path.symlink_to(alias)
    snapshot[member] = None
    code, output, floor = k4_write(ctx, snapshot, lambda: None)
    assert code == 2
    assert floor == (None if member == "floor" and kind == "missing" else HEADER)
    closed = receipt_survives and kind != "hardlink"
    refusal = K4.BACKLOG_CLOSED if closed else K4.ERROR_BACKLOG_STATE_UNKNOWN
    assert output.err.startswith(refusal + " ")
    assert (K4._owner_notice_preview() in output.err) is not closed


@pytest.mark.parametrize("member", ["ledger", "receipts"])
def test_intact_seal_after_closed_torn_line(evidence, member):
    ctx, snapshot, _, _ = evidence
    torn = b'{"cut"' + PC.TORN_CLOSER
    snapshot["ledger"], snapshot["receipts"], _ = sealed(
        ctx, ledger_line=3 if member == "ledger" else 2)
    snapshot[member] = HEADER + torn + snapshot[member][len(HEADER):]
    choice = PC.classify_first_seal(ctx, **snapshot, attempt=None)
    assert (choice.backlog, choice.finding, choice.faults) == ("closed", "proved", (member,))


def write_scraper_notice(root):
    from daily3_scraper import Run

    run = Run(None, root, None, stage=True)
    assert run._write_notice("FLOOR_LOG_NOT_OPEN", {
        "file": "predictions/outcome_known.jsonl", "error_kind": "lock",
        "first_seen_utc": EARLY.replace("Z", ".000000Z"), "period": 1, "opens_but_changed": False,
    }) is True


@pytest.mark.parametrize("interrupted", [False, True])
def test_scraper_notice_does_not_block(evidence, k4_write, interrupted):
    ctx, snapshot, paths, _ = evidence
    write_scraper_notice(paths["root"])
    assert json.loads(paths["notices"].read_bytes())["written_by"] == "scraper"
    ref = attempt(ctx, 5) if interrupted else None
    code, _, floor = k4_write(ctx, snapshot, lambda: ref)
    assert code == 0 and floor != HEADER


def grade_synthetic(paths, ledger, *, target=TARGET, arm="primary", version="synthetic"):
    rows = [{"date": target[0], "session": target[1], "draw": 123}]
    digest = PC.sha256_bytes(version.encode())
    identity = {"version_id": version, "sha256": digest, "published_utc": CLOSE}
    return PC.grade_sealed_ledger(ledger, paths["grades"], identity, rows,
                                  due_targets=[target], arms=[arm])


@pytest.mark.parametrize("pool_state", ["open_cut", "closed_cut", "whole"])
def test_interrupted_pool_graded_by_real_grader(evidence, k4_write, pool_state):
    ctx, snapshot, paths, ledger = evidence
    record = json.loads(sealed(ctx)[0].splitlines()[1])
    PC.append_sealed(ledger, [record])
    pool_bytes = ledger.read_bytes()
    if pool_state != "whole":
        pool_bytes = pool_bytes[:45]
    ledger.write_bytes(HEADER + pool_bytes)
    if pool_state == "closed_cut":
        assert PC.close_open_tail(ledger)
    snapshot["ledger"] = ledger.read_bytes()
    PC.receipts_path(ledger).write_bytes(HEADER)
    grade_synthetic(paths, ledger)
    grades, _ = PC._read_grades_ex(paths["grades"])
    assert any(row["state"] == PC.ERROR_SEAL_DAMAGED for row in grades)
    assert paths["notices"].is_file()
    code, _, floor = k4_write(ctx, snapshot, lambda: attempt(ctx, 5))
    assert code == 0 and floor != HEADER


@pytest.fixture
def staged_release(tmp_path, monkeypatch):
    from scripts import stage_release as release
    from tests import test_stage_release_k3 as examples

    monkeypatch.setattr(examples, "WORK", tmp_path)
    _, root, vault, delay = examples.practice_root("release")
    paths = release.stream_paths(root)
    ledger = paths["known"].with_name("sealed_pools.jsonl")
    ledger.parent.mkdir(exist_ok=True)
    for path in (ledger, PC.receipts_path(ledger), paths["known"]):
        path.write_bytes(HEADER)
    PC.lock_path(ledger).touch()
    binding = PC.FirstSealBinding(examples.STREAM, "practice", root, examples.LINEAGE)
    ctx = PC.FirstSealContext(binding, {examples.TARGET: "2000-01-11T10:00:00Z"}, enabled=True)

    def grade_candidate():
        candidate = json.loads(paths["candidate"].read_bytes())
        rows = json.loads((root / candidate["filename"]).read_bytes())
        return PC.grade_sealed_ledger(
            ledger, paths["grades"], candidate, rows, search_dirs=[root],
            due_targets=[examples.TARGET], arms=["step6_k20"],
            publications=PC.Publications([root]), outcome_known=paths["known"],
            release_record=paths["release"])

    def stage_and_release(*, sealed_state=None):
        if sealed_state:
            abstained = sealed_state == PC.ABSTAINED
            pool = {PC.GRADED_HIT: examples.pool_hit(), PC.GRADED_MISS: [999],
                    PC.ABSTAINED: []}[sealed_state]
            if sealed_state == PC.GRADED_MISS:
                assert pool[0] != examples.VAL[examples.TARGET]
            producer_sha = examples.sha256_bytes(json.dumps(examples.V1).encode())
            record = PC.build_pool_record(
                arm_id="step6_k20", settings={}, dataset_sha256=producer_sha,
                history_rows=examples.V1, target_date=examples.TARGET[0],
                target_session=examples.TARGET[1], pool=pool, k_requested=max(1, len(pool)),
                abstain=abstained, abstain_reason="synthetic" if abstained else None,
                generated_at_utc=examples.T["seal"])
            monkeypatch.setattr(PC, "utc_now_z", lambda: examples.T["seal"])
            PC.append_sealed(ledger, [record])
        monkeypatch.setattr(PC, "utc_now_z", lambda: "2000-01-20T22:00:00Z")
        args = examples.base_args(root)
        assert release.main(args + ["--stage", "--source", f"vault:{vault}"]) == 0
        grade_candidate()
        assert release.main(args + ["--release", "--delay-config", str(delay),
                                    "--primary-arm", "step6_k20"]) == 0

    def run_k4(interrupted=False):
        ref = None
        if interrupted:
            ref = attempt(ctx, 5, arms=("step6_k20",))
            ref = replace(ref, target=examples.TARGET,
                          journal=ref.journal.replace(b"2025-06-13", b"2000-01-11"))
            monkeypatch.setattr(K4, "_frontier_date",
                                lambda *_, **__: datetime(2000, 1, 9).date())
        end = "2000-01-10" if interrupted else "2000-01-13"
        return K4.main(["--root", str(root), "--to-date", end, "--sealed-ledger",
                        str(ledger), "--write"], first_seal_context=ctx,
                       first_seal_attempt=lambda: ref,
                       clock=lambda: datetime(2000, 1, 21, tzinfo=timezone.utc))

    return paths, ledger, stage_and_release, run_k4, grade_candidate


@pytest.mark.parametrize("interrupted", [False, True])
def test_missing_grade_released_by_real_release(staged_release, interrupted):
    paths, ledger, stage_and_release, run_k4, _ = staged_release
    stage_and_release()
    rows = [json.loads(raw) for raw in paths["release"].read_bytes().splitlines()]
    assert rows[-1]["phase"] == "released"
    assert {ref["state"] for row in rows for ref in row["grade_refs"]} == {PC.ERROR_MISSING}
    assert ledger.read_bytes() == PC.receipts_path(ledger).read_bytes() == HEADER
    before = paths["known"].read_bytes()
    assert run_k4(interrupted) == 0
    assert paths["known"].read_bytes() != before


@pytest.mark.parametrize("sibling", ["grades", "notices"])
def test_real_writer_repairs_sibling(evidence, k4_write, sibling):
    ctx, snapshot, paths, ledger = evidence
    ledger.write_bytes(HEADER)
    PC.receipts_path(ledger).write_bytes(HEADER)
    path = paths[sibling]
    path.write_bytes(b'{"schema":"tfm.e2e.')
    if sibling == "grades":
        grade_synthetic(paths, ledger)
        grades, torn = PC._read_grades_ex(path)
        assert torn is None and [g["state"] for g in grades] == [PC.ERROR_MISSING]
        assert PC.SCHEMA_GRADE_TORN.encode() in path.read_bytes()
    else:
        write_scraper_notice(paths["root"])
        assert PC.TORN_CLOSER in path.read_bytes()
    code, _, floor = k4_write(ctx, snapshot, lambda: None)
    assert code == 0 and floor != HEADER


def test_real_release_repairs_sibling(staged_release):
    paths, _, stage_and_release, run_k4, _ = staged_release
    from scripts import stage_release as release

    paths["release"].write_bytes(b'{"schema":"tfm.e2e.')
    stage_and_release()
    assert PC.TORN_CLOSER in paths["release"].read_bytes()
    assert len(release._release_lines(paths["release"])) == 2
    assert run_k4() == 0


@pytest.mark.parametrize("state", [PC.GRADED_HIT, PC.GRADED_MISS, PC.ABSTAINED])
def test_real_release_grade_ref_proves_seal(staged_release, state, capsys):
    paths, ledger, stage_and_release, run_k4, _ = staged_release
    stage_and_release(sealed_state=state)
    refs = json.loads(paths["release"].read_bytes().splitlines()[-1])["grade_refs"]
    assert {ref["state"] for ref in refs} == {state}
    paths["grades"].unlink()
    ledger.write_bytes(HEADER)
    PC.receipts_path(ledger).write_bytes(HEADER)
    before = paths["known"].read_bytes()
    assert run_k4() == 2
    assert "release file" in capsys.readouterr().err
    assert paths["known"].read_bytes() == before


@pytest.mark.parametrize("when", ["no_attempt", "other_line", "other_digest", "transient_read"])
def test_damage_evidence_without_a_matching_interruption_blocks(evidence, k4_write, when):
    ctx, snapshot, paths, ledger = evidence
    ref = None if when == "no_attempt" else attempt(ctx, 5)
    ledger.write_bytes(HEADER + b'{"cut"')
    receipts = PC.receipts_path(ledger)
    if when == "transient_read":
        ledger.write_bytes(HEADER)
        receipts.mkdir()
    else:
        receipts.write_bytes(HEADER)
        snapshot["ledger"] = ledger.read_bytes()
    if when == "other_line":
        ledger.write_bytes(HEADER + sealed(ctx)[0][len(HEADER):] + b'{"cut"')
    elif when == "other_digest":
        ledger.write_bytes(HEADER + b'{"different"')
    grade_synthetic(paths, ledger)
    if when == "transient_read":
        receipts.rmdir()
    if when == "no_attempt":
        snapshot["ledger"] = HEADER
    paths["notices"].unlink()
    before, _ = PC._read_grades_ex(paths["grades"])
    assert PC.ERROR_SEAL_DAMAGED in {row["state"] for row in before}
    paths["grades"].write_bytes(b"".join(line(row) for row in before
                                        if row["state"] == PC.ERROR_SEAL_DAMAGED))
    code, out, floor = k4_write(ctx, snapshot, lambda: ref)
    assert (code, floor) == (2, HEADER)
    assert out.err.startswith(K4.ERROR_BACKLOG_STATE_UNKNOWN)
    assert "grades file" in out.err


@pytest.mark.parametrize("code", [PC.NOTICE_SEAL_DAMAGED_AFTER_GRADE, PC.NOTICE_SEAL_LOSS_SEEN])
@pytest.mark.parametrize("v2", [False, True])
def test_real_checked_seal_notice_blocks(staged_release, capsys, code, v2):
    from utils import owner_notice

    paths, ledger, stage_and_release, run_k4, grade_candidate = staged_release
    stage_and_release(sealed_state=PC.GRADED_HIT)
    PC.receipts_path(ledger).write_bytes(HEADER)
    if code == PC.NOTICE_SEAL_LOSS_SEEN:
        paths["release"].write_bytes(b"unreadable line\n")
    grade_candidate()
    rows = [json.loads(raw) for raw in paths["notices"].read_bytes().splitlines()]
    notice, = [row for row in rows if row["code"] == code]
    if v2:
        grade_fields = {field: notice[field] for field in (
            "grading_version_id", "grading_dataset_sha256", "target", "arm_id", "state", "damage")}
        paths["notices"].unlink()
        assert owner_notice.append_owner_notice(paths["notices"], owner_notice.owner_notice_for_grade(
            grade_fields, written_by="grader", code=code))
    ledger.write_bytes(HEADER)
    paths["grades"].unlink()
    paths["release"].unlink()
    before = paths["known"].read_bytes()
    assert run_k4(interrupted=True) == 2
    assert "notices file" in capsys.readouterr().err
    assert paths["known"].read_bytes() == before


@pytest.mark.parametrize("name, raw", [
    ("grades", HEADER + HEADER),
    ("grades", line({"schema": "wrong-schema"})),
    ("notices", b'{"cut"' + PC.TORN_CLOSER[:-1] + b'extra\n'),
    ("release", b'bad prefix' + PC.TORN_CLOSER),
])
def test_unrepaired_or_invalid_sibling_blocks(evidence, k4_write, name, raw):
    ctx, snapshot, paths, _ = evidence
    paths[name].write_bytes(raw)
    code, out, floor = k4_write(ctx, snapshot, lambda: attempt(ctx, 5))
    assert (code, floor) == (2, HEADER)
    assert out.err.startswith(K4.ERROR_BACKLOG_STATE_UNKNOWN)


@pytest.mark.parametrize("kind", ["started_then_failed", "foreign_schema", "unbound_pool",
                                 "closer_suffix", "closer_prefix"])
def test_attack_history_stays_unknown(evidence, kind):
    ctx, snapshot, _, _ = evidence
    ref = attempt(ctx, 5)
    if kind == "started_then_failed":
        ref = replace(ref, journal=ref.journal.replace(b'"ended"', b'"launch_failed"'))
    elif kind == "foreign_schema":
        ref = replace(ref, journal=ref.journal.replace(b"tfm.loop.child.v1", b"tfm.loop.child.v2"))
    elif kind == "unbound_pool":
        pool = json.loads(sealed(ctx)[0].splitlines()[1])
        pool.pop("first_seal_binding")
        pool["record_sha256"] = PC.record_sha256(pool)
        snapshot["ledger"] += line(pool)
    elif kind == "closer_suffix":
        snapshot["ledger"] += b'{"cut"' + PC.TORN_CLOSER[:-1] + b'extra\n'
    else:
        snapshot["ledger"] += b'cut' + PC.TORN_CLOSER
    assert PC.classify_first_seal(ctx, **snapshot, attempt=ref).backlog != "open"


@pytest.mark.parametrize("fault", ["wrong_run", "wrong_source", "wrong_count", "adopted"])
def test_attack_intake_fields(evidence, fault):
    ctx, snapshot, paths, _ = evidence
    floor = paths["known"]
    floor.write_bytes(HEADER)
    if fault == "adopted":
        def interrupted_read():
            raise OSError("synthetic read interrupted")
        with pytest.raises(OSError):
            PC.outcome_known_intake(floor, interrupted_read, source="practice:synthetic",
                                    _now=lambda: EARLY)
    PC.outcome_known_intake(floor, lambda: ([NEXT], None), source="practice:synthetic",
                            _now=lambda: CLOSE)
    rows = floor.read_bytes().splitlines(keepends=True)
    if fault == "wrong_run":
        done = json.loads(rows[-1])
        rows[-1] = line(dict(done, run_id="another-run"))
    elif fault == "wrong_source":
        rows[1] = line(dict(json.loads(rows[1]), source="other/source"))
    elif fault == "wrong_count":
        rows[-1] = line(dict(json.loads(rows[-1]), keys_written=-1))
    choice = PC.classify_first_seal(ctx, **dict(snapshot, floor=b"".join(rows)),
                                    attempt=attempt(ctx, 5))
    assert choice.backlog == ("open" if fault == "adopted" else "unknown")


def test_invalid_release_phase_stays_unknown(staged_release, capsys):
    paths, _, stage_and_release, run_k4, _ = staged_release
    stage_and_release()
    from scripts import stage_release as release

    rows = release._release_lines(paths["release"])
    paths["release"].unlink()
    release._append_line(paths["release"], dict(rows[-1], phase="invalid"))
    before = paths["known"].read_bytes()
    assert run_k4() == 2
    assert "release file" in capsys.readouterr().err
    assert paths["known"].read_bytes() == before


@pytest.mark.parametrize("insert_digest", [False, True])
def test_v2_notice_cannot_establish_interrupted_bytes(evidence, k4_write, insert_digest):
    from utils import owner_notice

    ctx, snapshot, paths, ledger = evidence
    snapshot["ledger"] += b'{"cut"'
    ledger.write_bytes(snapshot["ledger"])
    PC.receipts_path(ledger).write_bytes(HEADER)
    grade_synthetic(paths, ledger, version="daily3-20250613T210000000000Z-aaaaaaaaaaaa")
    grade, = PC._read_grades_ex(paths["grades"])[0]
    assert grade["state"] == PC.ERROR_SEAL_DAMAGED
    paths["grades"].unlink()
    paths["notices"].unlink()
    notice = owner_notice.owner_notice_for_grade(
        grade, written_by="grader", code=PC.NOTICE_SEAL_DAMAGED)
    assert owner_notice.append_owner_notice(paths["notices"], notice)
    assert b"line_sha256" not in paths["notices"].read_bytes()
    if insert_digest:
        # A digest added to the file by hand violates the v2 writer's format.
        stored = json.loads(paths["notices"].read_bytes())
        stored["damage"]["evidence"][0]["line_sha256"] = grade["damage"]["evidence"][0]["line_sha256"]
        paths["notices"].write_bytes(line(stored))
    code, output, floor = k4_write(ctx, snapshot, lambda: attempt(ctx, 5))
    assert (code, floor) == (2, HEADER)
    assert "notices file" in output.err


@pytest.fixture
def first_seal_history(tmp_path, monkeypatch):
    from tests import test_stage_release_k3 as examples

    monkeypatch.setattr(examples, "WORK", tmp_path)
    ticks = count()
    origin = datetime(2000, 1, 11, 20, tzinfo=timezone.utc)
    monkeypatch.setattr(examples.PC(), "utc_now_z", lambda: (
        origin + timedelta(seconds=next(ticks))).strftime("%Y-%m-%dT%H:%M:%SZ"))
    _, root, vault, delay = examples.practice_root("history")
    paths = examples.SR().stream_paths(root)
    ledger = paths["known"].with_name("sealed_pools.jsonl")
    ledger.parent.mkdir(exist_ok=True)
    receipts = PC.receipts_path(ledger)
    for path in (ledger, receipts, paths["known"]):
        path.write_bytes(HEADER)
    PC.lock_path(ledger).touch()

    binding = PC.FirstSealBinding(examples.STREAM, "practice", root, examples.LINEAGE)
    ctx = PC.FirstSealContext(binding, {examples.TARGET: "2000-01-11T10:00:00Z",
                                       examples.NEXT2: "2000-01-11T22:00:00Z"}, enabled=True)
    arm = "step6_k20"
    args = examples.base_args(root)

    def seal(*, kind="whole", interrupted=False):
        target = examples.NEXT2 if kind == "wrong_draw" else examples.TARGET
        abstain = kind == "abstain"
        record = PC.build_pool_record(
            arm_id=arm, settings={}, dataset_sha256=examples.sha256_bytes(
                json.dumps(examples.V1).encode()), history_rows=examples.V1,
            target_date=target[0], target_session=target[1], pool=[] if abstain else [123] if kind == "other_pool" else examples.pool_hit(),
            abstain=abstain, abstain_reason="synthetic" if abstain else None, k_requested=20,
            generated_at_utc="2000-01-11T09:00:00Z", extra={"first_seal_binding": binding.identity()})
        if kind == "invalid_value":
            record["pool"] = [1000]
            record["pool_sha256"] = PC.pool_sha256(record["pool"])
            record["record_sha256"] = PC.record_sha256(record)
        if interrupted:
            PC.close_open_tail(ledger)
        start = ledger.stat().st_size
        PC.append_sealed(ledger, [record], _now=lambda: (
            "2000-01-20T22:00:00Z" if kind == "late" else examples.T["seal"]))
        if interrupted:
            receipts.write_bytes(HEADER)
            if kind in ("cut", "closed"):
                ledger.write_bytes(ledger.read_bytes()[:start + 80])
                if kind == "closed":
                    assert PC.close_open_tail(ledger)

    def stage():
        rc, _, err = examples.run_sr(args + ["--stage", "--source", f"vault:{vault}"])
        assert rc == 0, err

    def grade(pointer="daily3_candidate.json"):
        return examples.grade_due(root, pointer=pointer)["due_grade"]["state"]

    def release():
        rc, _, err = examples.run_sr(args + ["--release", "--delay-config", str(delay),
                                            "--primary-arm", arm])
        assert rc == 0, err

    def run_k4(interrupted=False, *, next_draw=False, starts=None, rc=5):
        ref = None
        if interrupted:
            ref = attempt(ctx, rc, arms=(arm,))
            ref = replace(ref, target=examples.NEXT2 if next_draw else examples.TARGET,
                          journal=ref.journal.replace(b"2025-06-13", b"2000-01-11"))
        if starts is not None:
            ref = tuple(replace(ref, cycle=f"cycle-{i}",
                                target=examples.NEXT2 if later else examples.TARGET)
                        for i, later in enumerate(starts))
        end = "2000-01-10" if interrupted else "2000-01-13"
        return K4.main(["--root", str(root), "--to-date", end, "--sealed-ledger",
                        str(ledger), "--write"], first_seal_context=ctx,
                       first_seal_attempt=lambda: ref,
                       clock=lambda: datetime(2000, 1, 20, tzinfo=timezone.utc))

    return paths, ledger, receipts, seal, stage, grade, release, run_k4


@pytest.mark.parametrize("phase", ["graded", "released", "grades_lost"])
def test_history_five_with_abstention(first_seal_history, phase):
    paths, _, _, seal, stage, grade, release, run_k4 = first_seal_history
    seal(kind="abstain", interrupted=True)
    stage()
    assert grade() == PC.ERROR_SEAL_DAMAGED
    assert PC.ABSTAINED.encode() in paths["grades"].read_bytes()
    if phase != "graded":
        release()
        assert PC.ABSTAINED.encode() in paths["release"].read_bytes()
    if phase == "grades_lost":
        paths["grades"].unlink()
    assert run_k4(True) == 0


@pytest.mark.parametrize("kind", ["cut", "closed"])
@pytest.mark.parametrize("other_draw", ["previous", "next", "next_attempt"])
def test_history_cut_explains_damage_under_other_draw(first_seal_history, kind, other_draw):
    _, _, _, seal, stage, grade, release, run_k4 = first_seal_history
    seal(kind=kind, interrupted=True)
    stage()
    if other_draw == "previous":
        assert grade("daily3_current.json") == PC.ERROR_SEAL_DAMAGED
    else:
        assert grade() == PC.ERROR_SEAL_DAMAGED
        release()
        if other_draw == "next":
            stage()
            assert grade() == PC.ERROR_SEAL_DAMAGED
    assert run_k4(True, next_draw=other_draw == "next_attempt") == 0


@pytest.mark.parametrize("kind,later_five,lose_notices,expected", [
    ("late", False, False, PC.ERROR_NOT_FROZEN),
    ("late", False, True, PC.ERROR_NOT_FROZEN),
    ("late", True, False, PC.ERROR_NOT_FROZEN),
    ("late", True, True, PC.ERROR_NOT_FROZEN),
    ("lost_receipt", False, True, PC.ERROR_SEAL_DAMAGED),
    ("wrong_draw", False, False, PC.ERROR_TARGET_MISMATCH),
    ("invalid_value", False, False, PC.ERROR_VALUE),
])
def test_history_release_alone_preserves_seal(first_seal_history, capsys, kind, later_five,
                                             lose_notices, expected):
    paths, ledger, receipts, seal, stage, grade, release, run_k4 = first_seal_history
    if kind == "late":
        stage()
        seal(kind=kind)
    else:
        seal(kind=kind)
        if kind == "lost_receipt":
            receipts.write_bytes(HEADER)
        stage()
    if kind == "wrong_draw":
        assert grade() == PC.ERROR_MISSING
        release()
        stage()
    assert grade() == expected
    release()
    paths["grades"].unlink()
    if lose_notices:
        paths["notices"].unlink(missing_ok=True)
    assert expected.encode() in paths["release"].read_bytes()
    ledger.write_bytes(HEADER)
    receipts.write_bytes(HEADER)
    before = paths["known"].read_bytes()
    assert run_k4(later_five) == 2
    assert "release file" in capsys.readouterr().err
    assert paths["known"].read_bytes() == before


def test_history_cut_graded_before_and_after_closer(first_seal_history):
    _, ledger, _, seal, stage, grade, release, run_k4 = first_seal_history
    seal(kind="cut", interrupted=True)
    stage()
    assert grade() == PC.ERROR_SEAL_DAMAGED
    release()
    assert PC.close_open_tail(ledger)
    stage()
    assert grade() == PC.ERROR_SEAL_DAMAGED
    assert run_k4(True) == 0


@pytest.mark.parametrize("alteration", ["mixed_evidence", "no_evidence", "other_whole_digest",
                                        "other_whole_target", "other_whole_arm", "no_draw", "names_line"])
def test_history_damage_without_exact_evidence(evidence, k4_write, alteration):
    ctx, snapshot, paths, ledger = evidence
    whole = alteration.startswith("other_whole")
    snapshot["ledger"] = sealed(ctx)[0] if whole else HEADER + b'{"cut"'
    ledger.write_bytes(snapshot["ledger"])
    PC.receipts_path(ledger).write_bytes(HEADER)
    grade_synthetic(paths, ledger)
    damage, = [row for row in PC._read_grades_ex(paths["grades"])[0]
               if row["state"] == PC.ERROR_SEAL_DAMAGED]
    ref, = damage["damage"]["evidence"]
    if alteration == "mixed_evidence":
        damage["damage"]["evidence"].append(dict(ref, ledger_line=99))
    elif alteration == "no_evidence":
        damage["damage"]["evidence"].clear()
    elif alteration == "other_whole_digest":
        ref["line_sha256"] = "0" * 64
    elif alteration == "other_whole_target":
        damage["target"] = {"date": NEXT[0], "session": NEXT[1]}
    elif alteration == "no_draw":
        damage["target"] = {}
    elif alteration == "names_line":
        damage.update(ledger_line=ref["ledger_line"], line_sha256=ref["line_sha256"])
    else:
        damage["arm_id"] = "other"
    paths["notices"].unlink()
    paths["grades"].write_bytes(line(damage))
    code, output, floor = k4_write(ctx, snapshot, lambda: attempt(ctx, 5))
    assert (code, floor) == (2, HEADER)
    assert "grades file" in output.err


@pytest.mark.parametrize("alteration", ["digest", "number", "draw", "arm", "hit", "cut_pending"])
def test_history_grade_without_exact_evidence(evidence, k4_write, alteration):
    ctx, snapshot, paths, ledger = evidence
    snapshot["ledger"] = sealed(ctx, abstain=True)[0]
    ctx_rows = [{"date": "2025-06-12", "session": "evening", "draw": 1}]
    producer = json.dumps(ctx_rows).encode()
    (paths["root"] / "producer.json").write_bytes(producer)
    record = json.loads(snapshot["ledger"].splitlines()[1])
    record["dataset_sha256"] = PC.sha256_bytes(producer)
    record["record_sha256"] = PC.record_sha256(record)
    snapshot["ledger"] = HEADER + line(record)
    if alteration == "cut_pending":
        snapshot["ledger"] = HEADER + b'{"cut"' + PC.TORN_CLOSER
    ledger.write_bytes(snapshot["ledger"])
    PC.receipts_path(ledger).write_bytes(HEADER)
    rows = ctx_rows + [{"date": TARGET[0], "session": TARGET[1], "draw": 2}]
    identity = {"version_id": "synthetic", "sha256": "a" * 64, "published_utc": CLOSE}
    PC.grade_sealed_ledger(ledger, paths["grades"], identity, rows, search_dirs=[paths["root"]],
                          due_targets=[TARGET], arms=["primary"])
    grade, = [row for row in PC._read_grades_ex(paths["grades"])[0]
              if row["ledger_line"] is not None]
    assert grade["state"] == (PC.ERROR_MALFORMED if alteration == "cut_pending" else PC.ABSTAINED)
    changes = {
        "digest": {"line_sha256": "0" * 64},
        "number": {"ledger_line": 99},
        "draw": {"target": {"date": NEXT[0], "session": NEXT[1]}},
        "arm": {"arm_id": "other"},
        "hit": {"state": PC.GRADED_HIT},
        "cut_pending": {"state": PC.PENDING},
    }
    paths["notices"].unlink()
    paths["grades"].write_bytes(line(dict(grade, **changes[alteration])))
    code, output, floor = k4_write(ctx, snapshot, lambda: attempt(ctx, 5))
    assert (code, floor) == (2, HEADER)
    assert "grades file" in output.err


@pytest.mark.parametrize("alteration", ["missing_names_line", "wrong_repair_digest"])
def test_history_malformed_grade_evidence(evidence, k4_write, alteration):
    ctx, snapshot, paths, ledger = evidence
    ledger.write_bytes(HEADER)
    PC.receipts_path(ledger).write_bytes(HEADER)
    if alteration == "wrong_repair_digest":
        paths["grades"].write_bytes(b'{"schema":"tfm.e2e.')
    grade_synthetic(paths, ledger)
    rows = paths["grades"].read_bytes().splitlines(keepends=True)
    if alteration == "wrong_repair_digest":
        repair = json.loads(rows[1])
        assert repair["schema"] == PC.SCHEMA_GRADE_TORN
        rows[1] = line(dict(repair, torn_line_sha256="0" * 64))
    else:
        missing = json.loads(rows[0])
        assert missing["state"] == PC.ERROR_MISSING
        snapshot["ledger"] = sealed(ctx)[0]
        rows[0] = line(dict(missing, ledger_line=2,
                            line_sha256=PC.sha256_bytes(snapshot["ledger"].splitlines()[1])))
    paths["grades"].write_bytes(b"".join(rows))
    code, output, floor = k4_write(ctx, snapshot, lambda: attempt(ctx, 5))
    assert (code, floor) == (2, HEADER)
    assert "grades file" in output.err


def test_history_loss_seen_grade_alone(staged_release, capsys):
    paths, ledger, stage_and_release, run_k4, grade_candidate = staged_release
    stage_and_release(sealed_state=PC.GRADED_HIT)
    paths["release"].write_bytes(b"unreadable line\n")
    PC.receipts_path(ledger).write_bytes(HEADER)
    grade_candidate()
    loss, = [row for row in PC._read_grades_ex(paths["grades"])[0] if PC.is_loss_seen_line(row)]
    paths["grades"].write_bytes(line(loss))
    paths["release"].unlink()
    paths["notices"].unlink()
    ledger.write_bytes(HEADER)
    before = paths["known"].read_bytes()
    assert run_k4(interrupted=True) == 2
    assert "grades file" in capsys.readouterr().err
    assert paths["known"].read_bytes() == before


@pytest.mark.parametrize("state", [None, "UNKNOWN_GRADE_STATE"])
def test_history_invalid_release_refs(staged_release, capsys, state):
    from scripts import stage_release as release

    paths, _, stage_and_release, run_k4, _ = staged_release
    stage_and_release()
    row = json.loads(paths["release"].read_bytes().splitlines()[-1])
    paths["release"].unlink()
    row["grade_refs"] = [dict(row["grade_refs"][0], state=state)] if state else []
    release._append_line(paths["release"], row)
    before = paths["known"].read_bytes()
    assert run_k4() == 2
    assert "release file" in capsys.readouterr().err
    assert paths["known"].read_bytes() == before


def test_history_missing_disproved_release_preserves_seal(first_seal_history, capsys):
    from tests import test_stage_release_k3 as examples

    paths, ledger, receipts, seal, stage, grade, release, run_k4 = first_seal_history
    stage()
    assert grade() == PC.ERROR_MISSING
    seal()
    candidate = json.loads(paths["candidate"].read_bytes())
    root = paths["root"]
    rows = json.loads((root / candidate["filename"]).read_bytes())
    alternate = dict(candidate, version_id=candidate["version_id"] + "-alternate")
    grades = PC.grade_sealed_ledger(
        ledger, paths["grades"], alternate, rows, search_dirs=[root], arms=["step6_k20"],
        due_targets=[examples.TARGET], publications=PC.Publications([root]),
        outcome_known=paths["known"])
    assert any(PC.grade_shows_checked_seal(row) for row in grades["new"])
    ledger.write_bytes(HEADER)
    receipts.write_bytes(HEADER)
    release()
    row = json.loads(paths["release"].read_bytes().splitlines()[-1])
    assert {ref["state"] for ref in row["grade_refs"]} == {PC.ERROR_MISSING}
    assert PC._release_line_evidence(row)
    paths["grades"].unlink()
    paths["notices"].unlink()
    before = paths["known"].read_bytes()
    assert run_k4() == 2
    assert "release file" in capsys.readouterr().err
    assert paths["known"].read_bytes() == before


@pytest.mark.parametrize("kinds", [*product(("cut", "whole"), repeat=2),
                                   *product(("cut", "whole"), repeat=3)])
@pytest.mark.parametrize("next_draw", [False, True])
def test_stream_all_interrupted_starts(first_seal_history, kinds, next_draw):
    _, _, _, seal, stage, grade, release, run_k4 = first_seal_history
    starts = tuple(next_draw and i != 0 for i in range(len(kinds)))
    for kind, later in zip(kinds, starts):
        seal(kind="wrong_draw" if later and kind == "whole" else kind, interrupted=True)
    stage()
    grade()
    release()
    if next_draw:
        stage()
        grade()
        release()
    assert run_k4(True, starts=starts) == 0


@pytest.mark.parametrize("cut", [True, False])
def test_stream_later_grade_cannot_replace_release_bytes(first_seal_history, cut):
    paths, ledger, receipts, seal, stage, grade, release, run_k4 = first_seal_history
    seal()
    receipts.write_bytes(HEADER)
    stage()
    assert grade() == PC.ERROR_SEAL_DAMAGED
    release()
    paths["grades"].unlink()
    paths["notices"].unlink(missing_ok=True)
    ledger.write_bytes(HEADER)
    seal(kind="cut" if cut else "other_pool", interrupted=True)
    grade("daily3_current.json")
    before = paths["known"].read_bytes()
    assert run_k4(True) == 2
    assert paths["known"].read_bytes() == before


@pytest.mark.parametrize("with_journal", [False, True])
def test_stream_before_seal_and_after_receipt_loss(first_seal_history, with_journal):
    _, _, receipts, seal, _, _, _, run_k4 = first_seal_history
    assert run_k4() == 0
    seal()
    assert run_k4() == 2
    receipts.write_bytes(HEADER)
    assert run_k4(with_journal, rc=0) == 2


def test_stream_requires_all_children_in_cycle(evidence):
    ctx, snapshot, _, _ = evidence
    first = attempt(ctx, 5)
    journal = first.journal + journal_child(ctx, 5, "next")
    first = replace(first, journal=journal)
    second = replace(first, child="next")
    assert PC.classify_first_seal(ctx, **snapshot, attempt=(first,)).backlog == "unknown"
    assert PC.classify_first_seal(ctx, **snapshot, attempt=(first, second)).backlog == "open"
    assert PC.classify_first_seal(ctx, **snapshot, attempt=(first, first)).backlog == "unknown"



def test_stream_governing_abstention_survives_receipt_loss(first_seal_history):
    paths, _, receipts, seal, stage, grade, release, run_k4 = first_seal_history
    seal(kind="abstain")
    stage()
    assert grade() == PC.ABSTAINED
    release()
    paths["grades"].unlink()
    receipts.write_bytes(HEADER)
    before = paths["known"].read_bytes()
    assert run_k4(True) == 2
    assert paths["known"].read_bytes() == before


def test_stream_closed_notice_with_only_newline_lost(evidence, k4_write):
    ctx, snapshot, paths, _ = evidence
    notice = {"schema": PC.SCHEMA_OWNER_NOTICE, "code": PC.NOTICE_SEAL_DAMAGED_AFTER_GRADE,
              "notice_key": "synthetic"}
    paths["notices"].write_bytes(line(notice)[:-1] + PC.TORN_CLOSER)
    code, _, floor = k4_write(ctx, snapshot, lambda: None)
    assert (code, floor) == (2, HEADER)


@pytest.mark.parametrize("starts,arms,closed_tail", product(
    (1, 2, 3), (("primary",), ("primary", "other")), (False, True),
))
def test_cut_receipt_at_every_byte(evidence, starts, arms, closed_tail):
    ctx, snapshot, _, ledger = evidence
    ledger.write_bytes(HEADER)
    receipt_path = PC.receipts_path(ledger)
    receipt_path.write_bytes(HEADER)
    refs = []
    for index in range(starts):
        records = [json.loads(sealed(ctx, arm=arm)[0][len(HEADER):]) for arm in arms]
        PC.close_open_tail(receipt_path)
        receipt_start = receipt_path.stat().st_size
        PC.append_sealed(ledger, records, _now=lambda: EARLY)
        written = receipt_path.read_bytes()
        batch = written[receipt_start:]
        first_receipt_length = batch.index(b"\n") + 1
        receipt_path.write_bytes(written[:receipt_start])
        if index < starts - 1:
            with receipt_path.open("ab") as stream:
                stream.write(batch[:first_receipt_length // 2])
        refs.append(replace(attempt(ctx, 5, arms=arms), cycle=f"cycle-{index}"))
    snapshot["ledger"] = ledger.read_bytes()
    prior = receipt_path.read_bytes()
    for cut in range(len(batch) + 1):
        receipt_path.write_bytes(prior + batch[:cut])
        if closed_tail:
            PC.close_open_tail(receipt_path)
        snapshot["receipts"] = receipt_path.read_bytes()
        result = PC.classify_first_seal(ctx, **snapshot, attempt=tuple(refs))
        assert result.backlog == ("closed" if cut >= first_receipt_length else "open"), cut


@pytest.mark.parametrize("fault,expected", [
    ("sync", "closed"),
    ("sync_then_cut", "open"),
    ("sync_then_cut_after_grade", "unknown"),
    ("exit_zero", "closed"),
    ("no_end", "unknown"),
    ("excess", "unknown"),
    ("same_pool", "unknown"),
    ("one_start_two_files", "unknown"),
    ("bad_prefix", "unknown"),
    ("wrong_digest", "unknown"),
    ("unbound_pool", "unknown"),
    ("no_pool", "unknown"),
    ("missing_header", "unknown"),
    ("bad_closed_row", "unknown"),
])
def test_cut_receipt_scope(evidence, fault, expected):
    ctx, snapshot, paths, ledger = evidence
    ledger_bytes, receipts, receipt = sealed(ctx, durable=CLOSE)
    raw = receipts[len(HEADER):]
    snapshot.update(ledger=ledger_bytes, receipts=HEADER + raw[:-1])
    refs = (attempt(ctx, {"exit_zero": 0, "no_end": None}.get(fault, 5)),)
    if fault == "sync":
        snapshot["receipts"] = receipts
    elif fault == "sync_then_cut_after_grade":
        paths["grades"].write_bytes(line(dict(schema=PC.SCHEMA_GRADE, state=PC.GRADED_HIT)))
    elif fault in ("excess", "same_pool"):
        pool2 = sealed(ctx, arm="other", ledger_line=3)[0][len(HEADER):]
        snapshot["ledger"] += pool2
        refs = (attempt(ctx, 5, arms=("primary", "other")),)
        first_cut = raw[:1] if fault == "excess" else raw[:-1]
        second_cut = sealed(ctx, arm="other", ledger_line=3)[1][len(HEADER):-1]
        if fault == "same_pool":
            refs += (replace(refs[0], cycle="cycle-2"),)
            second_cut = raw[:-1]
        snapshot["receipts"] = HEADER + first_cut + PC.TORN_CLOSER + second_cut
    elif fault == "one_start_two_files":
        snapshot["ledger"] += b"{"
    elif fault == "bad_prefix":
        snapshot["receipts"] = HEADER + b'{"unknown"'
    elif fault == "wrong_digest":
        snapshot["receipts"] = HEADER + line(dict(receipt, line_sha256="f" * 64))[:-1]
    elif fault == "unbound_pool":
        pool = json.loads(ledger_bytes[len(HEADER):])
        del pool["first_seal_binding"]
        snapshot["ledger"] = HEADER + line(pool)
    elif fault == "no_pool":
        snapshot["ledger"] = HEADER
    elif fault == "missing_header":
        snapshot["receipts"] = raw[:-1]
    elif fault == "bad_closed_row":
        snapshot["receipts"] = HEADER + b"{}\n" + raw[:-1]
    ledger.write_bytes(snapshot["ledger"])
    PC.receipts_path(ledger).write_bytes(snapshot["receipts"])
    paths["known"].write_bytes(snapshot["floor"])
    try:
        result = K4._first_seal_decision(ctx, paths, ledger, lambda: refs)
    except K4.Refusal as refusal:
        assert refusal.code == K4.ERROR_BACKLOG_STATE_UNKNOWN
        assert expected == "unknown"
    else:
        assert result.backlog == expected


@pytest.mark.parametrize("tail,expected", [
    (b'{"schema":"tfm.e2e.', "open"),
    (b'{"code":"FLOOR_LOG_NOT_OPEN","details":', "open"),
    (b'{"stream_id":"other","code":"SEAL_DAMAGED","details":', "unknown"),
    (b'{"code":"SEAL_DAMAGED_AFTER_FINAL_GRADE","details":', "unknown"),
    (b'{"code":"SEAL_DAMAGED', "unknown"),
    (b'{"code":"SEAL_DAMAGED_AFTER', "unknown"),
    (b'{"code":"SEAL_LOSS', "unknown"),
    (b'{"code":"SEAL_LOSS","details":', "open"),
    (b'{"stream_id": "practice-local", "details":', "unknown"),
    (b'{"stream_id": "practice-local', "unknown"),
    (b'{"damage":{"ledger_line": 2,"line_sha256":', "unknown"),
    (b'{"file":"predictions/sealed_pools.receipts.jsonl","details":', "unknown"),
    (b'{"file":"predictions/sealed_pools.jsonl","details":', "unknown"),
    (b'{"code":"SEAL_FILE_NOT_OPEN","details":', "open"),
    (b'{"code":"FLOOR_LOG_NOT_OPEN","x":\xff', "unknown"),
    (b'broken bytes', "unknown"),
    (b'\n{"code":"FLOOR_LOG_NOT_OPEN","details":', "unknown"),
])
def test_cut_notice_tail(evidence, k4_write, tail, expected):
    ctx, snapshot, paths, _ = evidence
    paths["notices"].write_bytes(tail)
    code, _, floor = k4_write(ctx, snapshot, lambda: attempt(ctx, 5))
    assert code == (0 if expected == "open" else 2)
    assert (floor != HEADER) == (expected == "open")


@pytest.mark.parametrize("version,code,state", [
    (version, code, state)
    for version in ("v1", "v2")
    for code, state in (
        (PC.NOTICE_SEAL_DAMAGED, PC.ERROR_SEAL_DAMAGED),
        (PC.NOTICE_SEAL_DAMAGED_AFTER_GRADE, PC.GRADED_MISS),
        (PC.NOTICE_SEAL_LOSS_SEEN, None),
    )
] + [
    ("scraper", "FLOOR_LOG_NOT_OPEN", None),
    ("scraper", "SEAL_FILE_NOT_OPEN", None),
])
def test_owner_notice_every_cut(evidence, k4_write, version, code, state):
    ctx, snapshot, paths, _ = evidence
    path = paths["notices"]
    scraper = version == "scraper"
    if scraper:
        fields = dict(error_kind="lock", first_seen_utc=EARLY.replace("Z", ".000000Z"), period=1)
        if code == "FLOOR_LOG_NOT_OPEN":
            fields.update(file="predictions/outcome_known.jsonl", opens_but_changed=False)
        else:
            fields.update(file="predictions/sealed_pools.jsonl")
        assert ON.append_owner_notice(path, ON.build_notice(code, written_by="scraper", **fields))
    else:
        writer = PC if version == "v1" else ON
        grade = dict(schema=PC.SCHEMA_GRADE, state=state, arm_id="primary",
                     grading_version_id="synthetic-version", target=dict(date=TARGET[0], session=TARGET[1]),
                     damage={"evidence": [dict(code=PC.DMG_RECEIPT_OTHER_BYTES, ledger_line=2,
                                               line_sha256="a" * 64)]})
        assert writer.append_owner_notice(path, writer.owner_notice_for_grade(
            grade, written_by="grader", code=code))
    full = path.read_bytes()
    assert full.startswith(b'{"code":"' if scraper else b'{"arm_id"')
    code_start = len(b'{"code":"')
    mismatched = []
    for cut in range(1, len(full) + 1):
        tail = full[:cut]
        # The first two bytes are shared with seal notices. The seal-open guard
        # also shares early code letters and eventually names the ledger.
        shared_code = code == "SEAL_FILE_NOT_OPEN" and 0 < cut - code_start <= len("SEAL_")
        names_ledger = cut < len(full) and b"sealed_pools.jsonl" in tail
        blocks = not scraper or cut <= 2 or shared_code or names_ledger
        path.write_bytes(tail)
        rc, _, floor = k4_write(ctx, snapshot, lambda: attempt(ctx, 5))
        if (rc, floor == HEADER) != (2 if blocks else 0, blocks):
            mismatched.append(cut)
    assert not mismatched, f"{len(mismatched)} of {len(full)} cuts or whole lines differed: {mismatched}"


def test_cut_notice_keeps_earlier_seal_evidence(evidence, k4_write):
    ctx, snapshot, paths, _ = evidence
    notice = {"schema": PC.SCHEMA_OWNER_NOTICE, "code": PC.NOTICE_SEAL_DAMAGED_AFTER_GRADE}
    paths["notices"].write_bytes(line(notice) + b'{"code":"FLOOR_LOG_NOT_OPEN","details":')
    code, _, floor = k4_write(ctx, snapshot, lambda: None)
    assert (code, floor) == (2, HEADER)


def test_release_caller_lock_contract():
    contract = " ".join(K4.main.__doc__.split())
    assert "stage, grade and ledger locks in that order" in contract
    assert "even when the ledger file does not exist" in contract
    assert "through the pointer move and the sync of its directory" in contract
    assert ("Under the held ledger lock, call `_first_seal_decision` and "
            "`_sibling_seal_evidence` directly because `main()` takes the same lock "
            "again and would wait for itself.") in contract


@pytest.mark.parametrize("fault,subject", [
    ("G12", "grades"), ("N19", "attempt journal"), ("N06", "grades"),
    ("G06", "release"), ("N05", "release"), ("N04", "release"),
])
def test_attack_fault_cannot_open_backlog(evidence, k4_write, fault, subject):
    ctx, snapshot, paths, _ = evidence
    snapshot["ledger"], _, receipt = sealed(ctx)
    start = attempt(ctx, 5)
    refs = (start,)
    digest = receipt["line_sha256"]
    if fault in ("G12", "N06"):
        grade = dict(schema=PC.SCHEMA_GRADE, arm_id="primary",
                     target=dict(date=TARGET[0], session=TARGET[1]))
        if fault == "G12":
            grade.update(state=PC.SUPERSEDED, ledger_line=2, line_sha256=digest)
        else:
            grade.update(state=PC.ERROR_SEAL_DAMAGED, damage={"evidence": [
                dict(code=PC.DMG_RECEIPT_OTHER_BYTES, ledger_line=2, line_sha256=digest),
            ]})
        paths["grades"].write_bytes(line(grade))
    elif fault == "N19":
        snapshot["ledger"] += sealed(ctx, ledger_line=3)[0][len(HEADER):]
        refs = (start, start)
    else:
        arm, target = "primary", TARGET
        if fault == "G06":
            arm = "other"
            key = ["line", 2, digest, "a" * 64]
        else:
            if fault == "N05":
                target = NEXT
            else:
                snapshot["ledger"] = HEADER
            key = ["missing", arm, *target, "a" * 64]
        paths["release"].write_bytes(line(dict(
            schema=PC.SCHEMA_RELEASE_RECORD, stream_id=ctx.binding.stream_id,
            phase="released", grade_refs=[
                dict(state=PC.ERROR_SEAL_DAMAGED, arm_id=arm, grade_key=key),
            ],
        )))
    code, out, floor = k4_write(ctx, snapshot, lambda: refs)
    assert (code, floor) == (2, HEADER), fault
    assert subject in out.err, (fault, out.err)
