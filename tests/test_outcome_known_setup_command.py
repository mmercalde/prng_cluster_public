"""Command acceptance using a temporary stream and synthetic records."""

import json

import pytest


def invoke(root, write=False):
    from scripts import outcome_known_setup

    arguments = [str(root), "Synthetic Operator"]
    return outcome_known_setup.main(arguments + (["--write"] if write else []))


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_look_write_and_repeat(tmp_path, capsys):
    root = tmp_path / "synthetic"
    root.mkdir()
    assert invoke(root) == 0
    assert not list(root.iterdir())
    assert "would" in capsys.readouterr().out
    assert invoke(root, True) == 0
    files = snapshot(root)
    record = json.loads((root / "predictions/outcome_known_setup.json").read_bytes())
    assert record["owner_reference"] == "Synthetic Operator"
    assert record["created_utc"].endswith("Z")
    assert invoke(root) == invoke(root, True) == 0
    assert "already done" in capsys.readouterr().out
    assert snapshot(root) == files


FAULTS = [
    ("predictions/sealed_pools.jsonl", "", "sealed_pools.jsonl"),
    ("predictions/sealed_pools.receipts.jsonl", "", "sealed_pools.receipts.jsonl"),
    ("predictions/sealed_pools.jsonl.lock", "", "sealed_pools.jsonl.lock"),
    ("predictions/outcome_known.jsonl", "", "outcome_known.jsonl"),
    ("predictions/next_draw_prediction.json", '{"pool_sha256":"synthetic"}', "next_draw_prediction.json"),
    ("predictions/history/predictions_synthetic.json", "{", "predictions_synthetic.json"),
    ("predictions/pool_grades.jsonl", "{}\n", "pool_grades.jsonl"),
    ("predictions/owner_notices.jsonl", '{"pool_id":"fake"}\n', "owner_notices.jsonl"),
    ("predictions/release_record.jsonl", '{"grade_refs":[{"grade_key":"fake"}]}\n', "grade"),
    ("predictions/release_record.jsonl", '{"pool_id":"fake"}\n', "pool"),
    ("predictions/release_record.jsonl", '{"phase":"released"}\n', "first stage"),
    ("daily3_candidate.json", "{}", "first stage"),
    ("predictions/stage_report.json", "{}", "first stage"),
    (".loop_workspace.claim", "claim", ".loop_workspace.claim"),
    ("loop_runs/cyc_synthetic/children.jsonl", "{}\n", "cyc_synthetic"),
]


@pytest.mark.parametrize("path,body,reason", FAULTS, ids=[
    "ledger", "receipts", "ledger-lock", "floor-log", "prediction", "archive",
    "grades", "pool-notice", "grade-release", "pool-release", "released-line",
    "candidate", "stage-report", "workspace-claim", "open-cycle",
])
def test_evidence_refusal(tmp_path, capsys, path, body, reason):
    root = tmp_path / "synthetic"
    evidence = root / path
    evidence.parent.mkdir(parents=True)
    evidence.write_text(body)
    before = snapshot(root)
    for write in [False, True]:
        assert invoke(root, write) == 2
        assert reason in capsys.readouterr().err
        assert snapshot(root) == before


def test_unreadable_release_refuses(tmp_path, capsys):
    root = tmp_path / "synthetic"
    evidence = root / "predictions/release_record.jsonl"
    evidence.parent.mkdir(parents=True)
    evidence.write_bytes(b'{"phase":"released"')
    assert invoke(root, True) == 2
    assert "release_record.jsonl" in capsys.readouterr().err


@pytest.mark.parametrize("operation,boundary", [
    *(("write", n) for n in range(1, 7)),
    *(("fsync", n) for n in range(1, 16)),
    *(("link", n) for n in range(1, 8)),
    ("unlink", 1),
])
def test_process_exit_at_publication_boundary(tmp_path, operation, boundary):
    import multiprocessing
    import os

    from scripts import outcome_known_setup  # Load dependencies before intercepting system calls.

    root = tmp_path / "synthetic"
    root.mkdir()

    def interrupted():
        original = getattr(os, operation)
        calls = 0

        def halt(*args, **kwargs):
            nonlocal calls
            result = original(*args, **kwargs)
            calls += 1
            if calls == boundary:
                os._exit(91)
            return result

        setattr(os, operation, halt)
        os._exit(outcome_known_setup.main([str(root), "First Operator", "--write"]))

    child = multiprocessing.get_context("fork").Process(target=interrupted)
    child.start()
    child.join(timeout=5)
    if child.is_alive():
        child.kill()
        child.join()
    assert child.exitcode == 91
    intent = root / "predictions/outcome_known_setup.intent.json"
    evidence = intent.read_bytes() if intent.exists() else None
    assert invoke(root) == invoke(root, True) == 0
    if evidence is not None:
        assert intent.read_bytes() == evidence
        assert json.loads(evidence)["owner_reference"] == "First Operator"
    assert not (intent.parent / "outcome_known_setup.pending.json").exists()
    assert invoke(root) == 0


def test_interrupted_setup_refuses_later_activity(tmp_path, monkeypatch, capsys):
    from scripts.outcome_known_setup import setup

    root = tmp_path / "synthetic"
    root.mkdir()
    original = setup._publish_file

    def interrupt(fd, name, content, mode=0o600):
        original(fd, name, content, mode)
        if name.endswith(".intent.json"):
            raise OSError("interrupted after intent")

    with monkeypatch.context() as patch:
        patch.setattr(setup, "_publish_file", interrupt)
        assert invoke(root, True) == 2
    capsys.readouterr()
    (root / "predictions/sealed_pools.jsonl.lock").write_bytes(b"")
    before = snapshot(root)
    assert invoke(root, True) == 2
    assert "sealed_pools.jsonl.lock" in capsys.readouterr().err
    assert snapshot(root) == before


@pytest.fixture
def stream(tmp_path):
    from types import SimpleNamespace

    from scripts import stage_release as stage
    from tests.test_k4_outcome_known_backfill import FRONTIER, NEXT, _publish, _row

    root = tmp_path / "synthetic"
    root.mkdir()
    history = [_row(FRONTIER, "midday")]
    current = _publish(root, history, f"{FRONTIER}T23:30:00Z")
    current["dataset_lineage_id"] = "practice-synthetic-L001"
    paths = stage.stream_paths(root)
    paths["current"].write_text(json.dumps(current))
    draw = _row(NEXT, "midday")
    vault = tmp_path / "synthetic_vault.json"
    vault.write_text(json.dumps([draw]))
    delay = tmp_path / "synthetic_delay.json"
    delay.write_text(json.dumps({"schema": stage.SCHEMA_DELAY, "release_delay_seconds": 0}))
    ledger = paths["known"].parent / "sealed_pools.jsonl"
    args = ["--root", str(root), "--stream-id", "synthetic"]
    return SimpleNamespace(root=root, ledger=ledger, history=history, current=current,
                           paths=paths, draw=draw, vault=vault, delay=delay, args=args)


def _stage(stream):
    from scripts import stage_release

    return stage_release.main(stream.args + ["--stage", "--source", f"vault:{stream.vault}", "--primary-arm",
                                             "k4-synthetic", "--delay-config", str(stream.delay)])


def _seal(stream):
    import pool_contract as PC
    from tests.test_k4_outcome_known_backfill import NEXT, _record

    at = f"{NEXT}T02:00:00Z"
    return PC.append_sealed(
        stream.ledger, [_record(NEXT, generated=at, rows=stream.history, identity=stream.current)],
        _now=lambda: at,
    )[0]["ledger_line"]


@pytest.mark.parametrize("writer,setup_first", [
    ("stage", False), ("stage", True), ("sealer", False), ("sealer", True),
    ("k4", False), ("k4", True), ("setup", True),
])
def test_writer_races(stream, writer, setup_first, monkeypatch, capsys):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from threading import Event

    import pool_contract as PC
    from scripts import outcome_known_backfill as k4, outcome_known_setup as cli
    from tests.test_k4_outcome_known_backfill import _run
    from scripts.outcome_known_setup import setup

    run_writer = {"stage": lambda: _stage(stream), "sealer": lambda: _seal(stream),
                  "k4": lambda: _run(stream), "setup": lambda: invoke(stream.root, True)}[writer]
    paused = Event()
    release = Event()
    arrived = Event()
    original_stage_lock = cli._stage_lock
    original_link = setup._link_file
    original_pc_lock = PC.file_lock
    original_k4_lock = k4._existing_ledger_lock

    @contextmanager
    def stage_lock(*args, **kwargs):
        if not setup_first:
            paused.set()
            assert release.wait(5)
        elif writer == "setup" and paused.is_set():
            arrived.set()
        with original_stage_lock(*args, **kwargs):
            yield

    def link(fd, source, name):
        original_link(fd, source, name)
        if setup_first and name == stream.ledger.name + ".lock":
            paused.set()
            assert release.wait(5)

    @contextmanager
    def pc_lock(path):
        arrived.set()
        with original_pc_lock(path):
            yield

    @contextmanager
    def k4_lock(path):
        arrived.set()
        with original_k4_lock(path):
            yield

    monkeypatch.setattr(cli, "_stage_lock", stage_lock)
    monkeypatch.setattr(setup, "_link_file", link)
    monkeypatch.setattr(PC, "file_lock", pc_lock)
    monkeypatch.setattr(k4, "_existing_ledger_lock", k4_lock)
    with ThreadPoolExecutor(max_workers=2) as workers:
        command = workers.submit(invoke, stream.root, True)
        try:
            assert paused.wait(5)
            other = workers.submit(run_writer)
            assert arrived.wait(5)
            if setup_first:
                assert not other.done()
            else:
                assert other.result(timeout=5) == {"stage": 0, "sealer": 1, "k4": 2}[writer]
        finally:
            release.set()
        assert command.result(timeout=5) == (0 if setup_first or writer == "k4" else 2)
        if setup_first:
            assert other.result(timeout=5) == {"stage": 0, "sealer": 2, "k4": 0, "setup": 0}[writer]
        if writer == "setup":
            assert "already done" in capsys.readouterr().out


def test_first_use_practice_stream(stream, capsys):
    import pool_contract as PC
    from agents import watcher_loop as loop
    from scripts import stage_release
    from tests.test_k4_outcome_known_backfill import END, NEXT, UTC_TOMORROW, _row, _run

    assert invoke(stream.root) == 0
    assert invoke(stream.root, True) == 0
    assert invoke(stream.root) == 0
    ws = loop.Workspace(stream.root, {"stream": {
        "stream_id": "synthetic", "watch_pointer": str(stream.paths["current"]),
        "ledger_dir": str(stream.ledger.parent),
    }})
    binding, fresh = loop.bind_stream(ws)
    assert fresh
    loop.write_json_atomic(str(stream.ledger.parent / loop.BINDING_NAME), binding)
    assert _run(stream, END, write=False) == 0

    assert _stage(stream) == 0
    candidate = stage_release.read_pointer(stream.paths["candidate"], "synthetic")
    grades = PC.grade_sealed_ledger(
        stream.ledger, stream.paths["grades"], candidate, stream.history + [stream.draw],
        search_dirs=[stream.root], publications=PC.Publications([stream.root]),
        outcome_known=stream.paths["known"], due_targets=[(NEXT, "midday")], arms=["k4-synthetic"],
    )
    assert [grade["state"] for grade in grades["new"]] == [PC.ERROR_MISSING]
    args = stream.args + ["--release", "--primary-arm", "k4-synthetic", "--delay-config", str(stream.delay)]
    assert stage_release.main(args) == 0
    assert loop.bind_stream(ws) == (binding, False)

    from tests.test_k4_outcome_known_backfill import _record

    at = f"{UTC_TOMORROW}T02:00:00Z"
    record = _record(UTC_TOMORROW, generated=at, rows=stream.history + [stream.draw],
                     identity={"sha256": candidate.sha256})
    receipt, = PC.append_sealed(stream.ledger, [record], _now=lambda: at)
    assert receipt["ledger_line"] == 2
    stream.vault.write_text(json.dumps([_row(UTC_TOMORROW, "midday")]))
    assert _stage(stream) == 0
    assert PC.OutcomeKnown(stream.paths["known"]).known((UTC_TOMORROW, "midday")) is not None
    capsys.readouterr()
    assert _run(stream, END, write=False) == 2
    assert "contains a seal receipt" in capsys.readouterr().err



def test_reports_from_actual_stage_directory(tmp_path, capsys):
    root = tmp_path / "synthetic"
    run = root / "data/dataset_staging/runs/scraper-synthetic"
    run.mkdir(parents=True)
    (run / "stage_report.json").write_text('{"mode":"stage"}')
    assert invoke(root, True) == 2
    assert "first stage" in capsys.readouterr().err


def test_split_loop_workspace_refuses(tmp_path, capsys):
    from agents import watcher_loop as loop

    root = tmp_path / "synthetic"
    root.mkdir()
    marker = root / loop.MARKER_NAME
    marker.write_text(json.dumps({
        "schema": loop.SCHEMA_WORKSPACE, "workspace": str(root),
        "stream": {"stream_id": "synthetic",
                   "watch_pointer": str(root / "loop_pub/daily3_current.json"),
                   "ledger_dir": str(root / "loop_ledger")},
    }))
    assert invoke(root, True) == 2
    assert loop.MARKER_NAME in capsys.readouterr().err
    assert list(root.iterdir()) == [marker]


def test_predictions_symlink_refuses(tmp_path, capsys):
    root = tmp_path / "synthetic"
    root.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    (root / "predictions").symlink_to(other, target_is_directory=True)
    assert invoke(root, True) == 2
    assert "predictions" in capsys.readouterr().err
    assert not list(other.iterdir())


def test_completed_damage_refuses_without_repair(tmp_path, capsys):
    root = tmp_path / "synthetic"
    root.mkdir()
    assert invoke(root, True) == 0
    capsys.readouterr()
    (root / "predictions/sealed_pools.jsonl").unlink()
    before = snapshot(root)
    assert invoke(root, True) == 2
    assert "sealed_pools.jsonl" in capsys.readouterr().err
    assert snapshot(root) == before


@pytest.mark.parametrize("sign", [
    {}, {"reason": "sealed"}, {"hand_on": {"ledger_line": 1}},
    {"seal_refs": {"synthetic": {"record_sha256": "f" * 64}}},
])
def test_terminal_cycle_seal(tmp_path, capsys, sign):
    cycle = tmp_path / "loop_runs/cyc_synthetic/cycle.json"
    cycle.parent.mkdir(parents=True)
    cycle.write_text(json.dumps({"schema": "tfm.loop.cycle.v1", "state": "COMPLETE", **sign}))
    before = snapshot(tmp_path)
    assert invoke(tmp_path) == (2 if sign else 0)
    if sign:
        assert str(cycle) in capsys.readouterr().err
        assert invoke(tmp_path, True) == 2
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("name,length", [
    ("sealed_pools.jsonl", None), ("sealed_pools.jsonl", 0),
    ("sealed_pools.jsonl", 93), ("sealed_pools.jsonl", 200),
    ("sealed_pools.receipts.jsonl", 93), ("sealed_pools.receipts.jsonl", "damaged"),
])
def test_scraper_seal_mark(tmp_path, capsys, name, length):
    from utils.scraper_guards import backlog_closed

    marks = tmp_path / "data/dataset_staging/marks"
    marks.mkdir(parents=True)
    mark = marks / (name + ".mark.json")
    if length == "damaged":
        mark.write_text("{")
    elif length is not None:
        mark.write_text(json.dumps({"mark": {"length": length, "lines": int(bool(length)),
                                            "sha256": "a" * 64,
                                            "time_utc": "2025-06-10T23:00:00Z"}}))
    before = snapshot(tmp_path)
    ledger = tmp_path / "predictions/sealed_pools.jsonl"
    closed = backlog_closed(ledger, ledger.with_name("pool_grades.jsonl"), marks)
    assert invoke(tmp_path) == (2 if closed else 0)
    if closed:
        assert str(mark) in capsys.readouterr().err
        assert invoke(tmp_path, True) == 2
    assert snapshot(tmp_path) == before


def test_old_prediction_output(tmp_path, capsys):
    predictions = [
        tmp_path / "predictions/next_draw_prediction.json",
        tmp_path / "predictions/history/predictions_synthetic.json",
    ]
    predictions[1].parent.mkdir(parents=True)
    for path in predictions:
        path.write_text('{"predictions": [123], "pool_size": 1}')
    before = snapshot(tmp_path)
    assert invoke(tmp_path) == 0
    output = capsys.readouterr().out
    for path in predictions:
        assert f"{path}: old prediction output, names no sealed pool" in output
    assert snapshot(tmp_path) == before
    assert invoke(tmp_path, True) == 0
    assert all(snapshot(tmp_path)[path] == body for path, body in before.items())


def test_folder_is_first_and_required(tmp_path, monkeypatch, capsys):
    from scripts import outcome_known_setup

    monkeypatch.chdir(tmp_path)
    for argv in ([], ["", "Synthetic Operator", "--write"]):
        try:
            result = outcome_known_setup.main(argv)
        except SystemExit as exc:
            result = exc.code
        assert result == 2
        assert not list(tmp_path.iterdir())
    capsys.readouterr()
    assert invoke(tmp_path, True) == 0
    assert capsys.readouterr().out.splitlines()[0] == f"Setup folder: {tmp_path}"


@pytest.mark.parametrize("sign,refused", [
    ({"code": "ERROR_BACKLOG_STATE_UNKNOWN", "fault": "MISSING"}, False),
    ({"code": "ERROR_BACKLOG_STATE_UNKNOWN", "fault": "MISSING",
      "seal_shown_by": "sealed_pools.jsonl"}, True),
    ({"code": "ERROR_BACKLOG_STATE_UNKNOWN", "fault": "MISSING",
      "seal_shown_keys": [{"date": "2025-06-11", "session": "midday"}]}, True),
    ({"code": "ERROR_BACKLOG_STATE_UNKNOWN", "fault": "BAD_LINES", "bad_lines": [1]}, True),
    ({"code": "ERROR_FIRST_SEAL_UNKNOWN"}, True),
    ({"code": "RESOLVED", "file": "predictions/sealed_pools.jsonl",
      "resolves": "SEAL_FILE_NOT_OPEN"}, True),
    ({"code": "RESOLVED", "file": "predictions/outcome_known.jsonl",
      "resolves": "FLOOR_LOG_NOT_OPEN"}, False),
])
def test_notice_that_shows_a_seal(tmp_path, capsys, sign, refused):
    from utils import owner_notice

    sign = dict(sign)
    code = sign.pop("code")
    if code == "ERROR_FIRST_SEAL_UNKNOWN":  # today's writer refuses it, its reader accepts it
        line = json.dumps({"schema": owner_notice.SCHEMA_V2, "code": code}) + "\n"
    else:
        if code == "RESOLVED":
            fields = {"reason": "OPENS_AGAIN", "resolves": {
                "code": sign["resolves"], "file": sign["file"],
                "first_seen_utc": "2025-06-10T23:00:00.000000Z"}}
        else:
            fields = {"file": "sealed_pools.receipts.jsonl", "bad_lines": [],
                      "seal_shown_by": None, "seal_shown_keys": [],
                      "candidate_version_id": "daily3-20250611T000000000000Z-" + "a" * 12,
                      "candidate_keys": [], **sign}
        notice = owner_notice.build_notice(code, written_by="k4", **fields)
        assert owner_notice.append_owner_notice(tmp_path / "predictions/owner_notices.jsonl", notice)
        line = None
    path = tmp_path / "predictions/owner_notices.jsonl"
    if line is not None:
        path.parent.mkdir()
        path.write_text(line)
        path.with_name(path.name + ".lock").touch()
    before = snapshot(tmp_path)
    assert invoke(tmp_path) == (2 if refused else 0)
    if refused:
        assert str(path) in capsys.readouterr().err
    assert snapshot(tmp_path) == before
    assert invoke(tmp_path, True) == (2 if refused else 0)


@pytest.mark.parametrize("reason,ledger,receipts,refused", [
    ("interrupted", None, None, False), ("interrupted", 0, 0, False),
    ("interrupted", 93, 93, False),
    ("partial_seal", None, None, True), ("readback_mismatch", None, None, True),
    ("interrupted", 500, 0, True), ("interrupted", 0, 300, True),
])
def test_stopped_cycle_that_shows_a_seal(tmp_path, capsys, reason, ledger, receipts, refused):
    cycle = tmp_path / "loop_runs/cyc_synthetic"
    cycle.mkdir(parents=True)
    (cycle / "cycle.json").write_text(json.dumps(
        {"schema": "tfm.loop.cycle.v1", "state": "STOPPED", "reason": reason}))
    if ledger is not None:
        (cycle / "pre_seal.json").write_text(json.dumps(
            {"ledger": {"exists": bool(ledger), "bytes": ledger},
             "receipts": {"exists": bool(receipts), "bytes": receipts}}))
    before = snapshot(tmp_path)
    assert invoke(tmp_path) == (2 if refused else 0)
    if refused:
        assert str(cycle) in capsys.readouterr().err
    assert snapshot(tmp_path) == before
    assert invoke(tmp_path, True) == (2 if refused else 0)


@pytest.mark.parametrize("name,body,refused", [
    ("sealed_pools.jsonl", None, False), ("sealed_pools.receipts.jsonl", None, False),
    ("sealed_pools.jsonl", b"h" * 92 + b"\n", False),
    ("sealed_pools.jsonl", b"s" * 450 + b"\n", True),
    ("sealed_pools.receipts.jsonl", b"s" * 300 + b"\n", True),
    ("sealed_pools.jsonl", "cannot be opened", True),
], ids=["no-ledger", "no-receipts", "header-only", "ledger-line", "receipt-line", "not-open"])
def test_scraper_run_report_that_shows_a_seal(tmp_path, capsys, name, body, refused):
    from utils.scraper_guards import FileTrial, dump

    # The status is the scraper's own, from a trial in another folder that is not the stream.
    other, root = tmp_path / "other", tmp_path / "synthetic"
    (other / "predictions").mkdir(parents=True)
    if body == "cannot be opened":
        (other / "predictions" / name).mkdir()
    elif body is not None:
        (other / "predictions" / name).write_bytes(body)
    status = FileTrial(other, "predictions/" + name, locks=[], marks=other / "marks",
                       notices=other / "notices.jsonl", repeat_seconds=60, floor=False).run(1.0)
    report = root / "data/dataset_staging/runs/scraper-synthetic/run_report.json"
    report.parent.mkdir(parents=True)
    report.write_bytes(dump({"floor_log": {"mark": None}, name: status}))
    before = snapshot(root)
    assert invoke(root) == (2 if refused else 0)
    if refused:
        assert str(report) in capsys.readouterr().err
    assert snapshot(root) == before
    assert invoke(root, True) == (2 if refused else 0)
