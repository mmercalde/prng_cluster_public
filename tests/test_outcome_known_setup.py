"""Synthetic tests for the seal setup files and their durable record."""

import hashlib
import json
import os
import pwd
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import pool_contract as PC
from utils import outcome_known_setup_state as setup

FILES = (
    "sealed_pools.jsonl",
    "sealed_pools.receipts.jsonl",
    "outcome_known.jsonl",
    "sealed_pools.jsonl.lock",
)
INTENT = "outcome_known_setup.intent.json"
COMPLETE = "outcome_known_setup.json"
PENDING = "outcome_known_setup.pending.json"
NOW = datetime(2025, 6, 1, 12, 34, 56, tzinfo=timezone.utc)
HEADER = (b'{"format_version":1,"created_by":"outcome-known-setup",'
          b'"created_utc":"2025-06-01T12:34:56Z"}\n')


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "practice"
    (root / "predictions").mkdir(parents=True)
    return root


def publish(root):
    return setup.publish_initial_files(
        root, "practice", revision="a" * 40, owner_reference="practice approval", now=NOW
    )


def test_four_headed_files_and_records(root):
    assert publish(root) == root / "predictions" / COMPLETE
    predictions = root / "predictions"
    assert {p.name for p in predictions.iterdir()} == {*FILES, INTENT, COMPLETE}
    assert PC.is_setup_header(HEADER[:-1])
    for name in FILES:
        assert (predictions / name).read_bytes() == HEADER
    record = json.loads((predictions / COMPLETE).read_bytes())
    assert record["stream_id"] == "practice"
    assert record["root"] == str(root)
    assert record["operator"] == pwd.getpwuid(os.geteuid()).pw_name
    assert record["operator_uid"] == os.geteuid()
    assert record["owner_reference"] == "practice approval"
    assert record["created_utc"] == "2025-06-01T12:34:56Z"
    assert record["revision"] == "a" * 40
    assert record["files"] == {
        f"predictions/{name}": hashlib.sha256(HEADER).hexdigest() for name in FILES
    }
    assert setup.validate_initial_headers(root, "practice", exact=True) == record
    with pytest.raises(setup.SetupError, match="already exists"):
        publish(root)


@pytest.mark.parametrize("name", FILES + (INTENT, COMPLETE, PENDING))
@pytest.mark.parametrize("kind", ["empty", "headed", "symlink", "directory", "hardlink"])
def test_existing_entry_refuses_without_changes(root, name, kind):
    predictions = root / "predictions"
    target = predictions / name
    if kind == "symlink":
        target.symlink_to(root / "absent")
    elif kind == "directory":
        target.mkdir()
    elif kind == "hardlink":
        source = root / "other"
        source.write_bytes(HEADER)
        target.hardlink_to(source)
    else:
        target.write_bytes(HEADER if kind == "headed" else b"")
    original = target.lstat()
    with pytest.raises(setup.SetupError, match="already exists"):
        publish(root)
    assert list(predictions.iterdir()) == [target]
    assert target.lstat() == original
    if kind in {"empty", "headed", "hardlink"}:
        assert target.read_bytes() == (b"" if kind == "empty" else HEADER)


@pytest.mark.parametrize("name", FILES + (INTENT, COMPLETE))
@pytest.mark.parametrize("kind", ["empty", "missing", "torn", "changed"])
def test_required_initial_state_refuses_damage(root, name, kind):
    publish(root)
    path = root / "predictions" / name
    if kind == "missing":
        path.unlink()
    elif kind == "torn":
        path.write_bytes(path.read_bytes()[:-1])
    else:
        path.write_bytes(b"" if kind == "empty" else HEADER.replace(b"2025", b"2026"))
    with pytest.raises(setup.SetupError):
        setup.validate_initial_headers(root, "practice")


def test_total_loss_and_crossed_stream_refuse(root):
    publish(root)
    with pytest.raises(setup.SetupError):
        setup.validate_initial_headers(root, "other")
    for entry in (root / "predictions").iterdir():
        entry.unlink()
    with pytest.raises(setup.SetupError):
        setup.validate_initial_headers(root, "practice")


@pytest.mark.parametrize("alias", ["root", "predictions"])
def test_symlink_directory_refuses(root, alias):
    if alias == "root":
        link = root.with_name("alias")
        link.symlink_to(root, target_is_directory=True)
        root = link
    else:
        predictions = root / "predictions"
        other = root / "other"
        predictions.rename(other)
        predictions.symlink_to(other, target_is_directory=True)
    with pytest.raises(setup.SetupError):
        publish(root)
    assert not list((root / "predictions").iterdir())


def test_competing_publishers(root):
    def attempt():
        try:
            publish(root)
        except setup.SetupError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(lambda _: attempt(), range(2)))
    assert results.count(True) == 1
    setup.validate_initial_headers(root, "practice", exact=True)


@pytest.mark.parametrize("boundary", range(1, 14))
def test_sync_failure_stops_publication_and_prevents_repeat(root, monkeypatch, boundary):
    real_fsync = os.fsync
    calls = 0

    def fail_at_boundary(fd):
        nonlocal calls
        calls += 1
        if calls == boundary:
            raise OSError("injected sync failure")
        real_fsync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_at_boundary)
        with pytest.raises(setup.SetupError, match="may be incomplete"):
            publish(root)
    predictions = root / "predictions"
    assert (predictions / INTENT).is_file()
    # At the final directory sync, the entire verified set can already be visible.
    if boundary < 13:
        with pytest.raises(setup.SetupError):
            setup.validate_initial_headers(root, "practice")
    existing = {p.name: p.read_bytes() for p in predictions.iterdir()}
    with pytest.raises(setup.SetupError, match="already exists"):
        publish(root)
    assert {p.name: p.read_bytes() for p in predictions.iterdir()} == existing


def test_k4_dry_run_and_write_use_published_headers(root, capsys):
    from types import SimpleNamespace

    from tests.test_k4_outcome_known_backfill import END, FIRST, FRONTIER, _pointer, _row, _run

    publish(root)
    predictions = root / "predictions"
    pointer = root / "daily3_current.json"
    _pointer(pointer, [_row(FRONTIER, "midday")])
    ledger, receipts, known, lock = (predictions / name for name in FILES)
    stream = SimpleNamespace(root=root, ledger=ledger)
    paths = (pointer, ledger, receipts, known, lock, predictions / INTENT, predictions / COMPLETE)
    before = [path.read_bytes() for path in paths]
    assert _run(stream, END, write=False) == 0
    assert "DRY RUN count=4" in capsys.readouterr().out
    assert [path.read_bytes() for path in paths] == before
    assert _run(stream, END) == 0
    assert "WRITE count=4" in capsys.readouterr().out
    assert known.read_bytes().startswith(HEADER)
    assert PC.OutcomeKnown(known).known((FIRST, "midday")) is not None
    setup.validate_initial_headers(root, "practice")


def test_existing_binder_and_first_append_use_published_headers(root):
    from types import SimpleNamespace

    from agents.watcher_loop import bind_stream
    from tests.test_k4_outcome_known_backfill import NEXT, _record

    publish(root)
    predictions = root / "predictions"
    ledger, receipts, known, lock = (predictions / name for name in FILES)
    ws = SimpleNamespace(
        root=str(root), stream_id="practice", watch_pointer=str(root / "daily3_current.json"),
        ledger_dir=str(predictions), ledger=str(ledger), receipts=str(receipts),
        grades=str(predictions / "pool_grades.jsonl"), known_log=str(known),
    )
    binding, fresh = bind_stream(ws)
    assert fresh and binding["sealed_ledger"] == str(ledger)
    lock_inode = lock.stat().st_ino
    result = PC.append_sealed(ledger, [_record(NEXT)], _now=lambda: "2025-06-13T02:00:00Z")
    assert result[0]["ledger_line"] == 2
    line_number, line_digest, *_ = PC.read_ledger(ledger)[0]
    assert line_number == 2
    assert (line_number, line_digest) in PC.read_receipts(receipts)
    assert lock.read_bytes() == HEADER and lock.stat().st_ino == lock_inode
    setup.validate_initial_headers(root, "practice")


def test_competing_file_creation_preserves_writer_bytes(root, monkeypatch):
    real_fsync = os.fsync
    injected = False
    ledger = root / "predictions" / FILES[0]

    def create_after_intent(fd):
        nonlocal injected
        real_fsync(fd)
        if not injected:
            ledger.write_bytes(b"synthetic competing writer\n")
            injected = True

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", create_after_intent)
        with pytest.raises(setup.SetupError, match="may be incomplete"):
            publish(root)
    assert ledger.read_bytes() == b"synthetic competing writer\n"
    with pytest.raises(setup.SetupError):
        setup.validate_initial_headers(root, "practice")


def test_import_preserves_unset_cuda_visibility():
    env = os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    result = subprocess.run(
        [sys.executable, "-B", "-c",
         "import os\n"
         "before = dict(os.environ)\n"
         "assert 'CUDA_VISIBLE_DEVICES' not in before\n"
         "from utils import outcome_known_setup_state\n"
         "assert 'CUDA_VISIBLE_DEVICES' not in os.environ\n"
         "assert dict(os.environ) == before\n"],
        cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_missing_predictions_reports_no_write(tmp_path):
    with pytest.raises(setup.SetupError, match=r"predictions/.*Nothing was written"):
        publish(tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("field,value", [
    ("root", None),
    ("stream_id", None),
    ("revision", None),
    ("owner_reference", None),
    ("now", None),
    ("now", datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=1)))),
], ids=["root", "stream", "revision", "owner", "clock", "utc-underflow"])
def test_invalid_setup_inputs_write_nothing(root, field, value):
    arguments = dict(root=root, stream_id="practice", revision="a" * 40,
                     owner_reference="practice approval", now=NOW)
    arguments[field] = value
    with pytest.raises(setup.SetupError) as error:
        setup.publish_initial_files(**arguments)
    assert "\n" not in str(error.value)
    assert list((root / "predictions").iterdir()) == []


@pytest.mark.parametrize("setup_first", [True, False], ids=["before-stage", "after-release"])
def test_practice_order_against_stage_and_release(root, tmp_path, capsys, setup_first):
    from types import SimpleNamespace

    from agents.watcher_loop import bind_stream
    from scripts import stage_release
    from tests.test_k4_outcome_known_backfill import (
        END, FRONTIER, NEXT, _publish, _record, _row, _run,
    )

    history = [_row(FRONTIER, "midday")]
    identity = _publish(root, history, f"{FRONTIER}T23:30:00Z")
    identity["dataset_lineage_id"] = "practice-practice-L001"
    paths = stage_release.stream_paths(root)
    paths["current"].write_text(json.dumps(identity), encoding="utf-8")
    ledger, receipts, known, lock = (paths["known"].parent / name for name in FILES)
    stream = SimpleNamespace(root=root, ledger=ledger)
    vault = tmp_path / "synthetic_vault.json"
    draw = _row(NEXT, "midday")
    vault.write_text(json.dumps([draw]), encoding="utf-8")
    delay = tmp_path / "synthetic_release_delay.json"
    delay.write_text(json.dumps({"schema": stage_release.SCHEMA_DELAY,
                                 "release_delay_seconds": 0}), encoding="utf-8")
    args = ["--root", str(root), "--stream-id", "practice"]

    if setup_first:
        publish(root)
        ws = SimpleNamespace(root=str(root), stream_id="practice",
                             watch_pointer=str(paths["current"]), ledger_dir=str(ledger.parent),
                             ledger=str(ledger), receipts=str(receipts),
                             grades=str(paths["grades"]), known_log=str(known))
        binding, fresh = bind_stream(ws)
        assert fresh and binding["sealed_ledger"] == str(ledger)
        assert _run(stream, END, write=False) == 0
        assert "DRY RUN count=4" in capsys.readouterr().out
        header = lock.read_bytes()
        lock.write_bytes(b"")
        assert _run(stream, END, write=False) == 2
        assert f"{lock.name} (empty)" in capsys.readouterr().err
        lock.write_bytes(header)
        sealed_at = f"{NEXT}T02:00:00Z"
        record = _record(NEXT, generated=sealed_at, rows=history, identity=identity)
        receipt, = PC.append_sealed(ledger, [record], _now=lambda: sealed_at)
        assert receipt["ledger_line"] == 2

    assert stage_release.main(args + ["--stage", "--source", f"vault:{vault}", "--primary-arm", "k4-synthetic",
                                      "--delay-config", str(delay)]) == 0
    assert PC.OutcomeKnown(known).known((NEXT, "midday")) is not None
    release_args = args + ["--release", "--primary-arm", "k4-synthetic",
                           "--delay-config", str(delay)]
    assert stage_release.main(release_args) == stage_release.EXIT_NOT_READY
    candidate = stage_release.read_pointer(paths["candidate"], "practice")
    grades = PC.grade_sealed_ledger(
        ledger, paths["grades"], candidate, history + [draw],
        search_dirs=[root], publications=PC.Publications([root]), outcome_known=known,
        due_targets=[(NEXT, "midday")], arms=["k4-synthetic"],
    )
    expected = PC.GRADED_HIT if setup_first else PC.ERROR_MISSING
    assert [grade["state"] for grade in grades["new"]] == [expected]
    assert stage_release.main(release_args) == 0
    assert stage_release.read_pointer(paths["current"], "practice").sha256 == candidate.sha256

    if setup_first:
        assert _run(stream, END, write=False) == 2
        assert "contains a seal receipt" in capsys.readouterr().err
    else:
        assert known.is_file() and paths["grades"].is_file()
        with pytest.raises(setup.SetupError, match="already exists: outcome_known.jsonl"):
            publish(root)
