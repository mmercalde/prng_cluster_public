"""s390a re-attack on B160 round 5 (Codex). CPU only.

Every database here is made by the b1dee15 constructor itself (database_system.py read
from git at b1dee15), so the schema is the one the live prng_analysis.db has on the day
B160 lands. Without git the test is skipped, not faked.

HELD tests (round 5): readers never migrate and never write; only writers migrate.
  test_held_reader_writes_nothing_on_b1dee15_db
  test_held_reader_during_uncommitted_migration
  test_held_readonly_b1dee15_db_reader_reads_writer_fails_named
  test_held_reader_then_writer_same_process
  test_held_skip_line_does_not_swallow_db_errors
Replacement for s388a's obsolete concurrent-open test (item 7):
  test_concurrent_first_writers_on_b1dee15_db_migrate_once
Run: python3 -m pytest -p no:cacheprovider -q tests/attack_s390a
"""
import hashlib
import logging
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

from database_system import DistributedPRNGDatabase
try:
    from utils.step1_run_identity import new_step1_run_id
except ImportError:  # b1dee15 has no utils.step1_run_identity; same id shape, so BASE runs too
    from uuid import uuid4

    def new_step1_run_id():
        return f"step1_{uuid4().hex}"

REPO = Path(__file__).resolve().parents[2]
BASE_COMMIT = "b1dee15"
PARAMS = dict(window_size=8, offset=1, skip_min=0, skip_max=5, time_of_day="evening",
              forward_threshold=0.5, reverse_threshold=0.5)


def _base_module(tmp_path):
    try:
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:database_system.py"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("needs git and commit b1dee15 to build a true b1dee15 database")
    f = tmp_path / "database_system_b1dee15.py"
    f.write_text(src)
    spec = spec_from_file_location("database_system_b1dee15", f)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def b1dee15_db(tmp_path, name="prng_analysis.db"):
    """Create the database with the b1dee15 constructor and one legacy row."""
    path = str(tmp_path / name)
    base = _base_module(tmp_path)
    old = base.DistributedPRNGDatabase(path)
    old.write_step1_trial("step1_java_lcg_0", "s", 0, "java_lcg", 0, 9, PARAMS, 5.0, 1, 1, 1)
    old.write_downstream_score("step1_java_lcg_0", 0.1, 0.2, 0.3, 0.9)
    assert "run_id_verified" not in columns(path)
    return path


def columns(path):
    with closing(sqlite3.connect(path)) as c:
        return [r[1] for r in c.execute("PRAGMA table_info(step1_trial_history)")]


def rows(path):
    with closing(sqlite3.connect(path)) as c:
        return c.execute("SELECT * FROM step1_trial_history ORDER BY id").fetchall()


def file_digest(path):
    h = hashlib.sha256()
    for p in (path, path + "-wal"):
        h.update(Path(p).read_bytes() if os.path.exists(p) else b"<absent>")
    return h.hexdigest()


def write(db, run_id, trial, score):
    db.write_step1_trial(run_id, "s", trial, "java_lcg", 0, 9, PARAMS, score, 1, 1, int(score))


def test_held_reader_writes_nothing_on_b1dee15_db(tmp_path, monkeypatch):
    # Readers never migrate: every statement a reader sends is traced, and the file and
    # its WAL are byte-identical afterwards; data_version seen by another connection is unchanged.
    path = b1dee15_db(tmp_path)
    watcher = sqlite3.connect(path)
    v0 = watcher.execute("PRAGMA data_version").fetchone()[0]
    d0 = file_digest(path)
    connect = sqlite3.connect
    sent = []

    def traced(*a, **k):
        c = connect(*a, **k)
        c.set_trace_callback(lambda s: sent.append(" ".join(s.split()).upper()))
        return c

    monkeypatch.setattr(sqlite3, "connect", traced)
    got = DistributedPRNGDatabase(path).get_best_step1_params("java_lcg")
    monkeypatch.setattr(sqlite3, "connect", connect)
    assert [(r["run_id"], r["downstream_score"]) for r in got] == [("step1_java_lcg_0", 0.9)]
    bad = [s for s in sent if s.startswith(("BEGIN", "ALTER", "INSERT", "UPDATE", "DELETE"))]
    assert not bad, bad
    assert watcher.execute("PRAGMA data_version").fetchone()[0] == v0
    assert file_digest(path) == d0
    assert "run_id_verified" not in columns(path)
    watcher.close()


def test_held_reader_during_uncommitted_migration(tmp_path):
    # Migration racing a read: a writer holds BEGIN IMMEDIATE plus an uncommitted ALTER.
    # A reader opens and reads at once from its snapshot; the writer then commits.
    path = b1dee15_db(tmp_path)
    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    holder.execute("ALTER TABLE step1_trial_history ADD COLUMN run_id_verified INTEGER NOT NULL DEFAULT 0")
    try:
        t = time.monotonic()
        got = DistributedPRNGDatabase(path).get_best_step1_params("java_lcg")
        assert time.monotonic() - t < 1.0
        assert [r["run_id"] for r in got] == ["step1_java_lcg_0"]
        holder.execute("COMMIT")
    finally:
        if holder.in_transaction:
            holder.execute("ROLLBACK")
        holder.close()
    # A writer after the committed migration must not ALTER again.
    rid = new_step1_run_id()
    write(DistributedPRNGDatabase(path), rid, 0, 7.0)
    assert columns(path).count("run_id_verified") == 1
    assert [(r[1], r[-1]) for r in rows(path)] == [("step1_java_lcg_0", 0), (rid, 1)]


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores file modes")
def test_held_readonly_b1dee15_db_reader_reads_writer_fails_named(tmp_path, caplog):
    path = b1dee15_db(tmp_path)
    with closing(sqlite3.connect(path)) as c:
        c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    os.chmod(path, 0o444)
    try:
        got = DistributedPRNGDatabase(path).get_best_step1_params("java_lcg")
        assert [r["run_id"] for r in got] == ["step1_java_lcg_0"]
        rid = new_step1_run_id()
        with caplog.at_level(logging.WARNING):
            write(DistributedPRNGDatabase(path), rid, 0, 7.0)
        # The writer may not silently drop the row: the failure is a named warning.
        assert "write_step1_trial failed" in caplog.text and "readonly" in caplog.text, caplog.text
    finally:
        # A reader on a 0444 WAL database creates path-wal with mode 0444; writers stay
        # read-only until it is restored too. Same at b1dee15 (pre-existing, not B160).
        for f in (path, path + "-wal", path + "-shm"):
            if os.path.exists(f):
                os.chmod(f, 0o644)
    assert "run_id_verified" not in columns(path)
    write(DistributedPRNGDatabase(path), rid, 0, 7.0)
    assert columns(path).count("run_id_verified") == 1
    assert [(r[1], r[-1]) for r in rows(path)] == [("step1_java_lcg_0", 0), (rid, 1)]


def test_held_reader_then_writer_same_process(tmp_path):
    path = b1dee15_db(tmp_path)
    reader, writer = DistributedPRNGDatabase(path), DistributedPRNGDatabase(path)
    assert [r["run_id"] for r in reader.get_best_step1_params("java_lcg")] == ["step1_java_lcg_0"]
    rid = new_step1_run_id()
    write(writer, rid, 0, 7.0)
    got = reader.get_best_step1_params("java_lcg")
    # Old row still ranks first by its pre-B160 downstream score 0.9 vs trial 7.0? No:
    # COALESCE(0.9, 5.0)=0.9 < COALESCE(NULL, 7.0)=7.0, so the new row ranks first.
    assert [r["run_id"] for r in got] == [rid, "step1_java_lcg_0"]
    # The legacy write-back target is refused and named; the old row's score is untouched.
    assert writer.write_downstream_score("step1_java_lcg_0", 0, 0, 0, 0.0) == 0
    assert rows(path)[0][23] == 0.9


def test_held_skip_line_does_not_swallow_db_errors(tmp_path, caplog):
    # The id refusal (database_system.py:535) returns before any I/O. A real database error
    # on a verified id must still be logged as a failure, not as a skip.
    d = tmp_path / "is_a_dir.db"
    d.mkdir()
    db = DistributedPRNGDatabase.__new__(DistributedPRNGDatabase)
    db.db_path = str(d)
    rid = new_step1_run_id()
    with caplog.at_level(logging.WARNING):
        assert db.write_downstream_score(rid, 0, 0, 0, 0.5) == 0
        assert db.write_downstream_score("step1_java_lcg_0", 0, 0, 0, 0.5) == 0
    msgs = [r.getMessage() for r in caplog.records]
    assert any("write_downstream_score failed" in m for m in msgs), msgs
    assert not any("skipped" in m and rid in m for m in msgs), msgs
    assert any("cause=unverified_step1_run_id run_id=step1_java_lcg_0" in m for m in msgs), msgs


_WRITER = r"""
import sys, time, logging
sys.path.insert(0, sys.argv[1])
logging.basicConfig(level=logging.WARNING)
from database_system import DistributedPRNGDatabase
from uuid import uuid4
db = DistributedPRNGDatabase(sys.argv[2])
rid = f"step1_{uuid4().hex}"
t = float(sys.argv[3])
while time.time() < t:
    pass
db.write_step1_trial(rid, "s", 0, "java_lcg", 0, 9, dict(window_size=8, offset=1, skip_min=0,
    skip_max=5, time_of_day="evening", forward_threshold=0.5, reverse_threshold=0.5), 3.0, 1, 1, 3)
print(rid)
"""


def test_concurrent_first_writers_on_b1dee15_db_migrate_once(tmp_path):
    # Item 7: the right form of s388a's concurrent test under "readers never migrate".
    # 12 writer processes start together on a b1dee15 database, three rounds. Each must
    # store its own row, verified; the column exists exactly once; no writer logs a failure.
    path = b1dee15_db(tmp_path)
    repo = str(REPO)
    expected = [("step1_java_lcg_0", 0)]
    for attempt in range(3):
        if attempt:
            with closing(sqlite3.connect(path)) as c, c:
                c.execute("ALTER TABLE step1_trial_history DROP COLUMN run_id_verified")
            expected = [(rid, 0) for rid, _ in expected]
        start = time.time() + 1.5
        procs = [subprocess.Popen([sys.executable, "-c", _WRITER, repo, path, str(start)],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for _ in range(12)]
        outs = [p.communicate(timeout=120) for p in procs]
        assert all(p.returncode == 0 for p in procs), [o[1][-400:] for o in outs]
        errs = [o[1] for o in outs if "failed" in o[1]]
        assert not errs, errs[0][-400:]
        ids = [o[0].strip() for o in outs]
        assert columns(path).count("run_id_verified") == 1
        expected = expected + [(rid, 1) for rid in ids]
        assert sorted((r[1], r[-1]) for r in rows(path)) == sorted(expected)
