"""s388a re-attack on B160 round 4 (Codex). CPU only.

BREAK tests (fail on the r4 package, pass at b1dee15):
  test_break4_first_open_of_b1dee15_db_not_blocked_by_writer
  test_break4_readonly_b1dee15_db_still_opens_for_reading
    Both are the BREAK-2 residual. r4 takes no lock once the column exists, but a database
    created at b1dee15 (the live prng_analysis.db on the day B160 lands) still has no
    run_id_verified column, so the first reader open runs BEGIN IMMEDIATE + ALTER inside
    the constructor. No reader query uses the column.
HELD tests (pass on r4; extra inputs for BREAK-1 beyond the package's seven):
  test_held_break1_config_variants_are_named_skips
Run: python3 -m pytest -p no:cacheprovider -q tests/attack_s388a
"""
import logging
import os
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import chapter_13_orchestrator as chapter13
from database_system import DistributedPRNGDatabase


def _b1dee15_schema_db(path):
    """A database as b1dee15 leaves it: every table, no run_id_verified column."""
    DistributedPRNGDatabase(path)
    with sqlite3.connect(path) as c:
        cols = [r[1] for r in c.execute("PRAGMA table_info(step1_trial_history)")]
        if "run_id_verified" in cols:
            c.execute("ALTER TABLE step1_trial_history DROP COLUMN run_id_verified")
        c.execute("INSERT INTO step1_trial_history(run_id,study_name,trial_number,recorded_at,"
                  "prng_type,seed_range_start,seed_range_end,trial_score,downstream_score)"
                  " VALUES('step1_java_lcg_0','s',0,'t','java_lcg',0,9,5.0,0.9)")
        cols = [r[1] for r in c.execute("PRAGMA table_info(step1_trial_history)")]
    assert "run_id_verified" not in cols


def test_break4_first_open_of_b1dee15_db_not_blocked_by_writer(tmp_path):
    # b1dee15: a reader opens at once (0.0 s). r4: the first open of a b1dee15-schema
    # database enters BEGIN IMMEDIATE to ALTER, waits the 5 s default timeout behind the
    # other writer, and the constructor raises "database is locked".
    path = str(tmp_path / "prng_analysis.db")
    _b1dee15_schema_db(path)
    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    holder.execute("UPDATE step1_trial_history SET trial_score=6")
    try:
        started = time.monotonic()
        db = DistributedPRNGDatabase(path)
        db.get_best_step1_params("java_lcg")
        assert time.monotonic() - started < 1.0
    finally:
        holder.execute("ROLLBACK")
        holder.close()


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores file modes")
def test_break4_readonly_b1dee15_db_still_opens_for_reading(tmp_path):
    # b1dee15: a read-only prng_analysis.db (file mode 0444) opens and reads.
    # r4: the constructor's ALTER raises "attempt to write a readonly database".
    path = str(tmp_path / "prng_analysis.db")
    _b1dee15_schema_db(path)
    os.chmod(path, 0o444)
    try:
        DistributedPRNGDatabase(path).get_best_step1_params("java_lcg")
    finally:
        os.chmod(path, 0o644)


def _legacy_cycle(monkeypatch, tmp_path, make):
    monkeypatch.chdir(tmp_path)
    make(Path("optimal_window_config.json"))
    monkeypatch.setattr(chapter13, "generate_diagnostics", lambda **_: {
        "prediction_validation": {"best_rank": 1, "pool_coverage": 0.2}})
    monkeypatch.setattr(chapter13, "save_diagnostics", lambda _: None)
    orch = chapter13.Chapter13Orchestrator.__new__(chapter13.Chapter13Orchestrator)
    orch.trigger_manager = SimpleNamespace(
        evaluate_triggers=lambda _: SimpleNamespace(should_trigger=False, to_dict=dict),
        increment_run_counter=lambda: None)
    orch._log_cycle = lambda _: None
    orch.cycles_completed = 0
    return orch.run_cycle()


def _perm_denied(p):
    p.write_text('{"prng_type": "java_lcg", "seed_start": 5}')
    p.chmod(0)


def _symlink_loop(p):
    os.symlink(p.name, p)


_VARIANTS = {
    "permission-denied": (_perm_denied, "PermissionError", "unavailable"),
    "symlink-loop": (_symlink_loop, "OSError", "unavailable"),
    "non-utf8": (lambda p: p.write_bytes(b"\xff\xfe{}"), "UnicodeDecodeError", "unavailable"),
    "list-root": (lambda p: p.write_text("[1]"), "AttributeError", "unavailable"),
    "inf-seed": (lambda p: p.write_text('{"seed_start": 1e999}'), "OverflowError", "unavailable"),
    "huge-int-string": (lambda p: p.write_text('{"seed_start": "%s"}' % ("9" * 5000)),
                        "ValueError", "unavailable"),
    "deep-object": (lambda p: p.write_text('{"a":' * 100000), "RecursionError", "unavailable"),
    "float-seed": (lambda p: p.write_text('{"seed_start": 12.9}'), "none", "step1_java_lcg_12"),
}


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores file modes")
@pytest.mark.parametrize("name", sorted(_VARIANTS))
def test_held_break1_config_variants_are_named_skips(monkeypatch, tmp_path, caplog, name):
    make, error, legacy_id = _VARIANTS[name]
    with caplog.at_level(logging.WARNING, logger=chapter13.logger.name):
        result = _legacy_cycle(monkeypatch, tmp_path, make)
    assert result["outcome"] == "no_action_needed", result["outcome"]
    lines = [r.getMessage() for r in caplog.records if "legacy grading: no run id" in r.getMessage()]
    assert len(lines) == 1, caplog.text
    assert f"config_error={error}" in lines[0], lines[0]
    assert f"legacy_run_id={legacy_id} " in lines[0], lines[0]
