"""s386a attack on B160 (Codex rounds 2-3). CPU only.

BREAK tests fail on the r3 package and pass at b1dee15:
  test_break1_deep_config_does_not_abort_cycle
  test_break2_open_not_blocked_by_other_writer
  test_break3_default_ow_identity_gate          (needs a git checkout; runs an existing gate)
GAP tests pass on the r3 package; each kills a mutant the package's own tests let live:
  test_gap_repeat_insert_keeps_score            (INSERT OR REPLACE with the ON CONFLICT clause removed)
  test_gap_legacy_checkpoint_id_is_deterministic (uuid4 for legacy checkpoints)
  test_gap_unverified_skip_names_the_id         (NIT: DB-layer skip line names no id)
Run: python3 -m pytest -p no:cacheprovider -q tests/attack_s386a
"""
import importlib.util
import logging
import os
import subprocess
import sys
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import chapter_13_orchestrator as chapter13
from database_system import DistributedPRNGDatabase


def _legacy_cycle(monkeypatch, tmp_path, raw):
    monkeypatch.chdir(tmp_path)
    Path("optimal_window_config.json").write_bytes(raw)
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


def test_break1_deep_config_does_not_abort_cycle(monkeypatch, tmp_path, caplog):
    # b1dee15: the S140b block caught Exception, logged "write-back failed (non-fatal)"
    # and the cycle went on (outcome no_action_needed). r3 catches only
    # (OSError, ValueError, TypeError, AttributeError, OverflowError); json.loads
    # raises RecursionError on a deeply nested file, which escapes to run_cycle's
    # outer handler: outcome "error", triggers not evaluated, no skip line.
    with caplog.at_level(logging.INFO, logger=chapter13.logger.name):
        result = _legacy_cycle(monkeypatch, tmp_path, b"[" * 200_000)
    assert result["outcome"] == "no_action_needed", result["outcome"]
    assert "legacy grading: no run id" in caplog.text


def test_break2_open_not_blocked_by_other_writer(tmp_path):
    # b1dee15: the constructor ran only CREATE ... IF NOT EXISTS, which takes no
    # write lock when the objects exist, so a reader (WATCHER select_step1_search,
    # the Step 1 warm-start reader) opened at once. r3 runs BEGIN IMMEDIATE on
    # every open: while any other connection holds a write transaction the
    # constructor waits the 5 s default timeout and raises "database is locked".
    path = str(tmp_path / "h.db")
    DistributedPRNGDatabase(path)
    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    holder.execute("INSERT INTO lottery_draws(lottery_name,draw_date,winning_numbers,number_hash)"
                   " VALUES('x','d','[]','h')")
    try:
        started = time.time()
        db = DistributedPRNGDatabase(path)
        assert time.time() - started < 1.0
        assert db.get_best_step1_params("java_lcg") == []
    finally:
        holder.execute("ROLLBACK")
        holder.close()


def _insert(db, run_id, n, score):
    db.write_step1_trial(run_id=run_id, study_name="s", trial_number=n, prng_type="java_lcg",
                         seed_range_start=0, seed_range_end=99, params={"window_size": 8},
                         trial_score=score, forward_survivors=0, reverse_survivors=0,
                         bidirectional_survivors=0)


def test_gap_repeat_insert_keeps_score(tmp_path):
    from utils.step1_run_identity import new_step1_run_id
    db = DistributedPRNGDatabase(str(tmp_path / "h.db"))
    rid = new_step1_run_id()
    _insert(db, rid, 0, 10)
    assert db.write_downstream_score(run_id=rid, hit_at_20=1, hit_at_100=1,
                                     hit_at_300=1, downstream_score=0.9) == 1
    _insert(db, rid, 0, 99)          # repeat backfill of the same trial
    with sqlite3.connect(db.db_path) as c:
        assert c.execute("SELECT trial_score, downstream_score FROM step1_trial_history"
                         ).fetchall() == [(10.0, 0.9)]


def test_gap_legacy_checkpoint_id_is_deterministic():
    from utils.step1_run_identity import is_step1_run_id, legacy_checkpoint_step1_run_id
    a = legacy_checkpoint_step1_run_id("file:///ck/old", "window_opt_1")
    assert a == legacy_checkpoint_step1_run_id("file:///ck/old", "window_opt_1")
    assert a != legacy_checkpoint_step1_run_id("file:///ck/old", "window_opt_2")
    assert a != legacy_checkpoint_step1_run_id("file:///ck/other", "window_opt_1")
    assert is_step1_run_id(a)


def test_gap_unverified_skip_names_the_id(tmp_path, caplog):
    db = DistributedPRNGDatabase(str(tmp_path / "h.db"))
    with caplog.at_level(logging.WARNING):
        assert db.write_downstream_score(run_id="step1_java_lcg_0", hit_at_20=0, hit_at_100=0,
                                         hit_at_300=0, downstream_score=0.0) == 0
    assert "step1_java_lcg_0" in caplog.text


REPO = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not (REPO / ".git").exists(), reason="G-DEFAULT-OW reads pinned blobs with git show")
@pytest.mark.skipif(importlib.util.find_spec("cupy") is None, reason="CuPy not available")
def test_break3_default_ow_identity_gate(tmp_path):
    # tests/test_step1_random_screen.py G-DEFAULT-OW runs optimize_window's default path
    # on the pinned base blobs and on the live files and requires the captured call to be
    # identical apart from named seams. r3 changes trial_history_context["run_id"] from
    # "step1_java_lcg_0" to "step1_<32 hex>" and adds no seam: PASS at b1dee15 (1.6 s),
    # FAIL on r3. SER8 could not run this gate (no git checkout), so READY_r3's
    # "counts matched across all 14 pairs" did not see it.
    env = dict(os.environ, S90D_SCRATCH=str(tmp_path / "s90d"), CUDA_VISIBLE_DEVICES="",
               PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "tests/test_step1_random_screen.py", "--only", "G-DEFAULT-OW"],
                       cwd=REPO, env=env, capture_output=True, text=True, timeout=900)
    assert "PASS G-DEFAULT-OW" in p.stdout, [l[:300] for l in p.stdout.splitlines() if l.startswith("FAIL")]
