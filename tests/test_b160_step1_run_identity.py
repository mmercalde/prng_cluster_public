"""CPU-only acceptance coverage for Step 1 run identity and S140b."""

import json
import logging
import sqlite3
import sys
from contextlib import closing
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from inspect import signature
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import pytest

import chapter_13_orchestrator as chapter13
import window_optimizer as window
import window_optimizer_bayesian as bayesian
from database_system import DistributedPRNGDatabase
from utils.step1_run_identity import checkpoint_step1_run_id, new_step1_run_id


@pytest.fixture
def database(tmp_path):
    return DistributedPRNGDatabase(str(tmp_path / "history.db"))


@pytest.fixture
def step1(monkeypatch):
    # These tests exercise SQLite and checkpoint I/O. Keep sieve imports off
    # the CPU test path without caching this copy as the production module.
    monkeypatch.setitem(sys.modules, "sieve_filter", None)
    path = Path(__file__).resolve().parents[1] / "window_optimizer_integration_final.py"
    spec = spec_from_file_location("_b160_cpu_step1", path)
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def insert_trial(database, run_id, trial_number, trial_score, seed_start=0):
    args = dict(
        run_id=run_id, study_name="fixture", trial_number=trial_number, prng_type="java_lcg",
        seed_range_start=seed_start, seed_range_end=seed_start + 99,
        params={"window_size": 8}, trial_score=trial_score, forward_survivors=0,
        reverse_survivors=0, bidirectional_survivors=0,
    )
    signature(database.write_step1_trial).bind(**args)
    database.write_step1_trial(**args)


def history(database):
    with sqlite3.connect(database.db_path) as conn:
        return conn.execute("""
            SELECT run_id, trial_number, seed_range_start, trial_score, downstream_score
            FROM step1_trial_history ORDER BY trial_score
        """).fetchall()


def score(database, run_id, value):
    args = dict(run_id=run_id, hit_at_20=value, hit_at_100=value,
                hit_at_300=value, downstream_score=value)
    signature(database.write_downstream_score).bind(**args)
    return database.write_downstream_score(**args)


def partition_trial(run_id, number, value):
    return SimpleNamespace(number=number, value=value, params={"window_size": 8},
                           state=SimpleNamespace(name="COMPLETE"),
                           user_attrs={"step1_trial_history": {
                               "run_id": run_id, "prng_type": "java_lcg",
                               "seed_range_start": 0, "seed_range_end": 99,
                               "time_of_day": "midday,evening",
                           }})


def test_overlapping_trial_numbers_store_four_rows(database, step1):
    run1 = new_step1_run_id()
    run2 = new_step1_run_id()
    study1 = SimpleNamespace(study_name="one", trials=[
        partition_trial(run1, 0, 100), partition_trial(run1, 1, 101)])
    study2 = SimpleNamespace(study_name="two", trials=[
        partition_trial(run2, 0, 200), partition_trial(run2, 1, 201)])
    signature(step1._backfill_partition_trial_history).bind(database, study1)
    step1._backfill_partition_trial_history(database, study1)
    step1._backfill_partition_trial_history(database, study2)
    step1._backfill_partition_trial_history(database, study2)
    rows = history(database)
    assert len(rows) == 4
    assert rows == [(run1, 0, 0, 100, None), (run1, 1, 0, 101, None),
                    (run2, 0, 0, 200, None), (run2, 1, 0, 201, None)]


@pytest.fixture
def checkpoint_args(tmp_path, monkeypatch, step1):
    monkeypatch.setenv("PRNG_CHECKPOINT_ROOT", str(tmp_path))
    monkeypatch.setenv("PRNG_CHECKPOINT_RUN_ID", "fixed-label")
    monkeypatch.setattr(step1, "_checkpoint_dataset_identity",
                        lambda path: ("fixture", "fixture.json", "a" * 64))
    monkeypatch.setattr(step1, "_checkpoint_execution_set_id", lambda: "b" * 64)
    monkeypatch.setattr(step1, "_repository_state", lambda: ("c" * 40, True))
    yield dict(dataset_path="fixture.json", prng_base="java_lcg",
               skip_modes_executed=("constant",), seed_start=0, seed_count=100)
    step1._clear_flush_run_context()


def test_checkpoint_resume_keeps_id_and_fresh_run_changes_it(step1, checkpoint_args):
    prepare = step1._prepare_checkpoint_run_context
    run_id = new_step1_run_id()
    args = checkpoint_args
    signature(prepare).bind(**args, resume_checkpoint="", resume_study=False, fresh_run_id=run_id)
    fresh, _ = prepare(**args, resume_checkpoint="", resume_study=False, fresh_run_id=run_id)
    step1._install_repaired_checkpoint_pair(fresh, {})
    resumed, _ = prepare(**args, resume_checkpoint=fresh.run_id, resume_study=True)
    new, _ = prepare(**args, resume_checkpoint="", resume_study=True,
                     fresh_run_id=new_step1_run_id())
    assert Path(resumed.checkpoint_dir) == Path(fresh.checkpoint_dir)
    assert checkpoint_step1_run_id(resumed.run_id) == run_id
    assert checkpoint_step1_run_id(new.run_id) != run_id
    assert new.checkpoint_dir != fresh.checkpoint_dir


def test_optimizer_hands_checkpoint_id_to_trial_history(step1, checkpoint_args, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    run_id = new_step1_run_id()
    fresh, _ = step1._prepare_checkpoint_run_context(
        **checkpoint_args, resume_checkpoint="", resume_study=False, fresh_run_id=run_id)
    step1._install_repaired_checkpoint_pair(fresh, {})

    class Coordinator:
        pass

    class SearchReached(Exception):
        pass

    def capture_search(self, *, trial_history_context, **kwargs):
        assert trial_history_context["run_id"] == run_id
        assert trial_history_context["resume_step1_run"] is True
        raise SearchReached

    monkeypatch.setitem(sys.modules, "coordinator", SimpleNamespace(MultiGPUCoordinator=Coordinator))
    monkeypatch.setattr(window.WindowOptimizer, "optimize", capture_search)
    step1.add_window_optimizer_to_coordinator()
    with pytest.raises(SearchReached):
        Coordinator().optimize_window(
            dataset_path=checkpoint_args["dataset_path"], seed_count=checkpoint_args["seed_count"],
            resume_checkpoint=fresh.run_id, resume_study=True, n_parallel=1,
        )


def test_checkpoint_resume_requires_binding_to_selected_study(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bayesian, "_OPTUNA_STORAGE_BASE", str(tmp_path))
    (tmp_path / "optuna_studies").mkdir()
    (tmp_path / "optuna_studies" / "fixture.db").touch()
    bound_id, unrelated_id = new_step1_run_id(), new_step1_run_id()
    study = SimpleNamespace(
        user_attrs={f"step1_history:{bound_id}": True},
        trials=[SimpleNamespace(state=SimpleNamespace(name="COMPLETE"))],
    )
    opened = []

    class StudyReached(Exception):
        pass

    def create_study(**kwargs):
        opened.append((kwargs["study_name"], kwargs["load_if_exists"]))
        raise StudyReached

    monkeypatch.setattr(bayesian, "optuna", SimpleNamespace(
        load_study=lambda **kwargs: study,
        create_study=create_study,
        pruners=SimpleNamespace(NopPruner=object),
    ), raising=False)
    monkeypatch.setattr(bayesian, "_load_trse_context", lambda _: None)
    search = bayesian.OptunaBayesianSearch.__new__(bayesian.OptunaBayesianSearch)
    search.enable_pruning = False
    search._d6_2_require_loaded_study = True

    def objective(*args):
        pytest.fail("Study binding must be checked before the objective")

    args = dict(objective_function=objective, bounds=window.SearchBounds(),
                max_iterations=1, scorer=None, sampler=object(), sampler_metadata={},
                resume_study=True, study_name="fixture")
    run = search.run_optimization
    context = {"run_id": unrelated_id, "resume_step1_run": True}
    signature(run).bind(**args, trial_history_context=context)
    with pytest.raises(bayesian.Step1AutopickRefusal, match=f"no binding to checkpoint run '{unrelated_id}'"):
        run(**args, trial_history_context=context)
    assert opened == []

    with pytest.raises(StudyReached):
        run(**args, trial_history_context={"run_id": bound_id, "resume_step1_run": True})
    assert opened == [("fixture", True)]


def test_tied_score_updates_only_own_run(database, caplog):
    run1, run2 = new_step1_run_id(), new_step1_run_id()
    insert_trial(database, run1, 0, 100)
    assert score(database, run1, 0.75) == 1
    insert_trial(database, run2, 0, 200, seed_start=100)
    insert_trial(database, run2, 1, 201, seed_start=100)
    assert score(database, run2, 0.25) == 2
    assert history(database) == [(run1, 0, 0, 100, 0.75),
                                 (run2, 0, 100, 200, 0.25), (run2, 1, 100, 201, 0.25)]
    assert score(database, new_step1_run_id(), 0.5) == 0
    assert "cause=unknown_step1_run_id" in caplog.text


def test_reader_sees_committed_trial_while_writer_holds_lock(database):
    run_id = new_step1_run_id()
    insert_trial(database, run_id, 0, 100)
    with closing(sqlite3.connect(database.db_path)) as writer, writer:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("UPDATE step1_trial_history SET trial_score=200")
        started = monotonic()
        reader = DistributedPRNGDatabase(database.db_path)
        ranked = reader.get_best_step1_params("java_lcg")
        assert [(row["run_id"], row["trial_score"]) for row in ranked] == [(run_id, 100)]
        assert monotonic() - started < 1.0


@pytest.fixture
def legacy_database(database):
    insert_trial(database, "step1_java_lcg_0", 0, 100)
    with closing(sqlite3.connect(database.db_path)) as conn, conn:
        conn.execute("ALTER TABLE step1_trial_history DROP COLUMN run_id_verified")
    return database


def test_old_schema_reader_returns_stored_id_without_migrating(legacy_database):
    path = legacy_database.db_path
    with closing(sqlite3.connect(path)) as writer, writer:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("UPDATE step1_trial_history SET trial_score=200")
        started = monotonic()
        reader = DistributedPRNGDatabase(path)
        ranked = reader.get_best_step1_params("java_lcg")
        assert [(row["run_id"], row["trial_score"]) for row in ranked] == [
            ("step1_java_lcg_0", 100),
        ]
        assert monotonic() - started < 1.0

    # An unlocked reader must also leave the legacy schema alone.
    DistributedPRNGDatabase(path).get_best_step1_params("java_lcg")
    with closing(sqlite3.connect(path)) as conn:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(step1_trial_history)")]
    assert "run_id_verified" not in columns


def test_first_writers_recheck_schema_under_migration_lock(legacy_database, monkeypatch):
    path = legacy_database.db_path
    first, second = DistributedPRNGDatabase(path), DistributedPRNGDatabase(path)
    first_id, second_id = new_step1_run_id(), new_step1_run_id()
    connect = sqlite3.connect
    competing_writes = []

    class InterleavedConnection(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql == "BEGIN IMMEDIATE":
                # Let a second writer migrate and commit before the first gets the lock.
                with monkeypatch.context() as patch:
                    patch.setattr(sqlite3, "connect", connect)
                    insert_trial(second, second_id, 0, 200)
                competing_writes.append(second_id)
            return super().execute(sql, *args)

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", lambda path: connect(path, factory=InterleavedConnection))
        insert_trial(first, first_id, 0, 300)

    assert competing_writes == [second_id]
    with closing(connect(path)) as conn:
        assert conn.execute("""
            SELECT run_id, run_id_verified FROM step1_trial_history ORDER BY trial_score
        """).fetchall() == [("step1_java_lcg_0", 0), (second_id, 1), (first_id, 1)]


def test_write_back_can_migrate_without_verifying_an_old_row(legacy_database, caplog):
    run_id = new_step1_run_id()
    path = legacy_database.db_path
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE step1_trial_history SET run_id=?, downstream_score=0.9", (run_id,))

    assert score(DistributedPRNGDatabase(path), run_id, 0.5) == 0
    assert f"cause=unknown_step1_run_id run_id={run_id}" in caplog.text
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("""
            SELECT run_id_verified, downstream_score FROM step1_trial_history WHERE run_id=?
        """, (run_id,)).fetchone() == (0, 0.9)


@pytest.mark.parametrize(("operation", "statement"), [
    ("insert", "INSERT INTO STEP1_TRIAL_HISTORY"),
    ("write-back", "UPDATE STEP1_TRIAL_HISTORY"),
])
def test_history_write_begins_immediate_before_dml(database, monkeypatch, operation, statement):
    run_id = new_step1_run_id()
    insert_trial(database, run_id, 0, 100)
    connect = sqlite3.connect
    statements = []

    def traced_connect(path):
        conn = connect(path)
        conn.set_trace_callback(lambda sql: statements.append(sql.strip().upper()))
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", traced_connect)
        if operation == "insert":
            insert_trial(database, run_id, 1, 200)
        else:
            assert score(database, run_id, 0.75) == 1

    transaction = [sql for sql in statements if sql.startswith(("BEGIN", statement))]
    assert len(transaction) == 2
    assert transaction[0] == "BEGIN IMMEDIATE"
    assert transaction[1].startswith(statement)
    assert history(database)[-1][3:] == ((200, None) if operation == "insert" else (100, 0.75))


def test_warm_start_ranks_by_trial_score_when_all_downstream_scores_are_null(database):
    run_id = new_step1_run_id()
    for trial_number, trial_score in enumerate((200, 300, 100)):
        insert_trial(database, run_id, trial_number, trial_score)

    get_best_params = database.get_best_step1_params
    signature(get_best_params).bind("java_lcg")
    ranked = get_best_params("java_lcg")
    assert [(row["trial_score"], row["downstream_score"]) for row in ranked] == [
        (300, None), (200, None), (100, None),
    ]


@pytest.mark.parametrize(("config", "legacy_run_id", "config_error"), [
    pytest.param({"prng_type": "minstd", "seed_start": 100, "seed_range_start": 200},
                 "step1_minstd_100", "none", id="seed-start"),
    pytest.param({"seed_range_start": "200"}, "step1_java_lcg_200", "none", id="seed-range-start"),
    pytest.param({}, "step1_java_lcg_0", "none", id="defaults"),
    pytest.param("{", "unavailable", "JSONDecodeError", id="malformed-config"),
    pytest.param(None, "unavailable", "FileNotFoundError", id="missing-config"),
    pytest.param("[" * 200_000, "unavailable", "RecursionError", id="deep-config"),
    pytest.param(None, "unavailable", "IsADirectoryError", id="unreadable-config"),
])
def test_legacy_cycle_skips_and_logs_missing_run(
    database, tmp_path, monkeypatch, caplog, config, legacy_run_id, config_error,
):
    run_id = new_step1_run_id()
    insert_trial(database, run_id, 0, 100)
    assert score(database, run_id, 0.75) == 1
    monkeypatch.chdir(tmp_path)
    config_sha256 = "unavailable"
    if config_error == "IsADirectoryError":
        Path("optimal_window_config.json").mkdir()
    elif config is not None:
        content = json.dumps({**config, "run_id": run_id}) if isinstance(config, dict) else config
        raw_config = content.encode("utf-8")
        Path("optimal_window_config.json").write_bytes(raw_config)
        config_sha256 = sha256(raw_config).hexdigest()
    monkeypatch.setattr(chapter13, "generate_diagnostics", lambda: {
        "prediction_validation": {"best_rank": 1, "pool_coverage": 0.2},
    })
    monkeypatch.setattr(chapter13, "save_diagnostics", lambda _: None)
    orchestrator = chapter13.Chapter13Orchestrator.__new__(chapter13.Chapter13Orchestrator)
    orchestrator.trigger_manager = SimpleNamespace(
        evaluate_triggers=lambda _: SimpleNamespace(should_trigger=False, to_dict=dict),
        increment_run_counter=lambda: None,
    )
    monkeypatch.setattr(orchestrator, "_log_cycle", lambda _: None)
    signature(orchestrator.run_cycle).bind()
    with caplog.at_level(logging.WARNING, logger=chapter13.logger.name):
        result = orchestrator.run_cycle()
    assert result["outcome"] == "no_action_needed"
    assert history(database) == [(run_id, 0, 0, 100, 0.75)]
    assert not Path("prng_analysis.db").exists()
    cause = "legacy_pool_missing_step1_run_id"
    assert result["steps"]["s140b"] == {"written": False, "reason": cause}
    skip_messages = [
        record.getMessage() for record in caplog.records
        if record.name == chapter13.logger.name and f"cause={cause}" in record.getMessage()
    ]
    assert len(skip_messages) == 1
    assert "legacy grading: no run id" in skip_messages[0]
    assert f"legacy_run_id={legacy_run_id} " in skip_messages[0]
    assert f"config_sha256={config_sha256}" in skip_messages[0]
    assert f"config_error={config_error}" in skip_messages[0]


def test_additive_migration_preserves_old_rows_and_accepts_new(tmp_path):
    path = str(tmp_path / "legacy.db")
    with sqlite3.connect(path) as conn:
        conn.executescript("""
            CREATE TABLE step1_trial_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL, study_name TEXT NOT NULL, trial_number INTEGER NOT NULL,
                recorded_at TEXT NOT NULL, prng_type TEXT NOT NULL,
                seed_range_start INTEGER NOT NULL, seed_range_end INTEGER NOT NULL,
                window_size INTEGER, offset INTEGER, skip_min INTEGER, skip_max INTEGER,
                session TEXT, forward_threshold REAL, reverse_threshold REAL, trial_score REAL,
                forward_survivors INTEGER, reverse_survivors INTEGER,
                bidirectional_survivors INTEGER, pruned INTEGER DEFAULT 0,
                hit_at_20 REAL, hit_at_100 REAL, hit_at_300 REAL, downstream_score REAL,
                downstream_recorded_at TEXT, UNIQUE(run_id, trial_number)
            );
            INSERT INTO step1_trial_history (
                run_id, study_name, trial_number, recorded_at, prng_type, seed_range_start,
                seed_range_end, window_size, trial_score, downstream_score, downstream_recorded_at
            ) VALUES ('step1_java_lcg_0', 'old', 0, '2026-12-01', 'java_lcg', 0, 99, 8,
                      999, 0.75, '2026-12-02');
        """)
        before = conn.execute("SELECT * FROM step1_trial_history").fetchone()
    database = DistributedPRNGDatabase(path)
    run_id = new_step1_run_id()
    insert_trial(database, run_id, 0, 100)
    assert score(database, "step1_java_lcg_0", 0.25) == 0
    assert score(database, run_id, 0.5) == 1
    database = DistributedPRNGDatabase(path)
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT * FROM step1_trial_history WHERE id=1").fetchone() == (*before, 0)
        assert conn.execute("SELECT run_id_verified FROM step1_trial_history WHERE run_id=?",
                            (run_id,)).fetchone() == (1,)
    ranked = database.get_best_step1_params("java_lcg")
    assert [(row["run_id"], row["downstream_score"]) for row in ranked] == [
        ("step1_java_lcg_0", 0.75), (run_id, 0.5)]
