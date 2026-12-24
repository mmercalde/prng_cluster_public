#!/usr/bin/env python3

import sqlite3
import json
import hashlib
import logging
import time
import threading
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
from datetime import datetime
import numpy as np
from utils.step1_run_identity import is_step1_run_id

@dataclass
class CacheResult:
    prng_type: str
    mapping_type: str
    seed: int
    samples: int
    parameters: str  # JSON string of additional parameters
    chi2_score: float
    lag5_score: float
    composite_score: float
    full_results: str  # JSON string of complete results
    computed_at: str
    node_id: str
    runtime: float

@dataclass
class SearchJob:
    job_id: str
    search_type: str
    prng_type: str
    mapping_type: str
    seed_start: int
    seed_end: int
    samples: int
    parameters: Dict[str, Any]
    priority: int = 1
    status: str = 'pending'
    assigned_node: Optional[str] = None
    created_at: str = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None

class DistributedPRNGDatabase:
    def __init__(self, db_path: str = "prng_analysis.db"):
        self.db_path = db_path
        self.lock = threading.Lock()
        self.init_database()
    
    def init_database(self):
        """Initialize database tables"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")  # [S142] WAL: concurrent NP2 writers
            conn.execute('''
                CREATE TABLE IF NOT EXISTS cache_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prng_type TEXT NOT NULL,
                    mapping_type TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    samples INTEGER NOT NULL,
                    parameters TEXT NOT NULL,
                    parameter_hash TEXT NOT NULL,
                    chi2_score REAL NOT NULL,
                    lag5_score REAL NOT NULL,
                    composite_score REAL NOT NULL,
                    full_results TEXT NOT NULL,
                    computed_at TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    runtime REAL NOT NULL,
                    UNIQUE(prng_type, mapping_type, seed, samples, parameter_hash)
                )
            ''')
            
            conn.execute('''
                CREATE TABLE IF NOT EXISTS search_jobs (
                    job_id TEXT PRIMARY KEY,
                    search_type TEXT NOT NULL,
                    prng_type TEXT NOT NULL,
                    mapping_type TEXT NOT NULL,
                    seed_start INTEGER NOT NULL,
                    seed_end INTEGER NOT NULL,
                    samples INTEGER NOT NULL,
                    parameters TEXT NOT NULL,
                    priority INTEGER DEFAULT 1,
                    status TEXT DEFAULT 'pending',
                    assigned_node TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT
                )
            ''')
            
            conn.execute('''
                CREATE TABLE IF NOT EXISTS exhaustive_progress (
                    search_id TEXT NOT NULL,
                    prng_type TEXT NOT NULL,
                    mapping_type TEXT NOT NULL,
                    seed_range_start INTEGER NOT NULL,
                    seed_range_end INTEGER NOT NULL,
                    seeds_completed INTEGER DEFAULT 0,
                    best_score REAL,
                    best_seed INTEGER,
                    last_updated TEXT NOT NULL,
                    PRIMARY KEY(search_id, prng_type, mapping_type, seed_range_start)
                )
            ''')
            
            conn.execute('''
                CREATE TABLE IF NOT EXISTS lottery_draws (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    lottery_name TEXT NOT NULL,
                    draw_date TEXT NOT NULL,
                    draw_number INTEGER,
                    winning_numbers TEXT NOT NULL,
                    number_hash TEXT NOT NULL,
                    metadata TEXT,
                    UNIQUE(lottery_name, draw_date, draw_number)
                )
            ''')
            
            conn.execute('''
                CREATE TABLE IF NOT EXISTS step1_trial_history (
                    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id                  TEXT NOT NULL,
                    study_name              TEXT NOT NULL,
                    trial_number            INTEGER NOT NULL,
                    recorded_at             TEXT NOT NULL,
                    prng_type               TEXT NOT NULL,
                    seed_range_start        INTEGER NOT NULL,
                    seed_range_end          INTEGER NOT NULL,
                    window_size             INTEGER,
                    offset                  INTEGER,
                    skip_min                INTEGER,
                    skip_max                INTEGER,
                    session                 TEXT,
                    forward_threshold       REAL,
                    reverse_threshold       REAL,
                    trial_score             REAL,
                    forward_survivors       INTEGER,
                    reverse_survivors       INTEGER,
                    bidirectional_survivors INTEGER,
                    pruned                  INTEGER DEFAULT 0,
                    hit_at_20               REAL DEFAULT NULL,
                    hit_at_100              REAL DEFAULT NULL,
                    hit_at_300              REAL DEFAULT NULL,
                    downstream_score        REAL DEFAULT NULL,
                    downstream_recorded_at  TEXT DEFAULT NULL,
                    run_id_verified         INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(run_id, trial_number)
                )
            ''')

            # Create indices for performance
            conn.execute('CREATE INDEX IF NOT EXISTS idx_cache_lookup ON cache_results(prng_type, mapping_type, seed, samples, parameter_hash)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_job_status ON search_jobs(status, priority)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_progress_search ON exhaustive_progress(search_id)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_lottery_hash ON lottery_draws(number_hash)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_step1_prng_recorded ON step1_trial_history(prng_type, recorded_at)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_step1_prng_scores ON step1_trial_history(prng_type, downstream_score, trial_score)')
    
    def get_parameter_hash(self, parameters: Dict[str, Any]) -> str:
        """Create hash of parameters for caching"""
        param_str = json.dumps(parameters, sort_keys=True)
        return hashlib.md5(param_str.encode()).hexdigest()
    
    def check_cached_result(self, prng_type: str, mapping_type: str, seed: int, 
                           samples: int, parameters: Dict[str, Any]) -> Optional[CacheResult]:
        """Check if result already exists in cache"""
        param_hash = self.get_parameter_hash(parameters)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute('''
                SELECT * FROM cache_results 
                WHERE prng_type=? AND mapping_type=? AND seed=? AND samples=? AND parameter_hash=?
            ''', (prng_type, mapping_type, seed, samples, param_hash))
            
            row = cursor.fetchone()
            if row:
                return CacheResult(
                    prng_type=row['prng_type'],
                    mapping_type=row['mapping_type'],
                    seed=row['seed'],
                    samples=row['samples'],
                    parameters=row['parameters'],
                    chi2_score=row['chi2_score'],
                    lag5_score=row['lag5_score'],
                    composite_score=row['composite_score'],
                    full_results=row['full_results'],
                    computed_at=row['computed_at'],
                    node_id=row['node_id'],
                    runtime=row['runtime']
                )
        return None
    
    def store_result(self, result: CacheResult, parameters: Dict[str, Any]):
        """Store computation result in cache"""
        param_hash = self.get_parameter_hash(parameters)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                INSERT OR REPLACE INTO cache_results 
                (prng_type, mapping_type, seed, samples, parameters, parameter_hash,
                 chi2_score, lag5_score, composite_score, full_results, 
                 computed_at, node_id, runtime)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                result.prng_type, result.mapping_type, result.seed, result.samples,
                result.parameters, param_hash, result.chi2_score, result.lag5_score,
                result.composite_score, result.full_results, result.computed_at,
                result.node_id, result.runtime
            ))
    
    def get_uncached_seeds(self, prng_type: str, mapping_type: str, 
                          seed_start: int, seed_end: int, samples: int,
                          parameters: Dict[str, Any]) -> List[int]:
        """Get list of seeds that haven't been computed yet"""
        param_hash = self.get_parameter_hash(parameters)
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute('''
                SELECT seed FROM cache_results 
                WHERE prng_type=? AND mapping_type=? AND samples=? AND parameter_hash=?
                AND seed BETWEEN ? AND ?
            ''', (prng_type, mapping_type, samples, param_hash, seed_start, seed_end))
            
            cached_seeds = set(row[0] for row in cursor.fetchall())
        
        all_seeds = set(range(seed_start, seed_end + 1))
        uncached_seeds = list(all_seeds - cached_seeds)
        return sorted(uncached_seeds)
    
    def create_search_job(self, job: SearchJob) -> str:
        """Create a new search job"""
        if job.created_at is None:
            job.created_at = datetime.now().isoformat()
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                INSERT OR REPLACE INTO search_jobs 
                (job_id, search_type, prng_type, mapping_type, seed_start, seed_end,
                 samples, parameters, priority, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                job.job_id, job.search_type, job.prng_type, job.mapping_type,
                job.seed_start, job.seed_end, job.samples, json.dumps(job.parameters),
                job.priority, job.status, job.created_at
            ))
        
        return job.job_id
    
    def get_pending_jobs(self, limit: int = 10) -> List[SearchJob]:
        """Get pending jobs ordered by priority"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute('''
                SELECT * FROM search_jobs 
                WHERE status='pending' 
                ORDER BY priority DESC, created_at ASC 
                LIMIT ?
            ''', (limit,))
            
            jobs = []
            for row in cursor.fetchall():
                job = SearchJob(
                    job_id=row['job_id'],
                    search_type=row['search_type'],
                    prng_type=row['prng_type'],
                    mapping_type=row['mapping_type'],
                    seed_start=row['seed_start'],
                    seed_end=row['seed_end'],
                    samples=row['samples'],
                    parameters=json.loads(row['parameters']),
                    priority=row['priority'],
                    status=row['status'],
                    assigned_node=row['assigned_node'],
                    created_at=row['created_at'],
                    started_at=row['started_at'],
                    completed_at=row['completed_at']
                )
                jobs.append(job)
            
            return jobs
    
    def assign_job(self, job_id: str, node_id: str):
        """Assign job to a node"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                UPDATE search_jobs 
                SET status='running', assigned_node=?, started_at=?
                WHERE job_id=?
            ''', (node_id, datetime.now().isoformat(), job_id))
    
    def complete_job(self, job_id: str):
        """Mark job as completed"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                UPDATE search_jobs 
                SET status='completed', completed_at=?
                WHERE job_id=?
            ''', (datetime.now().isoformat(), job_id))
    
    def update_exhaustive_progress(self, search_id: str, prng_type: str, mapping_type: str,
                                 seed_range_start: int, seed_range_end: int, 
                                 seeds_completed: int, best_score: float = None, 
                                 best_seed: int = None):
        """Update progress for exhaustive search"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                INSERT OR REPLACE INTO exhaustive_progress
                (search_id, prng_type, mapping_type, seed_range_start, seed_range_end,
                 seeds_completed, best_score, best_seed, last_updated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                search_id, prng_type, mapping_type, seed_range_start, seed_range_end,
                seeds_completed, best_score, best_seed, datetime.now().isoformat()
            ))
    
    def get_exhaustive_progress(self, search_id: str) -> List[Dict]:
        """Get progress for exhaustive search"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute('''
                SELECT * FROM exhaustive_progress WHERE search_id=?
                ORDER BY seed_range_start
            ''', (search_id,))
            
            return [dict(row) for row in cursor.fetchall()]

    # -----------------------------------------------------------------
    # [S145] CERTIFIED COVERAGE — the cursor authority.
    #
    # Team Beta ruling "S145 / SEED-DOMAIN SWEEP TERMINUS AND COVERAGE
    # AUTHORITY" (2026-08-07) deauthorized `exhaustive_progress` as a cursor
    # source entirely. Its 15 rows are RETAINED above as historical telemetry
    # and are never read by anything below this line.
    #
    # `update_exhaustive_progress` / `get_exhaustive_progress` are deliberately
    # unchanged: Beta ruled the rows may be displayed and audited, only never
    # used to select the seed start of a certified generation.
    # -----------------------------------------------------------------
    def _coverage_ledger(self):
        """The append-only certified coverage ledger, lazily constructed.

        Imported lazily so that adding a coverage authority does not change
        `database_system`'s import surface for its many existing consumers —
        matching this module's established style (see the in-function
        `import logging` calls).
        """
        ledger = getattr(self, '_coverage_ledger_obj', None)
        if ledger is None:
            from utils.seed_coverage_ledger import CoverageLedger
            ledger = CoverageLedger(self.db_path)
            self._coverage_ledger_obj = ledger
        return ledger

    def step1_search_ledger(self):
        """[STEP1-SEARCH stage 1] The append-only Step 1 SEARCH record, lazily built.

        Same file as the history ledger, its own tables and schema
        version (utils/step1_search_ledger.py). It is not a second certification door:
        it never writes the history table.
        """
        ledger = getattr(self, '_step1_search_ledger_obj', None)
        if ledger is None:
            from utils.step1_search_ledger import Step1SearchLedger
            ledger = Step1SearchLedger(self.db_path)
            self._step1_search_ledger_obj = ledger
        return ledger

    def select_step1_search(self, prng_type: str, *, test_both_modes: bool):
        """[STEP1-SEARCH stage 1] The search WATCHER schedules Step 1 from.

        Returns a `Selection` whose `state` is one of `no_open_search`,
        `search_complete` or `gap`; raises `Step1SearchLookupError` on any failure.
        `test_both_modes` is keyword-only with no default, for the reason
        `get_certified_cursor` gives below: the caller states what it searches.
        """
        from utils.seed_coverage_ledger import canonical_coverage_identity
        prng_base, required_modes = canonical_coverage_identity(
            prng_type, test_both_modes=test_both_modes)
        return self.step1_search_ledger().select(prng_base, sorted(required_modes))

    def get_certified_cursor(self, prng_type: str, *, test_both_modes: bool):
        """[S145] The certified cursor: first gap, or an explicit COMPLETE.

        Returns a `CursorResult` carrying `status` ('OPEN' | 'COMPLETE'),
        `next_seed_start` (None exactly when COMPLETE), the covered seed count
        and the normalized union. Read `status` — never the number alone.

        [R1 Blocker B] `prng_type` and `test_both_modes` are CANONICALIZED here
        into Beta's coverage identity — `prng_base` plus the required
        executed-mode set — so a WATCHER query for `java_lcg_hybrid` and a
        publication hook recording `java_lcg` land in the SAME namespace instead
        of splitting one logical search in two.

        `test_both_modes` is keyword-only with NO DEFAULT, deliberately. Under
        the containment law a smaller requested set is the WEAKER request, so a
        defaulted value would silently over-claim coverage — the exact failure
        the blocker exists to prevent. The caller must state what it searched.

        FAIL-CLOSED, and this is a deliberate change from S140. The old
        `get_next_seed_start` swallowed every exception and returned 0, so a
        broken coverage lookup was indistinguishable from "no coverage yet" and
        silently re-swept certified ground. Silent coverage failure is the
        defect class this whole amendment exists to close, so the exception now
        propagates and the caller must decide explicitly.
        """
        from utils.seed_coverage_ledger import canonical_coverage_identity
        prng_base, required_modes = canonical_coverage_identity(
            prng_type, test_both_modes=test_both_modes)
        return self._coverage_ledger().certified_cursor(prng_base, required_modes)

    def get_next_seed_start(self, prng_type: str, chunk_size: int,
                            *, test_both_modes: bool) -> Optional[int]:
        """[S145] Next certified seed_start — FIRST GAP, not MAX(seed_range_end).

        Beta §6: `MAX(seed_range_end)` is invalid in the presence of gaps and
        contaminated history. With certified [0, 1000) and [2^30, 2^31) the
        answer is 1000, not 2^31 — the old rule declared the ~1.07-billion-seed
        hole covered.

        Args:
            prng_type:  PRNG identifier e.g. 'java_lcg', 'mt19937'
            chunk_size: Size of each search chunk (logged for context only)

        Returns:
            Optional[int]: the first uncovered seed, or **None** when the
            certified union covers [0, 2^32) exactly. None is the explicit
            completion state — Beta §6: "There is no 4,294,967,296 next run."
            A caller that ignores it and uses the value arithmetically gets a
            TypeError, never an out-of-domain sweep.
        """
        import logging
        cursor = self.get_certified_cursor(prng_type,
                                           test_both_modes=test_both_modes)
        _log = logging.getLogger(__name__)

        if cursor.is_complete:
            _log.info(
                f"[COVERAGE] {prng_type}: certified domain "
                f"[{cursor.domain_start}, {cursor.domain_end_exclusive}) is "
                f"COMPLETE — no next seed_start exists."
            )
            return None

        if cursor.certified_interval_count == 0:
            _log.info(
                f"[COVERAGE] {prng_type}: no CERTIFIED coverage — starting at "
                f"seed 0. (The legacy exhaustive_progress tracker is retained "
                f"as telemetry and carries zero certified authority.)"
            )
        else:
            _log.info(
                f"[COVERAGE] {prng_type}: {cursor.covered_seed_count:,} seeds "
                f"certified across {cursor.certified_interval_count} interval(s) "
                f"— next seed_start={cursor.next_seed_start:,} (first gap; "
                f"chunk_size={chunk_size:,})"
            )
        return cursor.next_seed_start

    def record_certified_coverage(self, artifact, *, dataset_sha256: str,
                                  study_identity: str = None):
        """[S145] Bind ONE certified interval to a successful publication.

        Beta §5, verbatim: "Starting a run is not coverage. Receiving all GPU
        results is not coverage. Writing a provisional DB row is not coverage.
        The canonical retained artifact is the evidence wall."

        [R1 Blocker A] A thin pass-through to the ONE certification door.
        `artifact` must be the `RunArtifactResult` returned by a successful
        `utils.run_finalizer.finalize_run`; every coverage field — run_id,
        prng_base, skip_modes_executed, seed range, artifact digest, generation
        and repository commit — is derived FROM it. This wrapper accepts no
        substitute for any of them, so a caller cannot record a range or an
        identity the artifact does not attest.
        """
        return self._coverage_ledger().record_publication(
            artifact,
            dataset_sha256=dataset_sha256,
            study_identity=study_identity,
        )


    @staticmethod
    def _begin_step1_history_write(conn):
        def history_has_verified_column():
            return any(row[1] == "run_id_verified" for row in conn.execute(
                "PRAGMA table_info(step1_trial_history)"))

        needs_migration = not history_has_verified_column()
        conn.execute("BEGIN IMMEDIATE")
        # Another writer can migrate between the first schema check and the lock.
        if needs_migration and not history_has_verified_column():
            conn.execute("""
                ALTER TABLE step1_trial_history
                ADD COLUMN run_id_verified INTEGER NOT NULL DEFAULT 0
            """)

    # [B161] what write_sealed_grade needs from the caller's grade
    _SEALED_GRADE_KEYS = ("record_sha256", "ledger_line", "line_sha256", "arm_id", "target_date",
                          "target_session", "grading_dataset_sha256", "grading_version_id",
                          "state", "membership_hit", "k_distinct", "baseline_p",
                          "generation_id", "generation_artifact_sha256")

    def write_step1_trial(self, run_id, study_name, trial_number, prng_type,
                          seed_range_start, seed_range_end, params,
                          trial_score, forward_survivors, reverse_survivors,
                          bidirectional_survivors, pruned=False):
        """Write a trial once per run, preserving any score on repeat backfill."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                self._begin_step1_history_write(conn)
                conn.execute('''
                    INSERT INTO step1_trial_history
                    (run_id,study_name,trial_number,recorded_at,prng_type,
                     seed_range_start,seed_range_end,window_size,offset,
                     skip_min,skip_max,session,forward_threshold,reverse_threshold,
                     trial_score,forward_survivors,reverse_survivors,
                     bidirectional_survivors,pruned,run_id_verified)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(run_id,trial_number) DO NOTHING
                ''', (run_id,study_name,trial_number,datetime.now().isoformat(),
                       prng_type,seed_range_start,seed_range_end,
                       params.get('window_size'),params.get('offset'),
                       params.get('skip_min'),params.get('skip_max'),
                       params.get('time_of_day',params.get('session')),
                       params.get('forward_threshold'),params.get('reverse_threshold'),
                       trial_score,forward_survivors,reverse_survivors,
                       bidirectional_survivors,1 if pruned else 0,
                       int(is_step1_run_id(run_id))))
        except Exception as e:
            import logging; logging.getLogger(__name__).warning(f"[TRIAL_HISTORY] write_step1_trial failed: {e}")

    def write_downstream_score(self, run_id, hit_at_20, hit_at_100, hit_at_300, downstream_score):
        """Write a score for the caller's verified run identity."""
        logger = logging.getLogger(__name__)
        if not is_step1_run_id(run_id):
            logger.warning("[TRIAL_HISTORY] downstream write-back skipped "
                           "cause=unverified_step1_run_id run_id=%s", run_id)
            return 0
        try:
            with sqlite3.connect(self.db_path) as conn:
                self._begin_step1_history_write(conn)
                cursor = conn.execute('''
                    UPDATE step1_trial_history
                    SET hit_at_20=?,hit_at_100=?,hit_at_300=?,
                        downstream_score=?,downstream_recorded_at=?
                    WHERE run_id=? AND run_id_verified=1
                ''', (hit_at_20,hit_at_100,hit_at_300,downstream_score,
                       datetime.now().isoformat(),run_id))
                if cursor.rowcount:
                    logger.info("[TRIAL_HISTORY] downstream_score written run_id=%s rows=%d",
                                run_id, cursor.rowcount)
                else:
                    logger.warning("[TRIAL_HISTORY] downstream write-back skipped "
                                   "cause=unknown_step1_run_id run_id=%s", run_id)
                return cursor.rowcount
        except Exception as e:
            logger.warning("[TRIAL_HISTORY] write_downstream_score failed: %s", e)
            return 0

    def write_sealed_grade(self, grade, contributors, rows_total):
        """[B161] Append one counted sealed grade for every contributing (run, trial).

        Credit is shared: each row carries the same grade and its trial's row share. The table
        step1_sealed_grade is append-only and created here only, under the write lock; trial rows
        are never updated. grade: _SEALED_GRADE_KEYS. contributors: run_id, trial_number,
        study_name, rows (the sealed record's step1_generation).
        A contributor is tied only when run id, trial number and study name all match one verified
        trial row; an empty study name never matches. The others are skipped and logged. A null
        membership_hit writes nothing (the column is NOT NULL). The first grade of a (record, target, arm) stands: a later grading
        version, or another result, is logged with both and writes nothing.
        Returns {"rows_written", "contributors_skipped", "reason"}; never raises."""
        logger = logging.getLogger(__name__)
        skipped, reason = [], None
        try:
            g = {k: grade[k] for k in self._SEALED_GRADE_KEYS}
            if g["membership_hit"] is None:             # unknown is not a miss
                reason = "membership_hit is null"
                logger.warning("[B161] sealed write-back skipped: %s record_sha256=%s state=%s",
                               reason, g["record_sha256"], g["state"])
                return {"rows_written": 0, "contributors_skipped": skipped, "reason": reason}
            g["membership_hit"] = int(bool(g["membership_hit"]))
            with sqlite3.connect(self.db_path) as conn:
                self._begin_step1_history_write(conn)
                tied, seen = [], set()
                for c in contributors:
                    key = (c["run_id"], c["trial_number"])
                    if not is_step1_run_id(c["run_id"]):
                        why = "unverified_step1_run_id"
                    elif c["trial_number"] is None:
                        why = "trial_number_unavailable"
                    elif conn.execute("""
                            SELECT 1 FROM step1_trial_history
                            WHERE run_id=? AND trial_number=? AND run_id_verified=1
                            """, key).fetchone() is None:
                        why = "no_verified_trial_history_row"
                    elif not c["study_name"] or conn.execute("""
                            SELECT 1 FROM step1_trial_history
                            WHERE run_id_verified=1 AND run_id=? AND trial_number=? AND study_name=?
                            """, (*key, c["study_name"])).fetchone() is None:
                        why = "study_name_mismatch"     # the rows are another study's trial's
                    elif key in seen:
                        why = "same_run_and_trial_listed_twice"
                    else:
                        seen.add(key)
                        tied.append(c)
                        continue
                    skipped.append({"run_id": c["run_id"], "trial_number": c["trial_number"],
                                    "rows": c["rows"], "reason": why})
                    logger.warning("[B161] sealed write-back contributor skipped cause=%s "
                                   "record_sha256=%s run_id=%s trial_number=%s rows=%s", why,
                                   g["record_sha256"], c["run_id"], c["trial_number"], c["rows"])
                if not tied:
                    return {"rows_written": 0, "contributors_skipped": skipped,
                            "reason": "no contributor tied to a verified trial"}
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS step1_sealed_grade (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        record_sha256 TEXT NOT NULL, ledger_line INTEGER, line_sha256 TEXT,
                        arm_id TEXT NOT NULL, target_date TEXT NOT NULL,
                        target_session TEXT NOT NULL, grading_dataset_sha256 TEXT NOT NULL,
                        grading_version_id TEXT NOT NULL, state TEXT NOT NULL,
                        membership_hit INTEGER NOT NULL, k_distinct INTEGER, baseline_p REAL,
                        generation_id TEXT NOT NULL, generation_artifact_sha256 TEXT NOT NULL,
                        run_id TEXT NOT NULL, trial_number INTEGER NOT NULL, study_name TEXT,
                        rows INTEGER NOT NULL, rows_total INTEGER NOT NULL,
                        rows_skipped INTEGER NOT NULL, written_at TEXT NOT NULL,
                        UNIQUE(record_sha256, target_date, target_session, arm_id, run_id,
                               trial_number)
                    )
                """)
                first = conn.execute("""
                    SELECT grading_version_id, grading_dataset_sha256, state, membership_hit
                    FROM step1_sealed_grade
                    WHERE record_sha256=? AND target_date=? AND target_session=? AND arm_id=?
                    ORDER BY id LIMIT 1
                    """, (g["record_sha256"], g["target_date"], g["target_session"],
                          g["arm_id"])).fetchone()
                now = (g["grading_version_id"], g["grading_dataset_sha256"], g["state"],
                       g["membership_hit"])
                if first is not None and tuple(first) != now:
                    reason = "an earlier grade of this record and target stands"
                    logger.warning("[B161] sealed write-back skipped: %s record_sha256=%s "
                                   "first(version=%s dataset=%s state=%s hit=%s) "
                                   "later(version=%s dataset=%s state=%s hit=%s)",
                                   reason, g["record_sha256"], *first, *now)
                    return {"rows_written": 0, "contributors_skipped": skipped, "reason": reason}
                written, rows_skipped = 0, sum(s["rows"] for s in skipped)
                for c in tied:
                    row = {**g, "run_id": c["run_id"], "trial_number": c["trial_number"],
                           "study_name": c["study_name"], "rows": c["rows"],
                           "rows_total": rows_total, "rows_skipped": rows_skipped,
                           "written_at": datetime.now().isoformat()}
                    written += conn.execute(
                        f"INSERT INTO step1_sealed_grade ({','.join(row)}) "
                        f"VALUES ({','.join('?' * len(row))}) ON CONFLICT DO NOTHING",
                        tuple(row.values())).rowcount
            if written < len(tied):
                reason = f"{len(tied) - written} row(s) already on record"
            logger.info("[B161] sealed grade written record_sha256=%s rows=%d%s",
                        g["record_sha256"], written, f" ({reason})" if reason else "")
            return {"rows_written": written, "contributors_skipped": skipped, "reason": reason}
        except Exception as e:
            logger.warning("[B161] write_sealed_grade failed: %s: %s", type(e).__name__, e)
            return {"rows_written": 0, "contributors_skipped": skipped,
                    "reason": f"write_sealed_grade failed: {type(e).__name__}: {e}"}

    def get_best_step1_params(self, prng_type, limit=5):
        """Return best Step 1 params ordered by trial_score DESC, newest first on a tie.

        [B161] downstream_score is returned but does not rank (owner 2026-12-19, option (a))."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute('''
                    SELECT window_size,offset,skip_min,skip_max,session,
                           forward_threshold,reverse_threshold,trial_score,
                           downstream_score,run_id,seed_range_start,seed_range_end
                    FROM step1_trial_history
                    WHERE prng_type=? AND pruned=0 AND window_size IS NOT NULL
                    ORDER BY trial_score DESC, recorded_at DESC
                    LIMIT ?
                ''', (prng_type, limit))
                return [dict(row) for row in cursor.fetchall()]
        except Exception as e:
            import logging; logging.getLogger(__name__).warning(f"[TRIAL_HISTORY] get_best_step1_params failed: {e}")
            return []

    def store_lottery_draw(self, lottery_name: str, draw_date: str, draw_number: int,
                          winning_numbers: List[int], metadata: Dict = None):
        """Store lottery draw data"""
        numbers_str = json.dumps(winning_numbers)
        numbers_hash = hashlib.md5(numbers_str.encode()).hexdigest()
        metadata_str = json.dumps(metadata) if metadata else '{}'
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                INSERT OR REPLACE INTO lottery_draws
                (lottery_name, draw_date, draw_number, winning_numbers, number_hash, metadata)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (lottery_name, draw_date, draw_number, numbers_str, numbers_hash, metadata_str))
    
    def find_matching_draws(self, target_numbers: List[int], lottery_name: str = None) -> List[Dict]:
        """Find draws that match target numbers"""
        numbers_str = json.dumps(target_numbers)
        numbers_hash = hashlib.md5(numbers_str.encode()).hexdigest()
        
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            
            if lottery_name:
                cursor = conn.execute('''
                    SELECT * FROM lottery_draws 
                    WHERE number_hash=? AND lottery_name=?
                ''', (numbers_hash, lottery_name))
            else:
                cursor = conn.execute('''
                    SELECT * FROM lottery_draws WHERE number_hash=?
                ''', (numbers_hash,))
            
            return [dict(row) for row in cursor.fetchall()]
    
    def get_best_results(self, prng_type: str = None, mapping_type: str = None, 
                        limit: int = 100) -> List[CacheResult]:
        """Get best results (lowest composite scores)"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            
            query = 'SELECT * FROM cache_results'
            params = []
            
            if prng_type or mapping_type:
                conditions = []
                if prng_type:
                    conditions.append('prng_type=?')
                    params.append(prng_type)
                if mapping_type:
                    conditions.append('mapping_type=?')
                    params.append(mapping_type)
                query += ' WHERE ' + ' AND '.join(conditions)
            
            query += ' ORDER BY composite_score ASC LIMIT ?'
            params.append(limit)
            
            cursor = conn.execute(query, params)
            
            results = []
            for row in cursor.fetchall():
                result = CacheResult(
                    prng_type=row['prng_type'],
                    mapping_type=row['mapping_type'],
                    seed=row['seed'],
                    samples=row['samples'],
                    parameters=row['parameters'],
                    chi2_score=row['chi2_score'],
                    lag5_score=row['lag5_score'],
                    composite_score=row['composite_score'],
                    full_results=row['full_results'],
                    computed_at=row['computed_at'],
                    node_id=row['node_id'],
                    runtime=row['runtime']
                )
                results.append(result)
            
            return results
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get database statistics"""
        with sqlite3.connect(self.db_path) as conn:
            # Cache statistics
            cursor = conn.execute('SELECT COUNT(*) FROM cache_results')
            total_cached = cursor.fetchone()[0]
            
            cursor = conn.execute('''
                SELECT prng_type, mapping_type, COUNT(*) as count 
                FROM cache_results 
                GROUP BY prng_type, mapping_type
            ''')
            cache_by_type = {f"{row[0]}-{row[1]}": row[2] for row in cursor.fetchall()}
            
            # Job statistics
            cursor = conn.execute('''
                SELECT status, COUNT(*) as count 
                FROM search_jobs 
                GROUP BY status
            ''')
            jobs_by_status = {row[0]: row[1] for row in cursor.fetchall()}
            
            # Best scores
            cursor = conn.execute('''
                SELECT prng_type, mapping_type, MIN(composite_score) as best_score 
                FROM cache_results 
                GROUP BY prng_type, mapping_type
            ''')
            best_scores = {f"{row[0]}-{row[1]}": row[2] for row in cursor.fetchall()}
            
            return {
                'total_cached_results': total_cached,
                'cache_by_type': cache_by_type,
                'jobs_by_status': jobs_by_status,
                'best_scores': best_scores,
                'database_size_mb': self.get_db_size_mb()
            }
    
    def get_db_size_mb(self) -> float:
        """Get database file size in MB"""
        try:
            import os
            size_bytes = os.path.getsize(self.db_path)
            return size_bytes / (1024 * 1024)
        except:
            return 0.0

# Factory function for easy database access
_db_instance = None
_db_lock = threading.Lock()

def get_database(db_path: str = "prng_analysis.db") -> DistributedPRNGDatabase:
    """Get singleton database instance"""
    global _db_instance
    
    with _db_lock:
        if _db_instance is None:
            _db_instance = DistributedPRNGDatabase(db_path)
        return _db_instance
