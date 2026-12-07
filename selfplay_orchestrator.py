#!/usr/bin/env python3
"""
Selfplay Orchestrator
=====================
Version: 1.2.0
Date: 2026-02-13
Status: Phase 9B.2 Policy-Conditioned Learning Integration

PURPOSE:
    Air traffic controller for selfplay learning.
    Schedules work, collects results, emits telemetry, writes candidates.
    
    Phase 9B.2 adds policy-conditioned learning:
    - Loads active policy from learned_policy_active.json
    - Applies transforms (filter/weight/mask/window) to survivors before training
    - Tracks policy lineage across episodes
    - Emits candidates with fingerprints for Chapter 13 validation
    
    Does NOT:
    - Contain ML logic (delegated to inner_episode_trainer)
    - Contain GPU logic (delegated to coordinators)
    - Decide promotion (delegated to Chapter 13)
    - Have authority over ground truth

AUTHORITY CONTRACT (from CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md):
    
    ┌─────────────────────────────────────────────────────────────────┐
    │ "Selfplay explores. Chapter 13 decides. WATCHER enforces."     │
    └─────────────────────────────────────────────────────────────────┘
    
    Selfplay Orchestrator RESPONSIBILITIES:
        ✅ Schedule outer episodes (GPU sieving via coordinators)
        ✅ Schedule inner episodes (CPU ML via inner_episode_trainer)
        ✅ Emit telemetry (via learning_telemetry)
        ✅ Write learned_policy_candidate.json
        ✅ [NEW] Apply policy conditioning to survivors before training
        ✅ [NEW] Track policy lineage (parent_policy_id)
        
    Selfplay Orchestrator MUST NOT:
        ❌ Access live draw outcomes (Chapter 13 only)
        ❌ Promote policies (Chapter 13 only)
        ❌ Modify learned_policy_active.json (Chapter 13 only)
        ❌ Bypass coordinators for GPU work
        ❌ Make promotion decisions

INVARIANT 4 COMPLIANCE (Coordinator Requirement):
    "GPU sieving work MUST use coordinator.py / scripts_coordinator.py.
     Direct SSH to rigs for GPU work is FORBIDDEN."

PHASE 9B.2 INVARIANTS:
    - Policy transforms are pure functional (stateless, deterministic)
    - Transforms never fabricate data (only filter/weight/mask/window)
    - ABSOLUTE_MIN_SURVIVORS = 50 enforced
    - Fingerprints enable semantic deduplication

SINGLE-WRITER MODEL:
    Only this orchestrator writes telemetry.
    Workers return results; orchestrator records.

OUTPUTS:
    - learned_policy_candidate.json: Policy candidates for Chapter 13 review
    - Telemetry records via LearningTelemetry

USAGE:
    # Full selfplay run (baseline mode)
    python3 selfplay_orchestrator.py --config configs/selfplay_config.json
    
    # Policy-conditioned mode (Phase 9B.2)
    python3 selfplay_orchestrator.py --config configs/selfplay_config.json --policy-conditioned
    
    # Single outer+inner episode (testing)
    python3 selfplay_orchestrator.py --single-episode --survivors path/to/survivors.json
    
    # Testing without candidate emission
    python3 selfplay_orchestrator.py --survivors test.json --policy-conditioned --no-emit-candidate
    
    # Dry run (no actual work, just validation)
    python3 selfplay_orchestrator.py --config configs/selfplay_config.json --dry-run

CHANGELOG:
    v1.2.0 (2026-02-13):
        - S83 Phase 8A: Episode diagnostics (Team Beta v2 side-channel architecture)
        - Added episode_diagnostics to EpisodeResult, trend detection
    
    v1.1.0 (2026-01-30):
        - Phase 9B.2: Policy-conditioned learning integration
        - Added --policy-conditioned CLI flag
        - Added --no-emit-candidate CLI flag for testing
        - Integrated condition_episode() before training
        - Added candidate emission with lineage tracking
        - Fitness delta calculation vs parent policy
        - Requires: policy_transform.py, policy_conditioned_episode.py
    
    v1.0.0 (2026-01-30):
        - Initial release
        - Phase 8 Selfplay Integration
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import stat  # [hash policy B9; attack s56y G1/G2] regular-file check at emit
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
import uuid


def _text_mode_str(raw: bytes) -> str:
    """[hash policy B9, fix A1] Decode bytes exactly as open(path, 'r') did (locale encoding, strict
    errors, universal newlines), so the files that loaded or failed before the hash still do."""
    return io.TextIOWrapper(io.BytesIO(raw)).read()

# =============================================================================
# IMPORTS (with graceful fallbacks for standalone testing)
# =============================================================================

try:
    from modules.learning_telemetry import LearningTelemetry
    TELEMETRY_AVAILABLE = True
except ImportError:
    try:
        from learning_telemetry import LearningTelemetry
        TELEMETRY_AVAILABLE = True
    except ImportError:
        TELEMETRY_AVAILABLE = False
        print("⚠️  Warning: learning_telemetry not found, telemetry disabled")

try:
    from inner_episode_trainer import (
        InnerEpisodeTrainer, TrainerConfig, cap_n_jobs, cores_present,
        add_device_arguments, device_kwargs_from_args, parse_model_types,
        generate_run_storage_id, nn_arm_status,
    )
    TRAINER_AVAILABLE = True
except ImportError:
    TRAINER_AVAILABLE = False
    print("⚠️  Warning: inner_episode_trainer not found")

    # G2 (2026-11-27): without the trainer the run still needs its storage id (the episode
    # record of an opted-in run lands in the run folder) and the --model-types list (so a named
    # neural_net is recorded as 'trainer_unavailable', not dropped). Same id format as
    # inner_episode_trainer.generate_run_storage_id; names are split only, not validated.
    def generate_run_storage_id() -> str:
        import secrets
        return f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}_{secrets.token_hex(3)}"

    def parse_model_types(text: str) -> List[str]:
        names = [t.strip() for t in text.split(',') if t.strip()]
        if not names:
            raise ValueError("Empty model type list")
        return names

# =============================================================================
# PHASE 9B.2: Policy-Conditioned Learning Imports
# =============================================================================

try:
    from policy_conditioned_episode import (
        condition_episode,
        create_policy_candidate as create_9b_candidate,
        emit_policy_candidate,
        load_active_policy,
        PolicyConditionedResult,
        PolicyCandidate as PolicyCandidate9B,
    )
    from policy_transform import (
        compute_policy_fingerprint,
        create_empty_policy,
        PolicyViolationError,
    )
    POLICY_CONDITIONING_AVAILABLE = True
except ImportError:
    POLICY_CONDITIONING_AVAILABLE = False
    print("⚠️  Warning: policy_conditioned_episode not found, Phase 9B.2 disabled")


# =============================================================================
# CONFIGURATION
# =============================================================================

SCHEMA_VERSION = "1.1.0"
DEFAULT_CONFIG_PATH = "configs/selfplay_config.json"
DEFAULT_CANDIDATE_PATH = "learned_policy_candidate.json"
DEFAULT_TELEMETRY_DIR = "telemetry"

# Coordinator scripts (MANDATORY for GPU work)
COORDINATOR_SCRIPT = "coordinator.py"
SCRIPTS_COORDINATOR = "scripts_coordinator.py"

# Minimum fitness threshold to emit a candidate (configurable)
DEFAULT_MIN_FITNESS_THRESHOLD = 0.5


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class SelfplayConfig:
    """Configuration for selfplay orchestration."""
    
    # Episode configuration
    max_episodes: int = 10
    min_fitness_threshold: float = DEFAULT_MIN_FITNESS_THRESHOLD
    
    # Inner episode configuration (matches TrainerConfig)
    # Default stays trees only; neural_net is selectable (config "model_types" or
    # --model-types). See inner_episode_trainer.TrainerConfig for the S121 record.
    model_types: List[str] = field(default_factory=lambda: ["lightgbm", "xgboost", "catboost"])
    n_estimators: int = 100
    k_folds: int = 3
    n_jobs: int = -1  # -1 = auto-detect (cpu_count - 2, minimum 2)

    # Devices and subprocess models (passed to TrainerConfig; declared defaults there).
    # Owner direction 2026-11-23 08:19: GPU first, CPU multi-core. D3: a named neural_net asks
    # for the card first in every profile; trees stay on the processor unless 'gpu' (opt-in).
    device_profile: str = "cpu"
    model_devices: Dict[str, str] = field(default_factory=dict)
    gpu_fallback: str = "fail"
    nn_options: Dict[str, Any] = field(default_factory=dict)
    subprocess_timeout_s: float = 900.0
    keep_subprocess_artifacts: bool = False
    n_jobs_requested: Optional[int] = None  # set by __post_init__ (record of the request)
    n_jobs_cap: bool = False                # D7: cap n_jobs at the cores present; OFF by default
    catboost_gpu_ram_part: float = 0.2      # see TrainerConfig
    top_features_n: int = 5                 # see TrainerConfig (default = pre-v1.2.0 value)
    # D5 episode inputs: 'selfplay' (default) = today's _survivors_to_xy exactly; 'step5' =
    # Step 5's loader rules on the in-memory (policy-conditioned) survivors.
    input_profile: str = "selfplay"
    # D6: fold storage root, resolved once against project_root; the run folder under it is a
    # generated invocation id, even when --run-id is reused.
    fold_work_root: str = "data/selfplay_runs"
    
    # Outer episode configuration (GPU sieving)
    # NOTE: Disabled by default - coordinator integration needs matching interface
    use_coordinator: bool = False  # Set True only when coordinator interface is ready
    coordinator_script: str = COORDINATOR_SCRIPT
    sieve_params: Dict[str, Any] = field(default_factory=dict)
    
    # Paths
    survivors_input: str = "survivors_with_scores.json"
    # [ITEM 7 U4] slice reservation (plan v3 B.2b; brief §3.4). The survivors input's
    # generation folder (provenance.json) and the dataset its search sieved. None = resolved
    # from the survivors' folder (bidirectional_survivors_binary.npz -> generation, daily3.json);
    # an unresolvable generation refuses (HORIZON_UNKNOWN). horizon_source: [s99f R-8] taken
    # from configs/walk_forward_gate.json (the gate's one setting); None = use it. A value set
    # here or by --horizon-source that differs from the gate config refuses
    # (HORIZON_SOURCE_MISMATCH); it can never pick another source.
    survivors_generation_dir: Optional[str] = None
    survivors_dataset: Optional[str] = None
    horizon_source: Optional[str] = None
    candidate_output: str = DEFAULT_CANDIDATE_PATH
    telemetry_dir: str = DEFAULT_TELEMETRY_DIR
    project_root: str = "."  # Added for Phase 9B.2
    
    # Policy generation
    policy_prefix: str = "policy"
    
    # Phase 9B.2: Policy-conditioned learning
    policy_conditioned: bool = False  # Enable via --policy-conditioned
    
    # Phase 8A: Training diagnostics capture (Ch14)
    enable_diagnostics: bool = False  # S83_PHASE8A_DIAG
    emit_candidates: bool = True  # Disable via --no-emit-candidate
    
    def __post_init__(self):
        """Auto-detect n_jobs if set to -1."""
        if self.n_jobs == -1 or self.n_jobs is None:
            import multiprocessing
            cpu_count = multiprocessing.cpu_count()
            # Leave ~10% headroom (minimum 1 thread for OS), at least 2 for training
            headroom = max(1, cpu_count // 10)
            self.n_jobs = max(2, cpu_count - headroom)
        self.cap_n_jobs()
        # H2 (2026-11-28): model names checked at load (from_file builds through here), before
        # any episode; an unknown, forbidden, misspelt or duplicate name raises ValueError.
        self.model_types = check_config_model_types(self.model_types)

    def cap_n_jobs(self) -> None:
        """Record the request; cap n_jobs at the cores present only when n_jobs_cap (D7, off)."""
        if self.n_jobs_requested is None:
            self.n_jobs_requested = self.n_jobs
        if self.n_jobs_cap and TRAINER_AVAILABLE:
            self.n_jobs = cap_n_jobs(self.n_jobs)
    
    @classmethod
    def from_file(cls, path: str) -> "SelfplayConfig":
        """Load configuration from JSON file."""
        with open(path) as f:
            data = json.load(f)
        return cls(**data)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EpisodeResult:
    """Result of a single selfplay episode (outer + inner)."""
    
    episode_id: str
    timestamp: str
    
    # Inner episode results
    model_type: str
    fitness: float
    val_r2: float
    val_mae: Optional[float] = None
    fold_std: Optional[float] = None
    train_val_gap: Optional[float] = None
    training_time_ms: float = 0.0
    
    # Data stats
    survivor_count: int = 0
    survivor_count_before: int = 0  # Before conditioning (Phase 9B.2)
    feature_count: int = 0
    
    # Policy info
    policy_id: Optional[str] = None
    is_candidate: bool = False
    
    # Phase 9B.2: Policy conditioning info
    policy_conditioned: bool = False
    active_policy_id: Optional[str] = None
    active_policy_fingerprint: Optional[str] = None
    conditioning_log: List[str] = field(default_factory=list)
    
    # Phase 8A: Episode diagnostics (Ch14)  # S83_PHASE8A_DIAG
    episode_diagnostics: Optional[Dict[str, Any]] = None

    # v1.2.0 trainer (lane 1): devices, thread counts, per-model results of the inner episode,
    # the effective inputs (D5) and the NN arm status (D4). Set only when the run is not the
    # trees-only default (or an episode record is asked for); left out of to_dict() while None,
    # so the default episode dict keeps today's keys.
    inner_run_record: Optional[Dict[str, Any]] = None
    xy_record: Optional[Dict[str, Any]] = None
    nn_arm: Optional[Dict[str, Any]] = None
    # G1/G2 (2026-11-27): set only off the trees-only default. 'no_winner' marks an episode in
    # which no model returned metrics (or the input or trainer failed); it is recorded, never
    # emitted as a candidate. episode_failure = {'cause', 'cause_code'} of that episode.
    status: Optional[str] = None
    episode_failure: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in LANE1_RESULT_FIELDS:
            if d.get(k) is None:
                d.pop(k, None)
        return d


LANE1_RESULT_FIELDS = ('inner_run_record', 'xy_record', 'nn_arm', 'status', 'episode_failure')
# SelfplayConfig fields lane 1 added after 33f21ea. Any of them off its declared default (or
# 'neural_net' named) means the run is not the trees-only default: the episode record is then
# always written into the run folder and the candidate and telemetry entry carry LANE1_LINK_FIELDS
# (fix F1). n_jobs_requested is a derived record, not an option.
LANE1_CONFIG_FIELDS = ('device_profile', 'model_devices', 'gpu_fallback', 'nn_options',
                       'subprocess_timeout_s', 'keep_subprocess_artifacts', 'n_jobs_cap',
                       'catboost_gpu_ram_part', 'top_features_n', 'input_profile',
                       'fold_work_root')
LANE1_LINK_FIELDS = ('nn_arm', 'run_storage_id', 'episode_record_path')
EPISODE_RECORD_NAME = 'episode_record.json'
NN_ARM_NOT_REQUESTED = {'status': 'not_requested', 'cause': None, 'cause_code': None,
                        'device_fallback': False}
# G1/G2: status of an episode that has no winner (never a candidate).
EPISODE_STATUS_NO_WINNER = 'no_winner'
# G2: cause codes of an episode that failed before (or without) the trainer.
CAUSE_INPUT_FAILURE = 'input_failure'
CAUSE_TRAINER_UNAVAILABLE = 'trainer_unavailable'
CAUSE_NO_WINNER = 'no_winner'
# H1: TrainerConfig or InnerEpisodeTrainer refused a config value for the episode.
CAUSE_CONFIG_FAILURE = 'config_failure'
CAUSE_EPISODE_EXCEPTION = 'episode_exception'  # H4: any other exception inside an opted-in episode


def check_config_model_types(names: Any, source: str = "config file") -> List[str]:
    """H2 (2026-11-28): config-file model names get the CLI's --model-types rule, once, at
    config load. parse_model_types (inner_episode_trainer) refuses unknown, forbidden and
    duplicate names; here every name must also be a string read back exactly, so
    'neural_net ' (space), '' and 'a,b' are refused instead of being trimmed or split.
    Without the trainer the fallback parse_model_types checks the form only (it has no
    model list); the episode is then recorded as trainer_unavailable or mock, never emitted."""
    if not isinstance(names, (list, tuple)) or not all(isinstance(n, str) for n in names):
        raise ValueError(f"model_types in {source} must be a list of model names, got {names!r}")
    parsed = parse_model_types(",".join(names))
    if parsed != list(names):
        raise ValueError(f"model_types in {source} {list(names)!r} reads as {parsed!r}: "
                         f"every name must be exact (no spaces, no empty names, no commas)")
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"Duplicate model types in {parsed}")
    return parsed


def nn_arm_failed(cause: str, cause_code: str) -> Dict[str, Any]:
    """G2: the arm of a named neural_net that never reached the trainer (input or trainer
    failure). Same keys as inner_episode_trainer.nn_arm_status for an incomplete arm."""
    return {
        'status': 'incomplete',
        'cause_code': cause_code,
        'device_fallback': False,
        'named': True,
        'verified': False,
        'eligible_for_selection': False,
        'trees_plus_nn_comparison': 'incomplete',
        'failure_stage': cause_code,
        'cause': cause,
    }


def resolve_episode_record_path(run_storage_dir: Optional[str], path: str) -> str:
    """G3: --episode-record. An absolute path is allowed as given (design section 6). A relative
    path resolves under the run folder and must stay inside it after resolve(); otherwise
    ValueError, raised before anything is written. A nested relative path is allowed."""
    rec_path = Path(path)
    if rec_path.is_absolute():
        return str(rec_path.resolve())
    if not run_storage_dir:
        raise ValueError(f"--episode-record {path!r}: relative path needs a run folder, none set")
    base = Path(run_storage_dir).resolve()
    resolved = (base / rec_path).resolve()
    if base not in resolved.parents:
        raise ValueError(f"--episode-record {path!r} resolves to {resolved}, outside the run "
                         f"folder {base}; give a path inside it or an absolute path")
    return str(resolved)


def lane1_options_off_default(config: 'SelfplayConfig') -> List[str]:
    """Names of lane-1 options that differ from their SelfplayConfig defaults (F1)."""
    from dataclasses import fields as _fields, MISSING
    off = []
    for f in _fields(SelfplayConfig):
        if f.name not in LANE1_CONFIG_FIELDS:
            continue
        default = f.default if f.default is not MISSING else f.default_factory()
        if getattr(config, f.name) != default:
            off.append(f.name)
    return off
INPUT_PROFILES = ('selfplay', 'step5')
# Step 5's loader rules (meta_prediction_optimizer_anti_overfit.py:676-729,
# load_survivors_with_features defaults): four exclusions, target holdout_quality looked up in
# `features` first then the row, missing -> 0.0, float32 X and y.
STEP5_EXCLUDE_FEATURES = ('score', 'confidence', 'holdout_hits', 'holdout_quality')
STEP5_TARGET_FIELD = 'holdout_quality'


def survivors_to_xy_step5(survivors: List[Dict]) -> Tuple[Any, Any, List[str]]:
    """input_profile 'step5' (D5): Step 5's X/y rules applied to IN-MEMORY survivors.

    Schema: sorted keys of the first row that has a `features` dict, minus the four Step 5
    exclusions (get_feature_schema_from_data with the exclusions load_survivors_with_features
    passes). Row values: features.get(name, 0.0). Target: features[holdout_quality] first,
    then row[holdout_quality], else 0.0. X and y float32. The file is not re-read.
    """
    import numpy as np

    if not survivors:
        raise ValueError("Empty survivors list")
    first = next((r for r in survivors if isinstance(r, dict) and isinstance(r.get('features'), dict)), None)
    if first is None:
        raise ValueError("input_profile step5: no survivor has a 'features' dict")
    drop = set(STEP5_EXCLUDE_FEATURES)
    feature_names = [n for n in sorted(first['features'].keys()) if n not in drop]
    X_list, y_list = [], []
    for item in survivors:
        if not isinstance(item, dict):
            continue
        feats = item.get('features', {})
        X_list.append([feats.get(fn, 0.0) for fn in feature_names])
        if STEP5_TARGET_FIELD in feats:
            y_list.append(feats[STEP5_TARGET_FIELD])
        elif STEP5_TARGET_FIELD in item:
            y_list.append(item[STEP5_TARGET_FIELD])
        else:
            y_list.append(0.0)
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32), feature_names


@dataclass
class PolicyCandidate:
    """
    A policy candidate for Chapter 13 review.
    
    This is a HYPOTHESIS, not a DECISION.
    Only Chapter 13 can promote this to learned_policy_active.json.
    """
    
    schema_version: str
    policy_id: str
    created_at: str
    source: str  # "selfplay"
    
    # Model info
    model_type: str
    fitness: float
    val_r2: float
    
    # Metrics
    metrics: Dict[str, Any] = field(default_factory=dict)
    
    # Parameters (what would be applied if promoted)
    parameters: Dict[str, Any] = field(default_factory=dict)
    
    # Provenance
    episode_id: str = ""
    survivors_source: str = ""
    
    # Phase 9B.2: Policy lineage
    parent_policy_id: Optional[str] = None
    fitness_delta: Optional[float] = None
    fingerprint: Optional[str] = None
    transforms: Dict[str, Any] = field(default_factory=dict)
    
    # Status (always "candidate" - Chapter 13 decides promotion)
    status: str = "candidate"
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# =============================================================================
# MAIN ORCHESTRATOR CLASS
# =============================================================================

class SelfplayOrchestrator:
    """
    Selfplay Orchestrator — Air Traffic Controller
    
    Schedules outer episodes (GPU sieving) and inner episodes (CPU ML),
    emits telemetry, and writes policy candidates.
    
    Phase 9B.2 adds policy-conditioned learning:
    - Loads active policy before each episode
    - Applies transforms to survivors
    - Tracks lineage across episodes
    
    AUTHORITY:
        - Schedules work (outer via coordinators, inner via trainer)
        - Emits telemetry (single writer)
        - Writes learned_policy_candidate.json
        
    DOES NOT:
        - Decide promotion (Chapter 13)
        - Access ground truth (Chapter 13)
        - Bypass coordinators for GPU (Invariant 4)
    """
    
    def __init__(
        self,
        config: SelfplayConfig,
        run_id: Optional[str] = None,
        dry_run: bool = False,
        episode_record: Optional[str] = None
    ):
        """
        Initialize the orchestrator.
        
        Args:
            config: SelfplayConfig instance
            run_id: Optional run identifier
            dry_run: If True, validate but don't execute
            episode_record: --episode-record override (G3: checked before any write)
        """
        self.config = config
        self.dry_run = dry_run
        self.run_id = run_id or datetime.now(timezone.utc).strftime("selfplay_%Y%m%d_%H%M%S")
        # D6: storage id generated per invocation (never the reusable --run-id label), and the
        # fold root resolved ONCE against project_root to an absolute path.
        # G2: the fallback generator (import block) keeps the id when the trainer is missing.
        self.run_storage_id = generate_run_storage_id()
        _root = Path(config.fold_work_root)
        if not _root.is_absolute():
            _root = Path(config.project_root) / _root
        self.fold_work_root_abs = str(_root.resolve())
        self.run_storage_dir = str(Path(self.fold_work_root_abs) / self.run_storage_id) \
            if self.run_storage_id else None
        # Lane-1 records are attached only off the trees-only default, or when the CLI asks
        # for an episode record (main() sets this before run()).
        self.record_episode_details = False
        # F1: where the episode record goes: <run folder>/episode_record.json unless the CLI
        # --episode-record overrides it (set_episode_record_path). Absolute.
        self.episode_record_path: Optional[str] = (
            str(Path(self.run_storage_dir) / EPISODE_RECORD_NAME) if self.run_storage_dir else None)
        # G3: an --episode-record override is checked here, before telemetry makes any folder.
        if episode_record:
            self.set_episode_record_path(episode_record)
        
        # Initialize telemetry (single writer)
        self.telemetry: Optional[LearningTelemetry] = None
        if TELEMETRY_AVAILABLE and not dry_run:
            self.telemetry = LearningTelemetry(
                output_dir=config.telemetry_dir,
                run_id=self.run_id
            )
        
        # Episode tracking
        self.episodes_completed = 0
        self.best_fitness = -float('inf')
        self.best_episode: Optional[EpisodeResult] = None
        # CD-17: trend-record writes that failed this run (each one printed when it happens)
        self.trend_record_failures = 0
        # H6: the result of the episode now being published (set once training returned)
        self._episode_in_flight: Optional[EpisodeResult] = None
        
        # Phase 9B.2: Policy tracking
        self.active_policy: Optional[Dict] = None
        self.parent_fitness: Optional[float] = None
        
        # Validate configuration
        self._validate_config()
        
        print(f"\n{'='*60}")
        print(f"🎮 Selfplay Orchestrator v{SCHEMA_VERSION}")
        print(f"{'='*60}")
        print(f"   Run ID: {self.run_id}")
        print(f"   Max episodes: {config.max_episodes}")
        print(f"   Min fitness threshold: {config.min_fitness_threshold}")
        print(f"   Model types: {', '.join(config.model_types)}")
        print(f"   N estimators: {config.n_estimators}")
        print(f"   K-folds: {config.k_folds}")
        print(f"   CPU threads: {config.n_jobs}")
        print(f"   Outer episodes: {'enabled' if config.use_coordinator else 'disabled (inner-only)'}")
        print(f"   Policy-conditioned: {'✅ ENABLED' if config.policy_conditioned else 'disabled (baseline)'}")
        print(f"   Emit candidates: {'enabled' if config.emit_candidates else 'disabled (testing)'}")
        print(f"   Dry run: {dry_run}")
        print(f"{'='*60}\n")
    
    def _validate_config(self) -> None:
        """Validate configuration before running."""
        errors = []
        
        # H2: the same model-name rule for a config built or changed in process after load.
        self.config.model_types = check_config_model_types(self.config.model_types, "SelfplayConfig")

        # Phase 9B.2: Check policy conditioning availability
        if self.config.input_profile not in INPUT_PROFILES:
            raise ValueError(f"input_profile must be one of {INPUT_PROFILES}, "
                             f"got {self.config.input_profile!r}")
        if self.config.policy_conditioned and not POLICY_CONDITIONING_AVAILABLE:
            print("   ⚠️  Warning: --policy-conditioned requested but modules not found")
            print("      Requires: policy_transform.py, policy_conditioned_episode.py")
            print("      Falling back to baseline mode")
            self.config.policy_conditioned = False
        
        # INVARIANT 4 NOTE: Coordinator is required for GPU work, but inner-only mode is allowed
        if not self.config.use_coordinator:
            print("   ℹ️  Inner-only mode: Outer episodes (GPU sieving) disabled")
            print("      Set use_coordinator=true when coordinator interface is ready")
        
        # Check coordinator exists (only if enabled)
        if self.config.use_coordinator and not self.dry_run:
            coordinator_path = Path(self.config.coordinator_script)
            if not coordinator_path.exists():
                # Try common locations
                alt_paths = [
                    Path(self.config.coordinator_script),
                    Path("scripts") / self.config.coordinator_script,
                    Path.home() / "distributed_prng_analysis" / self.config.coordinator_script,
                ]
                found = False
                for alt in alt_paths:
                    if alt.exists():
                        self.config.coordinator_script = str(alt)
                        found = True
                        break
                if not found:
                    print(f"   ⚠️  Warning: Coordinator script not found at {coordinator_path}")
                    print(f"      Disabling outer episodes (inner-only mode)")
                    self.config.use_coordinator = False
        
        # Check inner trainer
        if not TRAINER_AVAILABLE and not self.dry_run:
            print("   ⚠️  Warning: InnerEpisodeTrainer not available")
        
        # Check survivors file
        survivors_path = Path(self.config.survivors_input)
        if not survivors_path.exists() and not self.dry_run:
            print(f"   ⚠️  Warning: Survivors file not found: {survivors_path}")
        
        if errors:
            for err in errors:
                print(f"❌ {err}")
            raise ValueError("Configuration validation failed")
    
    # =========================================================================
    # PHASE 9B.2: POLICY LOADING
    # =========================================================================
    
    def _load_active_policy(self) -> Tuple[Dict, bool]:
        """
        Load the currently active policy for conditioning.
        
        Phase 9B.2: Loads from learned_policy_active.json.
        If not found, returns an empty baseline policy.
        
        Returns:
            (policy_dict, was_loaded)
        """
        if not POLICY_CONDITIONING_AVAILABLE:
            return {"policy_id": "baseline_unavailable", "transforms": {}}, False
        
        policy, was_loaded = load_active_policy(self.config.project_root)
        
        if was_loaded:
            self.parent_fitness = policy.get("fitness")
            print(f"   📜 Active policy loaded: {policy.get('policy_id')}")
            if self.parent_fitness is not None:
                print(f"      Parent fitness: {self.parent_fitness:.4f}")
        else:
            print(f"   📜 No active policy found, using baseline")
        
        return policy, was_loaded
    
    # =========================================================================
    # MAIN RUN LOOP
    # =========================================================================
    
    def run(self) -> List[EpisodeResult]:
        """
        Run the selfplay loop.
        
        Returns:
            List of EpisodeResult for all completed episodes
        """
        results: List[EpisodeResult] = []
        
        print(f"🚀 Starting selfplay run: {self.run_id}")
        print(f"   Target: {self.config.max_episodes} episodes\n")
        
        if self.dry_run:
            print("   [DRY RUN] Skipping actual execution")
            return results
        
        # Phase 9B.2: Load active policy at start of run
        if self.config.policy_conditioned:
            self.active_policy, _ = self._load_active_policy()
        
        # S83 Phase 8A: Episode diagnostics history  # S83_PHASE8A_DIAG
        diagnostics_history = []

        for episode_num in range(1, self.config.max_episodes + 1):
            print(f"\n{'─'*50}")
            print(f"📍 Episode {episode_num}/{self.config.max_episodes}")
            print(f"{'─'*50}")
            
            appended = False  # H4
            self._episode_in_flight = None  # H6
            try:
                result = self._run_episode(episode_num)
                results.append(result)
                appended = True  # H4
                self._write_episode_record(results, complete=False)   # F1
                if result.status == EPISODE_STATUS_NO_WINNER:
                    # G1/G2: recorded above with its NN evidence; no best, no candidate.
                    print(f"   ⛔ Episode {episode_num}: no winner "
                          f"({(result.episode_failure or {}).get('cause_code')}); recorded, not emitted")
                    self._episode_in_flight = None  # H7: settled (recorded, no candidate)
                    continue
                self.episodes_completed += 1
                
                # S83 Phase 8A: Collect episode diagnostics  # S83_PHASE8A_DIAG
                if hasattr(result, 'episode_diagnostics') and result.episode_diagnostics:
                    diagnostics_history.append({
                        'episode': episode_num,
                        'severity': result.episode_diagnostics.get('severity', 'absent'),
                        'best_round_ratio': result.episode_diagnostics.get('best_round_ratio', 0.0),
                        'fitness': result.fitness,
                        'model_type': result.model_type,
                    })
                    diagnostics_history = diagnostics_history[-20:]
                    self._check_episode_training_trend(diagnostics_history)

                # Track best
                if result.fitness > self.best_fitness:
                    self.best_fitness = result.fitness
                    self.best_episode = result
                    print(f"   🏆 New best fitness: {result.fitness:.4f}")
                
                # Check if we should emit a candidate. G2: never from an 'error' result (failed
                # input), on every path; the one default-behaviour change of this pass.
                if result.model_type == "error":
                    print(f"   ⛔ No candidate: episode {episode_num} has no trained model (error result)")
                elif result.model_type == "mock":
                    # Lead 2026-11-28: the trainer-unavailable 'mock' result (fitness 0.5) is a test stand-in,
                    # never a candidate (on 33f21ea it was emitted on the trees-only default).
                    print(f"   No candidate: episode {episode_num} is a mock result (trainer unavailable)")
                elif result.fitness >= self.config.min_fitness_threshold and self.config.emit_candidates:
                    self._emit_candidate(result)
                self._episode_in_flight = None  # H7: settled (recorded, and emitted if it qualified)

            except Exception as e:
                print(f"   ❌ Episode {episode_num} failed: {e}")
                import traceback
                traceback.print_exc()
                self._episode_in_flight = None  # H7 (attack 4 B2): this clause settles the episode
                if self._lane1_details_wanted() and not appended:
                    self._record_raised_episode(results, episode_num, e)  # H4
                continue
            except BaseException as e:
                # H5 (B3-3): Ctrl-C or SystemExit in an opted-in episode is recorded
                # (run_finished false), then the run stops as asked. H6: at any point.
                if self._lane1_details_wanted():
                    self._publish_on_interrupt(results, episode_num, e)
                raise
        
        try:
            self._write_episode_record(results, complete=True)   # F1
        except BaseException as e:
            # H6: an interrupted end-of-run write; ordinary exceptions propagate as before.
            if not isinstance(e, Exception) and self._lane1_details_wanted():
                self._publish_on_interrupt(results, None, e)
            raise
        if self._lane1_details_wanted() and self.episode_record_path and not self.dry_run:
            print(f"📝 Episode record: {self.episode_record_path}")

        # Summary
        self._print_summary(results)
        
        return results
    
    def _run_episode(self, episode_num: int) -> EpisodeResult:
        """
        Run a single selfplay episode (outer + inner).
        
        Phase 9B.2: Applies policy conditioning before inner episode.
        
        Args:
            episode_num: Episode number for logging
            
        Returns:
            EpisodeResult with metrics
        """
        episode_id = f"{self.run_id}_ep{episode_num:03d}"
        timestamp = datetime.now(timezone.utc).isoformat()
        
        # Step 1: Outer episode (GPU sieving) - optional
        survivors_path = self.config.survivors_input
        if self._should_run_outer_episode():
            print(f"   📡 Running outer episode (GPU sieving)...")
            survivors_path = self._run_outer_episode(episode_id)
        else:
            print(f"   📁 Using existing survivors: {survivors_path}")
        # [ITEM 7 U4] the survivors' search read span against the slice reservation.
        self._check_survivors_reservation(survivors_path)
        
        # Step 2: Inner episode (CPU ML training)
        # Phase 9B.2: With optional policy conditioning
        print(f"   🧠 Running inner episode (CPU ML)...")
        result = self._run_inner_episode(
            episode_id=episode_id,
            timestamp=timestamp,
            survivors_path=survivors_path,
            episode_num=episode_num
        )
        self._episode_in_flight = result  # H6: a result exists from here on
        
        # Step 3: Record telemetry (single writer model)
        if self.telemetry:
            self.telemetry.record_inner_episode(
                model_type=result.model_type,
                training_time_ms=result.training_time_ms,
                fitness=result.fitness,
                val_r2=result.val_r2,
                val_mae=result.val_mae,
                fold_std=result.fold_std,
                train_val_gap=result.train_val_gap,
                survivor_count=result.survivor_count,
                feature_count=result.feature_count,
                policy_id=result.policy_id,
                **(self._lane1_link(result) if self._lane1_details_wanted() else {}),
                # G1: a no-winner entry is marked; the field is absent otherwise.
                **({'status': result.status} if result.status else {})
            )
        
        print(f"   ✅ Episode complete: {result.model_type} fitness={result.fitness:.4f}")
        
        return result
    
    def _check_survivors_reservation(self, survivors_path: str) -> Dict[str, Any]:
        """[ITEM 7 U4] Refuse a survivors input whose producing search could read a protected
        slice (utils.search_horizon read_span vs utils.gate_reservation). Unknown -> refused."""
        from utils import gate_reservation as GR
        from utils import search_horizon as SH
        HorizonError = SH.HorizonError
        cache = self.__dict__.setdefault("_reservation_checked", {})

        def _sha(p):
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            return h.hexdigest()

        gdir = self.config.survivors_generation_dir
        run_dir = Path(survivors_path).resolve().parent if survivors_path else None
        npz = run_dir / "bidirectional_survivors_binary.npz" if run_dir is not None else None
        own = None                      # the generation the survivors' own NPZ resolves to
        if npz is not None and npz.exists():
            cand = npz.resolve().parent
            if (cand / "provenance.json").is_file():
                own = str(cand)
        if gdir is None:
            gdir = own
        elif own is not None and Path(gdir).resolve() != Path(own):
            # [s101x X1-7] a named generation must be the survivors' own (their NPZ's)
            raise HorizonError("HORIZON_UNKNOWN",
                               f"survivors input {survivors_path}: survivors_generation_dir {gdir} "
                               f"is not the generation its NPZ resolves to ({own})")
        if gdir is not None and npz is not None and npz.exists():
            # [s101x X1-7] hash policy: the NPZ beside the survivors is that generation's artifact
            try:
                art = json.loads((Path(gdir) / "provenance.json").read_bytes()).get("artifact_sha256")
            except (OSError, ValueError, AttributeError):
                art = None
            if art is None or _sha(npz) != art:
                raise HorizonError("HORIZON_UNKNOWN",
                                   f"survivors input {survivors_path}: NPZ {npz} sha256 is not the "
                                   f"artifact_sha256 {art} of generation {gdir}")
        if gdir is None:
            raise HorizonError("HORIZON_UNKNOWN",
                               f"survivors input {survivors_path}: its generation is not known "
                               f"(set survivors_generation_dir / --survivors-generation-dir)")
        ds = self.config.survivors_dataset
        if ds is None:
            cand = Path(gdir).resolve().parent.parent.parent / "daily3.json"
            if cand.is_file():
                ds = str(cand)
        if ds is None:
            raise HorizonError("HORIZON_UNKNOWN",
                               f"survivors input {survivors_path}: the dataset its search sieved is "
                               f"not known (set survivors_dataset / --survivors-dataset)")
        # [s101x X1-8] the cache is keyed by what is checked (by sha256), not by the path alone
        key = (str(Path(survivors_path).resolve()) if survivors_path else None,
               _sha(survivors_path) if survivors_path and Path(survivors_path).is_file() else None,
               str(Path(gdir).resolve()), _sha(npz) if npz is not None and npz.is_file() else None,
               str(Path(ds).resolve()), _sha(ds))
        if key in cache:
            return cache[key]
        # [s99f R-8] the gate config's horizon_source is the only source; a value set in the
        # selfplay config or by --horizon-source that differs from it refuses.
        try:
            gate_src = GR.configured_horizon_source()
        except GR.ReservationError as e:
            raise HorizonError("HORIZON_UNKNOWN", f"horizon source: {e}") from None
        if self.config.horizon_source is not None and self.config.horizon_source != gate_src:
            raise HorizonError("HORIZON_SOURCE_MISMATCH",
                               f"horizon source {self.config.horizon_source!r} (selfplay config or "
                               f"--horizon-source) differs from configs/walk_forward_gate.json "
                               f"horizon_source {gate_src!r}; selfplay uses the gate's setting")
        h = SH.horizon_exclusive(Path(gdir), source=gate_src, dataset_path=Path(ds))
        SH.require_agreement(h)              # [s99f R-9] a trial-table disagreement refuses
        GR.check_read_span(h["read_span"], purpose="selfplay_sieve_params", dataset_path=Path(ds))
        cache[key] = h
        return h

    def _should_run_outer_episode(self) -> bool:
        """
        Determine if we should run an outer episode.
        
        For now, we only run outer episodes if explicitly configured
        and the coordinator is available.
        """
        if not self.config.use_coordinator:
            return False
        
        coordinator_path = Path(self.config.coordinator_script)
        return coordinator_path.exists()
    
    def _run_outer_episode(self, episode_id: str) -> str:
        """
        Run outer episode via coordinator (GPU sieving).
        
        INVARIANT 4: MUST use coordinator.py / scripts_coordinator.py.
        Direct SSH to rigs is FORBIDDEN.
        
        Args:
            episode_id: Episode identifier
            
        Returns:
            Path to survivors file
        """
        # [ITEM 7 U4] slice reservation, read by default with no flag (brief §3.4): every
        # sieve_params key must be in the coordinator's verified key map; a window key with no
        # verified mapping to combined indices refuses (KEY_MAP_UNVERIFIED), a mapped window
        # overlapping a protected slice refuses (SIEVE_PARAMS_OVERLAP). Before any child.
        from utils.gate_reservation import check_sieve_params
        check_sieve_params(self.config.sieve_params,
                           coordinator_script=self.config.coordinator_script)

        # Build coordinator command
        cmd = [
            "python3",
            self.config.coordinator_script,
            "--episode-id", episode_id,
        ]
        
        # Add any configured sieve params
        for key, value in self.config.sieve_params.items():
            cmd.extend([f"--{key}", str(value)])
        
        print(f"      Running: {' '.join(cmd[:4])}...")
        
        # Execute via coordinator (NOT direct SSH)
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3600  # 1 hour timeout
            )
            
            if result.returncode != 0:
                print(f"      ⚠️  Coordinator returned non-zero: {result.returncode}")
                print(f"      stderr: {result.stderr[:200]}")
            
            # Parse output for survivors path
            # Convention: coordinator outputs "SURVIVORS_PATH: /path/to/file.json"
            for line in result.stdout.split('\n'):
                if line.startswith("SURVIVORS_PATH:"):
                    return line.split(":", 1)[1].strip()
            
            # Fallback to default
            return self.config.survivors_input
            
        except subprocess.TimeoutExpired:
            print(f"      ❌ Coordinator timed out")
            return self.config.survivors_input
        except Exception as e:
            print(f"      ❌ Coordinator failed: {e}")
            return self.config.survivors_input
    
    def _run_inner_episode(
        self,
        episode_id: str,
        timestamp: str,
        survivors_path: str,
        episode_num: int
    ) -> EpisodeResult:
        """
        Run inner episode (CPU ML training).
        
        Phase 9B.2: Applies policy conditioning before training if enabled.
        
        Args:
            episode_id: Episode identifier
            timestamp: Episode timestamp
            survivors_path: Path to survivors file
            episode_num: Episode number
            
        Returns:
            EpisodeResult with training metrics
        """
        policy_id = f"{self.config.policy_prefix}_{episode_id}"
        self._survivors_read = None  # [hash policy B9] (path, sha256) of the bytes this episode loads
        
        if not TRAINER_AVAILABLE and self._lane1_details_wanted():
            # G2: opted in (neural_net named or a lane-1 option set): no mock result; the
            # episode is recorded as no-winner with the cause.
            print(f"      ❌ InnerEpisodeTrainer not available; episode recorded, no candidate")
            return self._no_winner_result(
                episode_id, timestamp, policy_id, model_type="error",
                cause="inner_episode_trainer could not be imported",
                cause_code=CAUSE_TRAINER_UNAVAILABLE)
        if not TRAINER_AVAILABLE:
            # Fallback for testing without trainer
            print(f"      ⚠️  InnerEpisodeTrainer not available, using mock")
            return EpisodeResult(
                episode_id=episode_id,
                timestamp=timestamp,
                model_type="mock",
                fitness=0.5,
                val_r2=0.95,
                policy_id=policy_id
            )
        
        # Load survivors
        try:
            survivors_raw = self._load_survivors_raw(survivors_path)
            survivor_count_before = len(survivors_raw)
        except Exception as e:
            print(f"      ❌ Failed to load survivors: {e}")
            if self._lane1_details_wanted():
                # G2: opted in: the named NN is 'incomplete' (input_failure), not 'not_requested'.
                return self._no_winner_result(
                    episode_id, timestamp, policy_id, model_type="error",
                    cause=f"failed to load survivors {survivors_path}: {type(e).__name__}: {e}",
                    cause_code=CAUSE_INPUT_FAILURE)
            return EpisodeResult(
                episode_id=episode_id,
                timestamp=timestamp,
                model_type="error",
                fitness=0.0,
                val_r2=0.0,
                policy_id=policy_id
            )
        
        # =====================================================================
        # PHASE 9B.2: Apply policy conditioning
        # =====================================================================
        conditioning_result: Optional[PolicyConditionedResult] = None
        active_policy_id = None
        active_policy_fingerprint = None
        conditioning_log = []
        
        if self.config.policy_conditioned and POLICY_CONDITIONING_AVAILABLE:
            try:
                print(f"      🔧 Applying policy conditioning...")
                conditioning_result = condition_episode(
                    survivors_raw,
                    project_root=self.config.project_root,
                    force_policy=self.active_policy,
                )
                
                survivors_raw = conditioning_result.conditioned_survivors
                active_policy_id = conditioning_result.active_policy_id
                active_policy_fingerprint = conditioning_result.active_policy_fingerprint
                conditioning_log = conditioning_result.transform_log
                
                print(f"      📊 Conditioned: {conditioning_result.survivors_before} → {conditioning_result.survivors_after} survivors")
                print(f"         Policy: {active_policy_id}")
                print(f"         Fingerprint: {active_policy_fingerprint}")
                
                # Log each transform
                for log_entry in conditioning_log:
                    if not log_entry.startswith("policy_fingerprint"):
                        print(f"         {log_entry}")
                
            except PolicyViolationError as e:
                print(f"      ⚠️  Policy violation: {e}")
                print(f"      ⚠️  Falling back to unconditioned training")
                conditioning_log = [f"FALLBACK: {e}"]
            except Exception as e:
                print(f"      ⚠️  Conditioning failed: {e}")
                print(f"      ⚠️  Falling back to unconditioned training")
                conditioning_log = [f"ERROR: {e}"]
        else:
            if self.config.policy_conditioned:
                print(f"      ℹ️  Policy conditioning requested but modules unavailable")
        
        # Convert to X, y format for trainer (D5: one X, y, names and fold split for every family)
        if self._lane1_details_wanted():
            try:
                X, y, feature_names = self._survivors_to_xy(survivors_raw)
            except Exception as e:
                # G2: an input that loads but cannot become X, y (e.g. empty after policy
                # conditioning) is an input failure of the opted-in episode.
                print(f"      ❌ Failed to build X, y: {e}")
                return self._no_winner_result(
                    episode_id, timestamp, policy_id, model_type="error",
                    cause=f"failed to build X, y: {type(e).__name__}: {e}",
                    cause_code=CAUSE_INPUT_FAILURE,
                    survivor_count=len(survivors_raw),
                    survivor_count_before=survivor_count_before,
                    policy_fields=(active_policy_id, active_policy_fingerprint, conditioning_log))
        else:
            X, y, feature_names = self._survivors_to_xy(survivors_raw)
        survivor_count = len(survivors_raw)
        
        # Configure trainer (matches TrainerConfig dataclass)
        try:
            trainer_config = TrainerConfig(
                model_types=self.config.model_types,
                n_estimators=self.config.n_estimators,
                k_folds=self.config.k_folds,
                n_jobs=self.config.n_jobs,
                device_profile=self.config.device_profile,
                model_devices=dict(self.config.model_devices),
                gpu_fallback=self.config.gpu_fallback,
                nn_options=dict(self.config.nn_options),
                fold_work_root=self.fold_work_root_abs,
                run_storage_id=self.run_storage_id,
                episode_tag=f"e{episode_num:03d}",
                subprocess_timeout_s=self.config.subprocess_timeout_s,
                keep_subprocess_artifacts=self.config.keep_subprocess_artifacts,
                n_jobs_requested=self.config.n_jobs_requested,
                n_jobs_cap=self.config.n_jobs_cap,
                catboost_gpu_ram_part=self.config.catboost_gpu_ram_part,
                top_features_n=self.config.top_features_n,
            )

            trainer = InnerEpisodeTrainer(trainer_config)
        except Exception as e:
            if not self._lane1_details_wanted():
                raise   # trees-only default: unchanged from 33f21ea (run() reports the episode failed)
            # H1 (2026-11-28): a config value that TrainerConfig or InnerEpisodeTrainer refuses
            # (e.g. top_features_n 0) makes a no-winner episode of the opted-in run, as in G1/G2.
            print(f"      ❌ Trainer config failed: {type(e).__name__}: {e}")
            return self._no_winner_result(
                episode_id, timestamp, policy_id, model_type="error",
                cause=f"trainer config failed: {type(e).__name__}: {e}",
                cause_code=CAUSE_CONFIG_FAILURE,
                survivor_count=survivor_count, survivor_count_before=survivor_count_before,
                feature_count=len(feature_names),
                policy_fields=(active_policy_id, active_policy_fingerprint, conditioning_log),
                xy_record=self._xy_record(X, y, feature_names))

        # Train and select best
        start_time = time.time()
        # S83 Phase 8A: Pass enable_diagnostics from config  # S83_PHASE8A_DIAG
        _enable_diag = self.config.__dict__.get('enable_diagnostics', False)
        best_result, all_results = trainer.train_best(X, y, feature_names, enable_diagnostics=_enable_diag)
        training_time_ms = (time.time() - start_time) * 1000
        
        # Log all model results
        for model_name, result in all_results.items():
            if result.success and result.metrics:
                m = result.metrics
                print(f"      {model_name}: R²={m.val_r2:.4f}, fitness={m.fitness:.4f}")
            else:
                print(f"      {model_name}: FAILED - {result.error}")
        
        # D4: a named NN that failed (NN-VERIFY, training, device, small fold) is excluded and
        # marks the trees-plus-NN comparison incomplete; None when neural_net was not named.
        nn_arm = nn_arm_status(self.config.model_types, all_results)
        if nn_arm is not None and not nn_arm['verified']:
            print(f"      ⚠️  neural_net excluded ({nn_arm['failure_stage']}): {nn_arm['cause']}; "
                  f"trees-plus-NN comparison INCOMPLETE")

        no_winner = best_result is None or not best_result.success or not best_result.metrics
        # Extract metrics from best result (trees-only default: unchanged from 33f21ea)
        if no_winner and not self._lane1_details_wanted():
            raise ValueError(f"Best model training failed: {best_result.error}")

        inner_run_record = xy_record = None
        if self._lane1_details_wanted():
            inner_run_record = {
                'device_profile': trainer_config.device_profile,
                'device_map': dict(trainer.device_map),
                'n_jobs_used': trainer_config.n_jobs,
                'n_jobs_requested': trainer_config.n_jobs_requested,
                'n_jobs_cap': trainer_config.n_jobs_cap,
                'cores_present': cores_present(),
                'run_id': self.run_id,
                'run_storage_id': self.run_storage_id,
                'run_storage_dir': self.run_storage_dir,
                'models': {name: r.to_dict() for name, r in all_results.items()},
            }
            xy_record = self._xy_record(X, y, feature_names)
            if nn_arm is None:
                nn_arm = dict(NN_ARM_NOT_REQUESTED)

        if no_winner:
            # G1: no model returned metrics (e.g. NN-only with every fold failing, or every
            # named family failing). The episode keeps its NN arm and per-model results.
            fails = "; ".join(f"{n}: {r.error}" for n, r in all_results.items()) or "no model ran"
            print(f"      ❌ No winner: {fails}")
            return self._no_winner_result(
                episode_id, timestamp, policy_id, model_type="none",
                cause=f"no model returned metrics ({fails})", cause_code=CAUSE_NO_WINNER,
                nn_arm=nn_arm, training_time_ms=training_time_ms,
                survivor_count=survivor_count, survivor_count_before=survivor_count_before,
                feature_count=len(feature_names),
                policy_fields=(active_policy_id, active_policy_fingerprint, conditioning_log),
                inner_run_record=inner_run_record, xy_record=xy_record)

        metrics = best_result.metrics

        # S83 Phase 8A: Extract diagnostics from best model  # S83_PHASE8A_DIAG
        _best_diag = getattr(best_result, 'diagnostics', None)

        return EpisodeResult(
            episode_id=episode_id,
            timestamp=timestamp,
            model_type=best_result.model_type,
            fitness=metrics.fitness,
            val_r2=metrics.val_r2,
            val_mae=metrics.val_mae,
            fold_std=metrics.fold_std,
            train_val_gap=metrics.train_val_gap,
            training_time_ms=training_time_ms,
            survivor_count=survivor_count,
            survivor_count_before=survivor_count_before,
            feature_count=len(feature_names),
            policy_id=policy_id,
            # Phase 9B.2 fields
            policy_conditioned=self.config.policy_conditioned,
            active_policy_id=active_policy_id,
            active_policy_fingerprint=active_policy_fingerprint,
            conditioning_log=conditioning_log,
            # Phase 8A  # S83_PHASE8A_DIAG
            episode_diagnostics=_best_diag,
            inner_run_record=inner_run_record,
            xy_record=xy_record,
            nn_arm=nn_arm,
        )
    

    def _record_raised_episode(self, results: List['EpisodeResult'], episode_num: int,
                               exc: BaseException) -> None:
        """H4/H5 (lead 2026-11-28): an opted-in episode that raised is kept as a no-winner episode
        with its cause and NN arm; never a candidate. H5: the record is written first and on its own,
        telemetry is separate, and a failure here never escapes run()."""
        try:
            ep_id = f"{self.run_id}_ep{episode_num:03d}"
            failed = self._no_winner_result(
                ep_id, datetime.now(timezone.utc).isoformat(),
                f"{self.config.policy_prefix}_{ep_id}", "error",
                cause=f"episode raised: {type(exc).__name__}: {exc}",
                cause_code=CAUSE_EPISODE_EXCEPTION)
        except Exception as build_exc:
            print(f"   Episode {episode_num}: could not build the failure result: {build_exc}")
            return
        results.append(failed)
        try:
            self._write_episode_record(results, complete=False)
        except Exception as rec_exc:
            print(f"   Episode {episode_num}: could not write the episode record: {rec_exc}")
        try:
            if self.telemetry:
                self.telemetry.record_inner_episode(
                    model_type=failed.model_type,
                    training_time_ms=failed.training_time_ms,
                    fitness=failed.fitness,
                    val_r2=failed.val_r2,
                    val_mae=failed.val_mae,
                    fold_std=failed.fold_std,
                    train_val_gap=failed.train_val_gap,
                    survivor_count=failed.survivor_count,
                    feature_count=failed.feature_count,
                    policy_id=failed.policy_id,
                    **self._lane1_link(failed),
                    status=failed.status,
                )
        except Exception as tel_exc:
            print(f"   Episode {episode_num}: could not write telemetry: {tel_exc}")

    def _publish_on_interrupt(self, results: List['EpisodeResult'], episode_num: Optional[int],
                              exc: BaseException) -> None:
        """H6 (Beta R3 Q2): a KeyboardInterrupt or SystemExit while an opted-in episode is run or
        published. One attempt to publish what is in memory, with run_finished false; the caller
        re-raises the original signal. Never raises: an ordinary failure of one step is printed and
        the next step still runs; a second interruption is printed and ends the attempt.
          - no result yet (training did not return): the H5 episode_exception record.
          - a result exists: it is kept (added to the list if not there yet), never replaced.
            Its is_candidate follows the candidate file on disk; the episode record is written;
            the episode event and the emission event are logged only if they are not in the log
            already (telemetry.has_logged reads the log when a write was cut short), so no event
            is logged twice and none is lost.
        H7: the printed list names only what is really on disk now; a result whose episode_id is
        already in the list is never added; and no print or step here can replace the original
        signal (every line, the last print included, is inside a BaseException guard)."""
        try:
            label = f"Episode {episode_num}" if episode_num is not None else "End of run"
            steps_done: List[str] = []
            msg = None
            try:
                result = self._episode_in_flight
                if result is None:
                    if episode_num is not None:
                        ep_id = f"{self.run_id}_ep{episode_num:03d}"
                        if not any(r.episode_id == ep_id for r in results):
                            self._record_raised_episode(results, episode_num, exc)
                            steps_done.append('episode_exception record')
                        else:
                            self._write_episode_record(results, complete=False)
                            steps_done.append('record')
                    else:
                        self._write_episode_record(results, complete=False)
                        steps_done.append('record')
                else:
                    if not any(r is result or r.episode_id == result.episode_id for r in results):
                        results.append(result)
                    flag_synced = False
                    for name, step in (('candidate flag', lambda: self._sync_candidate_flag(result)),
                                       ('record', lambda: self._write_episode_record(results, complete=False)),
                                       ('telemetry', lambda: self._publish_missing_events(result))):
                        try:
                            done = step()
                            # H7: the flag reaches disk only through the record write, and the
                            # telemetry entry names the events that are in the log now.
                            if name == 'candidate flag':
                                flag_synced = True
                            elif name == 'record':
                                steps_done.extend(['candidate flag', 'record'] if flag_synced
                                                  else ['record'])
                            elif done:
                                steps_done.append(f"telemetry ({', '.join(done)})")
                        except Exception as step_exc:
                            print(f"   {label}: interrupted; could not publish the {name}: {step_exc}")
                msg = (f"   {label}: interrupted ({type(exc).__name__}); published {steps_done}, "
                       f"run_finished false")
            except BaseException as again:
                msg = (f"   {label}: publication on interruption stopped "
                       f"({type(again).__name__}: {again}); done: {steps_done}")
            print(msg)
        except BaseException:
            # H7 (attack 4 B4): a second interruption in a print ends the attempt quietly; the
            # caller re-raises the original signal.
            return

    def _sync_candidate_flag(self, result: 'EpisodeResult') -> None:
        """H6: is_candidate is true exactly when the candidate file on disk is this result's
        (same policy id and run storage id), whatever step the interruption hit."""
        if result.is_candidate:
            return
        path = Path(self.config.candidate_output)
        if not path.is_file():
            return
        with open(path) as f:
            cand = json.load(f)
        if (cand.get('policy_id') == (result.policy_id or f"policy_{result.episode_id}")
                and cand.get('run_storage_id') == self.run_storage_id):
            result.is_candidate = True

    def _publish_missing_events(self, result: 'EpisodeResult') -> List[str]:
        """H6: the episode event, and for a candidate the emission event, each at most once.
        H7: returns the event types that are in the log now (found there or written here);
        an empty list when there is no telemetry."""
        in_log: List[str] = []
        if not self.telemetry:
            return in_log
        if not self.telemetry.has_logged('inner_episode', result.policy_id):
            self.telemetry.record_inner_episode(
                model_type=result.model_type,
                training_time_ms=result.training_time_ms,
                fitness=result.fitness,
                val_r2=result.val_r2,
                val_mae=result.val_mae,
                fold_std=result.fold_std,
                train_val_gap=result.train_val_gap,
                survivor_count=result.survivor_count,
                feature_count=result.feature_count,
                policy_id=result.policy_id,
                **self._lane1_link(result),
                **({'status': result.status} if result.status else {}))
        in_log.append('inner_episode')
        if result.is_candidate:
            with open(self.config.candidate_output) as f:
                cand = json.load(f)
            if not self.telemetry.has_logged('policy_emission', cand.get('policy_id')):
                self.telemetry.record_policy_emission(
                    policy_id=cand.get('policy_id'),
                    fitness=cand.get('fitness'),
                    model_type=cand.get('model_type'),
                    parameters=cand.get('parameters'),
                    source="selfplay")
            in_log.append('policy_emission')
        return in_log

    def _no_winner_result(self, episode_id: str, timestamp: str, policy_id: str, model_type: str,
                          cause: str, cause_code: str, nn_arm: Optional[Dict[str, Any]] = None,
                          training_time_ms: float = 0.0, survivor_count: int = 0,
                          survivor_count_before: int = 0, feature_count: int = 0,
                          policy_fields: Tuple[Any, Any, List[str]] = (None, None, []),
                          inner_run_record: Optional[Dict[str, Any]] = None,
                          xy_record: Optional[Dict[str, Any]] = None) -> EpisodeResult:
        """G1/G2: the opted-in episode that has no winner. Kept in the run's episode list and
        the episode record with its NN arm; run() never emits it as a candidate. A named
        neural_net that never reached the trainer is 'incomplete' with this cause."""
        if nn_arm is None:
            nn_arm = (nn_arm_failed(cause, cause_code) if 'neural_net' in self.config.model_types
                      else dict(NN_ARM_NOT_REQUESTED))
        active_policy_id, active_policy_fingerprint, conditioning_log = policy_fields
        return EpisodeResult(
            episode_id=episode_id,
            timestamp=timestamp,
            model_type=model_type,
            fitness=0.0,
            val_r2=0.0,
            training_time_ms=training_time_ms,
            survivor_count=survivor_count,
            survivor_count_before=survivor_count_before,
            feature_count=feature_count,
            policy_id=policy_id,
            policy_conditioned=self.config.policy_conditioned,
            active_policy_id=active_policy_id,
            active_policy_fingerprint=active_policy_fingerprint,
            conditioning_log=list(conditioning_log or []),
            inner_run_record=inner_run_record,
            xy_record=xy_record,
            nn_arm=nn_arm,
            status=EPISODE_STATUS_NO_WINNER,
            episode_failure={'cause': cause, 'cause_code': cause_code},
        )

    # =====================================================  # S83_PHASE8A_DIAG
    # S83 PHASE 8A: Episode Training Trend Detection
    # =====================================================

    def _check_episode_training_trend(self, diagnostics_history: List[Dict]) -> Optional[str]:
        """
        Detect degrading training quality across episodes.
        Ch14 Section 9.2. OBSERVE-ONLY -- no automatic intervention.
        
        Returns:
            'STABLE', 'WARNING_OVERFIT', 'CRITICAL_OVERFIT', 'DEGRADING', or None.
        """
        if len(diagnostics_history) < 3:
            return None
        
        recent = diagnostics_history[-3:]
        ratios = [d.get('best_round_ratio', 0.0) for d in recent]
        
        if ratios[0] > ratios[1] > ratios[2] and ratios[2] < 0.2:
            print(f"      [DIAG] Training quality DEGRADING: "
                  f"best_round_ratios={[f'{r:.2f}' for r in ratios]}")
            if self.telemetry:
                # CD-17 (2026-12-04): record_event exists (modules/learning_telemetry.py).
                # Observe-only: the return below does not depend on the write. A failed write
                # prints one line naming the file and the error, is counted, and the run goes on.
                try:
                    self.telemetry.record_event(
                        event_type='training_quality_degrading',
                        details={
                            'recent_ratios': ratios,
                            'recent_severities': [d.get('severity', 'absent') for d in recent],
                            'recent_episodes': [d.get('episode') for d in recent],
                            'run_storage_id': getattr(self, 'run_storage_id', None),
                        },
                    )
                except Exception as e:
                    self.trend_record_failures = getattr(self, 'trend_record_failures', 0) + 1
                    log_path = getattr(self.telemetry, 'health_log_path', '<unknown telemetry log>')
                    print(f"      [DIAG] ERROR: trend record write failed, record missing or partly "
                          f"written, in {log_path}: "
                          f"{type(e).__name__}: {e} "
                          f"(trend write failures this run: {self.trend_record_failures})",
                          file=sys.stderr, flush=True)
            return 'DEGRADING'
        
        severities = [d.get('severity', 'ok') for d in recent]
        critical_count = sum(1 for s in severities if s == 'critical')
        
        if critical_count >= 2:
            print(f"      [DIAG] Majority critical episodes: "
                  f"{critical_count}/{len(recent)}")
            return 'CRITICAL_OVERFIT'
        
        warning_count = sum(1 for s in severities if s in ('critical', 'warning'))
        if warning_count >= 2:
            return 'WARNING_OVERFIT'
        
        return 'STABLE'

    def _load_survivors_raw(self, path: str) -> List[Dict]:
        """
        Load survivors from JSON file as raw dicts.
        
        Phase 9B.2: Returns raw survivor dicts for policy conditioning.
        
        Returns:
            List of survivor dicts
        """
        with open(path, 'rb') as f:
            raw = f.read()
        data = json.loads(_text_mode_str(raw))
        
        # Handle both list and dict formats
        if isinstance(data, dict) and "survivors" in data:
            survivors = data["survivors"]
        elif isinstance(data, list):
            survivors = data
        else:
            raise ValueError(f"Unknown survivors format in {path}")
        
        if not survivors:
            raise ValueError(f"Empty survivors file: {path}")
        
        self._survivors_read = (path, hashlib.sha256(raw).hexdigest())  # [hash policy B9]
        return survivors

    @staticmethod
    def _sha_if_source_holds_read_bytes(read: Optional[Tuple[Any, ...]], source: Any) -> Optional[str]:
        """[hash policy B9, fix V1/V2 of s52x] Decide by hash, never by name, size or date (owner
        2026-12-02 07:55): read the bytes `source` names now and return the sha256 of the bytes this
        episode read when the two hashes are equal, else None. Path spelling, links, copies, rewrites,
        replaces and dates do not matter; only the bytes do. None when nothing was read, `source` is
        not a path (str/bytes/PathLike; an int would name a file descriptor), or it is missing or
        unreadable: never an error.
        [attack s56y G1/G2] `source` is opened without blocking and re-read only when the opened
        descriptor is a regular file. A FIFO, a device (/dev/zero), a pipe from process substitution
        (/dev/fd/N), a directory or a socket records None at once: never a block, never an endless
        read, never a hash of a drained pipe."""
        if not read or not isinstance(source, (str, bytes, os.PathLike)) or not os.fspath(source):
            return None
        try:
            fd = os.open(source, os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0))
        except (OSError, ValueError):
            return None
        h = hashlib.sha256()
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return None
            with open(fd, 'rb', closefd=False) as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    h.update(chunk)
        except (OSError, ValueError):
            return None
        finally:
            os.close(fd)
        return read[1] if h.hexdigest() == read[1] else None
    
    def _survivors_to_xy(self, survivors: List[Dict]) -> Tuple[Any, Any, List[str]]:
        """
        Convert survivor dicts to X, y arrays for training.
        
        Args:
            survivors: List of survivor dicts
            
        Returns:
            Tuple of (X, y, feature_names)

        D5: input_profile 'step5' routes to survivors_to_xy_step5 (Step 5's rules on these
        in-memory, policy-conditioned survivors). 'selfplay' (default) runs the body below,
        unchanged from 33f21ea.
        """
        import numpy as np

        if self.config.input_profile == 'step5':
            return survivors_to_xy_step5(survivors)
        if self.config.input_profile != 'selfplay':
            raise ValueError(f"input_profile must be one of {INPUT_PROFILES}, "
                             f"got {self.config.input_profile!r}")

        if not survivors:
            raise ValueError("Empty survivors list")
        
        # Extract features
        first = survivors[0]
        if "features" in first:
            features = first["features"]
        else:
            features = {k: v for k, v in first.items() if k not in ["seed", "score", "label", "holdout_hits"]}
        
        feature_names = sorted(features.keys())
        
        # Build X and y
        X = []
        y = []
        
        for survivor in survivors:
            if "features" in survivor:
                feat = survivor["features"]
            else:
                feat = {k: v for k, v in survivor.items() if k not in ["seed", "score", "label", "holdout_hits"]}
            
            row = [feat.get(name, 0) for name in feature_names]
            X.append(row)
            
            # Target: prefer "holdout_hits" (Phase 9B), then "score", fallback to "label"
            target = survivor.get("holdout_hits", survivor.get("score", survivor.get("label", 0)))
            y.append(target)
        
        return np.array(X), np.array(y), feature_names
    
    def _lane1_details_wanted(self) -> bool:
        """True off the trees-only default (neural_net named or any lane-1 option off its
        default), or when an episode record was asked for (F1)."""
        c = self.config
        return bool(self.record_episode_details or 'neural_net' in c.model_types
                    or lane1_options_off_default(c))

    def set_episode_record_path(self, path: str) -> str:
        """--episode-record override: relative paths go under the run folder (design line 160)
        and must stay inside it (G3, resolve_episode_record_path); absolute paths as given."""
        self.episode_record_path = resolve_episode_record_path(self.run_storage_dir, path)
        self.record_episode_details = True
        return self.episode_record_path

    def _lane1_link(self, result: 'EpisodeResult') -> Dict[str, Any]:
        """The three additive fields for the candidate and the telemetry episode entry (F1)."""
        return {'nn_arm': result.nn_arm if result.nn_arm is not None else dict(NN_ARM_NOT_REQUESTED),
                'run_storage_id': self.run_storage_id,
                'episode_record_path': self.episode_record_path}

    def _write_episode_record(self, results: List['EpisodeResult'], complete: bool) -> None:
        """F1: written after every episode and at the end of run() when lane-1 details are
        wanted, so an incomplete NN arm always leaves a record on disk. Atomic replace."""
        if self.dry_run or not self._lane1_details_wanted() or not self.episode_record_path:
            return
        rec_path = Path(self.episode_record_path)
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = rec_path.with_suffix(rec_path.suffix + ".tmp")
        with open(tmp, "w") as f:
            json.dump({"run_id": self.run_id,
                       "run_storage_id": self.run_storage_id,
                       "run_storage_dir": self.run_storage_dir,
                       "episode_record_path": str(rec_path),
                       "run_finished": bool(complete),
                       "lane1_options_off_default": lane1_options_off_default(self.config),
                       "config": self.config.to_dict(),
                       "episodes": [r.to_dict() for r in results]}, f, indent=2, default=str)
        os.replace(tmp, rec_path)

    def _xy_record(self, X, y, feature_names: List[str]) -> Dict[str, Any]:
        """Effective inputs of the episode (D5): profile, target, ordered schema, dtypes."""
        import hashlib as _hl
        if self.config.input_profile == 'step5':
            target = {'field': STEP5_TARGET_FIELD, 'lookup': 'features first, then row, else 0.0'}
            excluded = list(STEP5_EXCLUDE_FEATURES)
        else:
            target = {'field': 'holdout_hits', 'lookup': 'row holdout_hits, else score, else label, else 0'}
            excluded = []
        return {
            'input_profile': self.config.input_profile,
            'target': target,
            'excluded_features': excluded,
            'feature_names': list(feature_names),
            'n_features': len(feature_names),
            'feature_names_sha256': _hl.sha256(",".join(feature_names).encode()).hexdigest(),
            'X_dtype': str(getattr(X, 'dtype', None)),
            'y_dtype': str(getattr(y, 'dtype', None)),
            'n_rows': int(len(y)),
            'policy_conditioned': bool(self.config.policy_conditioned),
        }

    def _load_survivors(self, path: str) -> Tuple[Any, Any, List[str], int]:
        """
        Load survivors from JSON file.
        
        Legacy method - kept for compatibility.
        
        Returns:
            Tuple of (X, y, feature_names, count)
        """
        survivors = self._load_survivors_raw(path)
        X, y, feature_names = self._survivors_to_xy(survivors)
        return X, y, feature_names, len(survivors)
    
    # =========================================================================
    # CANDIDATE EMISSION
    # =========================================================================
    
    def _emit_candidate(self, result: EpisodeResult) -> None:
        """
        Emit a policy candidate for Chapter 13 review.
        
        Phase 9B.2: Uses policy_conditioned_episode for emission with lineage.
        
        This writes learned_policy_candidate.json.
        The candidate is a HYPOTHESIS, not a DECISION.
        Only Chapter 13 can promote it.
        
        Args:
            result: The episode result to emit as candidate
        """
        print(f"   📤 Emitting policy candidate: {result.policy_id}")
        
        # Calculate fitness delta
        fitness_delta = None
        if self.parent_fitness is not None:
            fitness_delta = result.fitness - self.parent_fitness
            print(f"      Fitness delta: {fitness_delta:+.4f} (vs parent)")
        
        # Get transforms from active policy
        transforms = {}
        if self.active_policy:
            transforms = self.active_policy.get("transforms", {})
        
        # Compute fingerprint
        fingerprint = None
        if POLICY_CONDITIONING_AVAILABLE:
            fingerprint = compute_policy_fingerprint({"transforms": transforms})
        
        candidate = PolicyCandidate(
            schema_version=SCHEMA_VERSION,
            policy_id=result.policy_id or f"policy_{result.episode_id}",
            created_at=datetime.now(timezone.utc).isoformat(),
            source="selfplay",
            model_type=result.model_type,
            fitness=result.fitness,
            val_r2=result.val_r2,
            metrics={
                "val_mae": result.val_mae,
                "fold_std": result.fold_std,
                "train_val_gap": result.train_val_gap,
                "training_time_ms": result.training_time_ms,
                "survivor_count": result.survivor_count,
                "survivor_count_before": result.survivor_count_before,
                "feature_count": result.feature_count,
            },
            parameters={
                "model_type": result.model_type,
                "k_folds": self.config.k_folds,
                "n_jobs": self.config.n_jobs,
            },
            episode_id=result.episode_id,
            survivors_source=self.config.survivors_input,
            # Phase 9B.2: Lineage tracking
            parent_policy_id=result.active_policy_id,
            fitness_delta=fitness_delta,
            fingerprint=fingerprint,
            transforms=transforms,
            status="candidate"  # Chapter 13 decides promotion
        )
        
        candidate_dict = candidate.to_dict()
        # [hash policy B9] sha256 of the survivors bytes this episode loaded, recorded only when the
        # file named in survivors_source holds those same bytes now (compared by hash); None when it
        # loaded nothing, or the source is missing, unreadable or holds other bytes
        _read = getattr(self, '_survivors_read', None)
        candidate_dict['survivors_sha256'] = self._sha_if_source_holds_read_bytes(
            _read, candidate.survivors_source)
        if self._lane1_details_wanted():
            # F1: additive; the trees-only default keeps the 33f21ea key set exactly.
            candidate_dict.update(self._lane1_link(result))

        # Write candidate file
        output_path = Path(self.config.candidate_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Atomic write
        tmp_path = output_path.with_suffix('.tmp')
        with open(tmp_path, 'w') as f:
            json.dump(candidate_dict, f, indent=2)
        os.replace(tmp_path, output_path)
        
        # H5 (B3-4): the file is on disk now; mark the result before any later step can fail.
        result.is_candidate = True
        print(f"   ✅ Candidate written to: {output_path}")
        
        # Phase 9B.2: Also write to policy_history/ for audit
        if POLICY_CONDITIONING_AVAILABLE:
            history_dir = Path(self.config.project_root) / "policy_history"
            history_dir.mkdir(exist_ok=True)
            archive_path = history_dir / f"{candidate.policy_id}.json"
            # H7 (attack 4 P2): temp file and replace, so an interruption or a failed write never
            # leaves a truncated copy; the temp file is removed on any failure.
            archive_tmp = archive_path.with_name(archive_path.name + '.tmp')
            try:
                with open(archive_tmp, 'w') as f:
                    json.dump(candidate_dict, f, indent=2)
                os.replace(archive_tmp, archive_path)
            except BaseException:
                try:
                    os.unlink(archive_tmp)
                except OSError:
                    pass
                raise
            print(f"   📁 Archived to: {archive_path}")
        
        # Record policy emission in telemetry
        if self.telemetry:
            self.telemetry.record_policy_emission(
                policy_id=candidate.policy_id,
                fitness=candidate.fitness,
                model_type=candidate.model_type,
                parameters=candidate.parameters,
                source="selfplay"
            )
        
        # Mark result
        result.is_candidate = True
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    
    def _print_summary(self, results: List[EpisodeResult]) -> None:
        """Print run summary."""
        print(f"\n{'='*60}")
        print(f"📊 Selfplay Run Summary")
        print(f"{'='*60}")
        print(f"   Run ID: {self.run_id}")
        print(f"   Episodes completed: {self.episodes_completed}")
        print(f"   Best fitness: {self.best_fitness:.4f}")
        
        if self.best_episode:
            print(f"   Best model: {self.best_episode.model_type}")
            print(f"   Best episode: {self.best_episode.episode_id}")
        
        candidates = [r for r in results if r.is_candidate]
        print(f"   Candidates emitted: {len(candidates)}")
        if getattr(self, 'trend_record_failures', 0):
            print(f"   Trend record writes failed (CD-17): {self.trend_record_failures}")

        # Phase 9B.2: Policy conditioning summary
        if self.config.policy_conditioned:
            print(f"\n   Policy Conditioning:")
            print(f"      Active policy: {self.active_policy.get('policy_id') if self.active_policy else 'baseline'}")
            if self.parent_fitness is not None:
                print(f"      Parent fitness: {self.parent_fitness:.4f}")
            if self.best_episode and self.parent_fitness:
                delta = self.best_fitness - self.parent_fitness
                print(f"      Best delta: {delta:+.4f}")
        
        if self.telemetry:
            summary = self.telemetry.get_health_summary()
            print(f"\n   Telemetry status: {summary['status']}")
            if summary['warnings']:
                print(f"   ⚠️  Warnings: {len(summary['warnings'])}")
        
        print(f"{'='*60}\n")


# =============================================================================
# CLI
# =============================================================================

def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Selfplay Orchestrator — Air Traffic Controller for Learning"
    )
    
    parser.add_argument(
        "--config", "-c",
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to selfplay config JSON (default: {DEFAULT_CONFIG_PATH})"
    )
    
    parser.add_argument(
        "--survivors", "-s",
        help="Override survivors input path"
    )
    # [ITEM 7 U4] slice reservation inputs (not an off switch: they only name the inputs).
    parser.add_argument("--survivors-generation-dir", default=None,
                        help="generation folder (provenance.json) of the survivors input")
    parser.add_argument("--survivors-dataset", default=None,
                        help="dataset the survivors' Step 1 search sieved")
    parser.add_argument("--horizon-source", default=None,
                        choices=("search_record", "search_bounds", "trial_table"),
                        help="must equal configs/walk_forward_gate.json horizon_source, which "
                             "selfplay always uses; a different value refuses (s99f R-8)")
    
    parser.add_argument(
        "--episodes", "-n",
        type=int,
        help="Override max episodes"
    )
    
    parser.add_argument(
        "--single-episode",
        action="store_true",
        help="Run only a single episode (for testing)"
    )
    
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config but don't execute"
    )
    
    parser.add_argument(
        "--run-id",
        help="Override run identifier"
    )
    
    parser.add_argument(
        "--min-fitness",
        type=float,
        help="Override minimum fitness threshold for candidates"
    )
    
    parser.add_argument(
        "--n-jobs",
        type=int,
        help="Override CPU threads for ML training"
    )
    
    # Phase 9B.2: New CLI arguments
    parser.add_argument(
        "--policy-conditioned",
        action="store_true",
        default=False,
        help="Enable policy-conditioned learning (Phase 9B.2)"
    )
    
    parser.add_argument(
        "--no-emit-candidate",
        action="store_true",
        default=False,
        help="Disable candidate emission (for testing)"
    )
    
    parser.add_argument(
        "--project-root",
        default=".",
        help="Project root directory (for policy files)"
    )

    # v1.2.0 trainer (lane 1): model list, devices, NN options, inputs, fold root, episode record
    parser.add_argument(
        "--model-types",
        help="Override config model_types, comma list, e.g. lightgbm,xgboost,catboost,neural_net"
    )
    if TRAINER_AVAILABLE:
        add_device_arguments(parser)
    parser.add_argument("--input-profile", choices=list(INPUT_PROFILES),
                        help="selfplay (default, today's X/y) or step5 (Step 5's columns, target, float32)")
    parser.add_argument("--fold-work-root",
                        help="Fold storage root (default data/selfplay_runs, relative to --project-root)")
    parser.add_argument(
        "--episode-record",
        help="Write every EpisodeResult (all models, devices, NN fold records, inputs) and the "
             "resolved config to this JSON path (default: not written)"
    )
    
    args = parser.parse_args()
    
    # Load or create config
    config_path = Path(args.config)
    if config_path.exists():
        print(f"📂 Loading config from: {config_path}")
        try:
            config = SelfplayConfig.from_file(str(config_path))
        except ValueError as e:
            # H2: a bad config-file value found at load stops the run before any episode.
            print(f"❌ Config error in {config_path}: {e}", file=sys.stderr, flush=True)
            sys.exit(1)
    else:
        print(f"📝 Using default config (file not found: {config_path})")
        config = SelfplayConfig()
    
    # Apply CLI overrides
    if args.survivors:
        config.survivors_input = args.survivors
    if args.survivors_generation_dir:
        config.survivors_generation_dir = args.survivors_generation_dir
    if args.survivors_dataset:
        config.survivors_dataset = args.survivors_dataset
    if args.horizon_source:
        config.horizon_source = args.horizon_source
    if args.episodes:
        config.max_episodes = args.episodes
    if args.single_episode:
        config.max_episodes = 1
    if args.min_fitness:
        config.min_fitness_threshold = args.min_fitness
    if args.n_jobs:
        config.n_jobs = args.n_jobs
        config.n_jobs_requested = None
        config.cap_n_jobs()
    if args.model_types:
        config.model_types = parse_model_types(args.model_types)
    if TRAINER_AVAILABLE:
        dev_kw = device_kwargs_from_args(args)
        if 'subprocess_work_dir' in dev_kw:
            parser.error("--subprocess-work-dir is not used by the orchestrator; use --fold-work-root (D6)")
        if dev_kw.pop('n_jobs_cap', False):
            config.n_jobs_cap = True
            config.cap_n_jobs()
        for key, value in dev_kw.items():
            setattr(config, key, value)
        # Validate the merged device declaration now (fail closed before any episode).
        TrainerConfig(model_types=config.model_types, n_jobs=config.n_jobs,
                      device_profile=config.device_profile, model_devices=config.model_devices,
                      gpu_fallback=config.gpu_fallback, nn_options=config.nn_options)
    if args.input_profile:
        config.input_profile = args.input_profile
    if args.fold_work_root:
        config.fold_work_root = args.fold_work_root
    
    # Phase 9B.2: Apply policy conditioning overrides
    if args.policy_conditioned:
        config.policy_conditioned = True
    if args.no_emit_candidate:
        config.emit_candidates = False
    if args.project_root:
        config.project_root = args.project_root
    
    # Create and run orchestrator
    orchestrator = SelfplayOrchestrator(
        config=config,
        run_id=args.run_id,
        dry_run=args.dry_run,
        episode_record=args.episode_record,   # G3: checked before any write
    )

    results = orchestrator.run()

    # The episode record is written by orchestrator.run() (F1).

    # Exit with appropriate code. G1: a no-winner episode is recorded but is not a result;
    # the trees-only default never sets status, so its exit code is unchanged.
    if not [r for r in results if r.status != EPISODE_STATUS_NO_WINNER] and not args.dry_run:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
