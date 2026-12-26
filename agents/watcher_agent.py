#!/usr/bin/env python3
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*found in sys.modules.*")
"""
Watcher Agent - Autonomous pipeline monitoring and orchestration.

The Watcher Agent monitors pipeline outputs, evaluates results using
the Pydantic Context Framework, and automatically triggers next steps
or escalates to human review.

Version: 2.0.0 (Daemon Lifecycle + Grammar-Constrained LLM)

Changes in v2.0.0:
- PID file management (prevent double-daemon)
- Signal handlers (SIGTERM/SIGINT graceful shutdown)
- daemon_state.json persistence (crash recovery)
- Enhanced --status (daemon PID, state, uptime)
- New --stop command (SIGTERM via PID file)
- New --explain command (decision artifact viewer)

Changes in v1.1.0:
- Integrated LLMRouter v1.1.0 with grammar-constrained decoding
- Uses router.evaluate_decision() for guaranteed JSON structure
- Fallback to direct HTTP if router unavailable
- Better error handling for LLM responses

Usage:
    # Start watcher daemon
    python3 watcher_agent.py --daemon

    # Evaluate a single result file
    python3 watcher_agent.py --evaluate /path/to/results.json

    # Run full pipeline from step 1
    python3 watcher_agent.py --run-pipeline --start-step 1

    # Check status
    python3 watcher_agent.py --status
"""

import argparse
import contextlib
import json
import os
import sys
import time
import subprocess
import signal
import sqlite3
import atexit
import errno
import fnmatch
import re  # [R1-4] Telegram reason-line extraction
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field

# Try to import progress display (optional)
try:
    from progress_display import WatcherProgress, print_banner
    PROGRESS_DISPLAY_AVAILABLE = True
except ImportError:
    PROGRESS_DISPLAY_AVAILABLE = False
    WatcherProgress = None

# Try to import LLM Router v1.1.0 (preferred)
try:
    from llm_services.llm_router import LLMRouter, get_router
    LLM_ROUTER_AVAILABLE = True
except ImportError:
    LLM_ROUTER_AVAILABLE = False
    LLMRouter = None

# Pydantic Context Framework imports - use direct submodule imports to avoid circular dependency
from agents.full_agent_context import FullAgentContext, build_full_context
from agents.agent_decision import AgentDecision, parse_llm_response
from agents.history import AnalysisHistory, load_history
# Step-specific prompt builders (Team Beta Approved 2026-01-04)
try:
    from agents.prompts.step1_prompt import build_step1_prompt, build_step1_corrective_prompt
    from agents.threshold_guardrail import validate_decision, enforce_thresholds
    STEP_PROMPTS_AVAILABLE = True
except ImportError:
    STEP_PROMPTS_AVAILABLE = False
# Preflight Check Integration (Team Beta Item A)
try:
    from preflight_check import PreflightChecker, named_step_inputs
    PREFLIGHT_AVAILABLE = True
except ImportError:
    PREFLIGHT_AVAILABLE = False
    PreflightChecker = None

# GPU Cleanup Integration (Team Beta Item C)
try:
    from gpu_cleanup import post_batch_cleanup, cleanup_all_nodes
    GPU_CLEANUP_AVAILABLE = True
except ImportError:
    GPU_CLEANUP_AVAILABLE = False


# Training Health Check Integration (Chapter 14 Phase 6)
try:
    from training_health_check import (
        check_training_health,
        reset_skip_registry,
        get_retry_params_suggestions,
    )
    TRAINING_HEALTH_CHECK_AVAILABLE = True
except ImportError:
    TRAINING_HEALTH_CHECK_AVAILABLE = False
    check_training_health = None
    reset_skip_registry = None
    get_retry_params_suggestions = None

# [BENCHING 2026-11-26] WATCHER looks out for why-report flags (owner ruling 07:10). Never stops a run.
try:
    from why_report_flags import watcher_run_start as _why_run_start, watcher_on_health as _why_on_health
except Exception as _why_err:  # logged at every run start and health check, never swallowed
    _why_run_start = _why_on_health = (lambda *a, _e=repr(_why_err), **k: logger.error(
        "[WATCHER][WHY-REPORT] flag reader not available: %s", _e))

# --- S81_PHASE7_LLM_DIAGNOSTICS_IMPORT ---
try:
    from diagnostics_llm_analyzer import (
        request_llm_diagnostics_analysis,
    )
    LLM_DIAGNOSTICS_AVAILABLE = True
except ImportError:
    LLM_DIAGNOSTICS_AVAILABLE = False
# --- S81_PHASE7_LLM_DIAGNOSTICS_IMPORT_END ---

# Steps that use distributed GPU cluster (need cleanup)
DISTRIBUTED_STEPS = {1, 2, 3}

# Telegram Notification Integration (Session 77)
def notify_telegram(message: str):
    """Send a Telegram notification via cluster_notify.sh.
    
    Session 77: Best-effort, non-blocking, silent on failure.
    Telegram is human attention routing, not logging.
    
    Notification classes:
        A. CRITICAL -- human intervention required
        B. DEGRADED -- autonomy self-corrected
        C. INFO     -- pipeline completed cleanly (optional)
    """
    try:
        message = _tg_finish(message)  # [R1-4] every text names the run; capped under Telegram's limit
        subprocess.Popen(
            ["/usr/local/bin/cluster_notify.sh", message],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return False  # best-effort, never block
    return True


# [R1-4 2026-12-05] Telegram text that a reader can place (owner 20:20: "totally out of context").
# Each message names the run, the step, the code's own reason, what changed and what WATCHER does next.
TELEGRAM_MAX_CHARS = 4000          # Telegram refuses a text over 4096 characters; keep a margin
TELEGRAM_REASON_LINES = 6          # at most this many of the step's own error lines
TELEGRAM_REASON_LINE_CHARS = 600   # each one cut to this length
TELEGRAM_TAIL_LINES = 200          # only the last lines of the step's output are searched
_TG_LOG_PREFIX = re.compile(r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}[,.]?\d*\s+-\s+\S+\s+-\s+[A-Z]+\s+-\s+')
_TG_REASON_MARK = re.compile(r'ERROR|REFUSED|MISMATCH|FATAL|CRITICAL|Traceback|Exception:|BLOCKED|ABORT')


def safe_text(build) -> str:
    """[R1-4] Build a Telegram text; a builder that raises gives a short fallback, never stops WATCHER."""
    try:
        return build()
    except Exception as e:
        logging.getLogger("WatcherAgent").warning("[WATCHER][TELEGRAM] message could not be built: %r", e)
        return _tg_finish(f"[WATCHER] a notification text could not be built ({type(e).__name__}: {e}); "
                          "see the WATCHER log")


def watcher_run_name() -> str:
    """The run's name: the basename of the directory WATCHER runs in (the run tree)."""
    return os.path.basename(os.path.abspath(os.getcwd())) or os.getcwd()


def _tg_finish(message: str) -> str:
    """Prefix the run name when the text does not carry it, and cap the length."""
    message = str(message)
    tag = f"run {watcher_run_name()}"
    if tag not in message:
        message = f"[{tag}] " + message
    if len(message) > TELEGRAM_MAX_CHARS:
        cut = "\n...[truncated; full text in the WATCHER log]"
        message = message[:TELEGRAM_MAX_CHARS - len(cut)] + cut
    return message


def step_reason_lines(output: str, limit: int = TELEGRAM_REASON_LINES) -> List[str]:
    """The step's own error lines from the tail (last TELEGRAM_TAIL_LINES) of its combined stdout/stderr.

    Lines carrying an error marker (ERROR, REFUSED, MISMATCH, ...), last `limit` kept, logging prefix
    removed, duplicates dropped (a logged line is often also printed). No marked line: the last
    three non-empty lines. Each line is cut to TELEGRAM_REASON_LINE_CHARS.
    """
    lines = [l.rstrip() for l in (output or '').splitlines() if l.strip()][-TELEGRAM_TAIL_LINES:]
    picked: List[str] = []
    for l in lines:
        if _TG_REASON_MARK.search(l):
            t = _TG_LOG_PREFIX.sub('', l.strip())
            if t in picked:
                picked.remove(t)
            picked.append(t)
    if not picked:
        picked = [_TG_LOG_PREFIX.sub('', l.strip()) for l in lines[-3:]]
    out = []
    for t in picked[-limit:]:
        out.append(t if len(t) <= TELEGRAM_REASON_LINE_CHARS else t[:TELEGRAM_REASON_LINE_CHARS] + '...')
    return out


def build_step_message(kind: str, step: int, why, changed: str, next_action: str,
                       extra: Optional[List[str]] = None) -> str:
    """One WATCHER Telegram text: run, step and step name, the reason, what changed, what happens next."""
    why_lines = [why] if isinstance(why, str) else [str(w) for w in (why or [])]
    parts = [f"[WATCHER][{kind}] run {watcher_run_name()}",
             f"Step {step}: {STEP_NAMES.get(step, 'Unknown')}"]
    parts += list(extra or [])
    if why_lines:
        parts.append("Why:" if len(why_lines) > 1 else f"Why: {why_lines[0]}")
        if len(why_lines) > 1:
            parts += [f"- {w}" for w in why_lines]
    parts.append(f"Changed: {changed}")
    parts.append(f"Next: {next_action}")
    return _tg_finish("\n".join(parts))


def info_texts_enabled(policies_path: str = "watcher_policies.json") -> bool:
    """[R1-4 s109h 2026-12-05] The per-step 'passed' texts follow notifications.classes.info.enabled
    (owner ruling 22:15, q2). Read from the run's watcher_policies.json (working directory, as
    _notify_complete and _get_max_training_retries read it) each time; off when absent or unreadable."""
    try:
        with open(policies_path) as f:
            info = json.load(f).get("notifications", {}).get("classes", {}).get("info", {})
        return info.get("enabled", False) is True  # S109H_INFO_SWITCH
    except Exception:
        return False

from agents.safety import KillSwitch, check_safety, create_halt, clear_halt
from agents.safety.kill_switch import configured_halt, default_halt_path, probe_halt, RESTART_HOLD
from agents.pipeline import get_step_info
from agents.doctrine import validate_decision_against_doctrine

# ════════════════════════════════════════════════════════════════════════════════
# FILE VALIDATION CONFIG (Team Beta Approved v1.1.0)
# ════════════════════════════════════════════════════════════════════════════════

FILE_VALIDATION_CONFIG = {
    "min_sizes": {
        ".json": 50,
        ".npz": 100,
        ".pth": 1000,
        ".pt": 1000,
        ".xgb": 1000,
        ".lgb": 1000,
        ".cbm": 1000,
        "default": 10
    },
    "json_array_minimums": {
        "bidirectional_survivors*.json": 50,   # [S122] lowered from 100 — real data yields 85
        "forward_survivors*.json": 50,          # [S122] lowered from 100
        "reverse_survivors*.json": 50,          # [S122] lowered from 100
        "survivors_with_scores*.json": 50,      # [S122] lowered from 100
        "train_history*.json": 10,
        "holdout_history*.json": 5,
    },
    "json_required_keys": {
        "optimal_window_config*.json": ["window_size", "offset"],
        "optimal_scorer_config*.json": ["residue_mod_1"],
        "best_model*.meta.json": ["model_type", "feature_schema"],
        "reinforcement_engine_config*.json": ["survivor_pool"],
        "predictions*.json": ["predictions"],
        "prediction_pool*.json": ["predictions"],
    }
}


def _get_min_file_size(filepath: str) -> int:
    """Get minimum expected file size based on extension."""
    ext = Path(filepath).suffix.lower()
    return FILE_VALIDATION_CONFIG["min_sizes"].get(
        ext, FILE_VALIDATION_CONFIG["min_sizes"]["default"]
    )


def _match_config_by_pattern(filename: str, table: dict):
    """Match filename against pattern-based config table using fnmatch."""
    for pattern, value in table.items():
        if fnmatch.fnmatch(filename, pattern):
            return value
    return None


def _validate_json_structure(filepath: str) -> tuple:
    """Validate JSON file has meaningful content. Returns (is_valid, reason)."""
    filename = Path(filepath).name
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        return False, f"Invalid JSON: {e}"
    except Exception as e:
        return False, f"Read error: {e}"

    if data is None:
        return False, "JSON contains null"

    if isinstance(data, list):
        if len(data) == 0:
            return False, "JSON array is empty"
        min_count = _match_config_by_pattern(
            filename, FILE_VALIDATION_CONFIG["json_array_minimums"]
        )
        if min_count and len(data) < min_count:
            return False, f"JSON array has {len(data)} items, expected >= {min_count}"

    elif isinstance(data, dict):
        if len(data) == 0:
            return False, "JSON object is empty"
        required_keys = _match_config_by_pattern(
            filename, FILE_VALIDATION_CONFIG["json_required_keys"]
        )
        if required_keys:
            missing_keys = [k for k in required_keys if k not in data]
            if missing_keys:
                return False, f"Missing required keys: {missing_keys}"

    return True, "Valid JSON structure"


def _validate_file_content(filepath: str) -> tuple:
    """Validate file content based on type. Returns (is_valid, reason)."""
    ext = Path(filepath).suffix.lower()

    if ext == ".json":
        return _validate_json_structure(filepath)

    elif ext == ".npz":
        try:
            import numpy as np
            with np.load(filepath, mmap_mode="r") as data:
                if len(data.files) == 0:
                    return False, "NPZ contains no arrays"
                for key in data.files:
                    if data[key].size > 0:
                        return True, f"NPZ valid with {len(data.files)} arrays"
                return False, "All NPZ arrays are empty"
        except Exception as e:
            return False, f"NPZ read error: {e}"

    elif ext in [".pth", ".pt"]:
        try:
            with open(filepath, "rb") as f:
                magic = f.read(16)
            if len(magic) < 16:
                return False, "PyTorch file too small"
            return True, "PyTorch checkpoint present (not deserialized)"
        except Exception as e:
            return False, f"PyTorch file read error: {e}"

    elif ext in [".xgb", ".lgb", ".cbm"]:
        try:
            with open(filepath, "rb") as f:
                magic = f.read(16)
            if len(magic) < 16:
                return False, f"{ext} model file too small"
            return True, f"{ext} model present (not deserialized)"
        except Exception as e:
            return False, f"{ext} file read error: {e}"

    return True, "Content validation skipped (unknown type)"


def evaluate_file_exists(filepath: str, validate_content: bool = True) -> tuple:
    """
    Evaluate if file exists AND has meaningful content.
    Returns (success, reason) tuple.
    """
    if not os.path.exists(filepath):
        return False, f"File does not exist: {filepath}"

    if not os.path.isfile(filepath):
        return False, f"Path is not a file: {filepath}"

    file_size = os.path.getsize(filepath)
    min_size = _get_min_file_size(filepath)

    if file_size < min_size:
        return False, f"File too small: {file_size} bytes (min: {min_size})"

    if validate_content:
        is_valid, content_reason = _validate_file_content(filepath)
        if not is_valid:
            return False, f"Content validation failed: {content_reason}"
        return True, f"Valid file: {file_size} bytes - {content_reason}"

    return True, f"Valid file: {file_size} bytes"


def _manifest_skip_on_fail(manifest_path) -> bool:
    """[R-1] True only if the step manifest exists, is a `file_exists`
    manifest, and declares `skip_on_fail: true` — the exact condition under
    which evaluate_results' existing skip path (S121) can be reached. Any read
    or parse failure answers False, so an unreadable manifest fails closed
    (escalate) rather than open."""
    if not manifest_path or not os.path.exists(manifest_path):
        return False
    try:
        with open(manifest_path) as f:
            _m = json.load(f)
    except Exception:
        return False
    return (isinstance(_m, dict)
            and _m.get('evaluation_type') == 'file_exists'
            and _m.get('skip_on_fail', False) is True)



# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("WatcherAgent")


# ════════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════════

@dataclass
class WatcherConfig:
    """Configuration for the Watcher Agent."""

    # Thresholds
    auto_proceed_threshold: float = 0.70  # Minimum confidence to auto-proceed
    escalate_threshold: float = 0.50      # Below this, always escalate

    # Retry limits
    max_retries_per_step: int = 3
    max_total_retries: int = 10

    # Timing
    poll_interval_seconds: int = 30
    step_timeout_minutes: int = 120
    # [S95] Per-step timeout overrides (minutes). Steps not listed use default.
    step_timeout_overrides: Optional[Dict[int, int]] = None  # e.g., {5: 360}

    def get_step_timeout_minutes(self, step: int) -> int:
        """Get timeout for a specific step, with per-step override support."""
        if self.step_timeout_overrides and step in self.step_timeout_overrides:
            return self.step_timeout_overrides[step]
        return self.step_timeout_minutes

    # Paths
    results_dir: str = "results"
    manifests_dir: str = "agent_manifests"
    history_file: str = "watcher_history.json"
    log_file: str = "watcher_decisions.jsonl"

    # LLM settings
    llm_endpoint: str = "http://localhost:8080/completion"
    llm_timeout: int = 60
    use_llm: bool = True
    use_grammar: bool = True  # v1.1.0: Enable grammar-constrained decoding

    # Daemon (Phase A, Session 79)
    pid_file: str = "watcher_daemon.pid"
    daemon_state_file: str = "daemon_state.json"
    pending_approval_file: str = "pending_approval.json"
    graceful_shutdown_timeout: int = 300  # 5 min max wait for running work

    # Safety
    halt_file: str = field(default_factory=default_halt_path)
    force_steps: set = None  # [S152] steps to bypass freshness check
    # [ITEM6 lane A] progress path; the loop sets <workspace>/loop_runs/cluster_progress.json
    progress_file: str = "/tmp/cluster_progress.json"
    step1_manifest_pin: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dict."""
        return {
            "auto_proceed_threshold": self.auto_proceed_threshold,
            "escalate_threshold": self.escalate_threshold,
            "max_retries_per_step": self.max_retries_per_step,
            "max_total_retries": self.max_total_retries,
            "poll_interval_seconds": self.poll_interval_seconds,
            "step_timeout_minutes": self.step_timeout_minutes,
            "step_timeout_overrides": self.step_timeout_overrides,
            "use_llm": self.use_llm,
            "use_grammar": self.use_grammar,
            "pid_file": self.pid_file,
            "daemon_state_file": self.daemon_state_file,
        }


# Step to script mapping
STEP_SCRIPTS = {
    0: "trse_step0.py",           # [S121] Step 0: Regime Segmentation (TRSE)
    1: "window_optimizer.py",
    2: "run_scorer_meta_optimizer.sh",
    3: "run_step3_full_scoring.sh",
    4: "adaptive_meta_optimizer.py",
    5: "meta_prediction_optimizer_anti_overfit.py",
    6: "prediction_generator.py"
}

# Step to manifest mapping
STEP_MANIFESTS = {
    0: "trse.json",              # [S121] Step 0: Regime Segmentation (TRSE)
    1: "window_optimizer.json",
    2: "scorer_meta.json",
    3: "full_scoring.json",
    4: "ml_meta.json",
    5: "reinforcement.json",
    6: "prediction.json"
}

# Step names
STEP_NAMES = {
    0: "Regime Segmentation (TRSE)",   # [S121]
    1: "Window Optimizer",
    2: "Scorer Meta-Optimizer",
    3: "Full Scoring",
    4: "ML Meta-Optimizer",
    5: "Anti-Overfit Training",
    6: "Prediction Generator"
}


# =============================================================================
# PHASE 1 PATCH v1.1.2 - Stale Output Detection (2026-01-27)
# =============================================================================
import os as _os_module
from datetime import datetime as _datetime_module

# Phase 7 Part B: Dispatch wiring (Session 58)
from agents.watcher_dispatch import bind_to_watcher

# Derive REPO_ROOT from this file's location (not os.getcwd())
REPO_ROOT = _os_module.path.dirname(_os_module.path.dirname(_os_module.path.abspath(__file__)))

# Preflight failure classification
PREFLIGHT_HARD_FAILURES = [
    "ssh", "unreachable", "connection refused", "connection timed out",
    "no such file", "input file missing", "no gpus available",
    "bidirectional_survivors_binary.npz not found",
    "train_history.json not found", "holdout_history.json not found",
    "primary input missing", "manifest missing"
]

PREFLIGHT_SOFT_FAILURES = [
    "ramdisk", "gpu count", "mismatch", "remediation failed", "degraded"
]


def classify_preflight_failure(failure_msg: str) -> str:
    """Classify preflight failure as HARD (block) or SOFT (warn + continue)."""
    msg_lower = failure_msg.lower()
    for keyword in PREFLIGHT_HARD_FAILURES:
        if keyword in msg_lower:
            return "HARD"
    return "SOFT"


def resolve_repo_path(p: str) -> str:
    """Resolve path relative to REPO_ROOT."""
    if _os_module.path.isabs(p):
        return p
    return _os_module.path.join(REPO_ROOT, p)


# ════════════════════════════════════════════════════════════════════════════
# [S172 Phase 6-P0.5] DATASET AUTHORITY — WATCHER resolves the pointer
# ════════════════════════════════════════════════════════════════════════════
# Phase 6-P0 published an immutable dataset version and an atomic pointer
# manifest, and deliberately wired nothing to them. These helpers are the wiring.
#
# The manifests declare the dataset under three different parameter names
# (`lottery_file` in window_optimizer.json, `lottery_data` in trse.json,
# `lottery_history` in prediction.json). They are the same file under three
# names, so all three are resolved — resolving only the one that happens to be
# on today's certifying path would leave the other two dispatching a bare,
# CWD-relative, version-less alias.
_P05_DATASET_PARAM_KEYS = ("lottery_file", "lottery_data", "lottery_history")


# ═══════════════════════════════════════════════════════════════════════════
# [S172 RUN-4 ROUTE-A] EXPLICIT OPERATOR WARM-START PIN
# ═══════════════════════════════════════════════════════════════════════════
# TB_RULING_RUN4_ROUTING_AND_PINNED_GEOMETRY.md §1/§3 and
# TB_RULING_RUN4_ROUTING_PATCH_BRIEF_REVIEW.md Blocker 1.
#
# The seven warm-start keys become routable through the real WATCHER path ONLY
# when an operator explicitly supplies ALL SEVEN for that pipeline invocation.
# Never defaults, never resume state, never WATCHER/LLM-generated, never
# carry-forward.
#
# LITERAL, NEVER DERIVED FROM THE MANIFEST. `args_map` declares ELEVEN entries
# with no `default_params` counterpart; deriving authorization from it would
# also authorize `forward_threshold` and `reverse_threshold` (whose downstream
# CLI aborts the run by design), `search_strategy` and `seed_count`. Ruling §8
# forbids exactly that. Mutant M3 pins this.
STEP1_EXPLICIT_PIN_KEYS = frozenset({
    'warm_start_window',
    'warm_start_offset',
    'warm_start_skip_min',
    'warm_start_skip_max',
    'warm_start_fwd_thresh',
    'warm_start_rev_thresh',
    'warm_start_session_idx',
})

# `warm_start_session` is the EIGHTH internal-only key. It has no `args_map`
# entry and appears nowhere in window_optimizer.py, so routing it would emit
# `--warm-start-session` via the underscore->hyphen fallback -- an argument the
# optimizer's parser does not define. It stays stripped unconditionally, on
# every path, pinned or not.

STEP1_PIN_SOURCE_MARKER = 'explicit_operator_warm_start'

# The two provenance keys, named once so the gate binds to the production
# names and cannot drift from them (no-hardcoding rule).
STEP1_PIN_PROVENANCE_KEY = 'step1_pin_source'
STEP1_PIN_ARGV_KEY = 'step1_pin_argv'


class Step1PinBundleError(ValueError):
    """The explicit warm-start pin is malformed. All seven, all usable, or none."""


class Step1PinAuthorityError(ValueError):
    """The seven appeared on an invocation that carries no operator authority."""


def _step1_pin_value_defect(value):
    """Return why the step-1 command builder could not route `value`, else None.

    R1 Blocker 2. Presence is not usability. These are the builder's OWN
    semantics, read off `run_step` at :2009-2018, not a second opinion:

      * `None`  -> `:2017` skips it; the flag never reaches argv.
      * `''`    -> `:2017` skips it; same.
      * `False` -> `:2010-2014` treats a bool as flag-only and omits it when
                   falsey; the flag never reaches argv.
      * `True`  -> `:2011` emits a VALUELESS `--warm-start-window`, and every
                   one of the seven is declared `type=int`/`type=float` in
                   `window_optimizer.py:1514-1526`, so argparse either consumes
                   the next token as this flag's value or aborts the dispatched
                   step -- which of the two depends on what follows in argv.
                   The command is corrupted either way.

    All four are "present but non-routable". Beta's ruling names `None` and
    `''`; the two bool cases are the identical defect class reached through the
    builder's other branch, so they are rejected here too rather than left as a
    known hole. Anything else the builder stringifies is out of this check's
    scope -- this is about builder-skip semantics, not general value sanity.
    """
    if value is None:
        return "None (builder :2017 skips it)"
    if isinstance(value, bool):
        return (f"{value!r} (builder :2010-2014 treats bools as flag-only: "
                "True emits a valueless flag that either consumes the next "
                "token or aborts the dispatched step -- corrupted either way; "
                "False omits it entirely)")
    if value == '':
        return "'' (builder :2017 skips it)"
    return None


def capture_step1_pin_bundle(operator_pin_params):
    """Capture the operator's explicit seven-key pin, once, at invocation entry.

    CONSUMES THE OPERATOR-AUTHORITY CHANNEL ONLY, NEVER ORDINARY `params`
    (R1 Blocker 1). Ordinary `params` reaching `run_pipeline` proves a bundle
    EXISTED, not who supplied it: `chapter_13_triggers.py:616` is a live
    programmatic caller that passes `params`, so authority inferred from
    `params` would misclassify an agent-triggered run as an explicit operator.
    Authority therefore travels in its own channel, populated only by the real
    CLI `--run-pipeline --params` seam (`split_operator_pin_params`, called at
    the `--run-pipeline` branch). Every other caller defaults to no authority.

    INVOCATION-LOCAL BY CONSTRUCTION. The returned mapping is owned by ONE
    `run_pipeline` invocation and threaded explicitly to that invocation's
    Step-1 `run_step` calls. It is never stored on the `WatcherAgent` instance,
    in module state, in `retry_params`, or in persisted state -- WATCHER is
    long-lived in daemon mode and instance state would silently hand a later
    pipeline this pipeline's pin authority.

    Captured BEFORE the retry/LLM loop can mutate anything, so a value WATCHER
    later manufactures cannot enter the bundle.

    PRESENCE IS SEPARATE FROM USABILITY (R1 Blocker 2). `present` is computed
    by key membership, so an explicit `None` or `''` member is a MALFORMED pin
    that fails loud -- not a key that quietly vanishes and collapses the
    request to "unpinned". Without this split, seven empty strings produced a
    complete "authorized" bundle that logged `pin accepted, 7 keys` while the
    builder routed zero.

    Returns an immutable mapping of all seven in SORTED key order (Beta
    non-blocking item: `step1_pin_argv` is audit evidence, so cross-run
    comparisons must not differ by dict insertion order), or None when the
    channel carries none of the seven.
    """
    from types import MappingProxyType

    if not operator_pin_params:
        return None
    present = STEP1_EXPLICIT_PIN_KEYS & set(operator_pin_params.keys())
    if not present:
        return None

    missing = STEP1_EXPLICIT_PIN_KEYS - present
    if missing:
        raise Step1PinBundleError(
            "PARTIAL explicit warm-start pin rejected (all-seven-or-none is "
            "binding, TB Run-4 routing ruling §5). present="
            f"{sorted(present)} missing={sorted(missing)}. Supply all seven "
            "explicitly, or none. A partial pin would mix operator-pinned and "
            "Optuna-sampled geometry while looking pinned, and cannot be "
            "delegated downstream: window_optimizer_bayesian.py:781 checks "
            "only SIX values and defaults session_idx to 0."
        )

    defects = {k: _step1_pin_value_defect(operator_pin_params[k])
               for k in sorted(STEP1_EXPLICIT_PIN_KEYS)}
    unusable = {k: why for k, why in defects.items() if why}
    if unusable:
        raise Step1PinBundleError(
            "EXPLICIT warm-start pin rejected: all seven keys are present but "
            f"{len(unusable)} carry a value the step-1 command builder treats "
            "as absent, so the run would log a seven-key pin and route fewer. "
            "Presence is not usability (TB patch review R1, Blocker 2). "
            + "; ".join(f"{k}={why}" for k, why in sorted(unusable.items()))
        )

    return MappingProxyType(
        {k: operator_pin_params[k] for k in sorted(STEP1_EXPLICIT_PIN_KEYS)})


def split_operator_pin_params(params):
    """CLI-ONLY SEAM: MOVE the seven out of ordinary params into the authority
    channel. Returns `(ordinary_params, operator_pin_params_or_None)`.

    THE SEAM DECISION, MADE DELIBERATELY (R1 Blocker 1). The seven are MOVED,
    not duplicated. Tracing both paths:

      MOVE (chosen). After the split the seven exist in exactly one place --
      the authority channel -- on every path. That makes the fail-loud check on
      ordinary params UNCONDITIONAL: there is no authorized-invocation
      exemption, hence no branch in which the check is weakened, which is the
      ambiguity the ruling exists to remove. It also settles the retry
      question: `_build_retry_params` copies `original_params` wholesale
      (:2234), so with the seven absent from that dict the retry path CANNOT
      re-carry them, and the frozen bundle stays the single source -- which is
      what "legitimate retry keeps the frozen bundle" has to mean.

      DUPLICATE (rejected). The seven would remain in ordinary params on a
      legitimate pinned invocation, so fail-loud on ordinary-params warm keys
      would trip the authorized run itself. Avoiding that needs an exemption
      branch keyed on authority -- reintroducing exactly the "authority
      inferred from params" coupling Blocker 1 removes -- and `retry_params`
      would re-carry the seven at :2234, restoring the second source the frozen
      bundle was created to eliminate.

    G-UNPINNED-IDENTICAL is unaffected either way: with no warm-start input
    nothing is popped, `operator_pin_params` is None, and `ordinary_params` is
    the same content the CLI has always passed.
    """
    if not params:
        return params, None
    pinned = {k: params[k] for k in sorted(STEP1_EXPLICIT_PIN_KEYS) if k in params}
    if not pinned:
        return params, None
    ordinary = {k: v for k, v in params.items() if k not in STEP1_EXPLICIT_PIN_KEYS}
    return ordinary, pinned


def assert_no_unauthorized_pin_keys(params, context):
    """FAIL LOUD when the seven appear on an invocation carrying no authority.

    Beta's stated preference (R1 Blocker 1). The essential property is that
    such a caller can never acquire authority or route the pin -- which the
    authority channel already guarantees, since WALL 1 reads only the bundle.
    This raises on top of that so the attempt is VISIBLE instead of silently
    dropped, matching the governing rule that WATCHER-manufactured values fail
    CLOSED and LOUD.

    Unconditional by construction: the CLI MOVES the seven into the authority
    channel (`split_operator_pin_params`), so on a legitimate pinned invocation
    ordinary `params` no longer contains them and this check does not fire.
    """
    if not params:
        return
    intruders = sorted(STEP1_EXPLICIT_PIN_KEYS & set(params.keys()))
    if intruders:
        raise Step1PinAuthorityError(
            f"UNAUTHORIZED warm-start pin keys in ordinary params ({context}): "
            f"{intruders}. These seven route ONLY through the explicit operator "
            "authority channel supplied by the real CLI "
            "`--run-pipeline --params` entry point. A programmatic caller "
            "cannot acquire operator authority by placing them in `params` "
            "(TB patch review R1, Blocker 1)."
        )


def _step1_explicit_pin(step, pin_bundle):
    """The single authority for 'is this dispatch operator-pinned?'.

    Returns the seven-key dict for a Step-1 dispatch carrying an
    invocation-local bundle, else None. Both walls consult this and nothing
    else, so pinned authority cannot be asserted at one wall and not the other.
    """
    if step != 1 or not pin_bundle:
        return None
    return dict(pin_bundle)


def _step1_stamp_pin_provenance(results, pin, argv):
    """Stamp operator-pin provenance onto a step's STRUCTURED RESULT.

    Brief §4 requires the marker on the `EXEC CMD` log record AND in the step's
    structured result; the log alone leaves the acceptance record dependent on
    scraping text. ABSENT -- not None, not empty -- on every unpinned run, so
    `'step1_pin_source' in results` is itself the whole test and absence is
    indistinguishable from the pre-patch state.

    The marker proves AUTHORITY; the argv proves what that authority actually
    REQUESTED (ruling §5). They are deliberately separate facts: a defect that
    strips the pins downstream of WALL 1 leaves the marker true and the argv
    honest about carrying no warm-start flags. PROVENANCE ONLY -- no decision
    logic reads either key (field-6 constraint).
    """
    if not pin or not isinstance(results, dict):
        return results
    results[STEP1_PIN_PROVENANCE_KEY] = STEP1_PIN_SOURCE_MARKER
    results[STEP1_PIN_ARGV_KEY] = list(argv)
    return results


# ============================================================================
# [STEP1-SEARCH stage 1] Step 1 search: result key, presented configuration, CLI.
# Design: docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md §2.2-§2.6.
# ============================================================================

#: The dedicated key on run_step's result that carries the Step 1 search outcome. The
#: pipeline loop stops CLEANLY (F-1's form) on exactly two of its values, by `in` on this
#: key only — never on blocked_by text.
STEP1_SEARCH_RESULT_KEY = 'step1_search_result'
STEP1_SEARCH_LOOKUP_FAILED = 'lookup_failed'


def _s1_result_lookup_failed():
    return STEP1_SEARCH_LOOKUP_FAILED


def step1_search_clean_stop_values():
    from utils import step1_search_ledger as _l
    return (_l.SEL_NO_OPEN_SEARCH, _l.SEL_SEARCH_COMPLETE)


def step1_presented_configuration(final_params, pin_bundle):
    """The configuration a Step 1 run presents (utils.step1_search_ledger.
    presented_configuration), with the live search bounds and session options read the
    way the child reads them (window_optimizer.load_search_bounds_from_config /
    SearchBounds). `pin_bundle` is the invocation-local operator bundle or None; it is
    READ here and never produced from a stored record."""
    from utils.step1_search_ledger import presented_configuration
    # [L-5] The first import of window_optimizer in a WATCHER process runs a chain
    # (sklearn -> scipy.stats -> numpy.testing -> numpy.distutils.log -> setuptools
    # `_distutils/log.py`) that sets the ROOT logger to WARNING, after which every
    # later INFO record of this process — `EXEC CMD`, `[S172-PIN] step1_pin_source` —
    # was dropped (docs/LEADS.md L-5). The root level WATCHER configured is restored
    # once the import returns; nothing else about logging is touched.
    _l5_root = logging.getLogger()
    _l5_level = _l5_root.level
    try:
        from window_optimizer import load_search_bounds_from_config, SearchBounds
    finally:
        _l5_root.setLevel(_l5_level)
    bounds = load_search_bounds_from_config(
        _os_module.path.join(REPO_ROOT, "distributed_config.json"))
    return presented_configuration(final_params, pin_bundle, bounds,
                                   SearchBounds().session_options)


def _step1_cli_final_params(watcher, params, pin_bundle):
    """The step-scoped merge run_step performs for Step 1 (manifest defaults, then only
    declared keys from `params`, then the operator pin). Used by the open/status commands
    so the record is computed from what a run would present; run_step compares the two
    before every dispatch, so any divergence refuses rather than passes."""
    manifest_path = _os_module.path.join(watcher.config.manifests_dir, STEP_MANIFESTS[1])
    with open(manifest_path) as f:
        default_params = json.load(f).get("default_params", {})
    final = dict(default_params)
    for k, v in (params or {}).items():
        if k in default_params:
            final[k] = v
    pin = _step1_explicit_pin(1, pin_bundle)
    if pin:
        final.update(pin)
    return final


def step1_search_cli(watcher, args, *, replaces_reason=None):
    """S2: open / close / status. Opening runs no step.
    CLI calls return an exit code. A loop-back open returns its committed search on success."""
    from database_system import DistributedPRNGDatabase as _DBM
    from utils import step1_search_ledger as _l
    ordinary = None
    if args.params:
        try:
            ordinary = json.loads(args.params)
        except json.JSONDecodeError as e:
            print(f"ERROR: invalid JSON in --params: {e}")
            return 2
    ordinary, operator_pin = split_operator_pin_params(ordinary)
    try:
        pin_bundle = capture_step1_pin_bundle(operator_pin)
    except Step1PinBundleError as e:
        print(f"ERROR: {e}")
        return 2
    ledger = _DBM().step1_search_ledger()
    final = _step1_cli_final_params(watcher, ordinary, pin_bundle)
    try:
        if args.step1_search_close:
            ledger.close_search(args.step1_search_close, args.search_reason or "")
            print(f"STEP1_SEARCH_CLOSED {args.step1_search_close} reason={args.search_reason!r}")
            return 0
        if args.step1_search_status:
            sel = _DBM().select_step1_search(
                final.get('prng_type', 'java_lcg'),
                test_both_modes=bool(final.get('test_both_modes', False)))
            print(json.dumps({"state": sel.state,
                              "search_id": None if sel.search is None else sel.search.search_id,
                              "next_seed_start": sel.next_seed_start,
                              "range": None if sel.search is None else
                              [sel.search.range_start, sel.search.range_end_exclusive]},
                             indent=2))
            return 0
        # --- open ---
        if args.search_range_start is None or args.search_range_end is None:
            print("ERROR: --step1-search-open needs --search-range-start and --search-range-end")
            return 2
        if not (args.search_reason or "").strip():
            print("ERROR: --step1-search-open needs --search-reason")
            return 2
        try:
            if replaces_reason is None:
                frozen = p05_freeze_dataset(run_label="watcher_step1_search_open")
            else:
                from miner import dataset_authority as authority
                # Resolve the release for the successor without changing the running search's freeze.
                frozen = authority.resolve_dataset_path(str(Path(REPO_ROOT) / authority.LEGACY_ALIAS_NAME))
        except Exception as e:
            print(f"ERROR: the current frozen dataset cannot be resolved ({e}); a search is "
                  f"not opened without its dataset identity")
            return 2
        dataset = {"dataset_version_id": frozen.version_id or "",
                   "dataset_sha256": frozen.sha256 or "",
                   "input_manifest_sha256": frozen.manifest_sha256 or "",
                   "dataset_lineage_id": frozen.dataset_lineage_id or ""}
        presented = step1_presented_configuration(final, pin_bundle)
        try:
            commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                                    capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:
            commit = ""
        automatic = replaces_reason is not None
        if automatic:
            _loopback_check_after_db_wait(watcher, ledger)
            watcher._loopback_refuse_if_stopped()
        rec, created = ledger.open_search(
            configuration=presented, range_start=args.search_range_start,
            range_end_exclusive=args.search_range_end, dataset=dataset,
            opened_reason=LOOPBACK_OPEN_REASON if automatic else "operator",
            opened_by_ref=f"{LOCKED_LOOPBACK_REF if automatic else 'watcher_cli:'}"
                          f"{_os_module.getpid()}:{datetime.now().isoformat(timespec='seconds')}",
            repository_commit=commit or "unknown",
            repeat_of=args.search_repeat_of,
            replaces=args.search_repeat_of if automatic else None,
            replaces_reason=replaces_reason or "")
        if automatic:
            return rec
        print(f"STEP1_SEARCH_{'OPENED' if created else 'ALREADY_OPEN'} {rec.search_id} "
              f"range=[{rec.range_start}, {rec.range_end_exclusive}) "
              f"dataset={rec.dataset_version_id} trials_per_chunk={rec.trials_per_chunk} "
              f"chunk_seeds={rec.chunk_seeds} space={rec.search_space['kind']}")
        return 0
    except _l.Step1SearchError as e:
        print(f"REFUSED: {e}")
        return 3


# ============================================================================
# [B109] Loop-back: a failing window gets a new window search (CLAUDE.md learning loop, item 5).
# Owner: 2026-12-07 12:42 and 19:44, 2026-12-08 17:07. Master list row B109.
# Switch: watcher_policies.json -> step1_loopback.mode, "off" | "on". Off: nothing
# below runs. A bad value is logged at ERROR and read as off.
# ============================================================================
LOOPBACK_POLICY_SECTION = "step1_loopback"
#: Recorded as the search's opened_reason: WATCHER opened it, not the operator's CLI.
#: utils/step1_search_ledger.OPEN_REASONS must list it, or the loop-back refuses (and escalates)
#: before it closes anything.
LOOPBACK_OPEN_REASON = "watcher_loopback"
LOCKED_LOOPBACK_REF = "watcher_loopback:manifest_pin:"
LOOPBACK_RANGE_USED_UP = "search_range_used_up"  # the trigger that follows no failed window: it counts for none
#: Belong to the failed search, so never carried into the new one. (The seven pins cannot be in
#: ordinary params; the new search runs with no pin bundle.)
LOOPBACK_DROPPED_PARAMS = frozenset({
    "study_name", "resume_study", "resume_checkpoint", "step1_search_id", "seed_start"})
#: One of the reasons _loopback_stop gives: the only one that no person caused.
LOOPBACK_SAFETY_STOP = "stopped by a safety check (free disk, memory), not by a person"


class LoopbackError(RuntimeError):
    """The loop-back cannot be decided or carried out; the pipeline escalates with this text."""


class LoopbackStopped(LoopbackError):
    """A halt file, the stop switch or SIGTERM: nothing is closed, opened or launched."""


def _loopback_db_busy(error):
    while error is not None and not isinstance(error, sqlite3.OperationalError):
        error = error.__cause__
    code = getattr(error, "sqlite_errorcode", None)
    return (isinstance(error, sqlite3.OperationalError)
            and ((code is not None and (code & 0xff) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED))
                 or str(error).startswith(("database is locked", "database table is locked",
                                           "database schema is locked"))))


def _loopback_hashed_read(path) -> Tuple[bytes, Dict[str, str]]:
    """One read: the bytes a decision uses and the sha256 of those same bytes (rule 9)."""
    import hashlib
    data = Path(path).read_bytes()
    return data, {"file": str(path), "sha256": hashlib.sha256(data).hexdigest()}


def _loopback_record_sha256(record: Dict[str, Any]) -> str:
    """sha256 of a count record, without the hash itself and _log_decision's timestamp."""
    import hashlib
    body = {k: v for k, v in record.items() if k not in ("record_sha256", "timestamp")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def loopbacks_used(log_file, ledger, search_id) -> Tuple[int, Optional[Dict[str, str]]]:
    """Loop-backs already spent in the chain that `search_id` belongs to, and the file read.

    THE RULE: the count belongs to the chain of searches opened by loop-backs, and only a search
    opened by the operator, or a window that passed Step 5, starts a new count.

    Nothing is kept in memory, so a restart or a second WATCHER gets the same number. The count is
    in the decision log, one hashed record per search. A search with no valid record (WATCHER died
    before writing it, or the line was edited) is counted from the append-only search ledger: one
    per search WATCHER opened, back to the operator's."""
    recorded, ref = {}, None
    if os.path.lexists(log_file):
        raw, ref = _loopback_hashed_read(log_file)
        for line in raw.splitlines():
            if b'"loopback_' not in line and b'"window_settled"' not in line:
                continue
            try:
                rec = json.loads(line)
                settled = rec["action"] == "window_settled" and rec["step"] == 5  # a pass with the switch off
                if not settled and rec["action"] not in ("loopback_to_step1", "loopback_run_passed"):
                    continue
                if rec["record_sha256"] != _loopback_record_sha256(rec):
                    raise ValueError("record_sha256 does not match the record")
                recorded[rec["search_id" if settled else "new_search_id"]] = 0 if settled else rec["loopbacks_used"]
            except Exception as e:
                logger.error("[B109] a loop-back record in %s is not used, the search ledger is "
                             "counted instead: %s: %s", log_file, type(e).__name__, e)
    used, sid = 0, search_id
    while sid not in recorded:
        rec = ledger.get_search(sid)
        if rec is None or rec.opened_reason != LOOPBACK_OPEN_REASON:
            return used, ref
        # the search that followed a used-up range replaced no failed window: "loop-back 0/n"
        after_pass = any("B109 loop-back 0/" in event["reason"] for event in ledger.events(sid))
        used, sid = used + (not after_pass), rec.repeat_of
    return used + recorded[sid], ref


def _loopback_last_window_passed(log_file, search_id) -> bool:
    """Is the last record on a window of this search its pass at Step 5?"""
    if not os.path.lexists(log_file):
        return False
    for line in reversed(_loopback_hashed_read(log_file)[0].splitlines()):
        try:
            rec = json.loads(line)
            action = rec["action"]
            if action == "loopback_run_passed" and rec["new_search_id"] == search_id:
                return rec["record_sha256"] == _loopback_record_sha256(rec)
            if action in ("window_started", "window_failed", "window_settled") and rec["search_id"] == search_id:
                return (action == "window_settled" and rec["step"] == 5
                        and rec["record_sha256"] == _loopback_record_sha256(rec))
        except (ValueError, KeyError, TypeError):
            continue  # a torn line, or one of another kind
    return False


def unfinished_loopback(log_file, search_id) -> Optional[Dict[str, Any]]:
    """The window of `search_id` that an earlier start left unsettled, or None.

    Every line names the WATCHER process that wrote it (`watcher`) and the search its run has
    (`search_id`). Only the process that has a note, in a run on that note's search, can settle it.
    `window_started` is written before Step 1 runs. It is settled once the last step of that run that
    can send it back was judged (its pass record or its proceed), or WATCHER halted (halt_written:
    the halt file is there and the text went out), or a later start found that it had passed
    (window_settled). Another run takes it over, or leaves it open, with a note that names the same
    `root`; such a note counts only while the window of that root is still the open one.
    `window_failed` is written before a failing window is dealt with. A loop-back replaces the search;
    otherwise only the window's own refusal and the halt of that same process settle it. `handler` is
    the process that deals with it, until that process has stopped or halted.
    A recorded pass of any run on the same search settles it too. `step5_passed`: Step 5 proceeded after
    it in a run that names no writer (switch off); the next start from Step 1 then counts again.
    `passed_steps`: the steps up to which Steps 2, 3, ... have proceeded in this order since the note,
    in runs of its owner or in runs that name no writer (switch off). `search_id`: the window's search."""
    found, refused = None, None  # refused: the process that refused this window its loop-back
    proceeds: Dict[int, int] = {}  # step: the line of its last proceed for this window
    if not os.path.lexists(log_file):
        return None
    raw, ref = _loopback_hashed_read(log_file)
    for number, line in enumerate(raw.splitlines()):
        if not any(k in line for k in (b'"window_started"', b'"window_failed"', b'"loopback_refused"',
                                       b'"loopback_run_passed"', b'"proceed"', b'"halt_written"',
                                       b'"window_settled"', b'"loopback_skipped_stop"')):
            continue
        try:
            rec = json.loads(line)
            action, last_step = rec["action"], (found or {}).get("end_step")  # window_started has it
            owner = found["watcher"] if last_step else refused
            own = owner is not None and rec.get("watcher") == owner
            here = rec.get("search_id") == search_id
            if action == "proceed" and last_step and ("watcher" not in rec or (own and here)):
                proceeds[rec["step"]] = number
            if action == "proceed" and found and not last_step and rec["step"] == 5 and "watcher" not in rec:
                found["step5_passed"] = True
            if not here and action != "loopback_run_passed":
                continue  # a run on another search, or one that has no window
            if action in ("halt_written", "loopback_skipped_stop") and found:
                if rec.get("watcher") == found.get("handler"):
                    found.pop("handler", None)
            if action == "loopback_refused":
                refused = rec["watcher"]
            elif action == "halt_written":
                found = None if own and not rec["window_kept"] else found
            elif action == "loopback_run_passed":
                if ((own or not last_step) and rec["new_search_id"] == search_id
                        and rec["record_sha256"] == _loopback_record_sha256(rec)):
                    found = None
            elif action == "proceed":
                found = None if last_step and own and rec["step"] == min(last_step, 5) else found
            elif action in ("window_started", "window_failed", "window_settled"):
                if rec["record_sha256"] != _loopback_record_sha256(rec):
                    raise ValueError("record_sha256 does not match the record")
                root = rec["window"].get("root")
                if root and root != (found or {}).get("root"):
                    continue  # about a note that was settled or replaced before this line was written
                found, refused = {**rec["window"], "resumed_from": ref}, None
                if action == "window_settled":
                    found = None
                elif action == "window_failed":
                    found["handler"] = rec["watcher"]
                elif not root:
                    found["root"], proceeds = rec["record_sha256"], {}
        except Exception as e:
            logger.error("[B109] a record in %s is not used: %s: %s", log_file, type(e).__name__, e)
    if found and "end_step" in found:
        found["passed_steps"] = []
        for step in (2, 3, 4, 5):
            if proceeds.get(step, -1) <= proceeds.get(step - 1, -1) or step not in proceeds:
                break
            found["passed_steps"].append(step)
    if found:
        found["search_id"] = search_id
    return found


def _loopback_process(pid) -> str:
    """pid and kernel start time: names one running process, also after its pid is used again. A
    process that was killed but not yet collected by its parent (state Z or X) is gone."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
    except OSError:
        return f"{pid}:gone"
    return f"{pid}:gone" if stat[0] in "ZX" else f"{pid}:{stat[19]}"


def _loopback_run_lock_path(log_file, process) -> Path:
    """The lock file of one WATCHER process, beside the decision log, in logs/ (git ignores it)."""
    return Path(log_file).resolve().parent / "logs" / "watcher_runs" / f"{process.replace(':', '-')}.lock"


def _loopback_run_start(log_file, process):
    """Hold this process's lock file while its run lasts; the open file, or None if that failed. Letting go
    of it needs no disk write, so another start can see that a run has ended although a full disk kept
    that out of the decision log. A POSIX lock: child processes do not hold it, forked ones neither.
    Lock files of processes that are gone are removed here: nobody asks for them any more."""
    import fcntl
    path = _loopback_run_lock_path(log_file, process)
    held = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        for old in path.parent.glob("*.lock"):
            if _loopback_process(old.stem.partition("-")[0]) != old.stem.replace("-", ":"):
                old.unlink(missing_ok=True)
        held = open(path, "ab")
        for attempt in range(40):  # another start that looks at the lock has it for an instant
            try:
                fcntl.lockf(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return held
            except (BlockingIOError, PermissionError):
                time.sleep(0.05)
        raise LoopbackError("the lock was not free")
    except Exception as e:
        logger.error("[B109] no lock file for this run, a start beside it is refused as long as this "
                     "process exists: %s: %s", type(e).__name__, e)
        try:
            if held:
                held.close()
            path.unlink(missing_ok=True)  # a free lock file would say that this run has ended
        except OSError as err:
            logger.error("[B109] %s was not removed: %s", path, err)
        return None


@contextlib.contextmanager
def _loopback_one_take_over(log_file):
    """One --take-over-window at a time, from the last look at the owner to the note that names the new
    one. The file stays (it is no *.lock, so no run removes it). LoopbackError if it is not free in 10 s."""
    import fcntl
    path = Path(log_file).resolve().parent / "logs" / "watcher_runs" / "take-over"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as turn:
        for attempt in range(200):
            try:
                fcntl.lockf(turn, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (BlockingIOError, PermissionError):
                time.sleep(0.05)
        else:
            raise LoopbackError("another take-over did not end")
        yield


def _loopback_run_ended(log_file, process) -> bool:
    """Has the run of that WATCHER process ended? True only if its lock file is there and free. Held, no
    file, or any doubt: False."""
    import fcntl
    try:
        with open(_loopback_run_lock_path(log_file, process), "rb") as f:
            fcntl.lockf(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return True
    except OSError:
        return False


def _step5_sidecar() -> Path:
    """The model sidecar WATCHER's file check judges Step 5 by (working directory, as that check)."""
    manifest = Path(REPO_ROOT) / "agent_manifests" / STEP_MANIFESTS[5]
    return Path(json.loads(manifest.read_bytes())["primary_output"])


def _run_meant_as_single(start_step, end_step, test_run) -> bool:
    """THE one place that decides it: this run opens no next search. Nothing else changes: the refusal beside another
    WATCHER, the window's note and the search's own dataset version are as in any run. A start from Step 0 or 1
    that ends before Step 5 cannot say whether its window passes; the poll's test mode is a test."""
    return test_run or (start_step <= 1 and end_step < 5)


def step5_model_hashes() -> Optional[Dict[str, str]]:
    """{file name: sha256} of the model files and sidecar in Step 5's model folder, or None."""
    try:
        return {p.name: _loopback_hashed_read(p)[1]["sha256"]
                for p in sorted(_step5_sidecar().parent.glob("best_model*"))}
    except Exception as e:
        logger.error("[B109] Step 5's model files are not readable: %s: %s", type(e).__name__, e)
        return None


def step5_model_written(before) -> Tuple[bool, Dict[str, Any]]:
    """Did this Step 5 write a model? Its exit code 0 does not say so (row B94): with every family
    failed, the earlier model and sidecar stay. True only if the sidecar AND the model file it names
    both have another sha256 than before the step. Returns that and the hashes compared."""
    after, name = step5_model_hashes(), None
    sidecar = _step5_sidecar()
    try:
        name = Path(json.loads(sidecar.read_bytes())["checkpoint_path"]).name
    except Exception as e:
        logger.error("[B109] %s names no model file: %s: %s", sidecar, type(e).__name__, e)
    out = {key: {"file": f, "sha256_before": (before or {}).get(f), "sha256_after": (after or {}).get(f)}
           for key, f in (("model", name), ("sidecar", sidecar.name))}
    return (before is not None and all(x["sha256_after"] not in (None, x["sha256_before"])
                                       for x in out.values())), out


def read_loopback_policy(policies_path: str = "watcher_policies.json") -> Optional[Dict[str, Any]]:
    """The settings when the switch is on, else None."""
    if not os.path.isfile(policies_path):
        return None
    try:
        raw, ref = _loopback_hashed_read(policies_path)
        sec = json.loads(raw).get(LOOPBACK_POLICY_SECTION, {})
        mode = sec.get("mode", "off")
        if mode == "off":
            return None
        if mode != "on":
            raise ValueError(f"mode must be 'off' or 'on', got {mode!r}")
        default_min = FILE_VALIDATION_CONFIG["json_array_minimums"]["survivors_with_scores*.json"]
        manifest_pin = sec.get("step1_manifest_pin", False)
        if type(manifest_pin) is not bool:
            raise ValueError(f"step1_manifest_pin must be a boolean, got {manifest_pin!r}")
        out = {"policy_file": ref, "step1_manifest_pin": manifest_pin}
        for key, null_value in (("max_loopbacks", None), ("min_own_survivors", default_min),
                                ("window_trials", None),
                                ("step5_all_families_failed_exit_code", None)):
            value = sec.get(key)
            value = null_value if value is None else value
            optional = key == "window_trials" and value is None
            if not optional and (type(value) is not int or value < 1):
                raise ValueError(f"{key} must be an integer >= 1, got {value!r}")
            out[key] = value
        if out["step5_all_families_failed_exit_code"] in (1, 2):
            raise ValueError("step5_all_families_failed_exit_code 1 and 2 already mean a refusal "
                             "or crash, and a degenerate target")
        return out
    except Exception as e:
        logger.error("[B109] %s.%s is not usable, loop-back stays OFF: %s: %s",
                     policies_path, LOOPBACK_POLICY_SECTION, type(e).__name__, e)
        return None


def read_current_generation() -> Optional[Dict[str, Any]]:
    """The published survivor generation's sidecar (working directory, as Step 1 writes it), or
    None before the first one. Its directory name ends in the sidecar's sha256: that is checked."""
    from utils.run_finalizer import (ACCUMULATOR_DIRNAME, CURRENT_POINTER_NAME, SIDECAR_NAME,
                                     BINARY_NPZ_NAME)
    pointer = Path(ACCUMULATOR_DIRNAME) / CURRENT_POINTER_NAME
    if not os.path.lexists(pointer):
        return None
    gen_dir = pointer.resolve()
    raw, ref = _loopback_hashed_read(gen_dir / SIDECAR_NAME)
    if gen_dir.name.rpartition("--")[2] != ref["sha256"]:
        raise LoopbackError(f"sidecar sha256 {ref['sha256']} is not the one named by {gen_dir.name}")
    return {"sidecar": json.loads(raw), "ref": ref, "npz": gen_dir / BINARY_NPZ_NAME}


def count_own_survivors(step: int, before_generation_id: Optional[str], search_id: Optional[str],
                        window_seed: Optional[int], any_chunk: bool = False) -> Dict[str, Any]:
    """This run's OWN survivors (owner 2026-12-08 17:07), never the cumulative file's rows.

    Step 1: `l2_winner_count` of the generation this run published: the distinct seeds its own
    sieve kept, before the merge with earlier rows. The generation must be the direct child of
    the one that was current before this run's Step 1, and the search database must link it to this
    window's search, at the seed this window's Step 1 started from; anything else raises. `any_chunk`: a
    run that has no Step 1 of its own asks for the link to the search only.
    Step 3: the same number, less every seed of this run's interval that has no scored row."""
    gen = read_current_generation()
    if gen is None:
        raise LoopbackError("no survivor generation is published")
    side = gen["sidecar"]
    if not any_chunk and (
            side["generation_id"] == before_generation_id
            or side["parent_generation_id"] != before_generation_id):
        raise LoopbackError(
            f"current generation {side['generation_id']} (parent {side['parent_generation_id']}) is "
            f"not the one this run's Step 1 published on top of {before_generation_id}")
    from database_system import DistributedPRNGDatabase
    link = DistributedPRNGDatabase().step1_search_ledger().generation_link(side["generation_id"], search_id)
    if (link is None or link["search_id"] != search_id or link["seed_start"] != side["seed_start"]
            or (not any_chunk and link["seed_start"] != window_seed)):
        raise LoopbackError(
            f"current generation {side['generation_id']} (seeds from {side['seed_start']}) is linked to "
            + (f"search {link['search_id']}, seeds from {link['seed_start']}" if link else "no search")
            + f"; this window is search {search_id}"
            + ("" if any_chunk else f", seeds from {window_seed}"))
    own, evidence = side["l2_winner_count"], [gen["ref"]]
    if type(own) is not int or own < 0:
        raise LoopbackError(f"l2_winner_count is {own!r}")
    if step == 3:
        import io
        import numpy as np
        raw, ref = _loopback_hashed_read(gen["npz"])
        if ref["sha256"] != side["artifact_sha256"]:
            raise LoopbackError(f"{gen['npz']} sha256 {ref['sha256']} is not the sidecar's")
        with np.load(io.BytesIO(raw)) as npz:
            seeds = {int(x) for x in npz["seeds"]}
        raw, scored_ref = _loopback_hashed_read("survivors_with_scores.json")
        scored = {int(row["seed"]) for row in json.loads(raw)}
        own = max(0, own - sum(1 for x in seeds - scored
                               if side["seed_start"] <= x < side["seed_end_exclusive"]))
        evidence += [ref, scored_ref]
    return {"own_survivors": own, "generation_id": side["generation_id"],
            "cumulative_rows": side["final_row_count"], "seed_start": side["seed_start"],
            "evidence": evidence}


def own_seeds_scored() -> Tuple[bool, List[Dict[str, str]]]:
    """Does Step 3's file hold every seed of the current generation's own interval, and the files read.
    Step 3 scores all or fails, so if one is missing the file is an older one: Step 3 has not run for this
    generation. (Which search a scored row belongs to is not known.)"""
    import io
    import numpy as np
    gen = read_current_generation()
    side = gen["sidecar"]
    raw, ref = _loopback_hashed_read(gen["npz"])
    if ref["sha256"] != side["artifact_sha256"]:
        raise LoopbackError(f"{gen['npz']} sha256 {ref['sha256']} is not the sidecar's")
    with np.load(io.BytesIO(raw)) as npz:
        own = {int(x) for x in npz["seeds"] if side["seed_start"] <= x < side["seed_end_exclusive"]}
    raw, scored_ref = _loopback_hashed_read("survivors_with_scores.json")
    return (own <= {int(row["seed"]) for row in json.loads(raw)}, [gen["ref"], ref, scored_ref])


def loopback_work_text(work) -> str:
    """What this run did before it was refused, for a person; '' if it did nothing."""
    parts = []
    if work["steps"]:
        steps = list(dict.fromkeys(work["steps"]))
        parts.append(f"Step{'s' if len(steps) > 1 else ''} {', '.join(map(str, steps))} ran")
    parts += [f"Step 1 search {old} was closed and replaced by {new}"
              for old, new in work["searches_replaced"]]
    return "; ".join(parts)


def loopback_valid_starts(window) -> str:
    """The --start-step values from which a run can take this window, besides Step 1; '' if none. A failed
    window (no end_step) can be taken from Steps 2 to 5."""
    last = min(window.get("end_step", 5), 5)
    return "" if last < 2 else "2" if last == 2 else f"2 to {last}"


def _locked_followup_params(record, window_trials=None):
    from utils.rule_a_cap import RULE_A_CAP_SEARCH_KEY
    from utils.window_anchor_domain import ANCHOR_DOMAIN_SEARCH_KEY, anchor_domain_tag

    modes, space = set(record.required_modes), record.search_space
    anchor = space.get(ANCHOR_DOMAIN_SEARCH_KEY)
    return {
        "prng_type": record.prng_base + ("_hybrid" if modes == {"variable"} else ""),
        "test_both_modes": modes == {"constant", "variable"},
        "window_trials": record.trials_per_chunk if window_trials is None else window_trials,
        "max_seeds": record.chunk_seeds,
        "strategy": record.sampler["strategy"],
        "n_parallel": record.sampler["n_parallel"],
        "enable_pruning": record.pruning,
        "rule_a_cap": space.get(RULE_A_CAP_SEARCH_KEY, "on"),
        "deliver_skip_range": space.get("constant_skip_delivery") == "trial_range",
        "derived_anchor_domain": anchor is not None,
        "anchor_holdout_guard": anchor == anchor_domain_tag(True, True),
    }


def _loopback_check_after_db_wait(watcher, ledger):
    state_of = ledger._search_state

    def look_again(conn, search_id):  # open_search asks this first once it has the database (up to 30 s)
        watcher._loopback_refuse_if_stopped()
        return state_of(conn, search_id)
    ledger._search_state = look_again  # on this one object, used for this one search only


def open_loopback_search(watcher, params, failed_search_id, seed_start, why, *,
                         automatic=False, window_trials=None) -> Dict[str, Any]:
    """Close the failed Step 1 search and open a new one with no pins, over the seeds of the
    failing run and the rest of the failed search's declared range, in one ledger transaction:
    both happen or neither does. The new record names the failed one in `repeat_of`.
    With the dataset pin enabled, use the CLI opener for the replacement and its fresh release."""
    from database_system import DistributedPRNGDatabase as _DBM
    final = _step1_cli_final_params(watcher, params, None)
    db = _DBM()
    ledger = db.step1_search_ledger()
    sel = db.select_step1_search(final.get("prng_type", "java_lcg"),
                                 test_both_modes=bool(final.get("test_both_modes", False)))
    if sel.search is None or sel.search.search_id != failed_search_id:
        raise LoopbackError(f"the selected Step 1 search is "
                            f"{None if sel.search is None else sel.search.search_id}, not the one "
                            f"this run used ({failed_search_id}); nothing was closed or opened")
    if getattr(watcher.config, "step1_manifest_pin", False):
        import shlex

        ended = sel.search
        followup = _locked_followup_params(ended, window_trials)
        command = shlex.join([
            "python3", "-m", "agents.watcher_agent", "--step1-search-open",
            "--search-range-start", str(seed_start),
            "--search-range-end", str(ended.range_end_exclusive),
            "--search-reason", "B109 failed window", "--search-repeat-of", ended.search_id,
            "--params", json.dumps(followup),
        ])
        omitted = (
            "The opener uses current search bounds, anchor bounds, session options, "
            "session filter and generator phase. It starts without warm-start pins or study state."
        )
        message = (
            f"Step 1 search {failed_search_id} ended. {why}. {omitted} "
            "For a manual open, run the command below. In the separate run, pass "
            "--step1-manifest-pin and merge these --params into the original run settings, "
            "including use_persistent_workers, use_range_miner and miner_stripe_size.\n"
            f"{command}"
        )
        if not automatic:
            watcher._loopback_refuse_if_stopped()
            with contextlib.closing(ledger._connect()) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                watcher._loopback_refuse_if_stopped()
                ledger.close_search(failed_search_id, f"STEP1_SEARCH_ENDED: {message}", conn=conn)
            return {"failed_search_id": failed_search_id, "ended_message": message}

        rec = step1_search_cli(watcher, argparse.Namespace(
            params=json.dumps(followup), step1_search_close=None, step1_search_status=False,
            search_range_start=seed_start, search_range_end=ended.range_end_exclusive,
            search_reason=why, search_repeat_of=ended.search_id,
        ), replaces_reason=f"STEP1_SEARCH_ENDED: {why}. {omitted}")
        if isinstance(rec, int):
            raise LoopbackError(f"the Step 1 opener refused the successor (exit {rec})")
        return {"failed_search_id": failed_search_id, "new_search_id": rec.search_id,
                "new_search_range": [rec.range_start, rec.range_end_exclusive],
                "new_dataset_version_id": rec.dataset_version_id,
                "followup_params": followup, "omitted_settings": omitted}
    frozen = p05_freeze_dataset(run_label="watcher_loopback")
    presented = step1_presented_configuration(final, None)
    commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                            capture_output=True, text=True, timeout=30).stdout.strip()
    _loopback_check_after_db_wait(watcher, ledger)
    watcher._loopback_refuse_if_stopped()
    try:
        rec, _ = ledger.open_search(
            configuration=presented, range_start=seed_start,
            range_end_exclusive=sel.search.range_end_exclusive,
            dataset={"dataset_version_id": frozen.version_id or "",
                     "dataset_sha256": frozen.sha256 or "",
                     "input_manifest_sha256": frozen.manifest_sha256 or "",
                     "dataset_lineage_id": frozen.dataset_lineage_id or ""},
            opened_reason=LOOPBACK_OPEN_REASON,
            opened_by_ref=f"{LOOPBACK_OPEN_REASON}:{_os_module.getpid()}:"
                          f"{datetime.now().isoformat(timespec='seconds')}",
            repository_commit=commit or "unknown", repeat_of=failed_search_id,
            replaces=failed_search_id, replaces_reason=why)
    except LoopbackStopped:
        raise
    except Exception as e:
        raise LoopbackError(f"the ledger refused to replace search {failed_search_id}, nothing was "
                            f"closed or opened: {type(e).__name__}: {e}") from e
    return {"failed_search_id": failed_search_id, "new_search_id": rec.search_id,
            "new_search_range": [rec.range_start, rec.range_end_exclusive],
            "new_search_space": rec.search_space["kind"],
            "new_search_trials": rec.trials_per_chunk}


def p05_freeze_dataset(run_label: str = "watcher"):
    """Resolve the pointer manifest and freeze the run's dataset identity.

    Idempotent by construction: `dataset_authority` holds the freeze, and a
    second call with the same identity returns the first one rather than
    re-resolving. That matters because WATCHER touches the dataset from three
    places (preflight freshness, param merge, fleet preflight) and all three must
    see the same identity — resolving the pointer three times would reintroduce,
    inside one run, exactly the mid-run pointer-movement hole the freeze closes.
    """
    from miner import dataset_authority as _dsauth
    existing = _dsauth.get_frozen_dataset()
    if existing is not None:
        return existing
    alias = _os_module.path.join(REPO_ROOT, _dsauth.LEGACY_ALIAS_NAME)
    return _dsauth.freeze_for_run(alias, run_label=run_label)


def _step1_search_before_freeze(final_params, *, closed_notice=False):
    """Read the open record or the last loop-back close notice without writing."""
    from contextlib import closing
    import sqlite3
    from utils import step1_search_ledger as ledger
    from utils.seed_coverage_ledger import canonical_coverage_identity

    db = Path("prng_analysis.db").resolve()
    try:
        db.stat()
    except FileNotFoundError:
        return None
    family, modes = canonical_coverage_identity(
        final_params.get("prng_type", "java_lcg"),
        test_both_modes=bool(final_params.get("test_both_modes", False)),
    )
    with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        tables = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        if not tables.intersection(ledger.ALL_TABLES):
            return None
        ledger.Step1SearchLedger._assert_schema_exact(conn)
        selector = ledger.selector_key(family, sorted(modes))
        ids = ledger.Step1SearchLedger._open_ids(conn, selector)
        if closed_notice:
            if ids:
                return None
            event = conn.execute(
                f"SELECT search_id, event_type, reason FROM {ledger.T_EVENT} "
                "WHERE selector_key=? ORDER BY seq DESC LIMIT 1", (selector,),
            ).fetchone()
            marker = "STEP1_SEARCH_ENDED: "
            if (event is not None and event["event_type"] == ledger.EV_CLOSED
                    and event["reason"].startswith(marker)):
                return event["search_id"], event["reason"][len(marker):]
            return None
        if not ids:
            return None
        if len(ids) != 1:
            raise ledger.Step1SearchLookupError(f"multiple open searches for {family}: {ids}")
        row = conn.execute(f"SELECT * FROM {ledger.T_SEARCH} WHERE search_id=?", ids).fetchone()
        if row is None:
            raise ledger.Step1SearchLookupError(f"open search {ids[0]} has no record")
        return ledger.Step1SearchLedger._row_to_record(row)


def _freeze_step1_search_dataset(record):
    """Prove the recorded version's bytes before making it the run's P0.5 freeze."""
    from miner import dataset_authority as authority
    from trse_context_io import dataset_identity_from_bytes

    def refuse(reason):
        return authority.DatasetIdentityError(f"STEP1_SEARCH_{reason}")

    if not record.dataset_version_id:
        raise refuse("VERSION_UNRECORDED")
    if not re.fullmatch(r"[0-9a-f]{64}", record.dataset_sha256 or ""):
        raise refuse("DIGEST_UNRECORDED")
    filename = f"{record.dataset_version_id}.json"
    if Path(filename).name != filename:
        raise refuse("VERSION_OUTSIDE_DATASET_FOLDER")
    if authority.VERSION_FILENAME_RE.fullmatch(filename) is None:
        raise refuse("VERSION_NAME_INVALID")
    folder = Path(REPO_ROOT).resolve()
    path = folder / filename
    pointer = str(folder / authority.POINTER_MANIFEST_NAME)
    try:
        if path.resolve().parent != folder:
            raise refuse("VERSION_OUTSIDE_DATASET_FOLDER")
    except (OSError, RuntimeError) as exc:
        raise refuse("VERSION_OUTSIDE_DATASET_FOLDER") from exc
    try:
        with authority._open_named_version(str(path), pointer) as dataset:
            identity = dataset_identity_from_bytes(dataset.read(), str(path))
    except FileNotFoundError as exc:
        raise refuse("VERSION_MISSING") from exc
    except (OSError, ValueError, RecursionError, authority.DatasetIdentityError) as exc:
        raise refuse("VERSION_DAMAGED") from exc
    if identity["sha256"] != record.dataset_sha256:
        raise refuse("DIGEST_MISMATCH")
    if not re.fullmatch(r"[0-9a-f]{64}", record.input_manifest_sha256 or ""):
        raise refuse("MANIFEST_UNRECORDED")
    frozen = authority.FrozenDataset(
        dataset_logical_name="daily3",
        filename=filename,
        resolution_source="explicit_version",
        dataset_lineage_id=record.dataset_lineage_id,
        manifest_path=pointer,
        manifest_sha256=record.input_manifest_sha256,
        frozen_utc=authority._utc_now_iso(),
        frozen_on_node=authority.local_node_identity(),
        **identity,
    )
    return authority.freeze_run_dataset(frozen, run_label="watcher_step1")


def _step1_runs_own_version(authority, search_id, lineage, own, *, needed=False):
    """The run's version: `own`, or else the newest now; None while it cannot be read, unless `needed`. Refused
    when its draw history is not the search's but a corrected one."""
    if own is None:
        try:
            own = authority.resolve_dataset_path(str(Path(REPO_ROOT) / authority.LEGACY_ALIAS_NAME))
        except Exception as exc:
            if needed:
                raise authority.DatasetIdentityError(f"the newest dataset version cannot be read: {exc}") from exc
            logger.warning("[P0.5] the newest dataset version cannot be read now; it is compared with Step 1 search "
                           "%s before a later step: %s", search_id, exc)
            return None
    if own.dataset_lineage_id != lineage:
        authority.clear_frozen_dataset()
        raise authority.DatasetIdentityError(
            "STEP1_SEARCH_VERSION_CORRECTED: draw history corrected: --step1-search-status (the ID), "
            "--step1-search-close ID --search-reason WHY, --step1-search-open, then start at Step 1. "
            f"Search {search_id}")
    return own


def _step_to_start_after_halt(watcher, step, reasoning=""):
    """The step that a halt's text names: the halted one, but Step 1 when only a start there compares the draw
    history: it was corrected, or this run prepared a search and could not compare its version yet."""
    for_search, own, _ = getattr(watcher, "_step1_freeze", None) or (None, None, None)
    not_compared = step > 1 and for_search is not None and own is None
    return 1 if not_compared or "STEP1_SEARCH_VERSION_CORRECTED" in reasoning else step


def _prepare_step1_dataset_freeze(watcher, params, pin_bundle, *, step=1, run_ended=False):
    """Freeze the selected open search's own dataset version, for Steps 0 and 1 only. The run's version (the
    newest when Step 0 or 1 begins) is set aside and is the freeze again from Step 2 on."""
    if not getattr(watcher.config, "step1_manifest_pin", False):
        return None
    from miner import dataset_authority as authority

    frozen = authority.get_frozen_dataset()
    for_search, own, search_id = getattr(watcher, "_step1_freeze", None) or (None, None, None)
    in_use = frozen is not None and frozen is for_search
    if in_use and step <= 1:
        return None
    if in_use:
        authority.clear_frozen_dataset()
        frozen = None
    if run_ended or step <= 1:
        watcher._step1_freeze = None
    final = params or {}
    try:
        if step > 1:
            if for_search is not None and own is None and not run_ended:  # it could not be read at Step 1
                own = _step1_runs_own_version(authority, search_id, for_search.dataset_lineage_id, frozen,
                                              needed=step == 6)
                watcher._step1_freeze = (for_search, own, search_id)
                in_use = frozen is None
            if in_use and own is not None:
                authority.freeze_run_dataset(own, run_label="watcher_run")
            return None
        try:
            final = _step1_cli_final_params(watcher, params, pin_bundle)
        except (FileNotFoundError, json.JSONDecodeError):
            if step == 1:
                # The existing Step 1 and loop-back paths report settings failures.
                return None
            raise
        if step != 1 or any(key in final for key in _P05_DATASET_PARAM_KEYS):
            record = _step1_search_before_freeze(final)
            if record is not None:
                authority.clear_frozen_dataset()
                for_search = _freeze_step1_search_dataset(record)
                own = _step1_runs_own_version(authority, record.search_id, record.dataset_lineage_id, frozen)
                watcher._step1_freeze = (for_search, own, record.search_id)
                if own is not None and own.version_id != record.dataset_version_id:
                    logger.warning("[P0.5] Step 1 search %s keeps its own dataset version %s, older than this "
                                   "run's %s; Steps 2 to 5 read the search's draws, Step 6 this run's", record.search_id,
                                   record.dataset_version_id, own.version_id)
    except authority.DatasetAuthorityError as exc:
        message = f"DATASET_AUTHORITY_P0_5: {exc}"
        logger.error("Step %d blocked before dispatch: %s", step, message)
        print(f"❌ {message}")
        return {"success": False, "error": message, "blocked_by": "dataset_authority_p0_5"}
    except Exception as exc:
        message = (f"STEP1_SEARCH_LOOKUP_FAILED: the Step 1 search for "
                   f"{final.get('prng_type', 'java_lcg')} could not be "
                   f"resolved: {type(exc).__name__}: {exc}. Step 1 is BLOCKED; there is "
                   f"no fallback to seed_start=0 and no default search.")
        logger.error("Step %d blocked before dispatch: %s", step, message)
        print(f"❌ {message}")
        return {"success": False, "error": message, "blocked_by": "step1_search_lookup_failed",
                STEP1_SEARCH_RESULT_KEY: _s1_result_lookup_failed()}
    return None


def p05_resolve_dataset_path(p: str) -> str:
    """Map a declared dataset path onto the run's frozen ABSOLUTE version path.

    Anything that is not the legacy alias is returned unchanged — this maps the
    one file P0 published, it is not a general path rewriter.

    Resolution failure is NOT swallowed here. A WATCHER that quietly fell back to
    the alias when the pointer was unreadable would be a gate that stops gating
    at precisely the moment it matters.
    """
    from miner import dataset_authority as _dsauth
    if _os_module.path.basename(p) != _dsauth.LEGACY_ALIAS_NAME:
        return p
    return p05_freeze_dataset().path


def get_step_io_from_manifest(step: int) -> tuple:
    """
    Get required inputs and primary output from step manifest.
    Returns: (required_inputs: List[str], primary_output: str)
    Raises ValueError if manifest missing required fields.
    """
    import json
    
    manifest_name = STEP_MANIFESTS.get(step)
    if not manifest_name:
        raise ValueError(f"No manifest defined for step {step}")
    
    manifest_path = _os_module.path.join(REPO_ROOT, "agent_manifests", manifest_name)
    if not _os_module.path.exists(manifest_path):
        raise ValueError(f"Manifest not found: {manifest_path}")
    
    with open(manifest_path) as f:
        manifest = json.load(f)
    
    required_inputs = manifest.get("required_inputs")
    primary_output = manifest.get("primary_output")
    
    if not required_inputs:
        raise ValueError(f"Manifest {manifest_name} missing 'required_inputs'")
    if not primary_output:
        raise ValueError(f"Manifest {manifest_name} missing 'primary_output'")
    
    # [S172 P0.5 §4] Preflight and dispatch must resolve the dataset to the SAME
    # object. Before P0.5 preflight checked <REPO_ROOT>/daily3.json while the
    # dispatched child received the bare string and resolved it against its own
    # CWD — two resolution bases, and the gate used the one the work did not.
    # Both sides now resolve through the pointer to one absolute immutable path.
    required_inputs = [p05_resolve_dataset_path(resolve_repo_path(p))
                       for p in required_inputs]
    primary_output = resolve_repo_path(primary_output)
    
    return required_inputs, primary_output


def check_output_freshness(step: int) -> tuple:
    """
    Check if output file is newer than all input files.
    Returns: (is_fresh: bool, reason: str, is_hard_failure: bool)
    
    NOTE: Freshness != semantic correctness. Phase 2 adds sidecar validation.
    """
    try:
        required_inputs, primary_output = get_step_io_from_manifest(step)
    except ValueError as e:
        return False, f"HARD: {e}", True
    
    # Check required inputs exist
    for inp in required_inputs:
        if not _os_module.path.exists(inp):
            return False, f"HARD: Primary input missing: {inp}", True
    
    # Check output exists
    if not _os_module.path.exists(primary_output):
        return False, f"Output missing: {primary_output}", False
    
    output_mtime = _os_module.path.getmtime(primary_output)
    output_time_str = _datetime_module.fromtimestamp(output_mtime).strftime("%Y-%m-%d %H:%M:%S")
    
    # Output must be newer than ALL inputs
    for inp in required_inputs:
        input_mtime = _os_module.path.getmtime(inp)
        if input_mtime > output_mtime:
            input_time_str = _datetime_module.fromtimestamp(input_mtime).strftime("%Y-%m-%d %H:%M:%S")
            return False, f"STALE: {primary_output} ({output_time_str}) older than {inp} ({input_time_str})", False

    return True, f"Fresh: {primary_output} ({output_time_str})", False


def check_step3_history_freshness(params: Dict[str, Any]) -> Tuple[bool, str]:
    """Match the Step 3 aggregate and the history bytes named by its invocation."""
    from utils.step2_config import HIST_FIELDS, sha256_file

    try:
        _, primary_output = get_step_io_from_manifest(3)
        output = Path(primary_output)
        # The Step 3 shell and its relative arguments use the child working directory.
        if output.parent.resolve() != Path.cwd():
            return False, "STALE: Step 3 output is outside the child working directory"
        record = json.loads(output.with_suffix(".history_inputs.json").read_bytes())
        if record["aggregate_sha256"] != sha256_file(output):
            return False, "STALE: Step 3 aggregate differs from its history record"
        for history, field, _ in HIST_FIELDS:
            path = params[f"{history}_history"]
            if not path or isinstance(path, bool):
                return False, f"STALE: Step 3 has no explicit {history} history argument"
            if record[field] != sha256_file(str(path)):
                return False, f"STALE: Step 3 {history} history differs from its history record"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return False, f"STALE: Step 3 history hashes could not be verified: {exc}"
    return True, "Step 3 aggregate and both history hashes match"


STEP0_IDENTITY_PARAM_KEYS = ("k_clusters", "recommended_window_size")


class Step0InvocationError(Exception):
    """[fix pass 3] Step 0's invocation could not be resolved. `p05` is True when the
    dataset authority refused (pointer missing or malformed, freeze refused): run_step
    then returns the P0.5 block. Otherwise the manifest is unusable (a hard failure)."""

    def __init__(self, msg: str, p05: bool = False):
        super().__init__(msg)
        self.p05 = p05


def resolve_step0_invocation(params: Optional[Dict[str, Any]] = None,
                             manifest_path: Optional[str] = None, *,
                             use_search_version: bool = False) -> Dict[str, Any]:
    """[fix pass 3, Beta R2 findings 2 and 3] Step 0's effective invocation, resolved ONCE.

    Both the Step 0 freshness check and the Step 0 command take their dataset, output
    and analysis params from this one result, so WATCHER never judges one file and
    dispatches another (Beta R2 finding 2: an explicit dataset B with an A context
    skipped; an output override to a missing file skipped).

    Order, as `run_step` merges: manifest `default_params`, then caller params for
    declared keys only, then `output_file` dropped. Then the P0.5 freeze (pointer
    resolved once, before any freshness decision) and the P0.5 rewrite of every dataset
    key from the bare alias to the frozen absolute version path. Relative dataset and
    output paths are resolved against REPO_ROOT, so the child gets the same absolute
    files the check read, whatever its working directory (the P0.5 section 4 point).

    Raises Step0InvocationError (p05=True for any dataset-authority failure, including
    a missing or malformed pointer; never a traceback out of run_step)."""
    import json
    if manifest_path is None:
        manifest_path = _os_module.path.join(REPO_ROOT, "agent_manifests", STEP_MANIFESTS[0])
    manifest_name = _os_module.path.basename(manifest_path)
    if not _os_module.path.exists(manifest_path):
        raise Step0InvocationError(f"Manifest not found: {manifest_path}")
    try:
        with open(manifest_path) as f:
            manifest = json.load(f)
    except Exception as e:
        raise Step0InvocationError(f"could not read {manifest_path}: {e}")
    required_inputs = manifest.get("required_inputs")
    primary_output = manifest.get("primary_output")
    if not required_inputs:
        raise Step0InvocationError(f"Manifest {manifest_name} missing 'required_inputs'")
    if not primary_output:
        raise Step0InvocationError(f"Manifest {manifest_name} missing 'primary_output'")
    default_params = manifest.get("default_params", {}) or {}

    final = dict(default_params)
    for key, value in (params or {}).items():
        if key in default_params:
            final[key] = value
    final.pop("output_file", None)

    try:
        frozen = p05_freeze_dataset(run_label="watcher_step0")
        from miner import dataset_authority as authority

        for key in _P05_DATASET_PARAM_KEYS:
            if key in final:
                path = resolve_repo_path(str(final[key]))
                if (use_search_version and frozen.resolution_source == "explicit_version"
                        and authority.VERSION_FILENAME_RE.fullmatch(Path(path).name)):
                    if path != frozen.path:
                        logger.info("[P0.5] Step 0 uses locked version %s in place of %s",
                                    frozen.path, path)
                    final[key] = frozen.path
                else:
                    final[key] = p05_resolve_dataset_path(path)
        required = [p05_resolve_dataset_path(resolve_repo_path(p)) for p in required_inputs]
    except Exception as e:                       # every dataset-authority failure, P0.5
        raise Step0InvocationError(f"{type(e).__name__}: {e}", p05=True)

    if "output" in final and final["output"] not in (None, ""):
        final["output"] = resolve_repo_path(str(final["output"]))
        output = final["output"]
    else:
        output = resolve_repo_path(primary_output)
    dataset = final.get("lottery_data") or required[0]
    return {
        "final_params": final,
        "dataset": dataset,
        "output": output,
        "step0_params": {k: final.get(k) for k in STEP0_IDENTITY_PARAM_KEYS},
        "required_inputs": required,
        "frozen": frozen,
        "manifest_path": manifest_path,
    }


def check_step0_context_identity(params: Optional[Dict[str, Any]] = None,
                                 invocation: Optional[Dict[str, Any]] = None) -> tuple:
    """[Step 0 repair 2026-11-28, F2] Step 0 freshness by input identity, not mtime.

    Fresh means the context at the output Step 0 would write names the dataset Step 0
    would read (sha256, record count, cut-off) and the Step 0 params that would be
    passed. [fix pass 3] All three come from `resolve_step0_invocation` - the same
    result run_step builds the command from (pass it as `invocation`). Same
    (is_fresh, reason, is_hard_failure) triple as `check_output_freshness`. A dataset
    authority refusal comes back as a hard failure whose reason starts
    `HARD: DATASET_AUTHORITY_P0_5:` (run_step itself returns the P0.5 block first).
    """
    import json
    try:
        inv = invocation if invocation is not None else resolve_step0_invocation(params)
    except Step0InvocationError as e:
        return False, f"HARD: {'DATASET_AUTHORITY_P0_5: ' if e.p05 else ''}{e}", True

    for inp in list(inv["required_inputs"]) + [inv["dataset"]]:
        if not _os_module.path.exists(inp):
            return False, f"HARD: Primary input missing: {inp}", True

    output, dataset = inv["output"], inv["dataset"]
    step0_params = inv["step0_params"]
    if not _os_module.path.exists(output):
        return False, f"Output missing: {output}", False

    try:
        with open(output) as f:
            ctx = json.load(f)
    except Exception as e:
        return False, f"STALE: {output} unreadable ({e})", False

    from trse_context_io import context_matches, dataset_identity, frozen_dataset_identity
    frozen = inv["frozen"]
    try:
        if frozen is not None and _os_module.path.abspath(dataset) == frozen.path:
            want = frozen_dataset_identity(frozen)
        else:                                    # an explicit dataset the caller named
            want = dataset_identity(dataset)
    except Exception as e:
        return False, f"STALE: dataset {dataset} unreadable ({e})", False
    ok, why = context_matches(ctx, want, params=step0_params)
    _cut = want.get("last_draw") or {}
    if ok:
        return (True, f"Fresh: {output} (context identity matches dataset "
                      f"{str(want.get('sha256'))[:12]} cut-off {_cut.get('date')} "
                      f"{_cut.get('session')}, params {step0_params}, input {dataset})", False)
    return (False, f"STALE: {output} context identity {why} against dataset "
                   f"{str(want.get('sha256'))[:12]} cut-off {_cut.get('date')} "
                   f"{_cut.get('session')}, params {step0_params}, input {dataset}", False)


# ════════════════════════════════════════════════════════════════════════════════
# WATCHER AGENT
# ════════════════════════════════════════════════════════════════════════════════

class WatcherAgent:
    """
    Autonomous pipeline monitoring and orchestration agent.

    The Watcher Agent:
    1. Monitors for completed pipeline steps
    2. Builds context using FullAgentContext
    3. Evaluates results (LLM or heuristic)
    4. Decides: proceed, retry, or escalate
    5. Triggers next step or alerts human

    v1.1.0: Now uses grammar-constrained LLM evaluation via LLMRouter
    """

    def __init__(self, config: WatcherConfig = None):
        self.config = config or WatcherConfig()
        self.history = self._load_history()
        self.kill_switch = KillSwitch(
            halt_file_path=self.config.halt_file,
            max_retries_per_step=self.config.max_retries_per_step
        )

        # Runtime state
        self.current_step = 0
        self.retry_counts: Dict[int, int] = {}
        self.total_retries = 0
        self.running = False
        self._pipeline_running = False
        self._step1_search_id = None  # [B109] the search this run has; None: its lines settle no window
        self._lb_writer = None  # [B109] this process's name in the log; None = loop-back switch off
        self._step5_output_dir = None  # [W2 2026-11-27] the dir Step 5 was told to write; set by run_step

        # v1.1.0: Initialize LLM Router if available
        self.llm_router = None
        if LLM_ROUTER_AVAILABLE and self.config.use_llm:
            try:
                self.llm_router = get_router()
                logger.info("LLMRouter v1.1.0 initialized with grammar support")
            except Exception as e:
                logger.warning(f"Could not initialize LLMRouter: {e}")

        # v1.1.1: Initialize LLM lifecycle manager
        self.llm_lifecycle = None
        try:
            from llm_services.llm_lifecycle import get_lifecycle_manager
            self.llm_lifecycle = get_lifecycle_manager()
            logger.info("LLM lifecycle manager initialized")
        except ImportError:
            logger.debug("LLM lifecycle manager not available")
        except Exception as e:
            logger.warning(f"Could not initialize LLM lifecycle: {e}")

        logger.info(f"WatcherAgent v2.0.0 initialized with config: {self.config.to_dict()}")

    def _load_history(self) -> AnalysisHistory:
        """Load or create analysis history."""
        if os.path.exists(self.config.history_file):
            return load_history(self.config.history_file)
        return AnalysisHistory()

    def _save_history(self):
        """Save analysis history."""
        self.history.save(self.config.history_file)

    def _log_decision(self, decision_record: Dict[str, Any]):
        """Append decision to JSONL log."""
        decision_record["timestamp"] = datetime.utcnow().isoformat()
        cut = ""
        if self._lb_writer:  # [B109] who wrote the line; and a line cut short keeps its damage to itself
            decision_record.setdefault("watcher", self._lb_writer)
            if "record_sha256" not in decision_record:  # a hashed record names its search itself
                decision_record.setdefault("search_id", self._step1_search_id)
            if os.path.exists(self.config.log_file) and os.path.getsize(self.config.log_file):
                with open(self.config.log_file, 'rb') as f:
                    f.seek(-1, os.SEEK_END)
                    cut = "" if f.read(1) == b"\n" else "\n"

        with open(self.config.log_file, 'a') as f:
            f.write(cut + json.dumps(decision_record, default=str) + "\n")

    # ════════════════════════════════════════════════════════════════════════
    # CORE EVALUATION
    # ════════════════════════════════════════════════════════════════════════

    def evaluate_results(
        self,
        step: int,
        results: Dict[str, Any],
        run_number: int = 1
    ) -> Tuple[AgentDecision, FullAgentContext]:
        """
        Evaluate results for a pipeline step.

        Args:
            step: Pipeline step (1-6)
            results: Results dict to evaluate
            run_number: Current run number for this step

        Returns:
            (AgentDecision, FullAgentContext) tuple
        """
        logger.info(f"Evaluating Step {step} ({STEP_NAMES.get(step, 'Unknown')})")

        # Get manifest path
        manifest_name = STEP_MANIFESTS.get(step)
        manifest_path = None
        if manifest_name:
            manifest_path = os.path.join(self.config.manifests_dir, manifest_name)
            if not os.path.exists(manifest_path):
                manifest_path = None
                logger.warning(f"Manifest not found: {manifest_path}")

        # [R-1 WATCHER SAFETY 2026-11-11] An explicit step failure beats "the
        # file exists". run_step reports a non-zero exit, timeout, exception or
        # pre-dispatch block as {"success": False, ...}; the file-based branch
        # below grades only the output files, so a stale or early-written file
        # used to turn a failed step into PASSED/1.00 (Gate-12 attempt 3).
        # `is False` exactly: a results dict with no `success` key (the
        # --evaluate CLI path) is graded as before. skip_on_fail manifests
        # (Step 0, TRSE_INTEGRATION_PLAN_S121.md §2C) keep their skip path.
        _step_failed = isinstance(results, dict) and results.get("success") is False
        # >>> R1_STEP_FAILED_BRANCH_BEGIN
        if _step_failed and not _manifest_skip_on_fail(manifest_path):
            _fail_detail = []
            if "return_code" in results:
                _fail_detail.append(f"return_code={results.get('return_code')}")
            if results.get("error"):
                _fail_detail.append(f"error={str(results.get('error'))[:200]}")
            _fail_reason = (
                f"Step {step} ({STEP_NAMES.get(step, 'Unknown')}) reported "
                f"success=False" + (f": {', '.join(_fail_detail)}" if _fail_detail else "")
                + " — explicit step failure overrides output-file evaluation"
            )
            logger.error(_fail_reason)
            decision = AgentDecision(
                success_condition_met=False,
                confidence=0.0,
                reasoning=_fail_reason,
                recommended_action="escalate",
                parse_method="step_failed",
            )
            context = build_full_context(
                step=step,
                results=results,
                run_number=run_number,
                manifest_path=manifest_path
            )
            return decision, context
        # <<< R1_STEP_FAILED_BRANCH_END

        # Check for file-based evaluation (Step 2.5 style)
        if manifest_path and os.path.exists(manifest_path):
            with open(manifest_path) as f:
                manifest_data = json.load(f)
            
            if manifest_data.get('evaluation_type') == 'file_exists':
                required_files = manifest_data.get('success_condition', [])
                if isinstance(required_files, str):
                    required_files = [required_files]
                
                # Validate files exist AND have meaningful content (v1.1.0 fix)
                validation_results = []
                for p in required_files:
                    is_valid, reason = evaluate_file_exists(p)
                    validation_results.append({"file": p, "valid": is_valid, "reason": reason})
                
                failed = [r for r in validation_results if not r["valid"]]
                success = len(failed) == 0

                if success:
                    logger.info(f"File-based evaluation: all {len(required_files)} files valid")
                else:
                    for f in failed:
                        logger.warning(f"File validation failed: {f['file']} - {f['reason']}")

                # [S121] skip_on_fail — advisory/optional steps continue pipeline on failure
                # rather than escalating. Step 0 (TRSE) uses this: absent context = default bounds.
                _skip_on_fail = manifest_data.get('skip_on_fail', False)
                # [R-1] a step that reported success=False takes the skip path
                # even when a (possibly stale) output file validates.
                if (not success or _step_failed) and _skip_on_fail:
                    _skip_reason = manifest_data.get(
                        'skip_on_fail_reason',
                        f'Step {step} failed but skip_on_fail=true — advancing to next step'
                    )
                    logger.warning(
                        f"[SKIP_ON_FAIL] Step {step} output missing but skip_on_fail=true. "
                        f"Reason: {_skip_reason}"
                    )
                    print(f"\n⚠️  [SKIP_ON_FAIL] Step {step} ({STEP_NAMES.get(step,'?')}): "
                          f"output not produced — continuing with defaults\n"
                          f"   → {_skip_reason}\n")
                    _skip_warnings = [f"Step {step} output absent — downstream step runs with defaults"]
                    if _step_failed:
                        _skip_warnings.append(
                            f"Step {step} exited non-zero (success=False, "
                            f"return_code={results.get('return_code')}) — any "
                            f"existing output may be stale"
                        )
                    decision = AgentDecision(
                        success_condition_met=True,   # treated as pass for pipeline flow
                        confidence=0.0,
                        reasoning=f"skip_on_fail: {_skip_reason}",
                        recommended_action="proceed",
                        parse_method="skip_on_fail",
                        warnings=_skip_warnings
                    )
                else:
                    decision = AgentDecision(
                        success_condition_met=success,
                        confidence=1.0 if success else 0.0,
                        reasoning="All required files valid" if success else f"File validation failed: {[r['file'] + ': ' + r['reason'] for r in failed]}",
                        recommended_action="proceed" if success else "escalate",
                        parse_method="file_exists"
                    )
                # Build minimal context for return
                context = build_full_context(
                    step=step,
                    results=results,
                    run_number=run_number,
                    manifest_path=manifest_path
                )
                return decision, context

        # Build full context
        context = build_full_context(
            step=step,
            results=results,
            run_number=run_number,
            manifest_path=manifest_path
        )

        # Set history
        context.history = self.history

        # Check safety first
        if not context.is_safe():
            logger.warning("Safety check failed - forcing escalate")
            decision = AgentDecision(
                success_condition_met=False,
                confidence=0.0,
                reasoning="Safety halt triggered - human review required",
                recommended_action="escalate",
                warnings=["Kill switch activated"]
            )
            return decision, context

        # Try LLM evaluation
        if self.config.use_llm:
            decision = self._evaluate_with_llm(context)
            if decision:
                return decision, context

        # Fallback to heuristic evaluation
        decision = self._evaluate_heuristic(context)
        return decision, context

    def _evaluate_with_llm(self, context: FullAgentContext) -> Optional[AgentDecision]:
        """
        Evaluate using LLM with grammar-constrained decoding.
        v1.2.0: Step-specific prompts with mission context (Team Beta 2026-01-04)
        v1.1.0: Uses LLMRouter.evaluate_decision() for guaranteed JSON structure.
        Returns AgentDecision or None if LLM unavailable.
        """
        # v1.2.0: Use step-specific prompts for supported steps
        if self.llm_router and self.config.use_grammar:
            # Step 1: Use new prompt with mission context
            if context.step == 1 and STEP_PROMPTS_AVAILABLE:
                try:
                    decision = self._evaluate_step1_with_new_prompt(context)
                    if decision:
                        return decision
                    # Fall through to legacy if new method returns None
                    logger.info("Step 1 new prompt failed, trying legacy router")
                except Exception as e:
                    logger.warning(f"Step 1 new prompt failed: {e}, trying legacy")
            
            # Legacy router for other steps or fallback
            try:
                decision = self._evaluate_with_router(context)
                if decision:
                    return decision
            except Exception as e:
                logger.warning(f"Router evaluation failed: {e}, trying direct HTTP")
        
        # Fallback: Direct HTTP request (legacy method)
        return self._evaluate_with_http(context)


    def _evaluate_step1_with_new_prompt(self, context: FullAgentContext) -> Optional[AgentDecision]:
        """
        Evaluate Step 1 using the new prompt structure.
        Team Beta Approved: 2026-01-04
        
        Uses raw + derived metrics instead of legacy to_context_dict().
        Includes mission context so LLM understands PRNG domain.
        """
        if not STEP_PROMPTS_AVAILABLE:
            logger.warning("Step prompts not available, falling back to legacy")
            return None
        
        # Get the WindowOptimizerContext
        agent_ctx = context.agent_context
        if not hasattr(agent_ctx, 'get_raw_metrics'):
            logger.warning("Agent context missing get_raw_metrics, falling back to legacy")
            return None
        
        # Extract metrics using new methods
        raw_metrics = agent_ctx.get_raw_metrics()
        derived_metrics = agent_ctx.get_derived_metrics()
        threshold_priors = agent_ctx.get_threshold_priors()
        data_source_type = getattr(agent_ctx, 'data_source_type', 'synthetic')
        
        # Build new prompt
        prompt = build_step1_prompt(
            raw_metrics=raw_metrics,
            derived_metrics=derived_metrics,
            threshold_priors=threshold_priors,
            data_source_type=data_source_type
        )
        
        agent_name = "watcher_step1_v2"
        
        try:
            # Use grammar-constrained evaluation with NEW grammar
            decision_dict = self.llm_router.evaluate_watcher_decision(
                prompt,
                step_id="step1_window_optimizer",
                agent=agent_name
            )
            
            # Validate checks
            checks = decision_dict.get("checks", {})
            if not checks.get("used_rates", False) or not checks.get("mentioned_data_source", False):
                logger.warning("LLM violated checks, attempting corrective retry")
                # One corrective retry (Team Beta rule)
                corrective_prompt = build_step1_corrective_prompt(
                    raw_metrics=raw_metrics,
                    derived_metrics=derived_metrics,
                    threshold_priors=threshold_priors,
                    data_source_type=data_source_type,
                    violation="checks.used_rates or checks.mentioned_data_source was false"
                )
                decision_dict = self.llm_router.evaluate_watcher_decision(
                    corrective_prompt,
                    step_id="step1_window_optimizer",
                    agent=agent_name + "_retry"
                )
                # If still failing, return None to trigger heuristic fallback
                checks = decision_dict.get("checks", {})
                if not checks.get("used_rates", False):
                    logger.error("LLM failed checks after retry, using heuristic fallback")
                    return None
            
            # Apply deterministic threshold guardrail (Team Beta rule)
            # LLMs reason, deterministic code decides on thresholds
            decision_dict = validate_decision(
                decision_dict,
                derived_metrics,
                threshold_priors,
                data_source_type
            )
            
            # Map new schema to AgentDecision
            decision = decision_dict.get("decision", "escalate")
            action_map = {
                "proceed": "proceed",
                "retry": "retry",
                "escalate": "escalate"
            }
            
            agent_decision = AgentDecision(
                success_condition_met=(decision == "proceed"),
                confidence=float(decision_dict.get("confidence", 0.5)),
                reasoning=decision_dict.get("reasoning", "No reasoning provided"),
                recommended_action=action_map.get(decision, "escalate"),
                suggested_param_adjustments=decision_dict.get("suggested_params") or {},
                warnings=decision_dict.get("warnings", [])
            )
            agent_decision.parse_method = "llm_step1_new_prompt"
            
            logger.info(
                f"Step 1 LLM decision (new prompt): {agent_decision.recommended_action} "
                f"(confidence={agent_decision.confidence:.2f}, "
                f"primary_signal={decision_dict.get('primary_signal', 'unknown')})"
            )
            return agent_decision
            
        except Exception as e:
            logger.warning(f"Step 1 new prompt evaluation error: {e}")
            return None

    def _evaluate_with_router(self, context: FullAgentContext) -> Optional[AgentDecision]:
        """
        Evaluate using LLMRouter v1.1.0 with grammar-constrained decoding.

        This method guarantees valid JSON output structure via GBNF grammar.
        """
        prompt = context.to_llm_prompt()

        # Set agent identity for logging
        agent_name = f"watcher_step{context.step}"

        try:
            # Use grammar-constrained evaluation
            # Returns Dict with guaranteed structure:
            # {
            #   "success_condition_met": bool,
            #   "confidence": float,
            #   "reasoning": str,
            #   "recommended_action": "proceed"|"retry"|"escalate"
            # }
            decision_dict = self.llm_router.evaluate_decision(
                prompt,
                agent=agent_name,
                temperature=0.1
            )

            # Convert to AgentDecision
            decision = AgentDecision(
                success_condition_met=decision_dict.get("success_condition_met", False),
                confidence=float(decision_dict.get("confidence", 0.5)),
                reasoning=decision_dict.get("reasoning", "No reasoning provided"),
                recommended_action=decision_dict.get("recommended_action", "escalate"),
                suggested_param_adjustments=decision_dict.get("suggested_param_adjustments", {}),
                warnings=decision_dict.get("warnings", [])
            )
            decision.parse_method = "llm_router_grammar"

            logger.info(
                f"LLM Router decision: {decision.recommended_action} "
                f"(confidence={decision.confidence:.2f}, grammar-enforced)"
            )
            return decision

        except json.JSONDecodeError as e:
            # Should not happen with grammar, but handle gracefully
            logger.error(f"JSON decode error (grammar may have failed): {e}")
            return None
        except Exception as e:
            logger.warning(f"Router evaluation error: {e}")
            return None

    def _evaluate_with_http(self, context: FullAgentContext) -> Optional[AgentDecision]:
        """
        Evaluate using direct HTTP request (legacy fallback).

        Used when LLMRouter is not available or grammar evaluation fails.
        """
        try:
            import requests

            prompt = context.to_llm_prompt()

            payload = {
                "prompt": prompt,
                "n_predict": 500,
                "temperature": 0.1,
                "stop": ["</s>", "<|im_end|>", "<|endoftext|>"]
            }

            response = requests.post(
                self.config.llm_endpoint,
                json=payload,
                timeout=self.config.llm_timeout
            )

            if response.status_code == 200:
                result = response.json()
                llm_response = result.get("content", result.get("response", ""))

                decision = parse_llm_response(llm_response)
                decision.parse_method = f"llm_http_{decision.parse_method}"

                logger.info(
                    f"LLM HTTP decision: {decision.recommended_action} "
                    f"(confidence={decision.confidence:.2f})"
                )
                return decision
            else:
                logger.warning(f"LLM request failed: {response.status_code}")
                return None

        except Exception as e:
            logger.warning(f"LLM HTTP evaluation failed: {e}")
            return None

    def _evaluate_heuristic(self, context: FullAgentContext) -> AgentDecision:
        """
        Evaluate using heuristic rules (no LLM).

        Uses the specialized agent context's built-in evaluation.
        """
        logger.info("Using heuristic evaluation (LLM unavailable)")

        # Get evaluation from context
        summary = context.get_evaluation_summary()
        success = summary.get("success", False)
        confidence = summary.get("confidence", 0.5)
        interpretation = summary.get("interpretation", "No interpretation")

        # Determine action based on thresholds
        if success and confidence >= self.config.auto_proceed_threshold:
            action = "proceed"
        elif confidence < self.config.escalate_threshold:
            action = "escalate"
        elif not success and self.retry_counts.get(context.step, 0) < self.config.max_retries_per_step:
            action = "retry"
        else:
            action = "escalate"

        # Get retry suggestions if needed
        suggested_adjustments = {}
        if action == "retry" and context.agent_context:
            suggestions = context.agent_context.get_retry_suggestions()
            for s in suggestions[:3]:  # Take top 3
                suggested_adjustments[s["param"]] = s["suggestion"]

        decision = AgentDecision(
            success_condition_met=success,
            confidence=confidence,
            reasoning=interpretation[:500],
            recommended_action=action,
            suggested_param_adjustments=suggested_adjustments,
            warnings=[]
        )
        decision.parse_method = "heuristic"

        logger.info(f"Heuristic decision: {action} (confidence={confidence:.2f})")
        return decision

    # ════════════════════════════════════════════════════════════════════════
    # ACTION EXECUTION
    # ════════════════════════════════════════════════════════════════════════

    def execute_decision(
        self,
        decision: AgentDecision,
        context: FullAgentContext
    ) -> bool:
        """
        Execute the decision.

        Args:
            decision: The AgentDecision to execute
            context: The FullAgentContext used

        Returns:
            True if pipeline should continue, False to stop
        """
        step = context.step

        # Record to history
        context.record_to_history(decision.model_dump())
        self._save_history()

        # Log decision
        self._log_decision({
            "step": step,
            "step_name": STEP_NAMES.get(step, "Unknown"),
            "run_number": context.run_number,
            "action": decision.recommended_action,
            "confidence": decision.confidence,
            "success": decision.success_condition_met,
            "reasoning": decision.reasoning,
            "warnings": decision.warnings,
            "parse_method": decision.parse_method
        })

        # Display LLM feedback to user
        print(f"\n{'='*60}")
        print(f"📊 WATCHER EVALUATION - Step {step}: {STEP_NAMES.get(step, 'Unknown')}")
        print(f"{'='*60}")
        print(f"   Parse Method: {decision.parse_method}")
        print(f"   Confidence:   {decision.confidence:.2f}")
        print(f"   Action:       {decision.recommended_action.upper()}")
        print(f"   Reasoning:    {decision.reasoning}")
        if decision.suggested_param_adjustments:
            print(f"   Adjustments:  {decision.suggested_param_adjustments}")
        if decision.warnings:
            print(f"   ⚠️  Warnings:  {decision.warnings}")
        print(f"{'='*60}\n")

        # Execute based on action
        if decision.recommended_action == "proceed":
            return self._handle_proceed(step, context)

        elif decision.recommended_action == "retry":
            return self._handle_retry(step, decision, context)

        else:  # escalate
            return self._handle_escalate(step, decision, context)

    def _handle_proceed(self, step: int, context: FullAgentContext) -> bool:
        """Handle proceed action - advance to next step."""
        logger.info(f"✅ Step {step} PASSED - proceeding to next step")

        # Reset retry count for this step
        self.retry_counts[step] = 0

        # >>> S82_REMOVE_DEAD_HEALTH_CALLSITE_BEGIN <<<
        # Removed dead Phase-6 training health callsite (S82 cleanup)
        # Real health check logic lives in run_pipeline() S76 retry loop
        # Team Alpha + Team Beta approved. See SESSION_CHANGELOG_20260213_S82.md
        # >>> S82_REMOVE_DEAD_HEALTH_CALLSITE_END <<<


        # Check if pipeline complete
        if step >= 6:
            logger.info("🎉 PIPELINE COMPLETE - all 6 steps finished!")
            self._notify_complete(context)
            return False

        # Trigger next step
        next_step = step + 1
        self.current_step = next_step

        logger.info(f"Triggering Step {next_step}: {STEP_NAMES.get(next_step, 'Unknown')}")
        return True

    def _record_training_incident(self, health: dict) -> None:
        """
        Record training health incident for Strategy Advisor consumption.
        Best-effort — failures don't block pipeline.
        
        Schema v1.0.0 — incidents written to watcher_training_incidents.jsonl
        """
        try:
            incident = {
                'schema_version': '1.0.0',
                'type': 'training_health',
                'model_type': health.get('model_type', 'unknown'),
                'severity': health.get('severity', 'unknown'),
                'action': health.get('action', 'unknown'),
                'issues': health.get('issues', [])[:5],
                'confidence': health.get('confidence', 0.0),
                'timestamp': datetime.now().isoformat(),
            }
            
            incidents_path = "watcher_training_incidents.jsonl"
            with open(incidents_path, 'a') as f:
                f.write(json.dumps(incident) + '\n')
            
            logger.debug(f"Recorded training incident: {incident['severity']}")
        except Exception as e:
            logger.warning(f"Failed to record training incident (non-fatal): {e}")

    def _handle_retry(
        self,
        step: int,
        decision: AgentDecision,
        context: FullAgentContext
    ) -> bool:
        """Handle retry action - re-run step with adjustments."""
        self.retry_counts[step] = self.retry_counts.get(step, 0) + 1
        self.total_retries += 1

        logger.warning(
            f"⚠️ Step {step} needs RETRY ({self.retry_counts[step]}/{self.config.max_retries_per_step})"
        )

        # Check retry limits
        if self.retry_counts[step] >= self.config.max_retries_per_step:
            logger.error(f"Max retries reached for step {step} - escalating")
            return self._handle_escalate(step, decision, context)

        if self.total_retries >= self.config.max_total_retries:
            logger.error(f"Max total retries ({self.config.max_total_retries}) reached - escalating")
            return self._handle_escalate(step, decision, context)

        # Log suggested adjustments
        if decision.suggested_param_adjustments:
            logger.info(f"Suggested adjustments: {decision.suggested_param_adjustments}")

        # Will re-run the same step
        return True

    def _handle_escalate(
        self,
        step: int,
        decision: AgentDecision,
        context: FullAgentContext,
        window_kept: bool = False
    ) -> bool:
        """Handle escalate action - stop and alert human.

        window_kept [B109]: this halt does not settle the window, the next start takes it up."""
        logger.error(f"❌ Step {step} ESCALATED - human review required")
        logger.error(f"   Reason: {decision.reasoning}")

        if decision.warnings:
            logger.error(f"   Warnings: {decision.warnings}")

        reason = f"Escalated at step {step}: {decision.reasoning[:100]}"
        shared_halt = configured_halt()
        if shared_halt:
            written, halt_status = self._write_shared_halt(reason)
        else:
            # Create halt file
            self.kill_switch.create_halt_file(reason)
            written, halt_status = True, "pipeline HALTED (halt file written)"

        # Notify human
        self._notify_escalation(step, decision, context)

        # Session 77: Telegram Class A -- CRITICAL
        # [R1-4] the step's own reason lines (e.g. 'STEP2 SURVIVORS HASH MISMATCH: ...',
        # 'STEP 6 REFUSED: ...'), then WATCHER's own verdict, what changed and what happens next.
        _res = getattr(context, 'results', None)
        _res = _res if isinstance(_res, dict) else {}
        _why = [f"Step's own words: {l}" for l in (_res.get('reason_lines') or [])]
        _why.append(f"WATCHER: {decision.reasoning[:300]}")
        _extra = []
        if 'return_code' in _res:
            _extra.append(f"Exit code: {_res.get('return_code')}")
        _from = _step_to_start_after_halt(self, step, decision.reasoning)
        notify_telegram(safe_text(lambda: build_step_message(
            "CRITICAL][ACTION REQUIRED", step, _why,
            changed=("no setting changed by WATCHER on a halt; retries used for this step: "
                     f"{self.retry_counts.get(step, 0)}"),
            next_action=(
                f"{halt_status}. After review, log the clear and run "
                "python3 -m agents.watcher_agent --clear-halt alone. "
                f"Then, in a separate command: --run-pipeline --start-step {_from}."
                if shared_halt else
                "pipeline HALTED (halt file written). Human review required; to resume after "
                f"review: watcher_agent.py --clear-halt --run-pipeline --start-step {_from}"
            ),
            extra=_extra)))

        if self._lb_writer:  # [B109] only now was a person told: this line settles the window
            self._log_decision({
                "step": step, "step_name": STEP_NAMES.get(step, "Unknown"), "action": "halt_written" if written else "halt_write_failed",
                "reasoning": decision.reasoning, "halt_file": self.kill_switch.halt_file_path,
                **({"halt_status": halt_status} if shared_halt else {}),
                "window_kept": window_kept or "STEP1_SEARCH_LOOKUP_FAILED" in decision.reasoning})

        return False

    def _notify_complete(self, context: FullAgentContext):
        """Notify that pipeline completed successfully."""
        # Session 77: Telegram Class C -- INFO (policy-gated, disabled by default)
        try:
            import json as _json_nc
            _notify_info = False
            if os.path.isfile("watcher_policies.json"):
                with open("watcher_policies.json") as _pf_nc:
                    _pol_nc = _json_nc.load(_pf_nc)
                _notify_info = _pol_nc.get("notifications", {}).get("info_on_complete", False)
            if _notify_info:
                notify_telegram(
                    "[WATCHER][INFO]\n"
                    "PIPELINE COMPLETE\n"
                    f"Steps completed: {context.step}\n"
                    f"Success rate: {self.history.get_success_rate():.1%}"
                )
        except Exception:
            pass  # best-effort
        print("\n" + "=" * 60)
        print("🎉 PIPELINE COMPLETE")
        print("=" * 60)
        print(f"Total runs in history: {len(self.history.runs)}")
        print(f"Success rate: {self.history.get_success_rate():.1%}")
        print("=" * 60 + "\n")

    def _notify_escalation(
        self,
        step: int,
        decision: AgentDecision,
        context: FullAgentContext
    ):
        """Notify human of escalation."""
        print("\n" + "=" * 60)
        print("⚠️  HUMAN REVIEW REQUIRED")
        print("=" * 60)
        print(f"Step: {step} - {STEP_NAMES.get(step, 'Unknown')}")
        print(f"Confidence: {decision.confidence:.2f}")
        print(f"Reason: {decision.reasoning}")
        if decision.warnings:
            print(f"Warnings: {decision.warnings}")
        print("-" * 60)
        step = _step_to_start_after_halt(self, step, decision.reasoning)
        print("To resume after review:")
        if configured_halt():
            print("  Log the clear in logs/e2e_session/, then run python3 -m agents.watcher_agent --clear-halt alone.")
            print(f"  Then run: python3 -m agents.watcher_agent --run-pipeline --start-step {step}")
        else:
            print(f"  python3 watcher_agent.py --clear-halt --run-pipeline --start-step {step}")
        print("=" * 60 + "\n")

    # ════════════════════════════════════════════════════════════════════════

    # ════════════════════════════════════════════════════════════════════════
    # PREFLIGHT AND CLEANUP HELPERS (Team Beta Integration)
    # ════════════════════════════════════════════════════════════════════════

    def _step1_declared_params(self, params: Dict[str, Any] = None) -> Dict[str, Any]:
        """Step 1's manifest defaults merged with the caller's params, step-scoped.

        Step 1 is the only step that selects a sieve BACKEND, so it is the only
        step that can answer "what is this run's backend?" — and the answer must
        be the same one step 1 itself will compute, which is why the manifest
        defaults and the same declared-keys filter are applied here rather than
        reading `params` raw.
        """
        declared: Dict[str, Any] = {}
        manifest_name = STEP_MANIFESTS.get(1)
        if manifest_name:
            manifest_path = os.path.join(self.config.manifests_dir, manifest_name)
            if os.path.exists(manifest_path):
                try:
                    with open(manifest_path) as f:
                        declared = (json.load(f).get("default_params", {}) or {})
                except Exception as e:                       # noqa: BLE001
                    logger.warning(f"Could not load step-1 manifest defaults "
                                   f"for the execution set: {e}")
        merged = {**declared}
        for key, value in (params or {}).items():
            if key in declared:                              # step-scoped filter
                merged[key] = value
        # [S172 RUN-4 ROUTE-A] Declaration parity (brief §3.1). This function
        # answers "what is this run's backend?" for the execution-set freeze --
        # it is NOT the command-building wall, and patching it alone would
        # route nothing. The recognition is mirrored here only so the two
        # notions of "declared" cannot drift. None of the seven is read for
        # backend or admission, so this cannot change fleet resolution.
        for key in STEP1_EXPLICIT_PIN_KEYS:
            if key in (params or {}) and params[key] is not None:
                merged[key] = params[key]
        return merged

    def _ensure_execution_set(self, params: Dict[str, Any] = None):
        """Resolve and freeze the run's execution set, once per WATCHER process.

        Returns the frozen `ResolvedExecutionSet`, or a blocked step-result dict
        if the fleet cannot be established. A run that cannot name the machines
        it runs on does not start — the same posture P0.5 takes toward a dataset
        it cannot identify.
        """
        from execution_set import (
            _peek_execution_set, resolve_execution_set, freeze_execution_set,
            ExecutionSetError,
        )
        # RESOLVER OWNER, NOT A CONSUMER — so this is the private non-consuming
        # peek, never `active_execution_set()`. `active_execution_set()` counts
        # every call, including one that returns None, because a consumer that
        # read None went on to behave as though no fleet authority existed
        # (Beta's refutation of the freeze-after-read claim). This method is the
        # code that DOES the freezing: it is asking "have I already frozen one
        # this process?" on step 2..6, not deciding how to run. Counting it would
        # make the resolver trip its own G-RESOLVE-ONCE guard on the first step,
        # refusing the very freeze it exists to perform.
        existing = _peek_execution_set()
        if existing is not None:
            return existing

        p = self._step1_declared_params(params)
        if p.get("use_range_miner"):
            backend = "miner"
        elif p.get("use_persistent_workers"):
            backend = "pwc"
        elif p.get("use_zmq_sqlite"):
            backend = "zmq"
        else:
            backend = "legacy"
        admission = (p.get("worker_pool_size") if backend == "miner"
                     else p.get("min_workers") if backend == "pwc"
                     else None)
        nodes = p.get("execution_set_nodes")
        if isinstance(nodes, str):
            nodes = [x.strip() for x in nodes.split(",") if x.strip()]

        try:
            s = freeze_execution_set(resolve_execution_set(
                backend=backend,
                invoked_by="watcher_agent.run_step",
                rig_profile=p.get("rig_profile"),
                declared_nodes=nodes,
                admission_count=admission,
            ))
        except ExecutionSetError as err:
            msg = f"EXECUTION_SET: {err}"
            logger.error("Step blocked before preflight: %s", msg)
            print(f"❌ {msg}")
            return {"success": False, "error": msg,
                    "blocked_by": "execution_set"}
        logger.info("[EXEC-SET] %s", s.describe())
        return s

    def _run_preflight_check(self, step: int, params: Optional[Dict] = None) -> Tuple[bool, str]:
        """
        Run preflight checks before executing a step.
        
        Returns:
            (passed, message) - passed=False blocks step execution
        """
        if not PREFLIGHT_AVAILABLE:
            logger.debug("Preflight check not available - skipping")
            return True, "Preflight skipped (module not available)"
        
        try:
            checker = PreflightChecker()
            result = (checker.check_all(step, params=params) if step != 1 and params
                      else checker.check_all(step))

            # DISPLAY FIX: Print preflight results visibly BEFORE Rich display
            print("\n" + "="*70)
            print(f"PREFLIGHT CHECK - Step {step}")
            print("="*70)
            print(result.summary())
            print("="*70 + "\n")
            
            # Categorize: SSH/ramdisk/input failures are hard blocks
            # GPU count mismatches are warnings only
            hard_fail_keywords = ["ssh", "unreachable", "ramdisk", "input", "not found"]
            hard_failures = [
                f for f in result.failures 
                if any(kw in f.lower() for kw in hard_fail_keywords)
            ]
            
            if hard_failures:
                msg = f"Preflight BLOCKED: {'; '.join(hard_failures)}"
                logger.error(msg)
                return False, msg
            
            # Warnings only - proceed
            if result.failures:
                logger.warning(f"Preflight warnings: {result.failures}")
            
            return True, result.summary() if hasattr(result, "summary") else "OK"
            
        except Exception as e:
            logger.warning(f"Preflight check error (non-blocking): {e}")
            return True, f"Preflight error (proceeding anyway): {e}"

    def _run_post_step_cleanup(self, step: int) -> None:
        """
        Run GPU cleanup after distributed steps.
        This is best-effort only - failures never block the pipeline.
        """
        if step not in DISTRIBUTED_STEPS:
            return
        
        if not GPU_CLEANUP_AVAILABLE:
            logger.debug("GPU cleanup not available - skipping")
            return
        
        try:
            logger.info(f"[CLEANUP] Running post-step cleanup for Step {step}")
            result = cleanup_all_nodes()
            nodes_cleaned = result.get("nodes_cleaned", 0) if isinstance(result, dict) else 0
            logger.info(f"[CLEANUP] Complete: {nodes_cleaned} nodes cleaned")
        except Exception as e:
            # Never block on cleanup failure
            logger.warning(f"[CLEANUP] Warning (non-blocking): {e}")

    # STEP EXECUTION
    # ════════════════════════════════════════════════════════════════════════

    def run_step(
        self,
        step: int,
        params: Dict[str, Any] = None,
        *,
        _pin_bundle=None,
        _loop=None
    ) -> Optional[Dict[str, Any]]:
        """
        Run a pipeline step and return results.

        Args:
            step: Step number (1-6)
            params: Optional parameters to pass (overrides defaults)
            _loop: [ITEM6 lane A] agents.watcher_loop.StepHook, only from the loop and its
                approval route: loop-scoped list encoding and the child journal. None = today.

        Returns:
            Results dict or None if failed
        """
        if _loop is not None and getattr(self, "_loop_ctx", None) is not _loop:
            _prev_loop_ctx = getattr(self, "_loop_ctx", None)
            self._loop_ctx = _loop
            try:
                return self.run_step(step, params, _pin_bundle=_pin_bundle, _loop=_loop)
            finally:
                self._loop_ctx = _prev_loop_ctx
        refused = _prepare_step1_dataset_freeze(self, params, _pin_bundle, step=step)
        if refused is not None:
            return refused
        _n1 = getattr(self, '_n1_record', None)  # [N1 item 6 lane N] applied-values record; absent when off
        if _n1 is not None and not _n1.in_dispatch:  # [N1] one dispatch wrapper records what the step applies
            return _n1.dispatch(type(self).run_step, self, step, params, _pin_bundle=_pin_bundle, _loop=_loop)  # [N1] [ITEM6 sync] _loop passed through
        script = STEP_SCRIPTS.get(step)
        if not script:
            logger.error(f"No script defined for step {step}")
            return None

        logger.info(f"Running Step {step}: {script}")

        # ====================================================================
        # [RESOLVED EXECUTION SET] RUN-START FLEET AUTHORITY
        # ====================================================================
        # WATCHER and the CLI invoke THE SAME RESOLVER — Beta's requirement, and
        # the reason this is `execution_set.resolve_execution_set` and not a
        # WATCHER-shaped reimplementation of it. Identical inputs produce an
        # identical `set_id` on both paths, which is what makes G-SAME-RESOLVER
        # checkable rather than asserted.
        #
        # First on the step, deliberately: everything after this line is a
        # consumer. `_run_preflight_check` immediately below is the WATCHER GPU
        # health check (one of the six), the P0.5 dataset gate further down is
        # another, and the child `window_optimizer.py` process resolves the same
        # set again for the coordinator it constructs. Resolving after any of
        # them would mean a decision was already made without the set.
        #
        # Frozen ONCE PER WATCHER PROCESS, not per step: the fleet is a property
        # of the run, not of step 4. Subsequent steps re-enter this and get the
        # same frozen object back.
        _xset_result = self._ensure_execution_set(params)
        if isinstance(_xset_result, dict):
            return _xset_result                    # blocked — fleet unestablished

        # Try to load default params from manifest
        default_params = {}
        manifest_data = {}
        manifest_log = []
        manifest_name = STEP_MANIFESTS.get(step)
        if manifest_name:
            manifest_path = os.path.join(self.config.manifests_dir, manifest_name)
            if os.path.exists(manifest_path):
                try:
                    with open(manifest_path) as f:
                        manifest_data = json.load(f)
                    default_params = manifest_data.get("default_params", {})
                    manifest_log.append((logging.DEBUG, f"Loaded default params: {list(default_params.keys())}"))
                except Exception as e:
                    manifest_log.append((logging.WARNING, f"Could not load manifest defaults: {e}"))

        # Merge declared values for preflight. A malformed default mapping reaches
        # the same preflight and manifest error as the ordinary step path.
        valid_defaults = isinstance(default_params, dict)
        final_params = default_params.copy() if valid_defaults else {}
        if params and valid_defaults:
            # Only merge params that this step's manifest declares (Team Beta: step-scoped filtering)
            allowed_params = set(default_params.keys())
            for key, value in params.items():
                if key in allowed_params:
                    final_params[key] = value
                else:
                    manifest_log.append((logging.DEBUG, f"Skipping param '{key}' - not declared in step {step} manifest"))

        preflight_params = final_params
        if step == 5 and _os_module.path.basename(str(final_params.get("lottery_data"))) == "daily3.json":
            # Dataset authority handles this alias at its usual point after freshness.
            preflight_params = {**final_params, "lottery_data": None}

        # PREFLIGHT CHECK (Team Beta Item A)
        if PREFLIGHT_AVAILABLE and named_step_inputs(step, preflight_params):
            preflight_passed, preflight_msg = self._run_preflight_check(step, preflight_params)
        else:
            preflight_passed, preflight_msg = self._run_preflight_check(step)
        if not preflight_passed:
            failure_type = classify_preflight_failure(preflight_msg)
            if failure_type == "HARD":
                logger.error(f"Step {step} blocked by HARD preflight failure: {preflight_msg}")
                return {
                    "success": False,
                    "error": preflight_msg,
                    "blocked_by": "preflight_hard_failure"
                }
            else:
                logger.warning(f"Step {step} SOFT preflight failure (continuing): {preflight_msg}")
                print(f"⚠️ SOFT FAILURE: {preflight_msg} - continuing anyway")

        # [Step 0 fix pass 3, Beta R2 findings 2 and 3] Step 0's dataset, output and params
        # are resolved ONCE, here, with the P0.5 freeze first. The freshness check below
        # and the command built further down both use this one result. A missing or
        # malformed pointer is the clean P0.5 block, before any freshness skip or dispatch.
        _step0_inv = None
        if step == 0:
            try:
                _step0_inv = resolve_step0_invocation(
                    params, manifest_path=os.path.join(self.config.manifests_dir,
                                                       STEP_MANIFESTS[0]),
                    use_search_version=getattr(self.config, "step1_manifest_pin", False))
            except Step0InvocationError as _s0e:
                if _s0e.p05:
                    _msg = f"DATASET_AUTHORITY_P0_5: {_s0e}"
                    logger.error("Step %d blocked before dispatch: %s", step, _msg)
                    print(f"❌ {_msg}")
                    return {"success": False, "error": _msg,
                            "blocked_by": "dataset_authority_p0_5"}
                logger.error(f"Step {step} blocked by hard failure: HARD: {_s0e}")
                return {"success": False, "error": f"HARD: {_s0e}",
                        "blocked_by": "freshness_hard_failure"}

        # Keep manifest messages in their original position relative to preflight.
        for level, message in manifest_log:
            logger.log(level, message)
        if not valid_defaults:
            raise TypeError(f"'{type(default_params).__name__}' object is not a mapping")

        # FRESHNESS CHECK (Phase 1 Patch v1.1.2)
        # [S152] --force-step bypass: treat output as stale for forced steps
        _force_steps = getattr(self.config, 'force_steps', None) or set()
        if step in _force_steps:
            print(f"[FORCE-STEP] Bypassing freshness check for step {step} (--force-step)")
            is_fresh, freshness_msg, is_hard_freshness = False, f"FORCE-STEP: step {step} forced", False
        else:
            # [Step 0 repair 2026-11-28, F2] Step 0 alone: freshness by context identity
            is_fresh, freshness_msg, is_hard_freshness = (
                check_step0_context_identity(params, invocation=_step0_inv) if step == 0
                else check_output_freshness(step))
        
        if is_hard_freshness:
            logger.error(f"Step {step} blocked by hard failure: {freshness_msg}")
            return {
                "success": False,
                "error": freshness_msg,
                "blocked_by": "freshness_hard_failure"
            }
        
        if is_fresh and step == 3:
            is_fresh, freshness_msg = check_step3_history_freshness(final_params)

        # [STEP1-SEARCH S5] For Step 1 ONLY, file times no longer skip it: Step 1 is due
        # when the open search has a gap, and that is decided by the search lookup below
        # (no open search / search complete are clean stops there).
        # The hard-failure branch above still applies.
        if is_fresh and step == 1:
            logger.info(
                "Step 1: %s - NOT skipped: Step 1 is due when its open search has a gap "
                "(decided by the search record, not by file times)", freshness_msg)
        if is_fresh and step != 1:
            if not preflight_passed:
                # Soft failure + fresh output = skip with warning
                warning_msg = f"⚠️ DEGRADED SKIP: Step {step} using existing output. Preflight: {preflight_msg}"
                logger.warning(warning_msg)
                print(warning_msg)
            logger.info(f"Step {step}: {freshness_msg} - skipping (output is fresh)")
            return {"success": True, "skipped": True, "reason": freshness_msg}
        else:
            logger.info(f"Step {step}: {freshness_msg} - will execute")



        if step == 5 and "k_folds" in final_params:
            from agents.watcher_applied_types import spec_for

            fold_spec = spec_for(step, "k_folds")
            for index, folds in enumerate((final_params["k_folds"], default_params["k_folds"])):
                if folds is None:
                    final_params["k_folds"] = None
                    break
                if isinstance(folds, bool) or not isinstance(folds, int):
                    reason = "type_mismatch"
                elif fold_spec["min"] <= folds <= fold_spec["max"]:
                    final_params["k_folds"] = folds
                    break
                else:
                    reason = "out_of_bounds"
                logger.warning("Step 5: refusing k_folds (%s)", reason)
                if index == 0 and params and "k_folds" in params and _n1 is not None:
                    try:
                        if _n1._ctx is not None:
                            from agents.watcher_applied_record import _Offer

                            # Point A resolves this offer and applies the recorder's normal redaction.
                            offers = _n1._ctx.offers
                            source = _n1.param_sources.get("k_folds", "operator")
                            offers.append(_Offer(f"{source}:{len(offers)}", source, "k_folds", folds, "bounds"))
                    except Exception as e:
                        _n1._internal(e, getattr(_n1, "_ctx", None))
            else:
                del final_params["k_folds"]

        # [W3 2026-11-27] one run id per Step 5 dispatch, made here (after any freshness skip) when the manifest
        # declares binding_run_id; always overwrites a caller's value. Stamped on every result returned below.
        _w3_run = None
        if step == 5 and 'binding_run_id' in final_params:
            from training_diagnostics import new_run_id as _w3_new_run_id
            _w3_run = _w3_new_run_id()
            final_params['binding_run_id'] = _w3_run[0]
            if 'binding_run_started_at' in final_params:
                final_params['binding_run_started_at'] = _w3_run[1]
            logger.info("[W3] Step 5 binding run id %s (started %s)", _w3_run[0], _w3_run[1])

        def _w3_stamp(res):
            if _w3_run is not None and isinstance(res, dict):
                res['step5_run_id'], res['step5_run_started_at'] = _w3_run
            return res

        # [S172 RUN-4 ROUTE-A] WALL 1 -- explicit operator pin.
        # The seven are DECLARED-AND-ROUTABLE, never DEFAULTED: they enter
        # `final_params` from the invocation-local operator bundle, and from
        # nowhere else. `default_params` is untouched (ruling §2 PROHIBITS
        # putting Run-4 values there). With no bundle this block does nothing
        # and the merge above is byte-identical to pre-patch behavior.
        _step1_pin = _step1_explicit_pin(step, _pin_bundle)
        if _step1_pin:
            final_params.update(_step1_pin)
            logger.info(
                "[S172-PIN] step %d: explicit operator warm-start pin accepted "
                "(%d keys, step1_pin_source=%s)",
                step, len(_step1_pin), STEP1_PIN_SOURCE_MARKER,
            )

        # Remove output_file if present (use script default)
        final_params.pop("output_file", None)

        # [Step 0 fix pass 3] Step 0 dispatches exactly what its freshness check judged:
        # the same merge, with the dataset already the frozen absolute path and the
        # output absolute (resolve_step0_invocation above).
        if _step0_inv is not None:
            final_params = dict(_step0_inv["final_params"])

        # ====================================================================
        # [S172 Phase 6-P0.5] DATASET AUTHORITY — resolve, freeze, verify, then
        # (and only then) let the step be dispatched.
        # ====================================================================
        # This runs before the command is built and long before Popen, so every
        # refusal below is a refusal BEFORE FIRST WORKER DISPATCH (requirement 4;
        # RUNTIME_DATASET_PROVISIONING_CONTRACT §2 — "not at first read, not
        # partway through a trial").
        #
        # Two things happen, in this order:
        #   1. every dataset parameter this step declares is rewritten from the
        #      bare `daily3.json` to the run's frozen ABSOLUTE immutable version
        #      path (requirements 1, 3, 8). An absolute path has no CWD
        #      dependence, which is what structurally closes the preflight-vs-
        #      dispatch divergence: the child at :1948 is launched with no `cwd=`
        #      and previously resolved the bare string against its own CWD.
        #   2. if the step consumes the dataset, the fleet is verified — each
        #      node's digest re-derived ON THAT NODE — and any node that is
        #      absent, mismatched or unreachable fails the step here
        #      (requirement 5).
        _p05_dataset_keys = [k for k in _P05_DATASET_PARAM_KEYS if k in final_params]
        if _p05_dataset_keys:
            from miner import dataset_authority as _dsauth
            from miner.range_miner_worker import (
                DatasetProvisioningError as _P05ProvErr,
            )
            try:
                _p05_frozen = p05_freeze_dataset(run_label=f"watcher_step{step}")
                for _k in _p05_dataset_keys:
                    _p05_before = final_params[_k]
                    final_params[_k] = p05_resolve_dataset_path(str(_p05_before))
                    if final_params[_k] != _p05_before:
                        logger.info(
                            "[P0.5] step %d param %s: %s -> %s",
                            step, _k, _p05_before, final_params[_k],
                        )

                # [Beta P0.5 closure ruling] The manifest decision is ONE
                # decision and it lives in dataset_authority, not here: an
                # unusable manifest (missing · unreadable · invalid · empty) is
                # fatal for a miner-backed step, before this step is dispatched.
                # `remote_execution` is left UNKNOWN (None) rather than guessed
                # per step — every non-miner step keeps today's UNAVAILABLE, and
                # nothing is silently relabelled NOT_APPLICABLE without evidence
                # that the step really has no fleet.
                # [RESOLVED EXECUTION SET] Same change as the CLI's P0.5 gate,
                # for the same reason: WHICH NODES ARE THIS RUN'S was never
                # P0.5's decision. The set was frozen at the top of run_step, so
                # WATCHER and the child window_optimizer.py verify the same
                # nodes at the same endpoints instead of one checking the CT100s
                # while the other checks bare metal. Everything P0.5 gets right
                # is untouched: on-target digest re-derivation, fail-before-
                # dispatch, and the UNAVAILABLE / NOT_APPLICABLE vocabulary
                # below (still reached whenever no set is frozen).
                _p05_xset = _dsauth._active_execution_set()
                if _p05_xset is not None:
                    _p05_nodes = _p05_xset.dataset_verification_targets()
                    logger.info(
                        "[P0.5] step %d verification targets from execution set "
                        "%s: %s", step, _p05_xset.set_id()[:12],
                        [n.node_id for n in _p05_nodes])
                else:
                    _p05_nodes = _dsauth.load_provisioning_nodes()
                if not _p05_nodes:
                    _p05_records = []
                    _p05_fleet_status = _dsauth.resolve_absent_fleet_status(
                        _p05_nodes,
                        manifest_path=_dsauth.default_provisioning_manifest_path(),
                        miner_backed=bool(final_params.get("use_range_miner")),
                        remote_execution=None,
                        context=f"watcher_step{step}",
                        # [PWC-STAGE3] PWC fails closed like the miner; False otherwise
                        require_fleet=bool(final_params.get("use_persistent_workers")),
                    )
                    logger.warning(
                        "[P0.5] provisioning manifest %s (%s) — per-node dataset "
                        "verification did NOT run for step %d. Recorded as %s.",
                        "missing" if _p05_nodes is None else "declares no nodes",
                        _dsauth.default_provisioning_manifest_path(), step,
                        _p05_fleet_status,
                    )
                else:
                    _p05_records = _dsauth.fleet_preflight(_p05_frozen, _p05_nodes)
                    _p05_fleet_status = "PASS"
                    for _r in _p05_records:
                        logger.info("[P0.5] %s", _r.message)

                _dsauth.write_run_provenance(
                    f"watcher_step{step}", _p05_frozen, _p05_records,
                    fleet_status=_p05_fleet_status,
                    extra={"step": step, "script": script,
                           "dataset_params": _p05_dataset_keys,
                           "dataset_files": {k: final_params[k] for k in _p05_dataset_keys}},  # as given to the step
                )
            except (_dsauth.DatasetAuthorityError, _P05ProvErr) as _p05_err:
                _msg = f"DATASET_AUTHORITY_P0_5: {_p05_err}"
                logger.error("Step %d blocked before dispatch: %s", step, _msg)
                print(f"❌ {_msg}")
                return {
                    "success": False,
                    "error": _msg,
                    "blocked_by": "dataset_authority_p0_5",
                }

        # [S145] CERTIFIED SEED COVERAGE CURSOR + PRE-DISPATCH DOMAIN WALL — Step 1 only
        #
        # Team Beta ruling "S145 / SEED-DOMAIN SWEEP TERMINUS AND COVERAGE AUTHORITY"
        # (2026-08-07). Three changes from the S140 block this replaces:
        #
        #   1. CURSOR LAW (§6). The cursor is the FIRST GAP, never MAX(seed_range_end)
        #      over exhaustive_progress, which stays deauthorized and unread here.
        #      [STEP1-SEARCH stage 1] SUPERSEDED FOR SCHEDULING by v1.1 §2.4: the gap
        #      is now the open SEARCH's (same `first_uncovered_seed`, over that
        #      search's credited chunks), not the history union's. The history union
        #      and its COMPLETE stay reportable (get_certified_cursor) but no longer
        #      decide where Step 1 starts — see the block below.
        #   2. COMPLETE IS EXPLICIT (§6). Kept, for the SEARCH: when the open search's
        #      declared range is covered by credited chunks, NO RUN IS GENERATED.
        #   3. FAIL-CLOSED (§7). S140 swallowed every exception and proceeded at
        #      seed_start=0, so a broken coverage lookup was indistinguishable from
        #      "no coverage yet". Step 1 is now BLOCKED instead, mirroring the
        #      dataset-authority P0.5 block immediately above.
        #
        # The pre-dispatch wall runs here because this is upstream of the backend
        # cascade: it is reached before the Step-1 subprocess is even spawned, and
        # therefore before fleet work assignment, sieve execution, staging, or any
        # coverage mutation — on the PWC path and the miner path alike.
        # [STEP1-SEARCH stage 1 — S3/S4/S6] STEP 1 IS SCHEDULED FROM THE OPEN SEARCH.
        #
        # v1.1 §2.4 (owner-accepted 2026-11-14), changing Beta 2026-08-07 §4 and the
        # cursor-zero boundary of 2026-08-08 R2 for the search cursor:
        #   * the start is the FIRST GAP of the one open search for the family and mode set
        #     (`first_uncovered_seed` over that search's credited chunks inside its declared
        #     range), ASSIGNED EVEN WHEN IT IS 0;
        #   * three durable results: no open search (clean stop), search complete (clean
        #     stop), lookup failure (blocks Step 1). Nothing falls back to seed 0 and
        #     nothing opens a search here — opening is the operator's CLI only;
        #   * the history (`certified_coverage`) union and its COMPLETE stay reportable but
        #     no longer decide where Step 1 starts;
        #   * before dispatch the dataset and every configuration field presented must
        #     equal the search record, or the run refuses naming both values. Stored
        #     settings are never authority: pins are READ from the operator bundle and
        #     COMPARED; nothing is read out of the record into `_pin_bundle`.
        # The pre-dispatch seed-domain wall below is unchanged.
        if step == 1:
            try:
                import sys as _sys
                _sys.path.insert(0, str(Path(__file__).parent.parent))
                from database_system import DistributedPRNGDatabase as _DBM
                from utils.seed_coverage_ledger import (
                    assert_seed_domain_preflight as _s145_domain_wall,
                    SeedDomainPreflightError as _S145DomainError,
                )
                from utils import step1_search_ledger as _s1l
                _db = _DBM()
                _prng_type = final_params.get('prng_type', 'java_lcg')
                # [S145 R1 Blocker B] truthiness kept: the stronger request can only
                # under-claim.
                _test_both = bool(final_params.get('test_both_modes', False))
                _sel = _db.select_step1_search(_prng_type, test_both_modes=_test_both)
            except Exception as _e:
                _msg = (f"STEP1_SEARCH_LOOKUP_FAILED: the Step 1 search for "
                        f"{final_params.get('prng_type', 'java_lcg')} could not be "
                        f"resolved: {type(_e).__name__}: {_e}. Step 1 is BLOCKED; there is "
                        f"no fallback to seed_start=0 and no default search.")
                logger.error("Step %d blocked before dispatch: %s", step, _msg)
                print(f"❌ {_msg}")
                return {
                    "success": False,
                    "error": _msg,
                    "blocked_by": "step1_search_lookup_failed",
                    STEP1_SEARCH_RESULT_KEY: _s1_result_lookup_failed(),
                }

            if _sel.state == _s1l.SEL_NO_OPEN_SEARCH:
                _msg = (f"STEP1_NO_OPEN_SEARCH: no Step 1 search is open for {_prng_type} "
                        f"(modes test_both_modes={_test_both}). No Step 1 run was "
                        f"generated. A search is opened only by the operator: "
                        f"watcher_agent.py --step1-search-open ...")
                logger.info("Step %d not generated: %s", step, _msg)
                print(f"⏹️  {_msg}")
                return {
                    "success": False,
                    "error": _msg,
                    "blocked_by": "step1_no_open_search",
                    STEP1_SEARCH_RESULT_KEY: _s1l.SEL_NO_OPEN_SEARCH,
                    "next_seed_start": None,
                }
            if _sel.state == _s1l.SEL_SEARCH_COMPLETE:
                _msg = (f"STEP1_SEARCH_COMPLETE: search {_sel.search.search_id} covers its "
                        f"declared range [{_sel.search.range_start}, "
                        f"{_sel.search.range_end_exclusive}) with credited chunks. No Step 1 "
                        f"run was generated. History is unchanged and stays reportable.")
                logger.info("Step %d not generated: %s", step, _msg)
                print(f"✅ {_msg}")
                return {
                    "success": False,
                    "error": _msg,
                    "blocked_by": "step1_search_complete",
                    STEP1_SEARCH_RESULT_KEY: _s1l.SEL_SEARCH_COMPLETE,
                    "step1_search_id": _sel.search.search_id,
                    "next_seed_start": None,
                }

            _s1_rec = _sel.search
            _s1_refusals = []
            # S6: the search id is WATCHER's, from the lookup. A params-supplied value
            # carries no authority; a DIFFERENT one refuses.
            _s1_supplied = final_params.get('step1_search_id') or ''
            if _s1_supplied and _s1_supplied != _s1_rec.search_id:
                _s1_refusals.append(
                    f"step1_search_id presented={_s1_supplied} open search="
                    f"{_s1_rec.search_id}")
            # S4: the dataset presented must be the one the search was opened on.
            # Stage 1 has no route to a named dataset version after the pointer moves
            # (v1.1 §2.4): it REFUSES, naming both versions.
            # The dataset is the one THIS run_step froze and verified in the P0.5 block
            # above (`_p05_frozen`), never a second resolution of the pointer.
            _s1_fz = locals().get('_p05_frozen')
            _s1_fz_ver = getattr(_s1_fz, 'version_id', None) or ''
            _s1_fz_sha = getattr(_s1_fz, 'sha256', None) or ''
            if _s1_fz is None:
                _s1_refusals.append(
                    f"dataset: no dataset is frozen for this run; the search was opened on "
                    f"{_s1_rec.dataset_version_id} ({_s1_rec.dataset_sha256})")
            elif (_s1_fz_sha != _s1_rec.dataset_sha256
                  or _s1_fz_ver != _s1_rec.dataset_version_id):
                _s1_refusals.append(
                    f"dataset presented={_s1_fz_ver} ({_s1_fz_sha}) "
                    f"recorded={_s1_rec.dataset_version_id} ({_s1_rec.dataset_sha256}); the "
                    f"current pointer is not the version this search was opened on")
            # S4: every configuration field presented must equal the record. Pins are
            # read from the invocation's operator bundle (the only authority), never
            # from the record.
            try:
                _s1_presented = step1_presented_configuration(
                    final_params, _step1_explicit_pin(step, _pin_bundle))
                _s1_refusals.extend(_s1l.compare_configuration(_s1_presented, _s1_rec))
            except Exception as _e:
                _s1_refusals.append(f"configuration could not be computed: {_e}")
            if _s1_refusals:
                _msg = (f"STEP1_SEARCH_MISMATCH: refusing Step 1 for search "
                        f"{_s1_rec.search_id} before dispatch: " + "; ".join(_s1_refusals))
                logger.error("Step %d blocked before dispatch: %s", step, _msg)
                print(f"❌ {_msg}")
                return {
                    "success": False,
                    "error": _msg,
                    "blocked_by": "step1_search_mismatch",
                    "step1_search_id": _s1_rec.search_id,
                }

            # The start is the search's first gap, ASSIGNED EVEN WHEN IT IS 0.
            _next_start = _sel.next_seed_start
            final_params['seed_start'] = _next_start
            final_params['max_seeds'] = min(
                _s1_rec.chunk_seeds, _s1_rec.range_end_exclusive - _next_start)
            final_params['step1_search_id'] = _s1_rec.search_id
            self._step1_search_id = _s1_rec.search_id  # [B109] the search this Step 1 ran
            _chunk_size = final_params['max_seeds']
            # Study continuity, as before: an explicit study_name resumes it (the child
            # checks it is the study this search owns, S9); otherwise a fresh study.
            _explicit_study = final_params.get('study_name', '')
            if not _explicit_study:
                final_params['resume_study'] = False
                final_params['study_name'] = ''
            else:
                final_params['resume_study'] = True
            logger.info(
                "[STEP1-SEARCH] Step 1: search %s first gap %s -> seed_start=%s "
                "max_seeds=%s (study_name=%r)", _s1_rec.search_id, f"{_next_start:,}",
                _next_start, final_params['max_seeds'], _explicit_study)

            # [S167] warm-start DB injection removed per Team Beta ruling.
            # Fresh runs must not be silently converted to historical warm-start runs.
            # Resume is handled exclusively via explicit study_name / --resume-study.

            # --- §7 PRE-DISPATCH SEED-DOMAIN WALL -------------------------------
            # Same law as utils/run_finalizer.py:533/:547, same imported constant,
            # applied BEFORE the work instead of after it. Zero GPU assignments on
            # failure: nothing has been dispatched at this point in the function.
            # [S145 R1 C.2] The values reach the wall in their AUTHORITATIVE
            # FORM. The pre-R1 code wrapped both in `int(...)`, which defeated
            # the wall's own type contract: `wall(True)` rejects, but
            # `int(True) -> 1` sails through, and `int(1.9) -> 1` silently
            # truncates a malformed request into an accepted one. Normal
            # argparse/manifest operation already yields integers, so nothing
            # legitimate changes.
            try:
                _s145_domain_wall(
                    final_params['seed_start'], _chunk_size,
                    context=f"watcher_step1 {_prng_type}",
                )
            except _S145DomainError as _e:
                logger.error("Step %d blocked before dispatch: %s", step, _e)
                print(f"❌ {_e}")
                return {
                    "success": False,
                    "error": str(_e),
                    "blocked_by": "seed_domain_preflight",
                }

        # Build command
        # Detect script type: .sh uses bash, .py uses python3
        if script.endswith(".sh"):
            cmd = ["bash", script]
        else:
            cmd = ["python3", script]
        # Build args based on manifest's declared arg_style
        arg_style = manifest_data.get("arg_style", "named") if manifest_data else "named"
        
        if arg_style == "positional":
            # Shell scripts with positional args - use manifest hints
            positional_args = manifest_data.get("positional_args", [])
            flag_args = manifest_data.get("flag_args", [])
            
            # Add positional args in order
            for arg_name in positional_args:
                if arg_name in final_params:
                    cmd.append(str(final_params[arg_name]))
            
            # Add flag args (--flag style, no value)
            for arg_name in flag_args:
                if final_params.get(arg_name):
                    cmd.append(f"--{arg_name.replace('_', '-')}")
            for arg_name, _b35_toks in (manifest_data.get("bool_flag_args") or {}).items():  # [B35 B8/P1] key exactly True -> its tokens
                if final_params.get(arg_name) is True:  # [B35 B8/P1]
                    cmd.extend(str(t) for t in _b35_toks)  # [B35 B8/P1]
        else:
            # Python scripts with named args (--key value)
            # Build reverse lookup from actions[0].args_map: param_name -> cli-arg
            # args_map is defined as {"cli-arg": "param_name"}, so reverse it.
            # Also merge top-level args_map if present (legacy placement).
            _param_to_cli = {}
            if manifest_data:
                for action in manifest_data.get("actions", []):
                    for cli_arg, param_name in action.get("args_map", {}).items():
                        _param_to_cli[param_name] = cli_arg
                # Also pick up any top-level args_map entries
                for cli_arg, param_name in manifest_data.get("args_map", {}).items():
                    _param_to_cli[param_name] = cli_arg

            # [S140b FIX] Strip internal-only params injected by WATCHER preflight
            # [S167] warm_start_* are not S114-S116 resume args — strip from CLI entirely.
            _INTERNAL_ONLY_PARAMS = {
                'warm_start_window', 'warm_start_offset',
                'warm_start_skip_min', 'warm_start_skip_max',
                'warm_start_session', 'warm_start_fwd_thresh',
                'warm_start_rev_thresh', 'warm_start_session_idx',
            }
            # [S172 RUN-4 ROUTE-A] WALL 2 -- narrow the strip ONLY under an
            # explicit operator pin (ruling §3). `warm_start_session` is not in
            # STEP1_EXPLICIT_PIN_KEYS, so the set difference leaves it stripped
            # unconditionally -- it has no CLI route and emitting it would kill
            # the dispatched step. Unpinned, this set is the original eight.
            if _step1_pin:
                _INTERNAL_ONLY_PARAMS = (
                    _INTERNAL_ONLY_PARAMS - STEP1_EXPLICIT_PIN_KEYS
                )

            _cli_params = {k: v for k, v in final_params.items()
                           if k not in _INTERNAL_ONLY_PARAMS}

            for key, value in _cli_params.items():
                # Use manifest-declared CLI arg name if available,
                # otherwise fall back to underscore->hyphen conversion.
                cli_key = _param_to_cli.get(key, key.replace("_", "-"))

                # [ITEM6 lane A] loop-scoped list encoding (plan §3.1a): one token per int
                if _loop is not None and key in _loop.list_keys and isinstance(value, list):
                    cmd.append(f"--{cli_key}")
                    cmd.extend(str(int(v)) for v in value)
                    continue

                # Boolean flag-only behavior
                if isinstance(value, bool):
                    if value:
                        cmd.append(f"--{cli_key}")
                    # If False, omit the flag entirely
                    continue

                # [S167] Skip None and empty string values
                if value is None or value == '':
                    continue

                cmd.extend([f"--{cli_key}", str(value)])

        # [S172 RUN-4 ROUTE-A] Provenance (ruling §3). Emitted ONLY on the
        # pinned path -- ABSENT, not null or empty, on every unpinned run, so
        # presence is positive evidence and absence is the pre-patch state.
        # The marker proves AUTHORITY; the argv above proves what that
        # authority requested. NO DECISION LOGIC CONSUMES THIS.
        if _step1_pin:
            logger.info(
                "[S172-PIN] step1_pin_source=%s keys=%s",
                STEP1_PIN_SOURCE_MARKER, ",".join(sorted(_step1_pin)),
            )

        streaming_kwargs = {}
        if step == 1 and getattr(self.config, "step1_manifest_pin", False):
            if final_params.get("lottery_file") != _p05_frozen.path:
                message = "STEP1_MANIFEST_PIN_INVALID: lottery_file must equal the frozen dataset path."
                logger.error("Step %d blocked before dispatch: %s", step, message)
                print(f"❌ {message}")
                return {"success": False, "error": message,
                        "blocked_by": "step1_manifest_pin_invalid"}
            cmd.append("--require-parent-manifest")
            streaming_kwargs["parent_frozen_dataset"] = _p05_frozen

        if _n1 is not None:  # [N1] point A: resolve offers and non-default keys against the built argv
            _n1.build_rows(step, default_params, final_params, params, cmd, manifest_data, _step1_pin)  # [N1]
        # [STEP1-SEARCH S6] A Step 1 run reached through WATCHER without its search id
        # refuses: the id must have reached argv (hop 1 manifest -> builder), carrying
        # exactly the open search's value. Checked on the built command, so a dropped
        # manifest declaration or args_map entry is caught here, before dispatch.
        if step == 1:
            _s1_want = final_params.get('step1_search_id') or ''
            _s1_got = None
            if '--step1-search-id' in cmd:
                _i = cmd.index('--step1-search-id')
                _s1_got = cmd[_i + 1] if _i + 1 < len(cmd) else None
            if not _s1_want or _s1_got != _s1_want:
                _msg = (f"STEP1_SEARCH_ID_NOT_ROUTED: the built Step 1 command carries "
                        f"--step1-search-id={_s1_got!r}, expected {_s1_want!r}. A Step 1 run "
                        f"through WATCHER must name its search; refused before dispatch.")
                logger.error("Step %d blocked before dispatch: %s", step, _msg)
                print(f"❌ {_msg}")
                return {"success": False, "error": _msg,
                        "blocked_by": "step1_search_id_not_routed"}

        _b35_pin_before = None  # [B35 B8/P1]
        if step == 2:  # [B35 B8/P1] refuse before dispatch unless the built command carries the pin (owner 2026-12-22 3:12 PM, 2.4)
            try:  # [B35 B8/P1]
                from agents import watcher_step2_pin as _b35  # [B35 B8/P1]
                _b35_ok = _b35.argv_carries_pin(cmd, cmd[1] if len(cmd) > 1 else None)  # [B35 B8/P1]
                _b35_pin_before = _b35.snapshot() if _b35_ok else None  # [B35 B8/P1]
            except Exception as _b35_e:  # [B35 B8/P1] the check could not run: refuse, fail closed
                logger.error("Step 2 pin check did not run: %s", _b35_e)  # [B35 B8/P1]
                _b35_ok = False  # [B35 B8/P1]
            if not _b35_ok:  # [B35 B8/P1]
                _msg = ("STEP2_PIN_NOT_ROUTED: the built Step 2 command does not carry "  # [B35 B8/P1]
                        "--step2-config-mode pin, or its launcher does not declare that flag. "  # [B35 B8/P1]
                        "A Step 2 run through WATCHER writes its pin; refused before dispatch.")  # [B35 B8/P1]
                logger.error("Step %d blocked before dispatch: %s (argv %s)", step, _msg, cmd)  # [B35 B8/P1]
                print(f"❌ {_msg}")  # [B35 B8/P1]
                return {"success": False, "error": _msg, "blocked_by": "step2_pin_not_routed"}  # [B35 B8/P1]
        if step == 2 and _b35_pin_before is None:  # [B210] only a pin that is truly absent counts as "no old pin"
            from utils.step2_config import pin_path_for
            _b210_pin = pin_path_for(_b35.CONFIG_FILE)
            try:
                _b210_err = _b210_pin.is_file() and "it is there, but its sha256 could not be taken"
                if not _b210_err:
                    with contextlib.suppress(FileNotFoundError):
                        os.stat(_b210_pin)
            except OSError as _b210_e:
                _b210_err = f"{type(_b210_e).__name__}: {_b210_e}"
            if _b210_err:
                _msg = (f"STEP2_OLD_PIN_UNREADABLE: the old Step 2 pin {_b210_pin} cannot be read ({_b210_err}), so a "
                        "new one could not be told from it; refused before dispatch.")
                logger.error("Step %d blocked before dispatch: %s", step, _msg)
                print(f"❌ {_msg}")
                return {"success": False, "error": _msg, "blocked_by": "step2_old_pin_unreadable"}
        if step == 5: self._step5_output_dir = final_params.get("output_dir")  # [W2 2026-11-27] for the why-report flag
        logger.info(f"EXEC CMD: {' '.join(cmd)}")
        try:
            # Run the script with live streaming (Team Beta approved)
            # [S95] Per-step timeout support
            _timeout_min = self.config.get_step_timeout_minutes(step)
            result = self._run_step_streaming(
                cmd,
                step,
                _timeout_min * 60,
                **streaming_kwargs,
            )
            if result.returncode != 0:
                logger.error(f"Step {step} failed with code {result.returncode}")
                logger.error(f"stderr: {result.stderr[:500]}")
                # [R1-4] _run_step_streaming merges stderr into stdout (stderr is ''), so the step's own
                # reason lived only in the log. Keep its error lines for the escalation text.
                _reason = step_reason_lines((result.stdout or '') + '\n' + (result.stderr or ''))
                for _rl in _reason:
                    logger.error(f"Step {step} reason: {_rl}")
                return _step1_stamp_pin_provenance(_w3_stamp({
                    "success": False,
                    "return_code": result.returncode,
                    "error": result.stderr[:500],
                    "reason_lines": _reason,
                }), _step1_pin, cmd)
            if step == 2:  # [B35 B8/P1] the new config and its pin must match, this one file only (owner 2.6)
                _b35_err = _b35.pair_error(_b35_pin_before)  # [B35 B8/P1]
                if _b35_err:  # [B35 B8/P1]
                    logger.error("Step %d failed after exit 0: %s", step, _b35_err)  # [B35 B8/P1]
                    print(f"❌ {_b35_err}")  # [B35 B8/P1]
                    return _step1_stamp_pin_provenance(_w3_stamp({"success": False, "error": _b35_err,  # [B35 B8/P1]
                                                                   "reason_lines": [_b35_err]}), _step1_pin, cmd)  # [B35 B8/P1]

            # POST-STEP CLEANUP (Team Beta Item C)
            self._run_post_step_cleanup(step)

            # Try to find and load results file
            results = self._find_results(step)
            if results:
                return _step1_stamp_pin_provenance(_w3_stamp(results), _step1_pin, cmd)

            # Return basic success
            return _step1_stamp_pin_provenance(_w3_stamp({
                "success": True,
                "return_code": 0,
                "stdout": result.stdout[:500]
            }), _step1_pin, cmd)

        except subprocess.TimeoutExpired:
            logger.error(f"Step {step} timed out after {_timeout_min} minutes")
            return _step1_stamp_pin_provenance(_w3_stamp({
                "success": False,
                "error": "Timeout"
            }), _step1_pin, cmd)
        except Exception as e:
            logger.error(f"Step {step} execution error: {e}")
            return _step1_stamp_pin_provenance(_w3_stamp({
                "success": False,
                "error": str(e)
            }), _step1_pin, cmd)

    def _find_results(self, step: int) -> Optional[Dict[str, Any]]:
        """Find and load results file for a step."""
        # Step-specific output files (check main directory first)
        step_files = {
            1: "optimal_window_config.json",
            2: "optimal_scorer_config.json",
            3: "full_scoring_results.json",
            4: "optimal_ml_config.json",
            5: "anti_overfit_results.json",
            6: "prediction_pool.json"
        }
        
        # First, check for step-specific file in main directory
        if step in step_files:
            main_file = Path(step_files[step])
            if main_file.exists():
                try:
                    with open(main_file) as f:
                        logger.debug(f"Loaded results from {main_file}")
                        return json.load(f)
                except Exception as e:
                    logger.warning(f"Could not load {main_file}: {e}")
        
        # Fallback: check results directory with patterns
        patterns = [
            f"step{step}_*.json",
            f"*_results.json",
            "results.json"
        ]
        results_path = Path(self.config.results_dir)
        if not results_path.exists():
            return None
        
        # Find most recent result file
        for pattern in patterns:
            files = sorted(results_path.glob(pattern), key=os.path.getmtime, reverse=True)
            if files:
                try:
                    with open(files[0]) as f:
                        return json.load(f)
                except Exception as e:
                    logger.warning(f"Could not load {files[0]}: {e}")
        return None

    # ════════════════════════════════════════════════════════════════════════
    # PIPELINE EXECUTION
    # ════════════════════════════════════════════════════════════════════════

    def _handle_training_health(self, health: Dict[str, Any]) -> str:
        """
        Post-Step-5 training health check with RETRY param-threading.
        
        Session 76: Maps check_training_health() result to pipeline action.
        Accepts pre-fetched health dict (caller caches -- no double call).
        
        Args:
            health: Result dict from check_training_health()
        
        Returns:
            "proceed" - continue to Step 6
            "retry"   - re-run Step 5 with modified params (caller handles)
            "skip"    - model skipped, continue to Step 6 anyway
        """
        action = health.get("action", "PROCEED")
        model_type = health.get("model_type", "unknown")
        severity = health.get("severity", "absent")
        issues = health.get("issues", [])
        _why_on_health(health, logger)  # [BENCHING] one notification per new flag_id (own sender, exit checked)
        
        # -- PROCEED / PROCEED_WITH_NOTE --
        if action in ("PROCEED", "PROCEED_WITH_NOTE"):
            if severity != "critical" and not (severity == "stale" and health.get("binding_run_id")):  # [W3]
                reset_skip_registry(model_type)
            if action == "PROCEED_WITH_NOTE":
                logger.warning(
                    "[WATCHER][HEALTH] Training health NOTE (%s): %s",
                    model_type, "; ".join(issues[:3])
                )
            else:
                logger.info("[WATCHER][HEALTH] Training health OK (%s) -- proceeding to Step 6", model_type)
            return "proceed"
        
        # -- SKIP_MODEL --
        if action == "SKIP_MODEL":
            consecutive = health.get("consecutive_critical", "?")
            logger.warning(
                "[WATCHER][HEALTH] Training health SKIP_MODEL (%s): %s consecutive critical -- skipping",
                model_type, consecutive
            )
            return "skip"
        
        # -- RETRY --
        if action == "RETRY":
            logger.warning(
                "[WATCHER][HEALTH] Training health CRITICAL (%s): %s -- requesting RETRY",
                model_type, "; ".join(issues[:3])
            )
            return "retry"
        
        # Unknown action -> proceed (best-effort)
        logger.warning("[WATCHER][HEALTH] Unknown health action: %s -- proceeding", action)
        return "proceed"


    # --- S81_PHASE7_POLICY_BOUNDS ---
    def _is_within_policy_bounds(self, param_name, proposed_value):
        """Validate LLM parameter proposal against policy bounds.
        
        Returns True if proposed value is within allowed range.
        Unknown parameters are rejected by default (whitelist approach).
        
        Chapter 14 Section 7.4 -- Session 81.
        """
        # None guard (Team Beta requirement)
        if proposed_value is None:
            return False

        td_config = {}
        if hasattr(self, 'config') and hasattr(self.config, 'get'):
            td_config = self.config.get('training_diagnostics', {})
        elif hasattr(self, 'policies'):
            td_config = self.policies.get('training_diagnostics', {})

        allowed_params = td_config.get('llm_adjustable_params', {
            'normalize_features': {'type': 'bool'},
            'nn_activation': {'type': 'enum', 'values': [0, 1, 2]},
            'learning_rate': {'type': 'float', 'min': 1e-6, 'max': 0.1},
            'dropout': {'type': 'float', 'min': 0.0, 'max': 0.5},
            'n_estimators': {'type': 'int', 'min': 50, 'max': 2000},
            'max_depth': {'type': 'int', 'min': 3, 'max': 15},
        })

        if param_name not in allowed_params:
            return False

        bounds = allowed_params[param_name]
        if bounds.get('type') == 'bool':
            return proposed_value in (0, 1, True, False)
        if bounds.get('type') == 'enum':
            return proposed_value in bounds.get('values', [])
        if 'min' in bounds and proposed_value < bounds['min']:
            return False
        if 'max' in bounds and proposed_value > bounds['max']:
            return False
        return True
    # --- S81_PHASE7_POLICY_BOUNDS_END ---

    def _build_retry_params(self, health: Dict[str, Any], original_params: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Build modified Step 5 params for retry based on diagnostics.
        Session 76: Uses get_retry_params_suggestions() from training_health_check.
        Accepts pre-fetched health dict (same instance as _handle_training_health).
        """
        suggestions = get_retry_params_suggestions(health)
        
        retry_params = dict(original_params or {})
        _n1 = getattr(self, '_n1_record', None)  # [N1] point R: retry offers, held in memory only
        if _n1 is not None:  # [N1]
            _n1.begin_retry(5)  # [N1]
        
        # Apply suggestions to retry params
        if suggestions.get("model_type"):
            retry_params["model_type"] = suggestions["model_type"]
            logger.info("[WATCHER][RETRY] Switching model_type to %s", suggestions["model_type"])
        
        # [R1-5(c) 2026-12-05] A retry changes only a setting the graded family uses. dropout, LeakyReLU
        # and feature normalization are neural-net settings (the tree families do not read them), so they
        # change only when the graded model (health['model_type'], the compare-models winner under
        # grading_rules fixed) is neural_net. Run 1 raised dropout for a catboost winner.
        _graded_family = health.get("model_type", "unknown")
        _nn_ok = _graded_family == "neural_net"
        self._last_retry_not_changed = []

        def _nn_only(name, reason):
            if _nn_ok:
                return True
            self._last_retry_not_changed.append(
                f"{name} ({reason}): not changed, {_graded_family} does not use it (neural-net setting)")
            logger.info("[WATCHER][RETRY] Not changing %s: graded model %s does not use it (neural-net only)",
                        name, _graded_family)
            return False

        if suggestions.get("increase_regularization") and _nn_only("dropout", "overfitting"):
            current = retry_params.get("dropout", 0.3)
            retry_params["dropout"] = min(current + 0.1, 0.7)
            logger.info("[WATCHER][RETRY] Increasing dropout to %.2f", retry_params["dropout"])

        if suggestions.get("normalize_features") and _nn_only("normalize_features", "gradient/scaling"):
            retry_params["normalize_features"] = True
            logger.info("[WATCHER][RETRY] Enabling feature normalization")

        if suggestions.get("use_leaky_relu") and _nn_only("use_leaky_relu", "dead neurons"):
            retry_params["use_leaky_relu"] = True
            logger.info("[WATCHER][RETRY] Enabling LeakyReLU activation")
        
        logger.info("[WATCHER][RETRY] Modified params: %s", {k: v for k, v in retry_params.items() if k != "reason"})
        if _n1 is not None:  # [N1]
            _n1.offer_health(suggestions, retry_params)  # [N1]

        # --- S81_PHASE7_LLM_REFINEMENT ---
        # Phase 7: LLM diagnostics refinement (Session 81)
        # Step gate enforced by calling context (Step 5 retry path only).
        # Defense-in-depth gate: health.get('action') == 'RETRY'.
        # LLM proposals are advisory -- each value clamped via policy bounds.
        # Lifecycle: opportunistic session() -- skip if LLM unavailable.
        # Step gate: _build_retry_params() is only called from the Step 5
        # RETRY path in run_pipeline() (line ~1849). The calling context
        # enforces step==5 + health_action=='retry'. We gate on the health
        # dict action value as defense-in-depth.
        # [R1-7 2026-12-05] --no-llm (config.use_llm False, main()) covers this call too: run 1 ran with
        # --no-llm and still started the LLM server here on each Step 5 retry.
        _use_llm = bool(getattr(getattr(self, 'config', None), 'use_llm', True))
        if not _use_llm and health.get('action') == 'RETRY':
            logger.info('[WATCHER][LLM_DIAG] skipped: LLM disabled (--no-llm); retry uses the health '
                        'check suggestions only')
        if (LLM_DIAGNOSTICS_AVAILABLE
                and _use_llm
                and health.get('action') == 'RETRY'):
            try:
                _llm_analysis = None
                _diag_path = 'diagnostics_outputs/training_diagnostics.json'
                _tier_path = 'diagnostics_outputs/tier_comparison.json'

                if os.path.isfile(_diag_path):
                    # Opportunistic lifecycle: use session() if available
                    _lifecycle = getattr(self, 'llm_lifecycle', None)
                    if _lifecycle and hasattr(_lifecycle, 'session'):
                        try:
                            with _lifecycle.session():
                                _llm_analysis = request_llm_diagnostics_analysis(
                                    diagnostics_path=_diag_path,
                                    tier_comparison_path=(
                                        _tier_path if os.path.isfile(_tier_path) else None
                                    ),
                                    timeout=120,
                                )
                        except Exception as _sess_err:
                            logger.warning(
                                '[WATCHER][LLM_DIAG] Lifecycle session failed: %s',
                                _sess_err,
                            )
                    else:
                        # No lifecycle manager -- call directly (server may be up)
                        _llm_analysis = request_llm_diagnostics_analysis(
                            diagnostics_path=_diag_path,
                            tier_comparison_path=(
                                _tier_path if os.path.isfile(_tier_path) else None
                            ),
                            timeout=120,
                        )

                # Apply proposals with clamp -- flat values only
                if _llm_analysis and hasattr(_llm_analysis, 'parameter_proposals'):
                    if not hasattr(self, '_is_within_policy_bounds'):
                        logger.warning(
                            '[WATCHER][LLM_DIAG] _is_within_policy_bounds missing -- skipping all proposals'
                        )
                    else:
                        # [S179][TRUTHFULNESS] `Applied` may not be emitted here.
                        # This loop runs at POLICY-validation time. The value is
                        # then filtered again in run_step(), which merges retry
                        # params only if the step manifest DECLARES them in
                        # `default_params` (the step-scoped executable-interface
                        # boundary Team Beta ruled CORRECT -- passing policy
                        # bounds does not authorise bypassing the step's
                        # parameter interface). So policy acceptance alone does
                        # not mean the value reaches the dispatched script.
                        #
                        # Resolve that same declared interface -- same manifest,
                        # same `default_params` key set, same path resolution as
                        # run_step() -- so the report states the real outcome
                        # instead of asserting one. Nothing about the filter, the
                        # manifest or the retry payload is changed here; this is
                        # a reporting repair only.
                        _step_declared = None   # None => interface UNKNOWN
                        _step_manifest = STEP_MANIFESTS.get(5)
                        try:
                            _mdir = getattr(
                                getattr(self, 'config', None), 'manifests_dir', None
                            )
                            if _step_manifest and _mdir:
                                _mpath = os.path.join(_mdir, _step_manifest)
                                if os.path.isfile(_mpath):
                                    with open(_mpath) as _mf:
                                        _step_declared = set(
                                            (json.load(_mf).get('default_params') or {}).keys()
                                        )
                        except Exception as _iface_err:
                            # Fail truthful, not optimistic: an unreadable
                            # interface means the outcome is unknown, and the
                            # report below says so rather than claiming either.
                            logger.warning(
                                '[WATCHER][LLM_DIAG] Step-5 parameter interface '
                                'unreadable (%s) -- proposal outcome reported as unknown',
                                _iface_err,
                            )

                        if _n1 is not None:  # [N1] offers recorded before the loop applies them
                            _n1.offer_llm(_llm_analysis.parameter_proposals, self._is_within_policy_bounds, _step_declared)  # [N1]
                        for _prop in _llm_analysis.parameter_proposals:
                            _pname = _prop.parameter
                            _pval = _prop.proposed_value
                            if self._is_within_policy_bounds(_pname, _pval):
                                # Behaviour unchanged: the value is still offered
                                # to the retry. run_step() decides whether it
                                # survives the step boundary.
                                retry_params[_pname] = _pval
                                if _step_declared is None:
                                    logger.info(
                                        '[WATCHER][LLM_DIAG] status=policy_valid: %s = %s '
                                        '-- proposal valid; Step-5 parameter interface could '
                                        'not be read, so application is NOT confirmed (%s)',
                                        _pname, _pval, _prop.rationale[:80],
                                    )
                                elif _pname in _step_declared:
                                    logger.info(
                                        '[WATCHER][LLM_DIAG] status=policy_valid_step_declared: '
                                        '%s = %s -- proposal valid and declared by the Step-5 '
                                        'parameter interface; passed to the retry dispatch (%s)',
                                        _pname, _pval, _prop.rationale[:80],
                                    )
                                else:
                                    logger.info(
                                        '[WATCHER][LLM_DIAG] status=validated_not_applied: '
                                        '%s = %s -- proposal valid, not applied: rejected by '
                                        'the Step-5 executable parameter interface (not '
                                        'declared in %s default_params). Retry continues with '
                                        'the existing effective value. (%s)',
                                        _pname, _pval, _step_manifest, _prop.rationale[:80],
                                    )
                            else:
                                logger.warning(
                                    '[WATCHER][LLM_DIAG] REJECTED (bounds): %s = %s',
                                    _pname, _pval,
                                )
                        if _n1 is not None:  # [N1] the proposal loop finished
                            _n1.llm_done()  # [N1]

                        logger.info(
                            '[WATCHER][LLM_DIAG] focus=%s confidence=%.2f',
                            _llm_analysis.focus_area.value,
                            _llm_analysis.root_cause_confidence,
                        )

            except Exception as _llm_err:
                logger.warning(
                    '[WATCHER][LLM_DIAG] Refinement failed (non-fatal): %s',
                    _llm_err,
                )
        # --- S81_PHASE7_LLM_REFINEMENT_END ---

        self._last_retry_changed = self._retry_change_summary(original_params, retry_params)  # [R1-4]
        return retry_params

    def _step_declared_defaults(self, step: int) -> Optional[Dict[str, Any]]:
        """The step manifest's default_params (its keys are what run_step passes on); None = unreadable."""
        try:
            _mname = STEP_MANIFESTS.get(step)
            _mdir = getattr(getattr(self, 'config', None), 'manifests_dir', None)
            if _mname and _mdir and os.path.isfile(os.path.join(_mdir, _mname)):
                with open(os.path.join(_mdir, _mname)) as _mf:
                    return dict(json.load(_mf).get('default_params') or {})
        except Exception:
            pass
        return None

    def _retry_change_summary(self, original_params: Optional[Dict[str, Any]],
                              retry_params: Dict[str, Any]) -> str:
        """[R1-4] Plain text: which settings the Step 5 retry changes, and whether each reaches Step 5.

        run_step passes on only the keys Step 5's manifest declares; any other key is dropped there,
        so a change to it does not reach the step (run 1: dropout)."""
        orig = dict(original_params or {})
        diffs = {k: (orig.get(k), v) for k, v in retry_params.items() if k not in orig or orig[k] != v}
        defaults = self._step_declared_defaults(5)
        declared = set(defaults) if defaults is not None else None
        # --compare-models trains all four families whatever model_type says
        # (meta_prediction_optimizer_anti_overfit.py _s88_run_compare_models model_list)
        compare_on = bool(retry_params.get('compare_models', (defaults or {}).get('compare_models', False)))
        reach, dropped, no_effect = [], [], []
        for k, (old, new) in sorted(diffs.items()):
            item = f"{k} {(repr(old) if k in orig else '(unset)')} -> {new!r}"
            if declared is not None and k in declared:
                (no_effect if (k == 'model_type' and compare_on) else reach).append(item)
            else:
                dropped.append(item)
        parts = []
        if reach:
            parts.append("passed to Step 5: " + ", ".join(reach))
        if no_effect:
            parts.append("passed to Step 5 but no effect (compare-models trains all four families): "
                         + ", ".join(no_effect))
        if dropped:
            parts.append(("NOT passed to Step 5 (not declared in its manifest): " if declared is not None
                          else "Step 5 interface unreadable, not confirmed: ") + ", ".join(dropped))
        parts += list(getattr(self, '_last_retry_not_changed', None) or [])
        if not reach:
            parts.append("no setting Step 5 reads changed; Step 5 re-runs with the same settings")
        return "; ".join(parts)

    def _health_why(self, health: Dict[str, Any], results: Optional[Dict[str, Any]] = None,
                    retries_off: bool = False) -> List[str]:
        """[R1-4] Plain lines for a Step 5 health text: the step's own result, the graded model, the
        health check's own issue texts, and what the early-stop number means.
        retries_off [s109m]: WATCHER's retry count is 0, so an action RETRY is not acted on."""
        h = health or {}
        rid = (results or {}).get("step5_run_id")
        lines = [f"Step 5 itself finished (exit 0){' run id ' + str(rid) if rid else ''}; the WATCHER "
                 f"training health check graded model {h.get('model_type', 'unknown')} "
                 f"(source {h.get('report_source', 'canonical')}, grading rules "
                 f"{h.get('grading_rules', 'legacy')}): {h.get('severity', 'unknown')}, action "
                 f"{h.get('action', '?')}"
                 + (" (WATCHER retries are off)" if retries_off and h.get('action') == "RETRY" else "")]
        m = h.get("metrics") or {}
        if isinstance(m, dict) and m.get("rounds_captured") is not None and m.get("best_round") is not None:
            r = m.get("early_stop_ratio")
            lines.append(f"best held-out round {m.get('best_round')} of {m.get('rounds_captured')} "
                         f"captured ({m.get('best_round_key', 'best_round')}); early-stop ratio "
                         + (f"{r:.2f}" if isinstance(r, (int, float)) else str(m.get('early_stop_note'))))
        lines += [f"health check: {i}" for i in (h.get("issues") or [])[:4]]
        return lines

    def _step_pass_message(self, step: int, end_step: int, results: Optional[Dict[str, Any]] = None,
                           health: Optional[Dict[str, Any]] = None, reasoning: Optional[str] = None) -> str:
        """[R1-4] Short text for a passed step."""
        if step >= min(end_step, 6):
            nxt = f"this run's last step (end step {end_step}); pipeline finished"
        else:
            nxt = f"starting Step {step + 1}: {STEP_NAMES.get(step + 1, 'Unknown')}"
        why = (self._health_why(health, results) if health is not None
               else [f"step finished; WATCHER evaluation: proceed ({(reasoning or 'no reason given')[:300]})"])
        return build_step_message("OK" if health is None or health.get("action") == "PROCEED" else "NOTE",
                                  step, why, changed="nothing", next_action=nxt)

    def _get_max_training_retries(self) -> int:
        """
        Read max_retries from watcher_policies.json (centralized).
        Session 76: Single source of truth for training retry limit.
        Path: training_diagnostics.severity_thresholds.critical.max_retries
        """
        try:
            if os.path.isfile("watcher_policies.json"):
                with open("watcher_policies.json") as pf:
                    policies = json.load(pf)
                td = policies.get("training_diagnostics", {})
                st = td.get("severity_thresholds", {}).get("critical", {})
                return st.get("max_retries", 2)
        except Exception as e:
            logger.debug("Could not read max_training_retries from policy: %s", e)
        return 2

    def _invalidate_step_freshness(self, step: int) -> None:
        """
        Invalidate freshness for a step so it re-executes on next run_step() call.
        
        Bug A fix (S93): When health check requests RETRY, the existing output is
        'fresh' but unhealthy. Touch the primary input to make output appear stale,
        forcing run_step() to actually re-execute instead of skipping.
        
        Strategy: Touch the first required input to current time.
        This makes check_output_freshness() return (False, "STALE: ...").
        """
        try:
            required_inputs, primary_output = get_step_io_from_manifest(step)
            if required_inputs and os.path.exists(required_inputs[0]):
                target = required_inputs[0]
                old_mtime = os.path.getmtime(target)
                os.utime(target, None)  # Touch to current time
                new_mtime = os.path.getmtime(target)
                logger.info(
                    "[S93][BUG-A] Invalidated freshness for Step %d: "
                    "touched %s (mtime %.0f -> %.0f)",
                    step, target, old_mtime, new_mtime
                )
            else:
                logger.warning(
                    "[S93][BUG-A] Could not invalidate freshness: "
                    "no inputs found for Step %d", step
                )
        except Exception as e:
            logger.warning(
                "[S93][BUG-A] Freshness invalidation failed (non-fatal): %s", e
            )

    def _hand_down_rig_profile(self, env, step):
        """[s42a O-6] Owner ruling 2026-12-01 (OWNER_RULING_o6_automatic_20261201.txt):
        "WATCHER hands its own rig addresses down to Steps 2 and 3, so they always match."

        Sets env["TFM_RIG_PROFILE"] to the NAME of the profile this process froze
        (e.g. "proxmox", never "default"), so the Step 2-3 child resolves that profile
        (step23_endpoints.py) even if rig_profiles_config.json's default_profile is
        edited after the freeze. Overrides any value inherited from WATCHER's own
        environment, including the opt-out "config": under WATCHER the frozen set wins.
        Resolver owner, so the non-counting peek (same reason as _ensure_execution_set).
        No frozen set: env is left as is (the child then follows the map default
        itself, or stops if it cannot resolve one). Returns the name handed down, or None.
        [s45f H1] Also sets env["TFM_RIG_SET_ID"] to the frozen set's id
        (step23_endpoints.handdown_set_id), so a child that resolves a different set
        (an endpoint edited after the freeze) refuses (rc 2) instead of reaching it.
        """
        try:
            from execution_set import _peek_execution_set
            xs = _peek_execution_set()
        except ImportError:
            xs = None
        if xs is None:
            logger.warning("[s42a O-6] Step %d: no frozen execution set to hand down; "
                           "the child resolves the rig profile itself", step)
            return None
        prev = env.get("TFM_RIG_PROFILE")
        if prev and prev != xs.rig_profile:
            logger.warning("[s42a O-6] Step %d: TFM_RIG_PROFILE=%r in WATCHER's environment "
                           "replaced by the frozen set's profile %r", step, prev, xs.rig_profile)
        env["TFM_RIG_PROFILE"] = xs.rig_profile
        env.pop("TFM_EXECUTION_SET_NODES", None)
        env.pop("TFM_RIG_SET_ID", None)  # [s45f H1] never pass on a stale inherited id
        try:
            from step23_endpoints import handdown_set_id
            env["TFM_RIG_SET_ID"] = handdown_set_id(xs)
            if xs.partial:
                env["TFM_EXECUTION_SET_NODES"] = ",".join(xs.node_ids())
        except Exception as e:  # the child cannot resolve without step23_endpoints either
            logger.error("[s45f H1] Step %d: set id not handed down (%s: %s); the child "
                         "checks the profile name only", step, type(e).__name__, e)
        logger.info("[s42a O-6] Step %d child: TFM_RIG_PROFILE=%s TFM_RIG_SET_ID=%s "
                    "(frozen set %s)", step, xs.rig_profile,
                    env.get("TFM_RIG_SET_ID", "<none>"), xs.set_id())
        return xs.rig_profile

    def _run_step_streaming(self, cmd, step, timeout_seconds, *, parent_frozen_dataset=None):
        """
        Run command with live output streaming.
        Adapted from complete_whitepaper_workflow_with_meta_optimizer.py
        
        Team Beta amendments applied:
        - PYTHONUNBUFFERED=1 for Python scripts
        - Token-aware progress parsing (not generic regex)
        - Atomic progress file writes
        - Process group kill on timeout
        """
        import re
        
        # Environment with unbuffered Python output
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        if parent_frozen_dataset is not None:
            env["TFM_STEP1_PARENT_MANIFEST_SHA256"] = parent_frozen_dataset.manifest_sha256
            env["TFM_STEP1_PARENT_FROZEN_DATASET"] = json.dumps(parent_frozen_dataset.to_provenance())
        if step in (2, 3):  # [s42a O-6] hand the frozen set's rig profile down to Steps 2-3
            self._hand_down_rig_profile(env, step)
        
        # [ITEM6 lane A] loop child journal (plan §3.7b): durable intent before Popen, identity after
        _lh = getattr(self, "_loop_ctx", None)
        _lk = _lh.intent(step, cmd) if _lh is not None else None
        # Start process in new session for clean group kill
        _n1 = getattr(self, '_n1_record', None)  # [N1] rows are written at child start
        if _n1 is not None:  # [N1]
            try:
                _n1.arm_launch(step)  # [N1] a Popen that raises leaves the rows launch_failed
            except Exception as _ne:  # [ITEM7 U3] gate launch: intent row not durable -> no child
                if _lh is not None:
                    _lh.launch_failed(_lk, getattr(_ne, "code", type(_ne).__name__))
                    if hasattr(_lh, "refuse"):
                        _lh.refuse(getattr(_ne, "code", "N1_GATE_INTENT_FAILED"), str(_ne))
                raise
        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                stdin=subprocess.DEVNULL,
                env=env,
                start_new_session=True
            )
        except Exception as _le:
            if _lh is not None:
                _lh.launch_failed(_lk, type(_le).__name__)
            raise
        if _lh is not None:
            _lh.started(_lk, process.pid)
        if _n1 is not None:  # [N1]
            _n1.launched(step, process.pid)  # [N1]

        # Guard against None stdout (Team Beta recommendation A)
        if process.stdout is None:
            raise RuntimeError("Process stdout not available")
        
        output_lines = []
        start_time = time.time()
        step_name = STEP_NAMES.get(step, f"Step {step}")
        
        # Token-aware progress patterns (Team Beta: not generic regex)
        PROGRESS_PATTERNS = [
            # Window optimizer: [5/50] or [Trial 5/50]
            re.compile(r'\[(?:Trial\s*)?(\d+)/(\d+)\]'),
            # Iteration format: --- Iteration 5/50 ---
            re.compile(r'Iteration\s+(\d+)/(\d+)'),
            # Coordinator jobs: Job 5/34 or similar
            re.compile(r'Job\s+(\d+)/(\d+)'),
        ]
        
        current_progress = {"current": 0, "total": 0}
        
        # Write initial progress (Team Beta recommendation B)
        self._write_progress_atomic(step, step_name, current_progress, 0.0)
        
        # [S145] timeout_seconds=0 means disabled — treat as infinite
        if timeout_seconds <= 0:
            timeout_seconds = float('inf')

        try:
            while True:
                # Check timeout
                elapsed = time.time() - start_time
                if elapsed > timeout_seconds:
                    # Kill entire process group
                    try:
                        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                        time.sleep(1)
                        if process.poll() is None:
                            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    raise subprocess.TimeoutExpired(cmd, timeout_seconds)
                
                output = process.stdout.readline()
                if output == '' and process.poll() is not None:
                    break
                if output:
                    line = output.strip()
                    print(line)  # Stream to terminal
                    output_lines.append(output)
                    
                    # Token-aware progress parsing
                    for pattern in PROGRESS_PATTERNS:
                        match = pattern.search(line)
                        if match:
                            groups = match.groups()
                            if len(groups) >= 2:
                                current_progress["current"] = int(groups[0])
                                current_progress["total"] = int(groups[1])
                                self._write_progress_atomic(step, step_name, current_progress, elapsed)
                            break
            
            # Final progress update
            self._write_progress_atomic(step, step_name, current_progress, 
                                        time.time() - start_time, finished=True)
            if _lh is not None:
                _lh.ended(_lk, process.returncode)
            
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=process.returncode,
                stdout=''.join(output_lines),
                stderr=''
            )
            
        except subprocess.TimeoutExpired:
            raise
        except Exception as e:
            logger.error(f"Streaming execution error: {e}")
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            except:
                pass
            raise

    def _write_progress_atomic(self, step, step_name, progress, elapsed, finished=False):
        """Atomic write to progress file (Team Beta: avoid partial JSON reads)."""
        progress_data = {
            "step": step,
            "step_name": step_name,
            "jobs_completed": progress.get("current", 0),
            "total_jobs": progress.get("total", 0),
            "elapsed_seconds": elapsed,
            "finished": finished,
            "timestamp": time.time()
        }
        
        # [ITEM6 lane A] WatcherConfig.progress_file, default the fixed path used before
        progress_file = getattr(self.config, "progress_file", "/tmp/cluster_progress.json")
        temp_file = f"{progress_file}.tmp.{os.getpid()}"
        
        try:
            with open(temp_file, 'w') as f:
                json.dump(progress_data, f)
            os.rename(temp_file, progress_file)  # Atomic on POSIX
        except Exception as e:
            logger.debug(f"Progress file write failed: {e}")


    # ---- [B109] loop-back ---------------------------------------------------
    def _loopback_stop(self) -> Optional[str]:
        """Why WATCHER is stopping (the same two conditions as run_pipeline's loop), or None."""
        if not self._pipeline_running:
            return "stopped by a shutdown request"
        if configured_halt():
            halt = probe_halt(self.kill_switch.halt_file_path)
            if halt.blocked:
                logger.warning("[B109] %s", halt.message)
                return "stopped by the halt file" if halt.present else LOOPBACK_SAFETY_STOP
        if os.path.exists(self.kill_switch.halt_file_path):
            return "stopped by the halt file"
        return None if check_safety() else LOOPBACK_SAFETY_STOP

    def _loopback_refuse_if_stopped(self):
        stop = self._loopback_stop()
        if stop:
            raise LoopbackStopped(f"{stop}; no search was closed or opened, the next start from Step 1 "
                                  f"takes this window up")

    def _loopback_selected(self, params):
        """The Step 1 search this run would use (the selection run_step makes)."""
        from database_system import DistributedPRNGDatabase
        final = _step1_cli_final_params(self, params, None)
        return DistributedPRNGDatabase().select_step1_search(
            final.get("prng_type", "java_lcg"),
            test_both_modes=bool(final.get("test_both_modes", False)))

    def _loopback_other_running(self, window) -> Optional[str]:
        """The name (`pid:start time`) of another WATCHER that has this window and whose run still lasts, or
        None. A process that exists but whose run has ended is idle: it has let its window go."""
        pid = window["watcher"].partition(":")[0]
        pid = pid if pid != str(os.getpid()) and window["watcher"] == _loopback_process(pid) else None
        if pid and _loopback_run_ended(self.config.log_file, window["watcher"]):
            logger.warning("[B109] WATCHER process %s still exists, but its run has ended: it no longer has "
                           "its window", pid)
            return None
        return pid and window["watcher"]

    def _loopback_claim(self, window, name):
        """(owner, window): the other WATCHER that has the window and whose run lasts, or None. `name`: a
        person's --take-over-window. Only if that is still the owner is the window taken, by a note under
        this process's name, and there is no owner any more. Two starts with the same name: one gets it."""
        def holder(w):  # of a failed window: the process that deals with it
            return self._loopback_other_running(w if "end_step" in w else {"watcher": w.get("handler", "")})
        owner = holder(window)
        if name is not None and not owner:
            logger.warning("[B109] --take-over-window %s: no other running WATCHER has the window of search "
                           "%s, so there is nothing to take over", name, self._step1_search_id)
        if not owner or name is None:
            return owner, window
        try:
            with _loopback_one_take_over(self.config.log_file):
                window = unfinished_loopback(self.config.log_file, self._step1_search_id)  # as it is now
                owner = window and holder(window)
                if owner and owner == name:
                    if "end_step" in window:
                        self._loopback_take_over(window)
                    else:  # a failed window stays failed
                        self._loopback_note_failed(window)
                    return None, unfinished_loopback(self.config.log_file, self._step1_search_id)
        except (OSError, LoopbackError) as e:
            logger.error("[B109] the window was not taken from %s: %s: %s", name, type(e).__name__, e)
            return name, window
        return owner, window

    def _loopback_take_over(self, window):
        """The note again under this process's name: from now on this run's lines settle the window."""
        if window["watcher"] != self._lb_writer:
            self._log_window("window_started", 1, None, {
                **window, "why": f"taken over from WATCHER process {window['watcher']}",
                "watcher": self._lb_writer, "taken_over_from": window["watcher"]})

    def _loopback_leave_open(self, window, why, step3_counted):
        """This run goes on but must not settle the window: the note again, with an owner that is no
        process. The next start from Step 1 judges the window."""
        logger.warning("[B109] this run does not settle the window of search %s, the next start from "
                       "Step 1 judges it: %s", self._step1_search_id, why)
        self._log_window("window_started", 1, None, {
            **window, "why": f"left open by a run that went on with it: {why}",
            "watcher": f"{self._lb_writer}:left open", "taken_over_from": window["watcher"],
            "step3_counted": step3_counted or window.get("step3_counted", False),
            "step3_skipped": False})  # of this run only
        self._step1_search_id = None

    def _loopback_note_failed(self, window):
        """A failed window's note again under this process's name: this process deals with it now."""
        self._log_window("window_failed", 1, None, {k: v for k, v in window.items() if k != "handler"})

    def _loopback_short(self, window, steps, policy) -> Optional[Dict[str, Any]]:
        """The window's loop-back trigger if its own survivors are too few at one of `steps` (1, 3),
        None if they are enough. Raises if they cannot be counted."""
        from types import SimpleNamespace
        for step in steps:
            trigger = self._loopback_trigger(
                step, {"skipped": window.get("step3_skipped")}, SimpleNamespace(recommended_action="proceed"),
                {"policy": policy, "search_id": window["search_id"], "window_seed": window.get("window_seed"),
                 "any_chunk": window.get("any_chunk", False),
                 "before_generation_id": window["before_generation_id"]})
            if trigger:
                return trigger
        return None

    def _loopback_why_short(self, window, steps, policy) -> Optional[str]:
        """Why a run that goes on with this window must not settle it, or None."""
        try:
            trigger = self._loopback_short(window, steps, policy)
            return trigger and trigger["why"]
        except Exception as e:
            return f"its own survivors could not be counted: {type(e).__name__}: {e}"

    def _loopback_continue(self, start_step, params, policy, take_over) -> Optional[Dict[str, Any]]:
        """A run that starts after Step 1 goes on with a window whose WATCHER is gone: it takes the
        note over, so that its own steps settle it, and returns the window. Too few own survivors, or
        not countable: the window is left open, the run goes on all the same, and the next start from
        Step 1 judges it. `take_over`: a person's --take-over-window, the only way to take a window
        from a WATCHER whose run still lasts: from the one it names. Another one has it, or that cannot
        be looked up: refused."""
        looked = False
        try:
            sel = self._loopback_selected(params)
            window = sel.search and unfinished_loopback(self.config.log_file, sel.search.search_id)
            looked = True
            if window and "end_step" in window and start_step > min(window["end_step"], 5):
                pid = None if take_over is None else self._loopback_other_running(window)
                if pid:  # a take-over that would lift nothing: no step runs
                    self._step1_search_id = sel.search.search_id
                    return self._loopback_refuse_start(pid, window, start_step=start_step, asked=take_over)
                starts = loopback_valid_starts(window)
                logger.warning("[B109] this run starts at Step %d, after the last step of the window of "
                               "search %s: it does not settle that window and does not lift its block. "
                               "Starts that do: Step 1%s", start_step, sel.search.search_id,
                               f", or --start-step {starts}" if starts else "")
            elif window and take_over is not None:
                self._step1_search_id = sel.search.search_id
                owner, window = self._loopback_claim(window, take_over)
                if owner:
                    return self._loopback_refuse_start(owner, window, asked=take_over)
                self._step1_search_id = None  # of a failed window: only a start from Step 1 deals with it
            if not window or start_step > min(window.get("end_step", 0), 5):
                return None
            pid = self._loopback_other_running(window)
            if pid:
                logger.warning("[B109] WATCHER process %s still has this window, not taken over", pid)
                return None
            gen = read_current_generation()
            unpublished = window["before_generation_id"] == (gen and gen["sidecar"]["generation_id"])
            short = None if unpublished else self._loopback_why_short(
                window, (1, 3) if start_step > 3 else (1,), policy)
            if short:
                self._step1_search_id = sel.search.search_id
                # a Step 3 that was skipped proceeded too: only a file with every own seed is this window's
                step3 = start_step > 3 and 3 in window["passed_steps"] and own_seeds_scored()[0]
                self._loopback_leave_open(window, short, step3)
                return None
            self._step1_search_id = sel.search.search_id
            self._loopback_take_over(window)
            if unpublished:  # this run has older survivors: neither its pass nor its halt settles anything
                self._step1_search_id = None
                return None
            return window
        except Exception as e:
            self._step1_search_id = None
            logger.error("[B109] the window was not taken over, the next start from Step 1 judges it: "
                         "%s: %s", type(e).__name__, e)
            if take_over is not None and not looked:  # a person asked for a take-over: no silent run without it
                return self._loopback_refuse_start(None, None, asked=take_over, unread=f"{type(e).__name__}: {e}")
            return None

    def _loopback_hand_check(self, step, window, policy) -> Optional[Dict[str, Any]]:
        """In a run that took a window over, before the proceed line of Step 3 and of the step that
        settles the window: its own survivors are counted as in the run that began it."""
        if step not in (3, min(window["end_step"], 5)):
            return window
        short = self._loopback_why_short(window, (1, 3) if step >= 3 else (1,), policy)
        if short:
            self._loopback_leave_open(window, short, step >= 3 and not window.get("step3_skipped"))
        return None if short else window

    def _loopback_settled_by_hand(self, window, policy) -> bool:
        """A failed window after which Step 5 passed with the switch off: settled here if the search's current
        generation has enough own survivors, all counted now. If not, it stays a failed window."""
        if not window.pop("step5_passed", False):
            return False
        short = self._loopback_why_short({"search_id": window["search_id"], "before_generation_id": None,
                                          "any_chunk": True}, (3,), policy)
        if short:
            logger.warning("[B109] Step 5 passed after the window of search %s failed, but that does not "
                           "settle it: %s", window["search_id"], short)
            return False
        self._log_window("window_settled", 5, None, {
            "why": f"Step 5 passed after this window failed ({window['why']}), in a run that names no writer "
                   "(switch off), and the search's current generation has enough own survivors"})
        return True

    def _loopback_late_start(self) -> Dict[str, Any]:
        """For a run that starts after Step 1: the survivors it works on, to judge its Step 5 pass by."""
        try:
            gen = read_current_generation()
            return {"generation_id": gen and gen["sidecar"]["generation_id"], "model_before": None}
        except Exception as e:
            logger.error("[B109] current generation unreadable, a pass of this run is not recorded: %s", e)
            return {"generation_id": None, "model_before": None}

    def _loopback_late_pass(self, step, results, decision, params, policy, late):
        """Step 5 passed in a run that started after Step 1: the same record as in a run from Step 1, if the
        run worked on survivors of the selected search, enough of them its own, and no other running WATCHER
        has the window. Otherwise nothing is recorded and the run goes on."""
        search_id = None
        try:
            sel = self._loopback_selected(params)
            search_id = sel.search and sel.search.search_id
            window = search_id and unfinished_loopback(self.config.log_file, search_id)
            gen = read_current_generation()
            now = gen and gen["sidecar"]["generation_id"]
            if not search_id or now is None:
                why = "there is no search or no survivor generation"
            elif window and self._loopback_claim(window, None)[0]:
                why = "another running WATCHER has the window"
            elif now != late["generation_id"] or (window and window.get("before_generation_id") == now):
                why = "it worked on older survivors than the window's"
            else:
                why = self._loopback_why_short({"search_id": search_id, "before_generation_id": None,
                                                "any_chunk": True}, (3,), policy)
        except Exception as e:
            why = f"{type(e).__name__}: {e}"
        if why:
            logger.info("[B109] this Step 5 pass is not recorded for search %s: %s", search_id, why)
        else:
            self._loopback_record_pass(step, results, decision, late["model_before"], search_id)

    def _loopback_record_pass(self, step, results, decision, model_before, search_id, *, verify_scores=False):
        """This window passed: a new count (the rule of loopbacks_used), if Step 5 wrote a model."""
        if step == 5 and decision.recommended_action == "proceed" and not results.get("skipped"):
            if verify_scores:
                try:
                    if not own_seeds_scored()[0]:
                        return
                except Exception as exc:
                    logger.warning("[B109] this Step 5 pass is not recorded for %s: %s", search_id, exc)
                    return
            wrote, hashes = step5_model_written(model_before)
            passed = {"action": "loopback_run_passed" if wrote else "loopback_pass_not_counted",
                      "new_search_id": search_id, "watcher": self._lb_writer,
                      **({"loopbacks_used": 0} if wrote else {}), **hashes}
            self._log_decision({**passed, "record_sha256": _loopback_record_sha256(passed)})

    def _loopback_refuse_start(self, owner, window, work=None, start_step=None, asked=None,
                               unread=None) -> Dict[str, Any]:
        """Another WATCHER has this search's window: a text and a log line, and this run ends. No halt
        file (it would stop the other one) and no note. `work`: what this run did before; if it did
        anything the answer carries it as `work_done`, and the run counts as failed at Step 1.
        `start_step`: of a take-over that starts after the window's last step. `owner`: that WATCHER's name,
        as --take-over-window wants it. `asked`: the name this run was given. `unread`: why the window could
        not be looked up; there is no owner and no window to name then."""
        if unread:
            return self._loopback_refused(
                f"--take-over-window was given, but the window could not be looked up: {unread}. Nothing was "
                "taken", "", None, "find the cause (is the decision log or the search database readable?), then give "
                "the same command again. Without the option the run goes on and takes nothing")
        pid = owner.partition(":")[0]
        why = (f"WATCHER process {pid} is still running and has the window of Step 1 search "
               f"{self._step1_search_id[:16]}. It is working on it, or it hangs, or it is idle and "
               f"left no lock file that shows it. Its name for --take-over-window is {owner}")
        if asked is not None and asked != owner:
            why += (f". This run was given {asked or 'no name'}: that is not the process that has the "
                    "window, so nothing was taken")
        elif asked is not None and not start_step:
            why += ". This run named it, but the take-over could not be noted (see the WATCHER log): nothing was taken"
        starts = loopback_valid_starts(window)
        if start_step:
            why += (f". --take-over-window with --start-step {start_step} does not lift this block: use it "
                    f"from Step 1{f' or with --start-step {starts}' if starts else ''}")
        done = loopback_work_text(work) if work else ""
        if done:
            why += f". Before this refusal this run did work: {done}"
        return self._loopback_refused(why, done, work, (
            f"none if process {pid} is working. If it hangs or is idle, end it and start "
            "again: the window is then judged. Or lift this block by hand and leave the "
            f"process alone: watcher_agent.py --run-pipeline --take-over-window {owner} (the "
            "window is judged now)"
            + (f", or the same with --start-step {starts} (the run goes on with it). " if starts else ". ") +
            f"Never do that while process {pid} is working"))

    def _loopback_db_stayed_busy(self, why, work) -> Dict[str, Any]:
        """The search database stayed busy: told and answered as a refused start. The window is kept."""
        done = loopback_work_text(work)
        return self._loopback_refused(
            f"the search database stayed busy. {why}" + (f". Before this refusal this run did work: {done}" if done else ""),
            done, work, "start again from Step 1 when no other program holds prng_analysis.db. A window that was not "
            "judged is kept and is taken up then")

    def _loopback_range_taken(self, lb) -> Optional[Dict[str, Any]]:
        """Another start opened the search that follows this used-up range: the answer of a refused start.
        None if the used-up search is still the selected one, or that cannot be looked up."""
        try:
            now = self._loopback_selected(lb["params"]).search
        except Exception as e:
            logger.error("[B109] the search that follows the used-up range was not looked up: %s", e)
            return None
        if now is None or now.search_id == self._step1_search_id:
            return None
        done = loopback_work_text(lb["work"])
        return self._loopback_refused(
            f"Step 1 search {self._step1_search_id[:16]} used up its seed range, and another start has already opened "
            f"the next one, {now.search_id[:16]}" + (f". Before this refusal this run did work: {done}" if done else ""),
            done, lb["work"], "none: the other start goes on with the new search. If it has ended, start again")

    def _loopback_refused(self, why, done, work, next_action) -> Dict[str, Any]:
        """The text, the log line and the answer of a refused start."""
        logger.error("[B109] start refused: %s", why)
        notify_telegram(safe_text(lambda: build_step_message(
            "START REFUSED][ACTION REQUIRED", 1, why,
            changed=(f"{done}. No halt file written" if done else
                     "nothing: no step was started, no search closed or opened, no halt file written"),
            next_action=next_action)))
        try:
            self._log_decision({"step": 1, "step_name": STEP_NAMES[1], "action": "start_refused",
                                "reasoning": why, "search_id": self._step1_search_id,
                                **({"work_done": work} if done else {})})
        except OSError as e:  # the text went out; a halt here would stop the other WATCHER
            logger.error("[B109] start_refused is not in the decision log: %s", e)
        return {"success": False, "error": f"start refused: {why}", "loopback_start_refused": True,
                **({"work_done": work, "failed_step": 1, "return_code": None} if done else {})}

    def _safety_ok(self):
        if configured_halt():
            path = self.kill_switch.halt_file_path
            if path != default_halt_path():
                return KillSwitch(halt_file_path=path).check_all()
        return check_safety()

    def _write_shared_halt(self, reason):
        path = self.kill_switch.halt_file_path
        try:
            self.kill_switch.create_halt_file(reason)
        except (OSError, ValueError) as exc:
            status = probe_halt(path)
            visible = "halt flag visible; durability unconfirmed" if status.present else "halt flag not confirmed"
            logger.error("WATCHER stopped at %s: %s (%s)", path, exc, visible)
            return False, f"WATCHER stopped at {path}: {visible} ({exc}). {RESTART_HOLD}"
        return True, f"WATCHER stopped; durable halt confirmed at {path}"

    def _loopback_log_unwritable(self, step, err):
        """A file WATCHER needs (the decision log, the history) cannot be written, or another system
        error ended the run: the halt file if that can be written, and the CRITICAL text. Nothing
        settles the window; the caller raises."""
        import errno
        files = err.errno in (errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.EFBIG, errno.EIO)
        what = "WATCHER cannot write its files, the run ended" if files else "a system error ended the run"
        why = f"{what}: {type(err).__name__}: {err}"
        logger.error("[B109] %s", why)
        shared_halt = configured_halt()
        if shared_halt:
            _, there = self._write_shared_halt(f"Stopped at step {step}: {why[:200]}")
        else:
            halt = self.kill_switch.halt_file_path
            try:
                if not os.path.exists(halt):  # a person's halt file keeps its text
                    self.kill_switch.create_halt_file(f"Stopped at step {step}: {why[:200]}")
            except OSError as e:
                logger.error("[B109] the halt file was not written completely either: %s", e)
            there = "pipeline HALTED (halt file written)" if os.path.exists(halt) else "NO halt file could be written"
        notify_telegram(safe_text(lambda: build_step_message(
            "CRITICAL][ACTION REQUIRED", step, why,
            changed="nothing more: what the run did before this stays as it is",
            next_action=(f"{there}. Find the cause{' (a full disk?)' if files else ''}, then: "
                         + ("log the clear and run python3 -m agents.watcher_agent --clear-halt alone. "
                            "Run --run-pipeline separately to take up an unjudged window" if shared_halt else
                            "watcher_agent.py --clear-halt --run-pipeline; a window that was not judged is then taken up")))))

    def _loopback_resume(self, lb) -> Optional[Dict[str, Any]]:
        """Before Step 1: step results standing for a window that an earlier start left unsettled, so
        it is dealt with now and the failed search is not run again. Otherwise None, after noting that
        the window Step 1 is about to make will have to be judged."""
        refused = _prepare_step1_dataset_freeze(self, lb["params"], lb.get("pins"))
        if refused is not None:
            return refused
        running = None
        try:
            from utils.step1_search_ledger import SEL_SEARCH_COMPLETE
            sel = self._loopback_selected(lb["params"])
            if sel.search is None:
                return None
            self._step1_search_id = sel.search.search_id
            lb["search_id"], lb["window_seed"] = self._step1_search_id, sel.next_seed_start
            complete = sel.state == SEL_SEARCH_COMPLETE
            self._loopback_replay_notices(sel.search)
            window = unfinished_loopback(self.config.log_file, self._step1_search_id)
            asked, lb["take_over"] = lb["take_over"], None  # only for the window found at the start
            if window and "end_step" in window:
                if lb["noted"] == self._step1_search_id and window["watcher"] == self._lb_writer:
                    window = None  # this run noted it, judged Step 1 and runs it again (a retry)
            if window:
                running, window = self._loopback_claim(window, asked)
            if running:
                pass  # refused below
            elif window and "end_step" in window:
                started, window = window, self._loopback_judge_started(window, complete, lb)
                if window:
                    self._loopback_take_over(started)
                    if lb.get("single") and "trigger" in window:
                        self._loopback_note_failed(window)
            elif window:  # it failed: refused only while another WATCHER is dealing with it
                window.pop("handler", None)
                if self._loopback_settled_by_hand(window, lb["policy"]):
                    window = None
                else:
                    self._loopback_note_failed(window)
            if lb.get("single") and not running and window and "trigger" in window:
                window, lb["left"] = None, True  # its note stays for a run that may open the next search
            used_up = None
            if complete and not running and not window:
                used_up = f"Step 1 search {self._step1_search_id[:16]} used up its seed range and its last window "
                passed = _loopback_last_window_passed(self.config.log_file, self._step1_search_id)
                if passed and not lb.get("single"):
                    window = {"trigger": LOOPBACK_RANGE_USED_UP, "seed_start": sel.search.range_start,
                              "why": f"{used_up}passed"}
            stop = None if running or window else self._loopback_stop()
            if stop:  # its owner may have halted since the first look: Step 1 does not run beside a halt file
                return {"success": False, "error": f"Step 1 was not started: {stop}", "loopback_stopped": True}
            if not window and not complete and not lb.get("left"):  # a new note would replace the failed window's
                self._log_window("window_started", 1, None, {
                    "why": "Step 1 is about to run", "end_step": lb["end_step"],
                    "before_generation_id": lb["before_generation_id"], "window_seed": lb["window_seed"],
                    "watcher": self._lb_writer})
                lb["noted"] = self._step1_search_id
        except Exception as e:  # Step 1 does not run un-noted; an earlier note stays unsettled
            if _loopback_db_busy(e):
                stop = self._loopback_stop()
                if stop:
                    return {"success": False, "error": f"Step 1 was not started: {stop}", "loopback_stopped": True}
                return self._loopback_db_stayed_busy(f"Step 1 was not started: {type(e).__name__}: {e}", lb["work"])
            return {"success": False, "error": "STEP1_SEARCH_LOOKUP_FAILED: before Step 1 the search or "
                                               f"the window's note failed: {type(e).__name__}: {e}"}
        if running:
            return self._loopback_refuse_start(running, window, lb["work"], asked=asked)
        if not window and used_up:  # Step 1 stops cleanly below; never without a text
            by_run = passed or lb.get("left")
            why = (used_up + ("passed" if passed else "failed" if by_run else "has no recorded pass at Step 5")
                   + (". This is a single run, which opens no next search" if by_run else
                      ". No next search is opened by itself"))
            logger.warning("[B109] %s", why)
            notify_telegram(safe_text(lambda: build_step_message(
                "SEARCH USED UP][ACTION REQUIRED", 1, why,
                changed="nothing: no search closed or opened, no halt file written",
                next_action="start Steps 1 to 6: that run deals with the next search" if by_run else
                "open the next search by hand (watcher_agent.py --step1-search-open), then start again")))
        if not window:
            return None
        logger.warning("[B109] unfinished window of search %s: %s", self._step1_search_id, window["why"])
        return {"success": False, "error": f"unfinished loop-back: {window['why']}",
                "unfinished_loopback": window}

    def _loopback_judge_started(self, window, complete, lb) -> Optional[Dict[str, Any]]:
        """A window whose WATCHER ended before judging it: its loop-back trigger, judged from the
        generation its Step 1 published; or the text to escalate with; or None: nothing to judge, or
        runs with the switch off finished it, and its own survivors are enough at Steps 1 and 3.
        Their lines name no writer, so they settle nothing by themselves: this is recorded here."""
        last = min(window["end_step"], 5)
        passed = last in window["passed_steps"]
        if window["before_generation_id"] == lb["before_generation_id"]:
            if not complete:
                return None  # Step 1 published nothing: it runs again
            why = "no survivor generation was published, and the search is complete"
        else:
            try:
                steps = (1, 3) if window.get("step3_counted") or (passed and last >= 3) else (1,)
                trigger = self._loopback_short(window, steps[:1], lb["policy"])
                if not trigger and steps[1:]:
                    scored, files = (True, None) if window.get("step3_counted") else own_seeds_scored()
                    if scored:
                        trigger = self._loopback_short(window, steps[1:], lb["policy"])
                    else:  # Step 1 published after those steps ran: they passed on older survivors
                        logger.warning("[B109] Step 3 has not scored all of this window's own seeds: %s", files)
                        passed = False
                if trigger:
                    return {**trigger, "resumed_from": window["resumed_from"]}
                if passed:
                    counted = count_own_survivors(steps[-1], window["before_generation_id"],
                                                  window["search_id"], window.get("window_seed"))
                    self._log_window("window_settled", last, None, {
                        **window, **counted, "why": f"Steps 2 to {last} passed after the note, in a run "
                                                    "that names no writer (switch off)"})
                    return None
                start = _step_to_start_after_halt(self, 2)
                why = ("Step 1 kept enough own survivors, the later steps have no recorded result. To judge it: "
                       + ("log the clear, run python3 -m agents.watcher_agent --clear-halt alone, "
                          f"then run --run-pipeline --start-step {start} separately" if configured_halt() else
                          f"--clear-halt --run-pipeline --start-step {start}"))
            except Exception as e:
                why = f"its own survivors could not be counted: {type(e).__name__}: {e}"
        return {"why": f"an earlier WATCHER ended before it judged this window: {why}",
                "resumed_from": window["resumed_from"]}

    def _log_window(self, action, step, context, window):
        """The durable note on a window, written before Step 1 runs (window_started) and before
        anything is done about a failure (window_failed)."""
        record = {"step": step, "step_name": STEP_NAMES.get(step, "Unknown"),
                  "run_number": context and context.run_number, "action": action,
                  "reasoning": window["why"], "search_id": self._step1_search_id, "window": window,
                  "watcher": self._lb_writer}
        record["record_sha256"] = _loopback_record_sha256(record)
        self._log_decision(record)

    def _loopback_trigger(self, step, results, decision, lb) -> Optional[Dict[str, Any]]:
        """Why this step sends the run back to Step 1, or None. `lb` is this invocation's state."""
        window = isinstance(results, dict) and results.get("unfinished_loopback")
        if window:
            if "trigger" not in window:
                raise LoopbackError(window["why"])
            return window
        failed = isinstance(results, dict) and results.get("success") is False
        if step == 5:
            code = lb["policy"]["step5_all_families_failed_exit_code"]
            if failed and results.get("return_code") == code:
                return {"trigger": "step5_all_families_failed", "return_code": code,
                        "seed_start": lb["seed_start"], "evidence": lb["evidence"],
                        "why": f"Step 5 exited {code}: every model family failed"}
            return None
        # Step 1 is counted only when it passed; Step 3 also when its own file check failed (that
        # is today's too-few halt). A step that itself reported failure escalates as before. A skipped
        # Step 3 scored nothing for this window: its file is not counted.
        skipped = step == 3 and isinstance(results, dict) and results.get("skipped")
        if failed or skipped or not (step == 3 or (step == 1 and decision.recommended_action == "proceed")):
            return None
        counted = count_own_survivors(step, lb["before_generation_id"], lb["search_id"], lb["window_seed"],
                                      lb.get("any_chunk", False))
        lb["seed_start"], lb["evidence"] = counted["seed_start"], counted["evidence"]
        minimum = lb["policy"]["min_own_survivors"]
        logger.info("[B109] Step %d: own survivors %d (minimum %d), cumulative file %d",
                    step, counted["own_survivors"], minimum, counted["cumulative_rows"])
        if counted["own_survivors"] >= minimum:
            self._log_decision({  # rule 9: the files that decided it
                "step": step, "step_name": STEP_NAMES[step], "action": "own_survivors_enough",
                "reasoning": f"Step {step}: own survivors {counted['own_survivors']} >= {minimum}",
                "search_id": lb["search_id"], "min_own_survivors": minimum, **counted})
            if step == 3:
                lb["step3_counted"] = True
            return None
        return {"trigger": "too_few_own_survivors", "min_own_survivors": minimum, **counted,
                "why": f"Step {step}: this run's own survivors {counted['own_survivors']} < "
                       f"{minimum} (cumulative file: {counted['cumulative_rows']} rows)"}

    def _try_loopback(self, step, results, decision, context, lb):
        """(True, decision): back to the top of the loop at Step 1, with a new search, or after a
        stop, which ends the run there (if it was cleared meanwhile, the unfinished window is taken
        up again). Otherwise (False, decision), where a failing window is an escalation."""
        trigger, used, count_file = None, None, None
        if lb.get("left"):
            return False, decision  # a single run that left its failed window open judges nothing more
        try:
            if step == 3:
                lb["step3_counted"] = False
            trigger = self._loopback_trigger(step, results, decision, lb)
            if trigger is None:
                self._loopback_record_pass(step, results, decision, lb["model_before"], self._step1_search_id,
                                           verify_scores=not lb.get("step3_counted"))
                return False, decision
            if not results.get("unfinished_loopback"):
                self._log_window("window_failed", step, context, trigger)
            if lb.get("single"):
                lb["left"] = True
                logger.warning("[B109] %s. A single run opens no next search: the next start of Steps 1 to 5 or 6 "
                               "takes this window up", trigger["why"])
                return False, decision
            self._loopback_refuse_if_stopped()
            from database_system import DistributedPRNGDatabase
            ledger = DistributedPRNGDatabase().step1_search_ledger()
            limit = lb["policy"]["max_loopbacks"]
            used, count_file = loopbacks_used(self.config.log_file, ledger, self._step1_search_id)
            if used >= limit:
                raise LoopbackError(f"{used} of {limit} loop-backs used")
            attempt = used + (trigger.get("trigger") != LOOPBACK_RANGE_USED_UP)
            params = {k: v for k, v in (lb["params"] or {}).items()
                      if k not in LOOPBACK_DROPPED_PARAMS}
            if lb["policy"]["window_trials"] is not None:
                params["window_trials"] = lb["policy"]["window_trials"]
            else:  # as many as the search it replaces
                params["window_trials"] = ledger.get_search(self._step1_search_id).trials_per_chunk
            open_kwargs = {}
            if getattr(self.config, "step1_manifest_pin", False):
                open_kwargs = {"automatic": True, "window_trials": lb["policy"]["window_trials"]}
            search = open_loopback_search(
                self, params, self._step1_search_id, trigger["seed_start"],
                f"B109 loop-back {attempt}/{limit}: {trigger['why']}", **open_kwargs)
        except Exception as e:
            if lb.get("single") and trigger is None:  # it goes on, as with the switch off; its proceed line ends the window
                lb["left"] = True
                logger.warning("[B109] Step %d: a single run, this window is not judged: %s: %s", step, type(e).__name__, e)
                return False, decision
            if (trigger or {}).get("trigger") == LOOPBACK_RANGE_USED_UP and not isinstance(e, LoopbackStopped):
                lb["refused"] = self._loopback_range_taken(lb)
                if lb["refused"]:
                    return True, decision
                del lb["refused"]
            busy = _loopback_db_busy(e)
            if busy:
                try:
                    self._loopback_refuse_if_stopped()
                except LoopbackStopped as stop:
                    e = stop
            why = (f"{trigger['why']}; no loop-back: {e}" if trigger else
                   str(e) if results.get("unfinished_loopback") else
                   f"B109: Step {step} own survivors could not be counted: "
                   f"{type(e).__name__}: {e}")
            stopped = isinstance(e, LoopbackStopped)
            if trigger is None and not busy:
                self._log_window("window_failed", step, context, {"why": why})
                stop = self._loopback_stop()
                stopped, why = bool(stop), f"{why}; {stop}" if stop else why
            logger.error("[B109] %s", why)
            self._log_decision({"step": step, "step_name": STEP_NAMES.get(step, "Unknown"),
                                "run_number": context.run_number,
                                "action": "loopback_skipped_stop" if stopped else "loopback_refused",
                                "reasoning": why, "loopbacks_used": used, "count_file": count_file,
                                "policy_file": lb["policy"]["policy_file"], **(trigger or {})})
            if stopped:
                if LOOPBACK_SAFETY_STOP in why:  # no person knows: the halt and text of switch off
                    self._handle_escalate(step, AgentDecision(
                        success_condition_met=False, confidence=0.0, reasoning=why[:500],
                        recommended_action="escalate", parse_method="step1_loopback"), context,
                        window_kept=True)
                self.current_step = 1
                return True, decision
            if busy:
                lb["refused"] = self._loopback_db_stayed_busy(why, lb["work"])
                return True, decision
            if (trigger is None and decision.recommended_action == "escalate"
                    and not results.get("unfinished_loopback")):
                return False, decision  # already halting, for its own reason
            return False, AgentDecision(
                success_condition_met=False, confidence=0.0, reasoning=why[:500],
                recommended_action="escalate", parse_method="step1_loopback")
        if "ended_message" in search:
            message = search["ended_message"]
            self._report_ended_search(step, context.run_number, search["failed_search_id"], message)
            lb["ended_message"] = message
            self._pipeline_running = False
            return True, decision
        followup = search.pop("followup_params", None)
        omitted = search.pop("omitted_settings", None)
        if followup is not None:
            from miner import dataset_authority as authority
            authority.clear_frozen_dataset()
            params.update(followup)
        lb["params"], lb["pins"] = params, None
        lb["work"]["searches_replaced"].append([search["failed_search_id"], search["new_search_id"]])
        record = {"step": step, "step_name": STEP_NAMES.get(step, "Unknown"),
                  "run_number": context.run_number, "action": "loopback_to_step1",
                  "reasoning": trigger["why"], "attempt": attempt, "max_loopbacks": limit,
                  "loopbacks_used": attempt, "count_file": count_file,
                  "policy_file": lb["policy"]["policy_file"], "watcher": self._lb_writer,
                  **trigger, **search}
        record["record_sha256"] = _loopback_record_sha256(record)
        self._log_decision(record)
        logger.warning("[B109] LOOP-BACK %d/%d to Step 1: %s. Search %s -> %s", attempt, limit,
                       trigger["why"], search["failed_search_id"], search["new_search_id"])
        message = f"{trigger['why']}. loop-back {attempt} of {limit}."
        if omitted:
            message += f" {omitted}"
        self._report_ended_search(step, context.run_number, search["failed_search_id"], message,
                                  search["new_search_id"], pinned=followup is not None)
        self.current_step = 1
        return True, decision

    def _loopback_replay_notices(self, successor):
        if successor.opened_reason != LOOPBACK_OPEN_REASON:
            return
        from database_system import DistributedPRNGDatabase
        from utils.step1_search_ledger import EV_CLOSED, EV_OPENED

        ledger = DistributedPRNGDatabase().step1_search_ledger()
        while successor and successor.opened_reason == LOOPBACK_OPEN_REASON and successor.repeat_of:
            predecessor = successor.repeat_of
            reason = next((event["reason"] for event in reversed(ledger.events(predecessor))
                           if event["event_type"] == EV_CLOSED), "")
            if not reason.startswith(("STEP1_SEARCH_ENDED: ", "B109 loop-back ")):
                reason = next((event["reason"] for event in ledger.events(successor.search_id)
                               if event["event_type"] == EV_OPENED), "")
            match = re.search(r"(?:^|[.:] )B109 loop-back (\d+)/(\d+): (.*)", reason)
            if match:
                attempt, limit, why = match.groups()
                why = why.split(" For a manual open,", 1)[0]
                self._report_ended_search(1, 1, predecessor, f"{why} (loop-back {attempt} of {limit})",
                                          successor.search_id,
                                          pinned=successor.opened_by_ref.startswith(LOCKED_LOOPBACK_REF))
            successor = ledger.get_search(predecessor)

    def _report_ended_search(self, step, run_number, search_id, message, successor_id=None, *, pinned=True):
        if os.path.lexists(self.config.log_file):
            raw, _ = _loopback_hashed_read(self.config.log_file)
            for line in raw.splitlines():
                try:
                    entry = json.loads(line)
                except (ValueError, UnicodeError):
                    continue  # a torn line is no proof of a notice
                if (isinstance(entry, dict) and entry.get("action") == "step1_search_ended"
                        and entry.get("search_id") == search_id):
                    return
        changed = f"Step 1 search {search_id} ended"
        next_action = "Open the next search before starting the run."
        if successor_id is not None:
            changed += f". Step 1 search {successor_id} began"
            next_action = "WATCHER goes on by itself from Step 1 when it can run."
        if pinned:
            print(message)
        if notify_telegram(safe_text(lambda: build_step_message(
                "SEARCH ENDED" if pinned else "LOOP-BACK", step, message,
                changed=changed, next_action=next_action))):
            self._log_decision({"step": step, "step_name": STEP_NAMES.get(step, "Unknown"),
                                "run_number": run_number, "action": "step1_search_ended",
                                "search_id": search_id, "reasoning": message})

    def run_pipeline(self, start_step: int = 1, end_step: int = 6, params: Dict[str, Any] = None,
                     *, _operator_pin_params: Dict[str, Any] = None, _operator_take_over: Optional[str] = None):
        """
        Run the full pipeline from start_step to end_step.

        Returns an outcome with success only when the requested range completes.
        A halted step includes failed_step and the child's return_code, if any.

        Args:
            start_step: First step to run (1-6)
            end_step: Last step to run (1-6)
            params: ordinary pipeline data. NEVER a source of pin authority.
            _operator_pin_params: the OPERATOR-AUTHORITY CHANNEL. Keyword-only,
                defaulting to None, so every existing caller -- the Chapter-13
                dispatch at the `--dispatch` branch, the selfplay path, and
                `chapter_13_triggers.py:616` -- acquires no authority without
                any change to its call. Populated ONLY by the real CLI
                `--run-pipeline --params` seam via `split_operator_pin_params`.
            _operator_take_over: [B109] a person's --take-over-window, populated ONLY by the real CLI:
                this run takes the window from the WATCHER process it names (`pid:start time`), if that
                still has it. Loop-back switch on only.
        """
        logger.info(f"Starting pipeline from step {start_step} to {end_step}")
        _why_run_start(logger)  # [BENCHING] open why-report flags, top of summary and log

        # [S172 RUN-4 ROUTE-A] Capture the explicit operator pin ONCE, here,
        # before the retry/LLM loop below can mutate anything (:2735 rebinds
        # `params` to `retry_params`, and the LLM proposal path writes into
        # it). INVOCATION-LOCAL: this name lives only in this frame and dies
        # when this invocation returns. A later pipeline on the same
        # WatcherAgent begins with no pin authority unless its own operator
        # input supplies all seven again (Blocker 1, prior review).
        #
        # [R1 BLOCKER 1] The capture source is the AUTHORITY CHANNEL, never
        # `params`. Presence of the seven in `params` proved a bundle existed,
        # not who supplied it -- and a live programmatic caller
        # (`chapter_13_triggers.py:616`) passes `params`, so that inference
        # misclassified an agent-triggered run as an explicit operator.
        try:
            assert_no_unauthorized_pin_keys(
                params, f"run_pipeline(start_step={start_step})")
            _pin_bundle = capture_step1_pin_bundle(_operator_pin_params)
        except Step1PinAuthorityError as _auth_err:
            logger.error("Pipeline blocked before step %d: %s", start_step, _auth_err)
            print(f"\u274c {_auth_err}")
            return {
                "success": False,
                "error": str(_auth_err),
                "blocked_by": "step1_unauthorized_warm_start_pin",
            }
        except Step1PinBundleError as _pin_err:
            logger.error("Pipeline blocked before step %d: %s", start_step, _pin_err)
            print(f"\u274c {_pin_err}")
            return {
                "success": False,
                "error": str(_pin_err),
                "blocked_by": "step1_partial_warm_start_pin",
            }
        if _pin_bundle:
            logger.info(
                "[S172-PIN] pipeline invocation carries an explicit operator "
                "warm-start pin (%d keys); authority is invocation-local",
                len(_pin_bundle),
            )

        
        # Check for halt file BEFORE starting
        if not self._safety_ok():
            if configured_halt():
                print(f"\nPIPELINE HALTED - Cannot start\n{probe_halt(self.kill_switch.halt_file_path).message}")
                print("For a halt flag, log the clear and run python3 -m agents.watcher_agent --clear-halt alone.")
            else:
                halt_file = default_halt_path()
                print("\n" + "="*60)
                print(f"⛔ PIPELINE HALTED - Cannot start")
                print("="*60)
                try:
                    with open(halt_file) as f:
                        reason = f.read().strip()
                    print(f"Reason: {reason}")
                except:
                    print("Reason: Unknown (halt file exists)")
                print(f"\nTo resume: python3 -m agents.watcher_agent --clear-halt")
                print("="*60 + "\n")
            return {"success": False, "error": "Pipeline blocked by safety halt",
                    "blocked_by": "safety_halt", "safety_start_blocked": True}
        self._pipeline_running = True
        outcome = {"success": False}
        step_started = False
        _why_normal_end = False  # [W2 2026-11-27] invocation-local; True only at the loop's normal end (below)
        training_health_retries = 0  # Session 76: RETRY param-threading counter
        self.current_step = start_step
        # [B109] None = off. Only a run whose own range includes Step 1 may go back to it, and only
        # such a run has survivors of its own to count. Invocation-local, as the pin bundle is.
        # With the switch on every run, also one that starts later, writes its name on its log lines.
        _lb_on = read_loopback_policy()
        _lb_single = bool(_lb_on) and _run_meant_as_single(start_step, end_step, getattr(self, "_test_run", False))
        if _lb_single:
            logger.info("[B109] Steps %d to %d%s: a single run, no next search is opened", start_step, end_step,
                        " in test mode" if getattr(self, "_test_run", False) else "")
        if _lb_on and TRAINING_HEALTH_CHECK_AVAILABLE and self._get_max_training_retries() != 0:
            logger.error("[B109] the loop-back stays OFF: training health retries are %r, not 0. A retry reruns "
                         "a Step 5 that was already recorded as a pass", self._get_max_training_retries())
            _lb_on = None
        self._lb_writer = _lb_on and _loopback_process(os.getpid())
        _lb_policy = _lb_on if start_step <= 1 <= end_step else None
        _lb = _lb_policy and {"policy": _lb_policy, "params": params, "pins": _pin_bundle,
                              "before_generation_id": None, "seed_start": None,
                              "end_step": end_step, "model_before": None, "noted": None,
                              "evidence": [], "search_id": None, "window_seed": None,
                              "take_over": _operator_take_over, "single": _lb_single,
                              "work": {"steps": [], "searches_replaced": []}}
        _lb_lock = self._lb_writer and _loopback_run_start(self.config.log_file, self._lb_writer)
        _lb_hand, _lb_refused = None, None  # the window this run took over; the answer of a refused start
        _lb_late = self._loopback_late_start() if _lb_on and start_step > 1 else None
        if _lb_on and start_step > 1:
            _lb_hand = self._loopback_continue(start_step, params, _lb_on, _operator_take_over)
            if _lb_hand and _lb_hand.get("loopback_start_refused"):  # before any step
                self._pipeline_running, self._step1_search_id = False, None
                if _lb_lock:
                    _lb_lock.close()
                return _lb_hand

        # Use progress display if available
        progress = None
        if PROGRESS_DISPLAY_AVAILABLE:
            progress = WatcherProgress()
            progress.__enter__()

        policy_pin = bool(_lb_policy and _lb_policy.get("step1_manifest_pin"))
        if policy_pin:
            from miner import dataset_authority as authority
            authority.clear_frozen_dataset()  # a new run: the newest version now, not an earlier run's
            prior_pin = self.config.step1_manifest_pin
            self.config.step1_manifest_pin = True
        try:
            while self._pipeline_running and self.current_step <= end_step:
                # Safety check
                if not self._safety_ok():
                    logger.error("Safety halt detected - stopping pipeline")
                    outcome["blocked_by"] = "safety_halt"
                    if not step_started:
                        outcome["safety_start_blocked"] = True
                        outcome["error"] = "Pipeline blocked by safety halt"
                    break

                step = self.current_step
                run_number = self.retry_counts.get(step, 0) + 1

                # Update progress display
                if progress:
                    # Get total trials from manifest if available
                    total_trials = self._get_step_trials(step, params=params)
                    progress.start_step(step, total_trials=total_trials)

                logger.info(f"\n{'='*60}")
                logger.info(f"STEP {step}: {STEP_NAMES.get(step, 'Unknown')} (run #{run_number})")
                logger.info(f"{'='*60}")

                if step == 1 and getattr(getattr(self, "config", None), "step1_manifest_pin", False):
                    try:
                        final = _step1_cli_final_params(self, params, _pin_bundle)
                        closed = _step1_search_before_freeze(final, closed_notice=True)
                    except Exception:
                        # The regular Step 1 lookup handles settings and ledger failures.
                        final = closed = None
                    if closed is not None:
                        search_id, message = closed
                        self._report_ended_search(step, run_number, search_id, message)
                        outcome.update(failed_step=step, error=message)
                        break
                    if _lb and final is not None:
                        try:
                            successor = _step1_search_before_freeze(final)
                        except Exception:
                            successor = None  # Step 1 handles lookup failures
                        if successor is not None and successor.opened_by_ref.startswith(LOCKED_LOOPBACK_REF):
                            from miner import dataset_authority as authority
                            params = {**{k: v for k, v in (params or {}).items()
                                         if k not in LOOPBACK_DROPPED_PARAMS},
                                      **_locked_followup_params(successor)}
                            from database_system import DistributedPRNGDatabase
                            ledger = DistributedPRNGDatabase().step1_search_ledger()
                            previous, earlier = successor, set()  # the versions back to the operator's own search
                            while previous is not None and previous.opened_reason == LOOPBACK_OPEN_REASON:
                                previous = ledger.get_search(previous.repeat_of)
                                earlier.add(previous and f"{previous.dataset_version_id}.json")
                            for key in _P05_DATASET_PARAM_KEYS:
                                if key in params and Path(str(params[key])).name in earlier:
                                    params[key] = authority.LEGACY_ALIAS_NAME
                            _lb["params"], _lb["pins"], _pin_bundle = params, None, None

                if _lb and step == 1:  # [B109] the generation this Step 1 will build on
                    _lb["step3_counted"] = False
                    try:
                        _lb_gen = read_current_generation()
                        _lb["before_generation_id"] = _lb_gen and _lb_gen["sidecar"]["generation_id"]
                    except Exception as _lb_err:  # no generation has this parent: the count refuses
                        logger.error("[B109] current generation unreadable: %s", _lb_err)
                        _lb["before_generation_id"] = f"unreadable: {_lb_err}"

                if _lb and step == 5:  # [B109] a pass needs a model that this Step 5 wrote
                    _lb["model_before"] = step5_model_hashes()
                if _lb_late and step == 5:
                    _lb_late["model_before"] = step5_model_hashes()

                # Run the step ([B109] or first settle the window an earlier stop or kill left)
                step_started = True
                _lb_resumed = _lb and step == 1 and self._loopback_resume(_lb)
                results = _lb_resumed or self.run_step(
                    step, params, _pin_bundle=_pin_bundle)
                if _lb and not _lb_resumed and isinstance(results, dict) and not (
                        results.get("skipped") or results.get("blocked_by")):
                    _lb["work"]["steps"].append(step)  # [B109] its child was started: work done

                if results is None:
                    results = {"success": False, "error": "No results returned"}

                if _lb and isinstance(results, dict) and results.get("loopback_start_refused"):
                    _lb_refused = results
                    break  # [B109] another WATCHER has this window; the text went out

                if _lb and isinstance(results, dict) and results.get("loopback_stopped"):
                    logger.error("Safety halt detected - stopping pipeline: %s", results["error"])
                    if self._pipeline_running:  # [B109] as at the top of the loop; not after a shutdown request
                        outcome["blocked_by"] = "safety_halt"
                        if not any(_lb["work"].values()):  # nothing was done: an approved request stays pending
                            outcome.update(safety_start_blocked=True, error=results["error"])
                    break

                # [F-1 WATCHER FOLLOW-UP 2026-11-11] A finished sweep is a clean
                # stop, not a failure. (History: run_step's S145 §6 COMPLETE return
                # carried success=False plus seed_domain_complete=True; superseded below.)
                # Since R-1 that would escalate (halt file + CRITICAL alert) and the
                # halt would block every later run. Stop here instead: no
                # evaluate_results / execute_decision / _handle_escalate, no halt
                # file, no step advance, no CRITICAL notification. `is True` on the
                # dedicated key only — never on blocked_by text. evaluate_results is
                # deliberately unchanged: other callers still escalate on it.
                # [STEP1-SEARCH stage 1] F-1's FORM, NOW ON THE SEARCH OUTCOME (v1.1 §3:
                # "The clean stop reports the search's state"). run_step no longer returns
                # the history-COMPLETE dict: the history union stopped deciding where Step
                # 1 starts. The two clean stops are `no_open_search` and `search_complete`,
                # read off the dedicated key with `in` only. A lookup failure is NOT a
                # clean stop: it falls through to evaluate/escalate, as every block does.
                # >>> F1_SEED_DOMAIN_COMPLETE_BEGIN
                if (isinstance(results, dict)
                        and results.get(STEP1_SEARCH_RESULT_KEY)
                        in step1_search_clean_stop_values()):
                    logger.info(
                        "STEP1_SEARCH_CLEAN_STOP (%s) — pipeline stopped cleanly at step %d: %s",
                        results.get(STEP1_SEARCH_RESULT_KEY), step, results.get("error", ""),
                    )
                    print(f"\n✅ STEP1_SEARCH_CLEAN_STOP "
                          f"({results.get(STEP1_SEARCH_RESULT_KEY)}) — pipeline stopped "
                          f"cleanly at Step {step}; no halt file written.\n")
                    break
                # <<< F1_SEED_DOMAIN_COMPLETE_END

                # Update progress with results
                if progress:
                    best_score = results.get("best_score", results.get("confidence", 0))
                    progress.update_step(step, best_score=best_score)

                # Evaluate results
                decision, context = self.evaluate_results(step, results, run_number)

                if _lb_hand and decision.recommended_action == "proceed":  # [B109] before its proceed line
                    if step == 3 and results.get("skipped"):
                        _lb_hand["step3_skipped"] = True
                    _lb_hand = self._loopback_hand_check(step, _lb_hand, _lb_on)

                if (_lb_late and step == 5 and not results.get("skipped")
                        and decision.recommended_action == "proceed"):  # [B109] before its proceed line
                    self._loopback_late_pass(step, results, decision, params, _lb_on, _lb_late)

                if _lb:  # [B109] a failing window: back to Step 1 with a new search and no pins
                    _lb_looped, decision = self._try_loopback(step, results, decision, context, _lb)
                    if _lb_looped:
                        if "refused" in _lb:
                            _lb_refused = _lb["refused"]
                            break
                        if "ended_message" in _lb:
                            outcome.update(failed_step=step, error=_lb["ended_message"])
                            break
                        params, _pin_bundle, training_health_retries = _lb["params"], _lb["pins"], 0
                        if progress:
                            progress.complete_step(step, success=False, score=0.0)
                        time.sleep(1)
                        continue

                # Update progress display with decision
                if progress:
                    success = decision.recommended_action == "proceed"
                    progress.complete_step(step, success=success, score=decision.confidence)

                # Execute decision
                should_continue = self.execute_decision(decision, context)

                # [R1-4] a short text when a step passes. Step 5's comes after its health check (below).
                _health_follows = (step == 5 and TRAINING_HEALTH_CHECK_AVAILABLE
                                   and not (results or {}).get("skipped", False))
                if decision.recommended_action == "proceed" and not _health_follows and info_texts_enabled():
                    notify_telegram(safe_text(lambda: self._step_pass_message(step, end_step, results,
                                                            reasoning=getattr(decision, "reasoning", None))))

                if not should_continue:
                    # _handle_proceed stops the loop at the final pipeline step.
                    if decision.recommended_action == "proceed":
                        outcome["success"] = step == end_step
                    else:
                        outcome.update(failed_step=step, return_code=results.get("return_code"))
                    break

                # If retry, stay on same step; if proceed, move to next
                # if decision.recommended_action == "proceed":  # REMOVED: double-increment bug
                #     self.current_step += 1  # Step advancement handled in _handle_proceed()

                # -- Session 76: Post-Step-5 training health check ----------
                # S93 defense-in-depth: Only run health check if Step 5
                # actually executed (not skipped by freshness gate).
                # Stale diagnostics = no new evidence = don't increment counter.
                _step5_skipped = (results or {}).get("skipped", False)
                if _step5_skipped and step == 5:
                    logger.info(
                        "[S93][A3] Step 5 was freshness-skipped — "
                        "bypassing health check (no new training evidence)"
                    )
                if (step == 5
                        and decision.recommended_action == "proceed"
                        and TRAINING_HEALTH_CHECK_AVAILABLE
                        and not _step5_skipped):

                    # Single health check call -- cached for both helpers
                    _w3_id = (results or {}).get("step5_run_id")  # [W3] this dispatch's id, never from self
                    _health = check_training_health(models_dir=self._step5_output_dir,  # [W2 2026-11-27]
                                                    **({"binding_run_id": _w3_id,
                                                        "run_started_at": results.get("step5_run_started_at")}
                                                       if _w3_id else {}))
                    _max_retries = self._get_max_training_retries()
                    health_action = self._handle_training_health(_health)

                    if health_action == "retry":
                        if training_health_retries < _max_retries:
                            training_health_retries += 1
                            retry_params = self._build_retry_params(_health, params)
                            logger.warning(
                                "[WATCHER][HEALTH] Training health RETRY %d/%d -- re-running Step 5",
                                training_health_retries, _max_retries
                            )
                            # Session 77: Telegram Class B -- DEGRADED (RETRY)
                            # [R1-4] says Step 5 itself passed, which model was graded and why, what
                            # the retry really changes, and what happens after the last retry.
                            notify_telegram(safe_text(lambda: build_step_message(
                                "DEGRADED", 5, self._health_why(_health, results),
                                changed=getattr(self, '_last_retry_changed', None) or "unknown",
                                next_action=(f"re-running Step 5 (retry {training_health_retries} of "
                                             f"{_max_retries}). If the check still fails after retry "
                                             f"{_max_retries}, WATCHER proceeds to Step 6 with confidence "
                                             "REDUCED."),
                                extra=[f"Retry {training_health_retries}/{_max_retries}"])))
                            # Stay on Step 5 -- override current_step back
                            # (_handle_proceed already advanced to 6)
                            # S93 Bug A fix: Invalidate freshness so run_step()
                            # actually re-executes instead of skipping
                            self._invalidate_step_freshness(5)
                            self.current_step = 5
                            params = retry_params
                            # [S99] Clear stale diagnostics before retry so health
                            # check reads fresh data from the new model run, not
                            # the previous model's cached diagnostics file.
                            _diag_clear = 'diagnostics_outputs/training_diagnostics.json'
                            try:
                                if os.path.isfile(_diag_clear):
                                    os.remove(_diag_clear)
                                    logger.info("[S99] Cleared stale diagnostics before retry")
                            except OSError as _e:
                                logger.warning("[S99] Could not clear diagnostics (non-fatal): %s", _e)
                            time.sleep(1)
                            continue
                        else:
                            logger.error(
                                "[WATCHER][HEALTH] Max training retries (%d) exhausted -- proceeding to Step 6",
                                _max_retries
                            )
                            # Session 77: Telegram Class B -- DEGRADED (exhausted)
                            # [R1-4/R1-8 s109m] with 0 retries nothing was retried: say so, and why.
                            _retries_off = _max_retries == 0
                            notify_telegram(safe_text(lambda: build_step_message(
                                "DEGRADED", 5,
                                (["no retry: max_training_retries is 0 in watcher_policies.json (owner "
                                  "ruling 2026-12-05, row R1-8: a retry re-runs Step 5 with the same "
                                  "settings)"] if _retries_off else
                                 [f"all {_max_retries} health retries used; the check still fails"])
                                + self._health_why(_health, results, retries_off=_retries_off),
                                changed=("nothing (retries are off)" if _retries_off else
                                         ("no further change. Last retry: "
                                          + (getattr(self, '_last_retry_changed', None) or "none"))),
                                next_action=("proceeding to Step 6 with this Step 5 model (best effort); "
                                             "confidence REDUCED"))))
                    elif health_action == "skip":
                        logger.warning("[WATCHER][HEALTH] Model type skipped -- proceeding to Step 6")
                        # Session 77: Telegram Class B -- DEGRADED (SKIP)
                        notify_telegram(safe_text(lambda: build_step_message(
                            "DEGRADED", 5,
                            [f"model {_health.get('model_type', 'unknown')} critical "
                             f"{_health.get('consecutive_critical', '?')} times in a row: skipped"]
                            + self._health_why(_health, results),
                            changed=f"model {_health.get('model_type', 'unknown')} benched (skip registry)",
                            next_action="proceeding to Step 6 without this model; confidence REDUCED")))
                    else:
                        # Reset only after successful health PROCEED
                        training_health_retries = 0
                        if info_texts_enabled():  # [R1-4 s109h] pass texts follow notifications.classes.info
                            notify_telegram(safe_text(lambda: self._step_pass_message(5, end_step, results, health=_health)))  # [R1-4]

                # Small delay between steps
                time.sleep(1)
            else:  # [W2] the loop's own condition ended it (no break: no halt, refusal or clean stop)
                _why_normal_end = self._pipeline_running and self.current_step > end_step  # not a shutdown

        except OSError as _os_err:
            if self._lb_writer:  # [B109] a full disk is no silent end; the error goes on as before
                self._loopback_log_unwritable(self.current_step, _os_err)
            raise

        finally:
            if policy_pin:
                # an older search's version ends with its run
                _prepare_step1_dataset_freeze(self, None, None, step=2, run_ended=True)
                self.config.step1_manifest_pin = prior_pin
            # Clean up progress display
            if progress:
                progress.__exit__(None, None, None)
            self._step1_search_id = None  # [B109] what this process does next settles no window of this run
            if _lb_lock:  # [B109] this run has ended; closing the file needs no disk write
                _lb_lock.close()

        self._pipeline_running = False
        logger.info("Pipeline execution finished")
        if _lb_refused:  # [B109] the caller must not count this as a run; `work_done`: it did part of one
            return _lb_refused
        if _why_normal_end and getattr(self, "_daemon_state", None) != "SHUTTING_DOWN":
            try:  # [W2 2026-11-27] automatic why-report (why_report_auto.py); off by default; never changes the run
                from why_report_auto import auto_run as _why_auto_run
                _why_auto_run(logger)
            except Exception as _why_auto_err:
                logger.error("[WATCHER][WHY-REPORT] automatic why-report hook failed (pipeline result unchanged): "
                             "%r", _why_auto_err, exc_info=True)
        if _why_normal_end and start_step <= end_step:
            outcome["success"] = True
        return outcome

    def _get_step_trials(self, step: int, params: dict = None) -> int:
        """Get expected number of trials for a step from manifest."""
        if params and "trials" in params:
            return params["trials"]
        manifest_name = STEP_MANIFESTS.get(step)
        if not manifest_name:
            return 0

        manifest_path = os.path.join(self.config.manifests_dir, manifest_name)
        if not os.path.exists(manifest_path):
            return 0

        try:
            with open(manifest_path) as f:
                data = json.load(f)
            return data.get("default_params", {}).get("trials", 20)
        except Exception:
            return 20  # Default

    # ════════════════════════════════════════════════════════════════════════
    # DAEMON STATE & PID MANAGEMENT (Phase A, Session 79)
    # ════════════════════════════════════════════════════════════════════════

    def _write_pid(self):
        """Write PID file. Checks for stale/active daemon first."""
        pid_path = Path(self.config.pid_file)

        # Check for existing PID file
        if pid_path.exists():
            try:
                old_pid = int(pid_path.read_text().strip())
                # Signal 0 = existence check (does not send a signal)
                os.kill(old_pid, 0)
                logger.error(
                    "Another daemon is running (PID %d). "
                    "Use '--stop' to stop it first, or remove %s if stale.",
                    old_pid, self.config.pid_file
                )
                return False
            except OSError as e:
                if e.errno == errno.ESRCH:
                    logger.warning("Removing stale PID file (PID %d not running)", old_pid)
                    pid_path.unlink()
                elif e.errno == errno.EPERM:
                    # Process exists but we can't signal it
                    logger.error("Daemon PID %d exists but not owned by us", old_pid)
                    return False
                else:
                    raise
            except ValueError:
                logger.warning("Corrupt PID file, removing")
                pid_path.unlink()

        # Write our PID atomically
        temp_path = pid_path.with_suffix('.pid.tmp')
        try:
            temp_path.write_text(str(os.getpid()))
            temp_path.rename(pid_path)  # Atomic on POSIX
            logger.info("PID file written: %s (PID %d)", self.config.pid_file, os.getpid())
        except Exception as e:
            logger.error("Failed to write PID file: %s", e)
            return False

        # Register cleanup on any exit
        atexit.register(self._remove_pid)
        return True

    def _remove_pid(self):
        """Remove PID file if it contains our PID."""
        pid_path = Path(self.config.pid_file)
        try:
            if pid_path.exists():
                stored_pid = int(pid_path.read_text().strip())
                if stored_pid == os.getpid():
                    pid_path.unlink()
                    logger.info("PID file removed")
        except Exception as e:
            logger.debug("PID file cleanup error: %s", e)

    @staticmethod
    def _read_pid(pid_file: str) -> Optional[int]:
        """Read PID from file. Returns None if missing/corrupt/stale."""
        pid_path = Path(pid_file)
        if not pid_path.exists():
            return None
        try:
            pid = int(pid_path.read_text().strip())
            os.kill(pid, 0)  # Check if alive
            return pid
        except OSError as e:
            if e.errno == errno.ESRCH:
                return None  # Process not found
            elif e.errno == errno.EPERM:
                return pid  # Process exists but not ours — still running
            return None
        except ValueError:
            return None

    def _save_daemon_state(self):
        """Persist daemon state to disk (atomic write).

        Called periodically and on shutdown. Enables crash recovery.
        State file is authoritative (Principle 1.6: Artifacts Are Canonical).
        """
        state = {
            "pid": os.getpid(),
            "started_at": getattr(self, '_daemon_started_at', None),
            "last_poll_at": datetime.utcnow().isoformat(),
            "state": getattr(self, '_daemon_state', "UNKNOWN"),
            "cycles_completed": getattr(self, '_daemon_cycles', 0),
            "last_event": getattr(self, '_daemon_last_event', None),
            "last_event_at": getattr(self, '_daemon_last_event_at', None),
            "requests_processed": getattr(self, '_daemon_requests_processed', 0),
            "results_processed": getattr(self, '_daemon_results_processed', 0),
            "errors": getattr(self, '_daemon_errors', 0),
            "version": "2.0.0",
        }

        state_path = Path(self.config.daemon_state_file)
        temp_path = state_path.with_suffix('.json.tmp')
        try:
            with open(temp_path, 'w') as f:
                json.dump(state, f, indent=2, default=str)
            temp_path.rename(state_path)  # Atomic on POSIX
        except Exception as e:
            logger.warning("Failed to save daemon state: %s", e)

    def _load_daemon_state(self) -> Dict[str, Any]:
        """Load daemon state from disk (crash recovery).

        Returns empty dict if no state file or parse error.
        """
        state_path = Path(self.config.daemon_state_file)
        if not state_path.exists():
            return {}
        try:
            with open(state_path) as f:
                return json.load(f)
        except Exception as e:
            logger.warning("Failed to load daemon state: %s", e)
            return {}

    def _setup_signal_handlers(self):
        """Install signal handlers for graceful shutdown.

        SIGTERM: Graceful shutdown (systemd, --stop command)
        SIGINT:  Graceful shutdown (Ctrl+C)

        Both trigger the same path: stop accepting work, wait for
        running jobs, persist state, clean exit.
        """
        def _graceful_shutdown(signum, frame):
            sig_name = signal.Signals(signum).name
            logger.info("Received %s — initiating graceful shutdown", sig_name)
            notify_telegram("🛑 WATCHER daemon received %s — shutting down" % sig_name)
            self._daemon_state = "SHUTTING_DOWN"
            self._save_daemon_state()
            self.running = False
            self._pipeline_running = False
            # Note: the daemon loop checks self.running each iteration.
            # If we're mid-sleep, we'll exit at the next poll.
            # If we're mid-work, it will finish the current operation first.

        signal.signal(signal.SIGTERM, _graceful_shutdown)
        signal.signal(signal.SIGINT, _graceful_shutdown)
        logger.info("Signal handlers installed (SIGTERM, SIGINT → graceful shutdown)")

    # ════════════════════════════════════════════════════════════════════════
    # DAEMON MODE
    # ════════════════════════════════════════════════════════════════════════

    def run_daemon(self, watch_dir: str = None):
        """
        Run as long-running daemon with PID management and state persistence.

        Phase A (Session 79): Proper daemon lifecycle with:
        - PID file to prevent double-daemon
        - Signal handlers for graceful shutdown
        - daemon_state.json persistence (atomic writes)
        - Crash recovery from prior state

        The daemon's primary state is WAITING ON INFORMATION.
        Learning is triggered by events, not schedules (Principle 1.2).

        Args:
            watch_dir: Directory to watch for results
        """
        watch_dir = watch_dir or self.config.results_dir

        # ── Cold Start ──
        # Step 1: PID file (prevent double-daemon)
        if not self._write_pid():
            logger.error("Cannot start daemon — PID conflict. Exiting.")
            sys.exit(1)

        # Step 2: Signal handlers
        self._setup_signal_handlers()

        # Step 3: Load prior state (crash recovery)
        prior_state = self._load_daemon_state()
        if prior_state:
            logger.info(
                "Recovered prior daemon state: %d cycles completed, last event: %s",
                prior_state.get("cycles_completed", 0),
                prior_state.get("last_event", "none"),
            )

        # Step 4: Initialize daemon runtime state
        self._daemon_started_at = datetime.utcnow().isoformat()
        self._daemon_state = "WAITING"
        self._daemon_cycles = prior_state.get("cycles_completed", 0)
        self._daemon_last_event = prior_state.get("last_event")
        self._daemon_last_event_at = prior_state.get("last_event_at")
        self._daemon_requests_processed = prior_state.get("requests_processed", 0)
        self._daemon_results_processed = prior_state.get("results_processed", 0)
        self._daemon_errors = prior_state.get("errors", 0)

        processed_files = set()
        self.running = True
        training_health_retries = 0  # Session 76: RETRY param-threading counter

        logger.info(
            "WATCHER_DAEMON operational — PID %d, watching: %s, poll: %ds",
            os.getpid(), watch_dir, self.config.poll_interval_seconds
        )
        notify_telegram("✅ WATCHER daemon started (PID %d)" % os.getpid())
        self._save_daemon_state()

        # ── Steady State Loop ──
        while self.running:
            # Safety check
            if not self._safety_ok():
                logger.warning("Safety halt detected — pausing daemon")
                self._daemon_state = "HALTED"
                self._save_daemon_state()
                for _ in range(self.config.poll_interval_seconds):
                    if not self.running:
                        break
                    time.sleep(1)
                continue

            self._daemon_state = "WAITING"

            # Phase 7 Part B: Scan for Chapter 13 requests
            try:
                count = self._scan_watcher_requests()
                if count and count > 0:
                    self._daemon_requests_processed += count
                    self._daemon_last_event = "watcher_request"
                    self._daemon_last_event_at = datetime.utcnow().isoformat()
            except Exception as _req_err:
                logger.warning(f'Request scan error: {_req_err}')
                self._daemon_errors += 1
                for _ in range(self.config.poll_interval_seconds):
                    if not self.running:
                        break
                    time.sleep(1)
                continue

            # Poll for Chapter 13 pending approvals (Soak C Gap 5 fix)
            try:
                if self._poll_pending_approval():
                    self._daemon_last_event = "pending_approval"
                    self._daemon_last_event_at = datetime.utcnow().isoformat()
            except Exception as _approval_err:
                logger.warning(f'Approval poll error: {_approval_err}')
                self._daemon_errors += 1

            # Scan for new result files
            results_path = Path(watch_dir)
            if results_path.exists():
                for result_file in results_path.glob("*.json"):
                    if str(result_file) not in processed_files:
                        self._process_result_file(result_file)
                        processed_files.add(str(result_file))
                        self._daemon_results_processed += 1
                        self._daemon_last_event = f"result:{result_file.name}"
                        self._daemon_last_event_at = datetime.utcnow().isoformat()

            # Increment cycle counter and persist state periodically
            self._daemon_cycles += 1
            if self._daemon_cycles % 10 == 0:  # Every 10 polls (~5 min at 30s)
                self._save_daemon_state()

            for _ in range(self.config.poll_interval_seconds):
                if not self.running:
                    break
                time.sleep(1)

        # ── Graceful Shutdown ──
        logger.info("Daemon loop exited — persisting final state")
        self._daemon_state = "STOPPED"
        self._save_daemon_state()
        self._remove_pid()
        notify_telegram("🛑 WATCHER daemon stopped cleanly (PID %d)" % os.getpid())
        logger.info("WATCHER_DAEMON shutdown complete")

    # ════════════════════════════════════════════════════════════════════════
    # PENDING APPROVAL POLLING (Phase A Chunk 2, Session 79)
    # ════════════════════════════════════════════════════════════════════════

    def _poll_pending_approval(self) -> bool:
        """Detect and optionally act on pending_approval.json.

        Chapter 13 orchestrator creates this file when a retrain proposal
        needs approval. WATCHER is the executor, not the judge.

        WATCHER does NOT:
        - Parse draw files
        - Re-run diagnostics
        - Mutate steps_to_run
        - Alter policy thresholds

        WATCHER does:
        - Read pending_approval.json
        - Validate schema minimally
        - In test_mode+auto_approve: dispatch run_pipeline(), archive
        - In production: notify Telegram, update daemon state

        Returns:
            True if an approval was processed (dispatched or notified)
        """
        approval_path = Path(self.config.pending_approval_file)
        if not approval_path.exists():
            return False

        # ── Read and validate ──
        try:
            with open(approval_path) as f:
                request = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(
                "[WATCHER][APPROVAL] Malformed pending_approval.json: %s — skipping", e
            )
            return False

        # Only act on status == "pending"
        status = request.get("status")
        if status != "pending":
            logger.debug(
                "[WATCHER][APPROVAL] Ignoring pending_approval.json (status=%s)", status
            )
            return False

        # Minimal schema validation
        steps_to_run = request.get("steps_to_run")
        request_id = request.get("request_id", "unknown")
        if not isinstance(steps_to_run, list) or not steps_to_run:
            logger.warning(
                "[WATCHER][APPROVAL] Invalid steps_to_run in %s — skipping",
                request_id
            )
            return False

        action_required = request.get("action_required", "unknown")
        logger.info(
            "[WATCHER][APPROVAL] Detected pending approval: %s (action=%s, steps=%s)",
            request_id, action_required, steps_to_run
        )

        # TB-REQ-2.1: Immediately mark as "processing" to prevent double execution
        request["status"] = "processing_by_watcher"
        try:
            with open(approval_path, 'w') as f:
                json.dump(request, f, indent=2)
        except Exception as e:
            logger.error("[WATCHER][APPROVAL] Could not mark as processing: %s", e)
            return False

        # ── Check auto-approve policy ──
        is_test_mode = False
        is_auto_approve = False
        try:
            policies_path = Path("watcher_policies.json")
            if policies_path.exists():
                with open(policies_path) as f:
                    policies = json.load(f)
                is_test_mode = policies.get("test_mode", False) is True
                is_auto_approve = policies.get("auto_approve_in_test_mode", False) is True
        except Exception as e:
            logger.warning("[WATCHER][APPROVAL] Could not read policies: %s", e)

        if request_id in getattr(self, "_lb_refused_requests", ()):
            # [B109] its start was refused and the person was told: it waits for --approve
            self._approval_stays_pending(request, approval_path)
            return False

        if is_test_mode and is_auto_approve:
            # ── Auto-approve (test mode only) ──
            logger.info(
                "[WATCHER][APPROVAL] APPROVED_BY_WATCHER (test_mode auto): %s",
                request_id
            )
            notify_telegram(
                "🤖 WATCHER auto-approved %s (test_mode) — steps %s"
                % (request_id, steps_to_run)
            )

            self._test_run = True  # [B109] see _run_meant_as_single
            try:
                from agents.watcher_dispatch import run_pending

                result = run_pending(self, steps_to_run, request)
            except Exception:
                logger.exception("[WATCHER][APPROVAL] Pipeline raised for %s", request_id)
                result = {"success": False}
            finally:
                self._test_run = False

            refused_after_work = isinstance(result, dict) and result.get("work_done")  # [B109]
            if (isinstance(result, dict) and result.get("loopback_start_refused")  # [B109]
                    and not refused_after_work):
                self._lb_refused_requests = {*getattr(self, "_lb_refused_requests", ()), request_id}
                self._approval_stays_pending(request, approval_path)
                notify_telegram(
                    f"[WATCHER][START REFUSED] approved request {request_id} is NOT done and stays "
                    "pending. Once the block named in the text before this one is lifted: "
                    "watcher_agent.py --approve")
                return True
            if isinstance(result, dict) and (result.get("safety_start_blocked")
                                             or result.get("retrain_approval_refused")):
                self._approval_stays_pending(request, approval_path)
                return True

            completed = isinstance(result, dict) and result.get("success") is True
            archive_status = "completed_by_watcher" if completed else "failed_by_watcher"
            if refused_after_work:  # [B109]
                request["work_done"] = refused_after_work
            self._archive_pending_approval(request, approval_path, archive_status)
            if refused_after_work:  # [B109]
                notify_telegram(
                    f"[WATCHER][START REFUSED] approved request {request_id} did part of its work "
                    f"({loopback_work_text(refused_after_work)}) and is archived as failed. It is not run "
                    "again by itself: a new request is needed")
            elif not completed:
                notify_telegram(f"[WATCHER][APPROVAL] Pipeline failed for approved request {request_id}")
            return True

        else:
            # ── Production mode: notify human (once per request_id) ──
            # Track notified requests to prevent repeated Telegram notifications
            if not hasattr(self, '_notified_approval_ids'):
                self._notified_approval_ids = set()

            if request_id in self._notified_approval_ids:
                logger.debug(
                    "[WATCHER][APPROVAL] Already notified for %s — waiting for human",
                    request_id
                )
                # Revert status back to "pending" for human/orchestrator
                request["status"] = "pending"
                try:
                    with open(approval_path, 'w') as f:
                        json.dump(request, f, indent=2)
                except Exception:
                    pass
                return False

            logger.info(
                "[WATCHER][APPROVAL] Production mode — human approval required: %s",
                request_id
            )
            notify_telegram(
                "📋 PENDING APPROVAL: %s — action=%s steps=%s\n"
                "Run: chapter_13_orchestrator.py --approve\n"
                "Or:  watcher_agent.py --approve"
                % (request_id, action_required, steps_to_run)
            )
            self._notified_approval_ids.add(request_id)

            # Revert status back to "pending" so human can approve via orchestrator
            request["status"] = "pending"
            try:
                with open(approval_path, 'w') as f:
                    json.dump(request, f, indent=2)
            except Exception:
                pass  # best-effort revert
            return True

    def _approval_stays_pending(self, request, approval_path):
        """[B109] The request's start was refused, no step ran: the request is not used up."""
        request["status"] = "pending"
        try:
            with open(approval_path, 'w') as f:
                json.dump(request, f, indent=2)
        except OSError as e:
            logger.error("[WATCHER][APPROVAL] Could not mark as pending again: %s", e)

    def _archive_pending_approval(
        self,
        request: Dict[str, Any],
        approval_path: Path,
        final_status: str,
        approved_by: str = "watcher_daemon",
    ) -> None:
        """Archive pending_approval.json preserving original content.

        Pattern: set status → copy to watcher_requests/archive/ → remove original.
        Only status, approved_at, and approved_by are added.
        No other fields are mutated.
        """
        request_id = request.get("request_id", "unknown")

        # Add minimal audit fields (no mutation of original request fields)
        request["status"] = final_status
        request["approved_at"] = datetime.utcnow().isoformat()
        request["approved_by"] = approved_by

        # TB-REQ-2.2: Archive to watcher_requests/archive/ (co-located with Ch13 artifacts)
        archive_dir = Path("watcher_requests/archive")
        archive_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        archive_name = f"pending_approval_{request_id}_{ts}.json"
        archive_path = archive_dir / archive_name

        try:
            with open(archive_path, 'w') as f:
                json.dump(request, f, indent=2, default=str)
            approval_path.unlink()
            logger.info(
                "[WATCHER][APPROVAL] Archived to %s, original removed",
                archive_path
            )
        except Exception as e:
            logger.error("[WATCHER][APPROVAL] Archive failed: %s", e)

    def _process_result_file(self, result_file: Path):
        """Process a new result file."""
        logger.info(f"Processing new result file: {result_file}")

        try:
            with open(result_file) as f:
                results = json.load(f)

            # Try to determine step from file or content
            step = results.get("pipeline_step",
                   results.get("agent_metadata", {}).get("pipeline_step", 1))

            run_number = self.retry_counts.get(step, 0) + 1

            # Evaluate
            decision, context = self.evaluate_results(step, results, run_number)

            # Execute
            self.execute_decision(decision, context)

        except Exception as e:
            logger.error(f"Error processing {result_file}: {e}")

    def stop(self):
        """Stop the watcher."""
        self.running = False
        logger.info("Watcher stopped")


# ════════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════════

APPROVAL_HALT_EXIT_CODE = 4


def _pipeline_failure_exit_code(outcome):
    """Return a nonzero process status for an unsuccessful pipeline outcome."""
    code = outcome.get("return_code") if isinstance(outcome, dict) else None
    if not isinstance(code, int) or code in (2, 3, APPROVAL_HALT_EXIT_CODE):
        return 1
    return min(255, max(1, code))


def main(*, legacy_clear=False):
    parser = argparse.ArgumentParser(
        description="Watcher Agent v2.0.0 - Autonomous pipeline daemon with grammar-constrained LLM"
    )

    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Run as daemon, watching for results"
    )
    parser.add_argument(
        "--run-pipeline",
        action="store_true",
        help="Run the full pipeline"
    )
    parser.add_argument(
        "--start-step",
        type=int,
        default=1,
        help="Starting step for pipeline (1-6)"
    )
    parser.add_argument(
        "--end-step",
        type=int,
        default=6,
        help="Ending step for pipeline (1-6)"
    )
    parser.add_argument(
        "--evaluate",
        type=str,
        help="Evaluate a single result file"
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show watcher status"
    )
    parser.add_argument(
        "--clear-halt",
        action="store_true",
        help="Clear the halt file to resume"
    )
    parser.add_argument(
        "--halt",
        type=str,
        nargs="?",
        const="Manual halt",
        help="Create halt file to stop watcher"
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM evaluation, use heuristics only"
    )
    parser.add_argument(
        "--no-grammar",
        action="store_true",
        help="Disable grammar-constrained decoding (v1.1.0)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.70,
        help="Auto-proceed confidence threshold (default: 0.70)"
    )
    parser.add_argument(
        "--params",
        type=str,
        default=None,
        help="JSON string of params to override manifest defaults"
    )
    parser.add_argument(
        "--force-step",
        type=int,
        action="append",
        dest="force_steps",
        metavar="N",
        default=[],
        help="Force step N to re-run even if output is fresh (repeatable: --force-step 1 --force-step 2)"
    )

    # Phase 7 Part B: Dispatch commands
    parser.add_argument("--episodes", type=int, default=5,
                        help="Number of selfplay episodes (default: 5)")
    parser.add_argument("--dispatch-selfplay", action="store_true",
                        help="Dispatch selfplay orchestrator")
    parser.add_argument("--dispatch-learning-loop", type=str, nargs="?",
                        const="steps_3_5_6", metavar="SCOPE",
                        help="Dispatch learning loop (default: steps_3_5_6)")
    parser.add_argument("--retrain-request", metavar="JSON_FILE",
                        help="Already version-bound request for --dispatch-learning-loop")
    parser.add_argument("--process-requests", action="store_true",
                        help="Process pending watcher_requests/*.json")
    parser.add_argument("--dry-run", action="store_true",
                        help="Dry run (log without executing)")
    # Phase A (Session 79): Daemon management commands
    parser.add_argument("--stop", action="store_true",
                        help="Stop running daemon (sends SIGTERM via PID file)")
    parser.add_argument("--explain", type=int, nargs="?", const=5, metavar="N",
                        help="Show last N decision records (default: 5)")
    parser.add_argument("--take-over-window", nargs="?", const="", metavar="PID:START_TIME",
                        help="[B109] with --run-pipeline, by a person only: take the Step 1 window from the "
                             "WATCHER process of this name, which still exists but hangs or is idle (lifts "
                             "START REFUSED, whose text gives the name). Refused if another WATCHER has the "
                             "window, or without a name. Does nothing while step1_loopback.mode is off")
    parser.add_argument("--approve", action="store_true",
                        help="Approve pending Chapter 13 request and execute pipeline")
    parser.add_argument("--step1-manifest-pin", action="store_true",
                        help="Require the Step 1 child to verify and use WATCHER's frozen dataset.")
    # [STEP1-SEARCH stage 1 — S2] The operator's ONLY route to open, close or read a Step
    # 1 search. Opening writes the record and exits; it runs no step. The configuration
    # (including the seven pins, via the existing --params route) is the one a run would
    # present; the dataset is the current frozen dataset.
    parser.add_argument("--step1-search-open", action="store_true",
                        help="[STEP1-SEARCH] Open a Step 1 search (operator only). Needs "
                             "--search-range-start, --search-range-end, --search-reason; "
                             "configuration and pins via --params. Runs no step.")
    parser.add_argument("--step1-search-close", type=str, default=None, metavar="SEARCH_ID",
                        help="[STEP1-SEARCH] Close a search (a lifecycle event; needs "
                             "--search-reason). Runs no step.")
    parser.add_argument("--step1-search-status", action="store_true",
                        help="[STEP1-SEARCH] Print which search Step 1 would run from, and "
                             "its first gap. Runs no step.")
    parser.add_argument("--search-range-start", type=int, default=None)
    parser.add_argument("--search-range-end", type=int, default=None,
                        help="exclusive end of the declared seed range")
    parser.add_argument("--search-reason", type=str, default=None)
    parser.add_argument("--search-repeat-of", type=str, default=None,
                        help="an earlier search_id; an EXPLICIT repeat gets a new id")
    # [ITEM6 lane A+B] --loop*, --approve-loop/--reject-loop (test hook), --request-id, --reason
    from agents import watcher_loop as _watcher_loop
    _watcher_loop.add_arguments(parser)
    parser.add_argument("--applied-record", choices=("off", "on"), default="off", help="[N1 item 6 lane N] record each setting WATCHER applies (one line per non-default or offered value) to <--applied-record-dir>/watcher_applied_params.jsonl; never a draw value")
    parser.add_argument("--applied-record-dir", type=str, default="logs/watcher_applied", help="[N1] directory of the applied-values record (used only with --applied-record on)")
    parser.add_argument("--applied-record-lock-timeout-s", type=float, default=5.0, help="[N1] seconds to wait for the record lock; on timeout that write is skipped and reported, the step is not changed")
    args = parser.parse_args()
    if args.retrain_request is not None:
        from agents.watcher_dispatch import retrain_option_error

        reason = retrain_option_error(args.retrain_request, args.dispatch_learning_loop, args.dry_run)
        if (args.status or args.stop or args.explain is not None or args.approve or args.evaluate
                or args.run_pipeline or args.daemon or args.dispatch_selfplay or args.process_requests
                or args.step1_search_open or args.step1_search_close or args.step1_search_status
                or args.halt or args.clear_halt or _watcher_loop.loop_mode_requested(args)):
            reason = "cannot be combined with another command"
        if reason:
            print(f"ERROR: --retrain-request {reason}", flush=True)
            sys.exit(2)

    # [R-2 WATCHER SAFETY 2026-11-11] --dry-run must never launch. Only the
    # three dispatch modes honour it; these three modes start real work and
    # ignore it (--run-pipeline -> run_pipeline; --approve -> run_pipeline;
    # --daemon -> request scan / approval poll / result processing). Refuse
    # before any WatcherAgent is constructed. Deliberately NOT inside the
    # --run-pipeline branch (the Route-A operator-authority seam).
    # >>> R2_DRY_RUN_REFUSAL_BEGIN
    if args.dry_run:
        _dry_unsupported = [_flag for _flag, _on in (
            ("--run-pipeline", args.run_pipeline),
            ("--approve", args.approve),
            ("--daemon", args.daemon),
        ) if _on]
        if _dry_unsupported:
            print(f"ERROR: --dry-run is not supported for {', '.join(_dry_unsupported)} "
                  f"(it would launch for real); refusing.", flush=True)
            sys.exit(2)
    # <<< R2_DRY_RUN_REFUSAL_END

    # Create config
    config = WatcherConfig(
        auto_proceed_threshold=args.threshold,
        use_llm=not args.no_llm,
        use_grammar=not args.no_grammar,
        step1_manifest_pin=args.step1_manifest_pin,
        force_steps=set(args.force_steps) if args.force_steps else set(),  # [S152]
        # [S95] Step 5 NN Optuna needs more time (20 trials × ~35min × 2 GPUs)
        # [S121] Step 0 TRSE is fast (~5s) — explicit override prevents default 120min wait
        step_timeout_overrides={0: 1, 1: 0, 5: 360}  # [S147 Q1] 1:0 → S145 guard fires (<=0 → inf)
    )

    if args.approve_loop or args.reject_loop:
        marker, _ = _watcher_loop.read_json(Path.cwd() / _watcher_loop.MARKER_NAME)
        if isinstance(marker, dict) and "practice" in marker:
            try:
                ws = _watcher_loop.load_workspace()
                if (Path(REPO_ROOT).resolve() != Path(ws.root)
                        or Path(_watcher_loop.__file__).resolve().parent.parent != Path(ws.root)):
                    raise _watcher_loop.LoopRefusal(
                        "PRACTICE_WORKSPACE_PROGRAM", f"use the WATCHER program inside {ws.root}")
                _watcher_loop.configure_practice_watcher(config, ws.root)
                _watcher_loop.require_practice_running(ws.root)
                from scripts.practice import run_practice_loop
                try:
                    run_practice_loop.receivers(Path(ws.root))
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    raise _watcher_loop.LoopRefusal("PRACTICE_WORKSPACE", str(exc)) from exc
            except _watcher_loop.LoopRefusal as exc:
                print(f"[LOOP] REFUSED {exc.code}: {exc.detail}", flush=True)
                sys.exit(2)
            sys.exit(_watcher_loop.main_entry(WatcherAgent(config), args))

    # Handle halt commands
    if configured_halt() and (args.clear_halt or args.halt is not None):
        if args.clear_halt and sys.argv[1:] != ["--clear-halt"]:
            parser.error("--clear-halt must be used alone after the lead logs the clear")
        try:
            if args.clear_halt:
                if legacy_clear:
                    clear_halt()
                else:
                    clear_halt(halt_file_path=config.halt_file)
            else:
                create_halt(args.halt, halt_file_path=config.halt_file)
        except (OSError, ValueError) as exc:
            print(f"Halt operation failed: {exc}. {RESTART_HOLD}", file=sys.stderr)
            sys.exit(1)
        return
    try:
        if args.clear_halt:
            clear_halt()
            print("Halt file cleared")
        if args.halt:
            create_halt(args.halt)
            print(f"Halt file created: {args.halt}. A reboot can clear this legacy halt.")
            return
    except (OSError, ValueError) as exc:
        print(f"Halt operation failed: {exc}. {RESTART_HOLD}", file=sys.stderr)
        sys.exit(1)

    # Create watcher
    watcher = WatcherAgent(config)
    if args.applied_record == "on":  # [N1 item 6 lane N]
        from agents.watcher_applied_record import AppliedRecorder  # [N1]
        watcher._n1_record = AppliedRecorder(args.applied_record_dir, args.applied_record_lock_timeout_s)  # [N1]
        logger.info("[N1] applied-values record on: dir=%s lock_timeout_s=%s run_id=%s", args.applied_record_dir, args.applied_record_lock_timeout_s, watcher._n1_record.run_id)  # [N1]

    # [STEP1-SEARCH stage 1 — S2] operator search commands: write/read and exit.
    if args.step1_search_open or args.step1_search_close or args.step1_search_status:
        sys.exit(step1_search_cli(watcher, args))

    # [ITEM6 lane A+B] the loop modes: their own exit code; no other mode runs with them
    if _watcher_loop.loop_mode_requested(args):
        sys.exit(_watcher_loop.main_entry(watcher, args))

    # Execute command
    if args.status:
        print("\n=== Watcher Agent Status (v2.0.0) ===")
        safe = watcher._safety_ok()
        detail = f" ({probe_halt(watcher.kill_switch.halt_file_path).message})" if configured_halt() else ""
        print(f"Safety: {'SAFE' if safe else 'HALTED'}{detail}")

        # Daemon status from PID file
        daemon_pid = WatcherAgent._read_pid(config.pid_file)
        if daemon_pid:
            print(f"Daemon: RUNNING (PID {daemon_pid})")
            # Read daemon state file for details
            state_path = Path(config.daemon_state_file)
            if state_path.exists():
                try:
                    with open(state_path) as f:
                        ds = json.load(f)
                    print(f"  State: {ds.get('state', '?')}")
                    print(f"  Started: {ds.get('started_at', '?')}")
                    print(f"  Cycles: {ds.get('cycles_completed', '?')}")
                    print(f"  Last event: {ds.get('last_event', 'none')}"
                          f" at {ds.get('last_event_at', '?')}")
                    print(f"  Requests: {ds.get('requests_processed', 0)}"
                          f"  Results: {ds.get('results_processed', 0)}"
                          f"  Errors: {ds.get('errors', 0)}")
                except Exception:
                    print("  (daemon state file unreadable)")
        else:
            print("Daemon: NOT RUNNING")

        print(f"History runs: {len(watcher.history.runs)}")
        print(f"Success rate: {watcher.history.get_success_rate():.1%}")
        print(f"LLM enabled: {config.use_llm}")
        print(f"Grammar enabled: {config.use_grammar}")
        print(f"LLM Router: {'Available' if watcher.llm_router else 'Not available'}")
        print(f"Threshold: {config.auto_proceed_threshold}")
        print("========================================\n")

    elif args.stop:
        # Phase A: Stop running daemon via PID file
        pid = WatcherAgent._read_pid(config.pid_file)
        if pid is None:
            print("No running daemon found (PID file missing or process dead)")
            sys.exit(1)
        print(f"Sending SIGTERM to daemon (PID {pid})...")
        try:
            os.kill(pid, signal.SIGTERM)
            # Wait briefly to confirm shutdown
            for _ in range(10):
                time.sleep(1)
                try:
                    os.kill(pid, 0)
                except OSError as _e:
                    if _e.errno == errno.ESRCH:
                        print("Daemon stopped successfully")
                        sys.exit(0)
            print(f"Daemon still running after 10s — check manually (PID {pid})")
            sys.exit(1)
        except OSError as _stop_err:
            if _stop_err.errno != errno.ESRCH:
                print(f"OS error sending signal to PID {pid}: {_stop_err}")
                sys.exit(1)
            print("Daemon already stopped (process not found)")
            # TB-REQ-1: Only clean PID file if daemon_state confirms shutdown
            pid_path = Path(config.pid_file)
            state_path = Path(config.daemon_state_file)
            safe_to_clean = False
            if pid_path.exists() and state_path.exists():
                try:
                    with open(state_path) as f:
                        ds = json.load(f)
                    stored_pid = int(pid_path.read_text().strip())
                    if (ds.get("pid") == stored_pid and
                            ds.get("state") in ("STOPPED", "SHUTTING_DOWN")):
                        safe_to_clean = True
                except Exception:
                    pass
            if safe_to_clean:
                pid_path.unlink()
                print("Stale PID file cleaned (state confirmed shutdown)")
            else:
                print(f"PID file retained — verify manually: {config.pid_file}")
            sys.exit(0)
        except PermissionError:
            print(f"Permission denied sending signal to PID {pid}")
            sys.exit(1)

    elif args.explain is not None:
        # Phase A: Show recent decision records
        # TB-REQ-2: Read canonical decision artifacts first, log as fallback
        records = []

        # Source 1: decisions/*.json (Chapter 13 request completion artifacts)
        decisions_dir = Path("decisions")
        if decisions_dir.exists():
            for dfile in sorted(decisions_dir.glob("*.json"), reverse=True):
                try:
                    with open(dfile) as f:
                        entry = json.load(f)
                    entry["_source"] = "decisions/"
                    entry["_file"] = dfile.name
                    records.append(entry)
                except Exception:
                    pass

        # Source 2: watcher_decisions.jsonl (pipeline step decision log)
        log_path = Path(config.log_file)
        if log_path.exists():
            try:
                lines = log_path.read_text().strip().split('\n')
                for line in reversed(lines):
                    try:
                        entry = json.loads(line)
                        entry["_source"] = "jsonl"
                        records.append(entry)
                    except json.JSONDecodeError:
                        pass
            except Exception:
                pass

        if not records:
            print("No decision records found")
            sys.exit(0)

        # Sort by timestamp (newest first), take N
        def _get_ts(rec):
            ts = rec.get("timestamp", rec.get("completed_at", ""))
            return ts if isinstance(ts, str) else ""
        records.sort(key=_get_ts, reverse=True)
        recent = records[:args.explain]

        print(f"\n=== Last {len(recent)} Decision Record(s) ===")
        for rec in recent:
            src = rec.get("_source", "?")
            ts = rec.get("timestamp", rec.get("completed_at", "?"))
            step = rec.get("step", rec.get("request_type", "?"))
            action = rec.get("action", rec.get("recommended_action",
                     rec.get("status", "?")))
            conf = rec.get("confidence", "—")
            reason = rec.get("reasoning", rec.get("reason",
                     rec.get("result", "")))
            if isinstance(reason, str) and len(reason) > 120:
                reason = reason[:117] + "..."
            fname = rec.get("_file", "")
            src_tag = f"[{src}]" if src != "jsonl" else ""
            if fname:
                src_tag = f"[{fname}]"
            print(f"  [{ts}] Step {step}: {action} (conf={conf}) {src_tag}")
            if reason:
                print(f"           {reason}")
        print("=" * 44 + "\n")

    elif args.approve:
        # Phase A Chunk 2: Approve pending_approval.json and dispatch pipeline
        approval_path = Path(config.pending_approval_file)
        if not approval_path.exists():
            print("No pending approval request found")
            sys.exit(1)

        try:
            with open(approval_path) as f:
                request = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"Error reading pending_approval.json: {e}")
            sys.exit(1)

        if request.get("status") != "pending":
            print(f"Approval request status is '{request.get('status')}', not 'pending'")
            sys.exit(1)

        steps = request.get("steps_to_run", [])
        if not steps:
            print("No steps_to_run in approval request")
            sys.exit(1)

        request_id = request.get("request_id", "unknown")
        action = request.get("action_required", "unknown")
        print(f"\n=== Approving Request: {request_id} ===")
        print(f"Action: {action}")
        print(f"Steps: {steps}")
        print(f"WARNING: This will execute pipeline immediately.")
        print(f"Dispatching pipeline: step {min(steps)} → {max(steps)}")
        print()

        try:
            from agents.watcher_dispatch import run_pending

            result = run_pending(watcher, steps, request)
        except Exception:
            logger.exception("[WATCHER][APPROVAL] Pipeline raised for %s", request_id)
            result = {"success": False}
        refused_after_work = isinstance(result, dict) and result.get("work_done")  # [B109]
        if refused_after_work:
            request["work_done"] = refused_after_work
            print(f"REFUSED AFTER WORK: {result['error']}\nThe request is archived as failed and is not run "
                  "again by itself: a new request is needed.")
        elif isinstance(result, dict) and result.get("loopback_start_refused"):  # [B109] no step ran
            print(f"NOT RUN: {result['error']}\nThe request stays pending.")
            sys.exit(3)

        if isinstance(result, dict) and result.get("retrain_approval_refused"):
            print(f"ERROR: {result['error']}")
            sys.exit(2)
        if isinstance(result, dict) and result.get("safety_start_blocked"):
            print(f"NOT RUN: {result['error']}\nThe request stays pending.")
            sys.exit(APPROVAL_HALT_EXIT_CODE)

        # Archive (uses watcher_requests/archive/ per TB-REQ-2.2)
        completed = isinstance(result, dict) and result.get("success") is True
        watcher._archive_pending_approval(
            request, approval_path, "completed_by_cli" if completed else "failed_by_cli",
            approved_by="watcher_cli"
        )
        if not completed:
            print("Approval archived. Pipeline failed.")
            sys.exit(_pipeline_failure_exit_code(result))
        print("Approval archived. Pipeline complete.")

    elif args.evaluate:
        # Evaluate single file
        with open(args.evaluate) as f:
            results = json.load(f)

        step = results.get("pipeline_step",
               results.get("agent_metadata", {}).get("pipeline_step", 1))

        decision, context = watcher.evaluate_results(step, results)

        print("\n=== Evaluation Result ===")
        print(f"Step: {step} - {STEP_NAMES.get(step, 'Unknown')}")
        print(f"Success: {decision.success_condition_met}")
        print(f"Confidence: {decision.confidence:.2f}")
        print(f"Action: {decision.recommended_action}")
        print(f"Reasoning: {decision.reasoning}")
        print(f"Parse method: {decision.parse_method}")
        if decision.suggested_param_adjustments:
            print(f"Adjustments: {decision.suggested_param_adjustments}")
        if decision.warnings:
            print(f"Warnings: {decision.warnings}")
        print("=========================\n")

    elif args.run_pipeline:
        # Parse params JSON if provided
        override_params = None
        if args.params is not None:
            try:
                override_params = json.loads(args.params)
                logger.info(f"CLI param overrides: {override_params}")
            except json.JSONDecodeError as e:
                print(f"ERROR: Invalid JSON in --params: {e}")
                sys.exit(1)
        # [S172 RUN-4 ROUTE-A / R1 BLOCKER 1] THE ONLY OPERATOR-AUTHORITY SEAM.
        # This branch is the real human `--run-pipeline --params` entry point,
        # so it -- and nothing else in the codebase -- may populate the
        # authority channel. The seven are MOVED out of `override_params`, not
        # copied: see `split_operator_pin_params` for the traced justification.
        override_params, _operator_pin = split_operator_pin_params(override_params)
        if _operator_pin:
            logger.info(
                "[S172-PIN] CLI supplied %d explicit warm-start key(s); moved "
                "from ordinary params into the operator-authority channel",
                len(_operator_pin),
            )
        result = watcher.run_pipeline(args.start_step, args.end_step, override_params,
                                      _operator_pin_params=_operator_pin,
                                      **({} if args.take_over_window is None else
                                         {"_operator_take_over": args.take_over_window}))
        if isinstance(result, dict) and result.get("work_done"):  # [B109] exits 1 below, by failed_step
            print(f"REFUSED AFTER WORK: {result['error']}")
        elif isinstance(result, dict) and result.get("loopback_start_refused"):  # [B109] no step ran
            print(f"NOT RUN: {result['error']}")
            sys.exit(3)
        if isinstance(result, dict):
            if result.get("blocked_by") in {
                "safety_halt",
                "step1_partial_warm_start_pin",
                "step1_unauthorized_warm_start_pin",
            }:
                sys.exit(1)
            if result.get("failed_step") is not None:
                sys.exit(_pipeline_failure_exit_code(result))

    elif args.daemon:
        watcher.run_daemon()

    # Phase 7 Part B: Dispatch handling
    elif hasattr(args, "dispatch_selfplay") and args.dispatch_selfplay:
        request = {"episodes": getattr(args, "episodes", 5)}
        dry = getattr(args, "dry_run", False)
        ok = watcher.dispatch_selfplay(request, dry_run=dry)
        sys.exit(0 if ok else 1)
    elif hasattr(args, "dispatch_learning_loop") and args.dispatch_learning_loop:
        dry = getattr(args, "dry_run", False)
        from agents.watcher_dispatch import dispatch_learning_entry

        ok = dispatch_learning_entry(
            watcher, args.dispatch_learning_loop, dry, args.retrain_request, parser)
        sys.exit(0 if ok else 1)
    elif hasattr(args, "process_requests") and args.process_requests:
        dry = getattr(args, "dry_run", False)
        count = watcher._scan_watcher_requests(dry_run=dry)
        print(f"Processed {count} request(s)")
        sys.exit(0)
    else:
        parser.print_help()



# ── Phase 7 Part B: Bind dispatch methods to WatcherAgent ──
bind_to_watcher(WatcherAgent)

if __name__ == "__main__":
    # Historical direct-file sweep commands clear only the legacy flag.
    main(legacy_clear=__spec__ is None)

