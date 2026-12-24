#!/usr/bin/env python3
"""
scripts_coordinator.py v1.4.0 - Universal ML Script Job Orchestrator

Executes script-based jobs across 26-GPU cluster for Steps 3, 4, and 5.
ML-agnostic: works with Neural Networks, XGBoost, Optuna, K-Fold CV.

Conforms to established environment protocols:
- distributed_config.json for node/GPU configuration
- ROCm env vars (HSA_OVERRIDE_GFX_VERSION, HIP_VISIBLE_DEVICES) for AMD
- CUDA env vars (CUDA_VISIBLE_DEVICES) for NVIDIA
- distributed_worker.py as execution wrapper
- File-based success detection (no stdout parsing)

Team Beta Recommendations (v1.3.0):
- Run ID scoping: {output_dir}/{run_id}/
- Manifest file: scripts_run_manifest.json for auditability
- Explicit failure modes: MISSING | EMPTY | INVALID_JSON | TIMEOUT

New in v1.4.0:
- --output-dir: Flexible output directory (default: full_scoring_results)
- --preserve-paths: Don't rewrite job output paths (for Step 5 compatibility)
- --dry-run: Print job distribution without execution
- Dynamic run ID based on output directory name
- manifest_version field in manifest

SCRIPT JOB SPEC v1.0:
{
    "job_id": "string",
    "script": "worker_script.py",
    "args": ["--arg1", "value1", ...],
    "expected_output": "path/to/output.json",
    "timeout": 7200
}

Usage:
    # Step 3 (default)
    python3 scripts_coordinator.py --jobs-file scoring_jobs.json
    
    # Step 5 (custom output)
    python3 scripts_coordinator.py --jobs-file anti_overfit_jobs.json \\
        --output-dir anti_overfit_results --preserve-paths

Author: Distributed PRNG Analysis System
Date: December 18, 2025
Version: 1.4.0
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# =============================================================================
# CONSTANTS (Established Environment Protocols)
# =============================================================================

ROCM_ENV_VARS = [
    "HSA_OVERRIDE_GFX_VERSION=10.3.0",
    "HSA_ENABLE_SDMA=0",
    "ROCM_PATH=/opt/rocm",
    "HIP_PATH=/opt/rocm/hip",
    "LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64:/opt/rocm/hip/lib:${LD_LIBRARY_PATH}",
    "PATH=/opt/rocm/bin:${PATH}",
]

STAGGER_LOCALHOST = 3.0   # seconds - CUDA init collision prevention
STAGGER_REMOTE = 2.0      # seconds - ROCm needs less separation

ROCM_HOSTNAMES = ['192.168.3.120', '192.168.3.154', '192.168.3.162', 'rig-6600', 'rig-6600b', 'rig-6600c']
# =============================================================================
# JOB BATCHING (Team Beta Approved - 2026-01-22)
# =============================================================================
# Prevents rig overload when dispatching large trial counts.
# Step-aware batching: Step 3 is 6-7x heavier than Step 2.5.
#
# TEAM BETA RULING (2026-01-22):
#   Step 3 exceeded validated envelope with cap=6 (GPU unknown states, crashes)
#   Step 3: cap=2, cooldown=10s
#   Step 2.5: cap=6, cooldown=5s (unchanged)

MAX_JOBS_PER_BATCH = 20          # Validated stable limit (benchmark: 100% success)
ENABLE_ALLOCATOR_RESET = True    # Reset memory between batches (drop_caches)

# HIP kernel cache clear (Team Beta ruling: Jan 23, 2026)
# Clears stale compiled kernels that cause "invalid device function" errors
# Set CLEAR_HIP_CACHE=0 to disable, CLEAR_HIP_CACHE=force to clear even localhost
CLEAR_HIP_CACHE = os.environ.get('CLEAR_HIP_CACHE', '1')  # Default ON for ROCm nodes

# ROCm warm-up barrier (Team Beta: Jan 23, 2026)
# Warms each GPU sequentially ONCE per node per run_id to reduce first-wave init/compile races
# Set WARMUP_ROCM=0 to disable, WARMUP_ROCM=force to include localhost
WARMUP_ROCM = os.environ.get('WARMUP_ROCM', '1')  # Default ON for ROCm nodes  # Default ON for ROCm nodes

# Step 2.5 and other steps (default)
DEFAULT_MAX_JOBS_PER_NODE_PER_BATCH = 6   # ROCm nodes crash with >6 simultaneous HIP inits
DEFAULT_INTER_BATCH_COOLDOWN = 5.0        # Seconds between batches

# Step 3 (Full Scoring) - heavier workload requires conservative limits
STEP3_MAX_JOBS_PER_NODE_PER_BATCH = 8     # Full GPU utilization (8 per node)
STEP3_INTER_BATCH_COOLDOWN = 5.0         # Standard cooldown (5s)

# Legacy aliases (for backward compatibility with any direct references)
MAX_JOBS_PER_NODE_PER_BATCH = DEFAULT_MAX_JOBS_PER_NODE_PER_BATCH
INTER_BATCH_COOLDOWN = DEFAULT_INTER_BATCH_COOLDOWN

# =============================================================================
# STEP DETECTION (Team Beta - 2026-01-22)
# =============================================================================

def detect_job_step(jobs_file: str, jobs: list = None) -> str:
    """
    Detect which pipeline step these jobs belong to.
    
    Returns:
        'step3' for Full Scoring jobs
        'step2.5' for Scorer Meta-Optimizer jobs
        'unknown' for other job types
    
    Detection methods (in priority order):
    1. Explicit 'job_type' field in job spec
    2. Jobs file name pattern
    3. Script name in job command
    """
    jobs_file_lower = jobs_file.lower() if jobs_file else ''
    
    # Method 1: Check job specs for explicit job_type
    if jobs:
        for job in jobs[:5]:  # Check first 5 jobs
            job_type = getattr(job, 'job_type', '')
            if job_type == 'full_scoring':
                return 'step3'
            elif job_type == 'scorer_trial':
                return 'step2.5'
    
    # Method 2: Jobs file name pattern
    if 'scoring_jobs' in jobs_file_lower and 'scorer' not in jobs_file_lower:
        return 'step3'
    if 'full_scoring' in jobs_file_lower:
        return 'step3'
    if 'scorer_jobs' in jobs_file_lower or 'scorer_trial' in jobs_file_lower:
        return 'step2.5'
    
    # Method 3: Check script names in jobs
    if jobs:
        for job in jobs[:5]:
            cmd = job.get('command', '') or job.get('script', '')
            if 'full_scoring_worker' in cmd:
                return 'step3'
            if 'scorer_trial_worker' in cmd:
                return 'step2.5'
    
    return 'unknown'


def get_step_aware_limits(step: str) -> tuple:
    """
    Get batching limits for the detected step.
    
    Returns:
        (max_jobs_per_node, cooldown_seconds, step_name)
    """
    if step == 'step3':
        return (STEP3_MAX_JOBS_PER_NODE_PER_BATCH, 
                STEP3_INTER_BATCH_COOLDOWN,
                'Step 3 (Full Scoring)')
    else:
        return (DEFAULT_MAX_JOBS_PER_NODE_PER_BATCH,
                DEFAULT_INTER_BATCH_COOLDOWN,
                f'Step 2.5/Other ({step})')



MANIFEST_VERSION = "1.0.0"
SCRIPT_JOB_SPEC_VERSION = "1.0"


# =============================================================================
# FAILURE MODES (Team Beta Recommendation 3)
# =============================================================================

class FailureMode:
    """Explicit failure modes - no ambiguity"""
    MISSING = "FILE_MISSING"
    EMPTY = "FILE_EMPTY"
    INVALID_JSON = "INVALID_JSON"
    TIMEOUT = "TIMEOUT"
    SSH_ERROR = "SSH_ERROR"
    EXECUTION_ERROR = "EXECUTION_ERROR"


# =============================================================================
# DATA CLASSES (ML/AI Friendly)
# =============================================================================

class LocalTreeError(RuntimeError):
    """[s36a B16] --local-tree launch was asked for outside a TFM tree, or
    [s38f W5] --job-base is not an absolute path, or [s42a W5b] a localhost job
    path still names the configured tree after mapping to the launch tree, or
    [s57f B-1] the Steps 2-3 verified-node list does not hold localhost."""


class RescoreError(RuntimeError):
    """[B137] the re-score of a discarded rig's jobs (--continue-manifest) is refused before any
    file is moved or job is run; main() prints one ERROR line and returns 2."""


class RescoreTooLongError(RescoreError):
    """[B137; owner 2026-12-11 12:11, answer 3] the jobs to re-score would not fit in the time the
    run has left; main() returns 4."""


# [B137; owner 2026-12-19 12:55, point 3] main() returns this when the re-score ran past the time
# the run had left and was stopped (its jobs' processes killed, its files set aside, nothing taken).
RESCORE_OVERRAN_RC = 5
# seconds between the stop signal (SIGTERM) and SIGKILL for a stopped re-score job and its children
RESCORE_KILL_GRACE_S = 5.0
# [s444a] seconds to wait for the processes to end after SIGKILL
RESCORE_SIGKILL_WAIT_S = 2.0
# [s444a; owner 2026-12-19 19:28, points 1 and 2] the stop comes this many seconds before the time left
# is used up, so the stop's record and the shell's ERROR line, or the tail after a re-score that ended
# in time (second check, merge, Phase 6), come before WATCHER's own kill of Step 3. A registered
# setting: agents/registry/parameter_registry.py, registry 'scripts_coordinator.py' (default and
# bounds there, read by rescore_margin_s() below); WATCHER reaches it through
# agent_manifests/full_scoring.json default_params and run_step3_full_scoring.sh --rescore-margin-s.
RESCORE_MARGIN_PARAM = 'rescore_margin_s'
RESCORE_MARGIN_REGISTRY = 'scripts_coordinator.py'


REGISTRY_REL = os.path.join('agents', 'registry', 'parameter_registry.py')


def _registry_file() -> Optional[Path]:
    """The parameter registry of this coordinator's tree, else of the working folder (the run tree
    run_step3_full_scoring.sh runs in). Loaded by path: importing the `agents` package would import
    WATCHER."""
    for base in (Path(__file__).resolve().parent, Path.cwd()):
        f = base / REGISTRY_REL
        if f.is_file():
            return f
    return None


def rescore_margin_s(value=None, source: Optional[Dict[str, Any]] = None) -> float:
    """[owner 2026-12-19 19:28, point 2] the margin in seconds: `value` (the CLI's) when given, else the
    registered default; checked against the registered bounds. RescoreError when the registry cannot be
    read, the setting is not registered, or the value is not a finite number inside its bounds. `source`
    (a dict) gets the registry file and its sha256 (CLAUDE.md section 1 rule 9)."""
    import math
    import importlib.util
    f = _registry_file()
    try:
        if f is None:
            raise FileNotFoundError(f"{REGISTRY_REL} is in neither {Path(__file__).resolve().parent} "
                                    f"nor {Path.cwd()}")
        spec_ = importlib.util.spec_from_file_location('_tfm_parameter_registry', f)
        mod = importlib.util.module_from_spec(spec_)
        spec_.loader.exec_module(mod)
        reg = mod.get_registry(RESCORE_MARGIN_REGISTRY)
        spec = reg.get_param(RESCORE_MARGIN_PARAM) if reg is not None else None
    except Exception as e:      # any load failure: a refusal, never a fall-back number
        raise RescoreError(f"the registered setting {RESCORE_MARGIN_PARAM} cannot be read from "
                           f"{f or REGISTRY_REL}: {type(e).__name__}: {e}") from None
    if source is not None:
        source.update({"registry_file": str(f), "registry_sha256": _sha256_file(f),
                       "registered_default": spec.default if spec is not None else None,
                       "given": value})
    if spec is None:
        raise RescoreError(f"the setting {RESCORE_MARGIN_PARAM} is not registered in "
                           f"agents/registry/parameter_registry.py ({RESCORE_MARGIN_REGISTRY})")
    raw = spec.default if value is None else value
    try:
        v = float(raw)
    except (TypeError, ValueError):
        v = float('nan')
    if isinstance(raw, bool) or not math.isfinite(v):
        raise RescoreError(f"{RESCORE_MARGIN_PARAM} is {raw!r}, not a finite number of seconds")
    ok, why = spec.validate_value(v)
    if not ok:
        raise RescoreError(f"{RESCORE_MARGIN_PARAM}: {why} (registered bounds "
                           f"{spec.min_value}..{spec.max_value})")
    return v


# [B137] the per-job line file, beside the manifest in this run's results folder
JOB_LOG_NAME = 'job_nodes.jsonl'


def write_json_atomic(path, obj) -> None:
    """[B137] write to a temporary file in the same folder, force it to disk, rename over `path`;
    a failed write leaves no half file behind."""
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    try:
        with open(tmp, 'w') as f:
            json.dump(obj, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.is_file():
            tmp.unlink()


def _sha256_file(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


class RunDirExistsError(RuntimeError):
    """[s297a; attack s293a A1; owner 2026-12-11 20:29] this start's results folder
    already exists. Raised before any job is sent; nothing is written into the folder."""


def new_run_id(output_dir: str) -> str:
    """[s297a] one run id per start: the old name (output-dir stem, local date and time to
    the second) plus 8 random hex characters, so two starts in one second, or in the
    repeated hour when daylight saving ends, get two folders. The date and time stay first,
    so the names still sort by start time within a second's resolution."""
    import secrets
    return (f"{Path(output_dir).stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            f"_{secrets.token_hex(4)}")


def claim_run_dir(path) -> Path:
    """[s297a] create this start's results folder, exist_ok=False. A folder that is already
    there is refused (RunDirExistsError) and nothing is written into it."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        p.mkdir(exist_ok=False)
    except FileExistsError:
        raise RunDirExistsError(
            f"the results folder {p} already exists, so it may hold another start's files. "
            f"Refused before any job was sent; nothing was written into it. What to do next: "
            f"make sure no other start is using that folder, then start again (a new start "
            f"gets a new folder name).") from None
    return p


# [s57f B-1] set by run_step3_full_scoring.sh / run_scorer_meta_optimizer.sh on the
# coordinator's command line: the nodes whose ramdisk copies verified in this run
VERIFIED_NODES_ENV = 'TFM_STEP23_VERIFIED_NODES'


def _checked_job_base(value: Optional[str]) -> Optional[str]:
    """[s38f W5] --job-base must be absolute. Job files hold absolute paths
    (generate_step3_scoring_jobs.py writes remote_base_path + suffix), so a
    relative base can never match one and would map nothing, silently."""
    if value is None or value == '':
        return None                      # unset = the localhost node's configured path
    if not os.path.isabs(str(value)):
        raise LocalTreeError(
            f"--job-base must be an absolute path (the tree the job files' absolute "
            f"paths were written against), got {value!r}")
    return value


@dataclass
class NodeConfig:
    """Node configuration from distributed_config.json"""
    hostname: str
    username: str
    gpu_count: int
    gpu_type: str
    script_path: str
    python_env: str
    max_concurrent: int = 12  # Max parallel jobs on this node
    # [s36a O-6] the node's hostname in the config file. Differs from `hostname`
    # only when a resolved execution set re-pointed the node to its profile endpoint
    # (step23_endpoints.py); ROCm detection keys on either, so a re-pointed rig is
    # still a ROCm node. Empty = same as hostname.
    config_hostname: str = ""
    
    @property
    def is_rocm(self) -> bool:
        return (self.hostname in ROCM_HOSTNAMES
                or (self.config_hostname or self.hostname) in ROCM_HOSTNAMES)
    
    @property
    def is_localhost(self) -> bool:
        return self.hostname in ['localhost', '127.0.0.1']
    
    @property
    def stagger_delay(self) -> float:
        return STAGGER_LOCALHOST if self.is_localhost else STAGGER_REMOTE


@dataclass
class Job:
    """Job specification from jobs file (SCRIPT JOB SPEC v1.0)"""
    job_id: str
    script: str
    args: List[str]
    expected_output: str
    chunk_file: str = ""
    seed_count: int = 0
    timeout: int = 7200


def clear_hip_cache_on_nodes(nodes: List[NodeConfig], run_id: str) -> None:
    """
    Clear HIP kernel cache once per node per run_id.
    
    Team Beta ruling (Jan 23, 2026):
    - B1: Once per node per run_id (NOT per batch/job)
    - B2: Non-fatal/idempotent (ignore failures)
    - B3: Configurable via CLEAR_HIP_CACHE env var
    - B4: Synchronous (wait before first wave)
    
    Fixes: "HIP error: invalid device function" from stale compiled kernels
    """
    if CLEAR_HIP_CACHE == '0':
        print("[PRE-FLIGHT] HIP cache clear disabled (CLEAR_HIP_CACHE=0)")
        return
    
    print(f"[PRE-FLIGHT] HIP cache clear for run_id={run_id}")
    
    # Select nodes to clear
    nodes_to_clear = []
    for node in nodes:
        # Skip localhost unless force mode
        if node.hostname == 'localhost' and CLEAR_HIP_CACHE != 'force':
            continue
        # ROCm detection: simple and stable (Team Beta required)
        is_rocm = 'rocm' in node.python_env.lower()
        if is_rocm or CLEAR_HIP_CACHE == 'force':
            nodes_to_clear.append(node)
    
    if not nodes_to_clear:
        print("[PRE-FLIGHT] No ROCm nodes to clear HIP cache")
        return
    
    node_names = [n.hostname for n in nodes_to_clear]
    print(f"[PRE-FLIGHT] Clearing HIP cache (once per run) on: {', '.join(node_names)}")
    
    cache_clear_cmd = "rm -rf ~/.cache/hip ~/.cache/amd_comgr ~/.cache/kernels 2>/dev/null || true"
    
    for node in nodes_to_clear:
        try:
            result = subprocess.run(
                ['ssh', '-o', 'ConnectTimeout=10', '-o', 'BatchMode=yes',
                 f'{node.username}@{node.hostname}', cache_clear_cmd],
                capture_output=True, text=True, timeout=30
            )
            if result.returncode == 0:
                print(f"[PRE-FLIGHT] {node.hostname}: cleared (ok)")
            else:
                print(f"[PRE-FLIGHT] {node.hostname}: cleared (warning: exit {result.returncode})")
        except subprocess.TimeoutExpired:
            print(f"[PRE-FLIGHT] {node.hostname}: timeout (continuing anyway)")
        except Exception as e:
            print(f"[PRE-FLIGHT] {node.hostname}: error {e} (continuing anyway)")


def warmup_rocm_on_nodes(nodes: List[NodeConfig], run_id: str) -> None:
    """
    Warm ROCm GPUs sequentially once per node per run_id.

    Goal: mitigate + diagnose first-wave transient failures caused by parallel HIP init
    and/or concurrent kernel compilation.

    Guardrails:
    - W1: Once per node per run_id (called once in run() pre-flight)
    - W2: Non-fatal/idempotent (ignore failures, log warning)
    - W3: Configurable via WARMUP_ROCM env var
    - W4: Synchronous barrier before first dispatch
    """
    if WARMUP_ROCM == '0':
        print("[PRE-FLIGHT] ROCm warm-up disabled (WARMUP_ROCM=0)")
        return

    # Select ROCm nodes (same stable heuristic as HIP cache clear)
    nodes_to_warm = []
    for node in nodes:
        if node.hostname == 'localhost' and WARMUP_ROCM != 'force':
            continue
        is_rocm = 'rocm' in node.python_env.lower()
        if is_rocm or WARMUP_ROCM == 'force':
            nodes_to_warm.append(node)

    if not nodes_to_warm:
        print("[PRE-FLIGHT] No ROCm nodes selected for warm-up")
        return

    node_names = [n.hostname for n in nodes_to_warm]
    print(f"[PRE-FLIGHT] ROCm warm-up barrier for run_id={run_id}")
    print(f"[PRE-FLIGHT] Warming GPUs sequentially on: {', '.join(node_names)}")

    # Tiny matmul per GPU; sequential loop prevents init storm.
    # Keep workload small but non-trivial to trigger kernel compile + synchronize.
    remote_py = r"""
import os
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
import torch
n = torch.cuda.device_count()
print(f'WARMUP gpu_count={n}')
for i in range(n):
    torch.cuda.set_device(i)
    x = torch.randn(512, 512, device='cuda')
    y = x @ x
    torch.cuda.synchronize()
print('WARMUP_OK')
"""

    for node in nodes_to_warm:
        try:
            # Run under node.python_env (venv python path from distributed_config.json)
            cmd = (
                f"{node.python_env} - << 'PY'\n"
                f"{remote_py}\n"
                f"PY"
            )
            result = subprocess.run(
                ['ssh', '-o', 'ConnectTimeout=10', '-o', 'BatchMode=yes',
                 f'{node.username}@{node.hostname}', cmd],
                capture_output=True, text=True, timeout=120
            )
            if result.returncode == 0:
                # Print a compact success line; keep stdout trimmed for logs
                print(f"[PRE-FLIGHT] {node.hostname}: warmup ok")
            else:
                print(f"[PRE-FLIGHT] {node.hostname}: warmup warning (exit {result.returncode})")
                if result.stderr:
                    print(f"[PRE-FLIGHT] {node.hostname}: stderr: {result.stderr.strip()[:300]}")
        except subprocess.TimeoutExpired:
            print(f"[PRE-FLIGHT] {node.hostname}: warmup timeout (continuing anyway)")
        except Exception as e:
            print(f"[PRE-FLIGHT] {node.hostname}: warmup error {e} (continuing anyway)")


@dataclass
class JobResult:
    """Execution result with explicit failure reason"""
    job_id: str
    success: bool
    node: str
    gpu_id: int
    runtime: float
    output_file: Optional[str] = None
    error: Optional[str] = None
    failure_mode: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


# =============================================================================
# SCRIPTS COORDINATOR
# =============================================================================

class ScriptsCoordinator:
    """
    Universal ML Script Job Orchestrator.
    
    Conforms to established environment protocols.
    Uses file-based success detection (no stdout parsing).
    ML-agnostic: works with any script-based worker.
    """
    
    def __init__(self, config_file: str, jobs_file: str,
                 output_dir: str = 'full_scoring_results',
                 preserve_paths: bool = False,
                 max_retries: int = 3, verbose: bool = False,
                 dry_run: bool = False,
                 local_tree: str = 'auto',
                 job_base: Optional[str] = None,
                 resolved_set: Any = None,
                 allow_unmapped_local_paths: bool = False):
        # [s36a B16] local_tree: 'config' = localhost jobs run in the localhost
        # node's configured script_path (behaviour before s36a); 'launch' = they run,
        # read and write in the directory this coordinator was started from (the run
        # tree); 'auto' (default) = 'launch' for run-scoped jobs, whose output paths
        # this coordinator owns and rewrites (Step 3), and 'config' under
        # --preserve-paths, where the worker owns its paths (Step 2 writes its results
        # under the home tree itself, scorer_trial_worker.py:559, coordinator.py:2603).
        # 'auto' also keeps 'config' when the launch directory is not a TFM tree.
        # Started from the configured tree, every mode is the behaviour before s36a.
        # Remote nodes always keep their configured script_path.
        # job_base: the tree the job files' absolute paths were written against
        # (default: the localhost node's configured script_path). Under 'launch',
        # localhost job paths under job_base are mapped to the launch tree.
        # resolved_set: [s36a O-6] a ResolvedExecutionSet (step23_endpoints.py) or
        # None; None = the config's addresses, unchanged.
        if local_tree not in ('auto', 'config', 'launch'):
            raise ValueError(f"local_tree must be 'auto', 'config' or 'launch', got {local_tree!r}")
        self.local_tree = local_tree
        self.job_base_arg = _checked_job_base(job_base)      # [s38f W5]
        self.job_base: Optional[str] = None
        self.resolved_set = resolved_set
        # [s42a W5b] True = the unmapped-path check warns and continues (hand-run override)
        self.allow_unmapped_local_paths = bool(allow_unmapped_local_paths)
        self.config_file = config_file
        self.jobs_file = jobs_file
        self.output_base_dir = output_dir
        self.preserve_paths = preserve_paths
        self.max_retries = max_retries
        self.verbose = verbose
        self.dry_run = dry_run
        
        # Dynamic run ID based on output directory (v1.4.0); [s297a] unique per start
        self.run_id = new_run_id(output_dir)
        self.output_dir = f"{output_dir}/{self.run_id}"
        
        self.nodes: List[NodeConfig] = []
        self.jobs: List[Job] = []
        self.results: List[JobResult] = []
        self.results_lock = threading.Lock()
        self.failed_jobs: List[Job] = []
        # [B137; owner 2026-12-11 08:57: "the manifest records which job went to which machine"]
        # per job: the machine it was planned for, every attempt (a failed one stays, with its
        # machine), and the machine whose file is the job's result (accepted_node). Kept only for
        # run-scoped jobs (Step 3); --preserve-paths (Step 2) and a dry run record nothing new.
        self.job_record: Dict[str, Dict[str, Any]] = {}
        self._job_log_path: Optional[Path] = None
        self._phase = 'first'
        self.jobs_file_sha256: Optional[str] = None
        # [B137; owner 2026-12-19 12:55, point 3] the re-score's stop: set when its time is used up;
        # localhost processes started by _run_local while it runs, by pid (each its own process group)
        self._started_mono = time.monotonic()
        self._rescore_stop: Optional[threading.Event] = None
        self._rescore_deadline: Optional[float] = None   # [B137 r3, Beta R1 Q3] monotonic; set in rescore()
        self._live_procs: Dict[int, subprocess.Popen] = {}
        self._procs_started: List[int] = []
        self._stopped_pids: List[int] = []
        # [s444a; owner 2026-12-19 19:28, point 1] the re-score's job processes stay in Step 3's process
        # group (WATCHER's kill of Step 3 reaches them); the stop ends each job's process and its children
        # by pid. Per job leader: every process seen in its tree, pid -> start time (a reused pid is
        # never signalled).
        self._job_trees: Dict[int, Dict[int, str]] = {}
        
        # Log warning for preserve_paths (Team Beta recommendation)
        if preserve_paths:
            logging.warning(
                "⚠️  --preserve-paths enabled: Coordinator will NOT rewrite output paths. "
                "Worker is responsible for path uniqueness."
            )
    
    def load_config(self) -> List[NodeConfig]:
        """Load cluster configuration from distributed_config.json"""
        with open(self.config_file) as f:
            config = json.load(f)
        
        raw_nodes = config.get('nodes', [])
        # [s36a B16] the base the job files were written against: the localhost
        # node's CONFIGURED path (before any launch-tree mapping). This is the value
        # the old hard-coded "/home/michael/distributed_prng_analysis" stood for.
        if self.job_base_arg:
            self.job_base = str(self.job_base_arg).rstrip('/')
        else:
            _loc = next((n for n in raw_nodes
                         if n.get('hostname') in ('localhost', '127.0.0.1')),
                        raw_nodes[0] if raw_nodes else None)
            self.job_base = str(_loc['script_path']).rstrip('/') if _loc else None

        # [s36a O-6] with a resolved set, nodes outside it are dropped and each
        # node's hostname becomes its profile endpoint (execution_set.filter_config_nodes);
        # with none, the list is used exactly as read.
        if self.resolved_set is not None:
            from step23_endpoints import repoint
            pairs = repoint(raw_nodes, self.resolved_set, consumer='ScriptsCoordinator')
        else:
            pairs = [(n, n['hostname']) for n in raw_nodes]

        mode = self.local_tree
        if mode == 'auto':
            mode = 'config' if self.preserve_paths else 'launch'
        launch_tree = str(Path.cwd().resolve()) if mode == 'launch' else None
        # [s38f W5] the localhost node's configured path, kept for the unmapped-path check
        _cfg_loc = next((n for n in raw_nodes
                         if n.get('hostname') in ('localhost', '127.0.0.1')), None)
        self.configured_local_path = (str(_cfg_loc['script_path']).rstrip('/')
                                      if _cfg_loc else None)
        if launch_tree is not None and not (Path(launch_tree) / 'distributed_worker.py').exists():
            if self.local_tree == 'launch':
                raise LocalTreeError(
                    f"--local-tree launch: {launch_tree} has no distributed_worker.py, so it "
                    f"is not a TFM tree; start the step from its tree")
            # auto: not a tree -> configured path
            # [s38f W2] say so, once, when that differs from where we were started: a
            # run-scoped job set (auto chose 'launch' above) will run its localhost
            # jobs in the configured tree, not here. Started from the configured tree
            # itself nothing prints, so a plain run's output is as before.
            if (self.configured_local_path is not None
                    and os.path.realpath(self.configured_local_path) != launch_tree):
                self._notice_auto_fallback(launch_tree)
            launch_tree = None
        self.effective_local_tree = 'launch' if launch_tree is not None else 'config'

        self.nodes = []
        for node_data, cfg_host in pairs:
            node = NodeConfig(
                hostname=node_data['hostname'],
                username=node_data.get('username', 'michael'),
                gpu_count=node_data['gpu_count'],
                gpu_type=node_data.get('gpu_type', 'unknown'),
                script_path=node_data['script_path'],
                python_env=node_data['python_env'],
                max_concurrent=node_data.get('max_concurrent_script_jobs', node_data['gpu_count']),
                config_hostname=cfg_host,
            )
            if launch_tree is not None and node.is_localhost:
                node.script_path = launch_tree      # [s36a B16] localhost = the launch tree
            self.nodes.append(node)

        # [s57f B-1] owner 2026-12-02 13:04 ("lets check the rigs"): Steps 2-3 set
        # TFM_STEP23_VERIFIED_NODES on this command line to the nodes whose ramdisk copies
        # verified in the run's preload (ramdisk_preload.sh). A node resolved here that is not
        # in it gets no job (WARNING names it), whatever the config or the map now says. Unset
        # (every other caller) = no filter, as before.
        _verified = os.environ.get(VERIFIED_NODES_ENV)
        if _verified is not None:
            _ok = set(_verified.split())
            _kept = []
            for node in self.nodes:
                if node.hostname in _ok or (node.is_localhost and _ok & {'localhost', '127.0.0.1'}):
                    _kept.append(node)
                else:
                    print(f"WARNING: [s57f] {node.hostname} ({node.config_hostname or node.hostname}): "
                          f"ramdisk copies not verified in this run's preload; no jobs go to it")
            if any(n.is_localhost for n in self.nodes) and not any(n.is_localhost for n in _kept):
                raise LocalTreeError(
                    f"{VERIFIED_NODES_ENV} does not list localhost: its ramdisk copies were not "
                    f"verified, and localhost runs every retried job")
            self.nodes = _kept
        
        return self.nodes

    def _map_path_for_node(self, node: NodeConfig, value: str) -> str:
        """[s36a B16] A job path as `node` must see it.

        Only under local_tree='launch' and only for localhost: a path equal to or
        under job_base is moved to the launch tree. Remote nodes, and 'config' mode,
        get the value unchanged.
        """
        if (getattr(self, 'effective_local_tree', 'config') != 'launch'
                or not node.is_localhost or not getattr(self, 'job_base', None)):
            return value
        base = self.job_base
        tree = node.script_path.rstrip('/')
        if not isinstance(value, str) or base == tree:
            return value
        if value == tree or value.startswith(tree + '/'):
            return value        # [s38f W6] already in the launch tree (nested run tree)
        if value == base:
            return tree
        if value.startswith(base + '/'):
            return tree + value[len(base):]
        return value
    
    def _notice_auto_fallback(self, cwd: str) -> None:
        """[s38f W2] one line: 'auto' fell back to the configured tree."""
        print(f"NOTICE: --local-tree auto: {cwd} is not a TFM tree (no distributed_worker.py); "
              f"localhost jobs run in the configured tree {self.configured_local_path}")

    def _unmapped_localhost_paths(self) -> List[Tuple[str, str]]:
        """[s38f W5] (job_id, value) for each localhost job value that, after
        mapping, still names the configured localhost tree (compared by real path,
        so a symlink to it counts) and not the launch tree. Only under an effective
        'launch' with a launch tree different from the configured one; else []."""
        loc = next((n for n in self.nodes if n.is_localhost), None)
        cfg = getattr(self, 'configured_local_path', None)
        if (getattr(self, 'effective_local_tree', 'config') != 'launch'
                or loc is None or not cfg):
            return []
        cfg_real = os.path.realpath(cfg)
        tree_real = os.path.realpath(loc.script_path)
        if cfg_real == tree_real:
            return []

        def under(p: str, root: str) -> bool:
            return p == root or p.startswith(root.rstrip('/') + '/')

        def reads(v: str, mapped: bool) -> str:
            # [s45f W5b-1] where the localhost worker would read v: its cwd is the launch
            # tree (_build_command: cd to node.script_path), so a relative value resolves there
            m = self._map_path_for_node(loc, v) if mapped else v
            return os.path.realpath(os.path.join(loc.script_path, m))

        hits: List[Tuple[str, str]] = []
        for job in self.jobs:
            # [s45f W5b-1] job.script too: the payload sends it unmapped (_build_command)
            for i, v in enumerate([job.script] + list(job.args) + [job.expected_output]):
                if not isinstance(v, str) or not v:
                    continue
                seen = [reads(v, i > 0)]
                if v.startswith('-') and '=' in v:
                    # [s45f W5b-1] --opt=VALUE: VALUE is never mapped (whole tokens only)
                    seen.append(reads(v.split('=', 1)[1], False))
                if any(under(m, cfg_real) and not under(m, tree_real) for m in seen):
                    hits.append((job.job_id, v))
        return hits

    def load_jobs(self) -> List[Job]:
        """Load jobs from jobs file (dynamic count)"""
        with open(self.jobs_file, 'rb') as f:
            _raw = f.read()
        import hashlib
        self.jobs_file_sha256 = hashlib.sha256(_raw).hexdigest()   # [B137; CLAUDE.md rule 9]
        jobs_data = json.loads(_raw)
        
        self.jobs = []
        for job_data in jobs_data:
            original_output = job_data['expected_output']
            
            if self.preserve_paths:
                # Step 5 mode: Use original paths as-is
                scoped_output = original_output
                updated_args = job_data.get('args', [])
            else:
                # Step 3 mode: Rewrite to run-scoped directory
                filename = Path(original_output).name
                scoped_output = f"{self.output_dir}/{filename}"
                updated_args = self._update_args_output_path(
                    job_data.get('args', []), 
                    scoped_output
                )
            
            job = Job(
                job_id=job_data['job_id'],
                script=job_data['script'],
                args=updated_args,
                expected_output=scoped_output,
                chunk_file=job_data.get('chunk_file', ''),
                seed_count=job_data.get('seed_count', 0),
                timeout=job_data.get('timeout', 7200)
            )
            self.jobs.append(job)
        
        return self.jobs
    
    def _update_args_output_path(self, args: List[str], new_output: str) -> List[str]:
        """Update --output-file argument to use run-scoped path"""
        updated_args = []
        skip_next = False
        found_output = False
        
        for i, arg in enumerate(args):
            if skip_next:
                skip_next = False
                continue
            
            if arg == '--output-file' and i + 1 < len(args):
                updated_args.append(arg)
                # Use absolute path for clarity
                # [s36a B16] was a hard-coded "/home/michael/distributed_prng_analysis";
                # now the job base read from the config (same value with the committed
                # config). Each node gets it mapped to its own tree at command build.
                script_path = self.job_base or "."
                updated_args.append(f"{script_path}/{new_output}")
                skip_next = True
                found_output = True
            else:
                updated_args.append(arg)
        
        return updated_args
    
    def _create_output_dirs(self):
        """Create run-scoped output directory on all nodes"""
        if self.preserve_paths:
            # For Step 5, create the base output directory only
            base_dir = Path(self.output_base_dir)
            print(f"  Creating base output directory: {base_dir}")
        else:
            print(f"  Creating output directories: {self.output_dir}")
        
        for node in self.nodes:
            if self.preserve_paths:
                path = f"{node.script_path}/{self.output_base_dir}"
            else:
                path = f"{node.script_path}/{self.output_dir}"
            
            if node.is_localhost:
                Path(path).mkdir(parents=True, exist_ok=True)
            else:
                try:
                    subprocess.run(
                        ['ssh', f'{node.username}@{node.hostname}', f'mkdir -p "{path}"'],
                        capture_output=True, timeout=10, check=True
                    )
                except Exception as e:
                    print(f"    WARNING: Failed to create dir on {node.hostname}: {e}")
    
    def assign_jobs_to_nodes(self) -> Dict[str, List[Job]]:
        """Distribute jobs proportionally by GPU count"""
        total_gpus = sum(n.gpu_count for n in self.nodes)
        assignments = {n.hostname: [] for n in self.nodes}
        
        # Round-robin assignment weighted by GPU capacity
        node_index = 0
        gpu_cursors = [0] * len(self.nodes)
        
        for job in self.jobs:
            # Find next node with available GPU slot
            assigned = False
            for _ in range(len(self.nodes) * 2):  # Prevent infinite loop
                node = self.nodes[node_index]
                assignments[node.hostname].append(job)
                gpu_cursors[node_index] = (gpu_cursors[node_index] + 1) % node.gpu_count
                node_index = (node_index + 1) % len(self.nodes)
                assigned = True
                break
            
            if not assigned:
                # Fallback: assign to first node
                assignments[self.nodes[0].hostname].append(job)
        
        return assignments
    
    def _reset_allocator_state(self):
        """
        Reset memory allocator on remote ROCm nodes.
        
        Mirrors benchmark_sample_sizes_v2.sh behavior:
        - sync filesystems
        - drop page cache (echo 3 > drop_caches)
        
        Note: localhost reset intentionally skipped (CUDA manages its own memory).
        """
        if not ENABLE_ALLOCATOR_RESET:
            return
            
        print("  Resetting allocator state on ROCm nodes...")
        for node in self.nodes:
            if not node.is_localhost:
                try:
                    subprocess.run(
                        ['ssh', f'{node.username}@{node.hostname}',
                         'sync && echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null 2>&1 || true'],
                        capture_output=True, timeout=10
                    )
                except Exception as e:
                    print(f"    Warning: Failed to reset {node.hostname}: {e}")
        time.sleep(2)  # Brief pause for stability
        print("  Allocator reset complete")

    def run(self) -> Dict[str, Any]:
        """Execute all jobs and return results"""
        start_time = time.time()
        
        # Load configuration and jobs
        self.load_config()
        self.load_jobs()
        
        print("=" * 60)
        print(f"SCRIPTS COORDINATOR v1.4.0 - Universal ML Orchestrator")
        print("=" * 60)
        print(f"  Run ID: {self.run_id}")
        print(f"  Output: {self.output_dir if not self.preserve_paths else self.output_base_dir}")
        print(f"  Preserve Paths: {self.preserve_paths}")
        # [s36a] where each node runs, and which addresses (B16, O-6). Printed only
        # when something differs from the config, so a plain run's output is as before.
        _loc = next((n for n in self.nodes if n.is_localhost), None)
        if self.resolved_set is not None or (
                _loc is not None and self.job_base and _loc.script_path.rstrip('/') != self.job_base):
            print(f"  Local tree: {self.effective_local_tree} (job base: {self.job_base})")
            for n in self.nodes:
                _cfg = f" (config {n.config_hostname})" if n.config_hostname and n.config_hostname != n.hostname else ""
                print(f"    node {n.hostname}{_cfg}: tree {n.script_path}{' ROCm' if n.is_rocm else ''}")
        if self.resolved_set is not None:
            print(f"  Execution set: {self.resolved_set.describe()}")
        # [s38f W5] a localhost job that still names the configured tree after mapping
        # (a --job-base that is not the base the jobs were written with, or a symlink)
        # would read or write there, not in the launch tree.
        # [s42a W5b] it now STOPS the run (LocalTreeError -> main(): ERROR line, rc 2),
        # before _create_output_dirs and before any dispatch, unless
        # --allow-unmapped-local-paths (a deliberate hand run): then a WARNING, as s38f.
        _unmapped = self._unmapped_localhost_paths()
        if _unmapped:
            _jobs = sorted({j for j, _ in _unmapped})
            _what = (f"{len(_jobs)} localhost job(s) still name the configured tree "
                     f"{self.configured_local_path} after mapping to {_loc.script_path} "
                     f"(job base {self.job_base}); first: job {_unmapped[0][0]} {_unmapped[0][1]}")
            logging.warning("[s38f W5] unmapped configured-tree paths on localhost: %s",
                            _unmapped[:5])
            if not self.allow_unmapped_local_paths:
                raise LocalTreeError(
                    f"{_what}. Refused: these jobs would read or write the configured tree, "
                    f"not the launch tree. Fix --job-base (the tree the job files were written "
                    f"against), or pass --allow-unmapped-local-paths for a deliberate hand run.")
            print(f"WARNING: {_what} (--allow-unmapped-local-paths: continuing)")
        print(f"  Nodes: {len(self.nodes)}")
        print(f"  Total GPUs: {sum(n.gpu_count for n in self.nodes)}")
        print(f"  Jobs: {len(self.jobs)}")
        if self.dry_run:
            print(f"  Mode: DRY RUN (no execution)")
        print("=" * 60)

        # [s297a; attack s293a A1; owner 2026-12-11 20:29] this start's own results folder (the
        # one the manifest goes into), created with exist_ok=False before anything is created
        # on a node and before any job is sent. Already there: RunDirExistsError (main(): ERROR
        # line, rc 2), nothing written into it. Under --preserve-paths the jobs keep their own
        # paths and no run folder is made here (unchanged).
        if not self.preserve_paths:
            claim_run_dir(self._manifest_dir())

        # Create run-scoped output directories
        self._create_output_dirs()
        
        # Assign jobs to nodes
        assignments = self.assign_jobs_to_nodes()
        
        print("Job Distribution:")
        for hostname, jobs in assignments.items():
            node = next(n for n in self.nodes if n.hostname == hostname)
            print(f"  {hostname} ({node.gpu_count} GPUs): {len(jobs)} jobs")
        
        # Dry run - stop here
        if self.dry_run:
            print("-" * 60)
            print("DRY RUN - Job assignments:")
            for hostname, jobs in assignments.items():
                print(f"\n  {hostname}:")
                for j in jobs[:5]:  # Show first 5
                    print(f"    - {j.job_id}: {j.script}")
                if len(jobs) > 5:
                    print(f"    ... and {len(jobs) - 5} more")
            print("-" * 60)
            print("DRY RUN complete. No jobs executed.")
            return {
                "status": "dry_run",
                "run_id": self.run_id,
                "total_jobs": len(self.jobs),
                "assignments": {h: len(j) for h, j in assignments.items()}
            }
        
        print("-" * 60)
        if not self.preserve_paths:
            # [B137] the plan, one line per job, on disk before the first job is sent
            self._job_log_path = self._manifest_dir() / JOB_LOG_NAME
            self._plan_record(assignments)
        # Clear HIP cache once per run (Team Beta: Jan 23, 2026)
        clear_hip_cache_on_nodes(self.nodes, self.run_id)
        warmup_rocm_on_nodes(self.nodes, self.run_id)

        
        print("Executing jobs...")
        print("-" * 60)
        
        # Check if batching needed
        total_jobs = len(self.jobs)
        if total_jobs > MAX_JOBS_PER_BATCH:
            # Step-aware batching (Team Beta 2026-01-22)
            detected_step = detect_job_step(self.jobs_file, self.jobs)
            effective_max_per_node, effective_cooldown, step_name = get_step_aware_limits(detected_step)
            
            # Batched execution
            num_batches = (total_jobs + MAX_JOBS_PER_BATCH - 1) // MAX_JOBS_PER_BATCH
            print(f"  [BATCH MODE] {total_jobs} jobs → {num_batches} batches of ≤{MAX_JOBS_PER_BATCH}")
            print(f"  [STEP-AWARE] Detected: {step_name}")
            print(f"  [STEP-AWARE] Limits: max_per_node={effective_max_per_node}, cooldown={effective_cooldown}s")
            
            # Build job queues per node
            node_queues = {}
            for node in self.nodes:
                node_queues[node.hostname] = list(assignments[node.hostname])
            
            # Form batches respecting per-node limits (using step-aware value)
            all_batches = []
            while any(node_queues.values()):
                batch = []
                for node in self.nodes:
                    queue = node_queues[node.hostname]
                    take = min(len(queue), effective_max_per_node)
                    for _ in range(take):
                        if len(batch) < MAX_JOBS_PER_BATCH:
                            batch.append((node, queue.pop(0)))
                if batch:
                    all_batches.append(batch)
            
            num_batches = len(all_batches)
            print(f"  [BATCH MODE] {total_jobs} jobs → {num_batches} batches (max {effective_max_per_node}/node)")
            
            # Process batches
            for batch_num, batch_jobs in enumerate(all_batches):
                
                print(f"\n  {'='*50}")
                print(f"  [BATCH {batch_num + 1}/{num_batches}] {len(batch_jobs)} jobs")
                print(f"  {'='*50}")
                
                # Reset allocator before batch (except first)
                if batch_num > 0:
                    self._reset_allocator_state()
                    print(f"  Cooling down {effective_cooldown}s...")
                    time.sleep(effective_cooldown)
                
                # Group batch jobs by node
                batch_by_node = {}
                for node, job in batch_jobs:
                    if node.hostname not in batch_by_node:
                        batch_by_node[node.hostname] = []
                    batch_by_node[node.hostname].append(job)
                
                # Launch node executor threads for this batch
                threads = []
                for node in self.nodes:
                    node_jobs = batch_by_node.get(node.hostname, [])
                    if node_jobs:
                        t = threading.Thread(
                            target=self._node_executor,
                            args=(node, node_jobs),
                            name=f"executor-{node.hostname}-batch{batch_num}"
                        )
                        threads.append(t)
                        t.start()
                
                # Wait for batch to complete
                for t in threads:
                    t.join()
                
                # Batch summary
                batch_successful = sum(1 for r in self.results[-len(batch_jobs):] if r.success)
                print(f"  [BATCH {batch_num + 1}] Complete: {batch_successful}/{len(batch_jobs)} successful")
        else:
            # Original non-batched execution for small job counts
            threads = []
            for node in self.nodes:
                node_jobs = assignments[node.hostname]
                if node_jobs:
                    t = threading.Thread(
                        target=self._node_executor,
                        args=(node, node_jobs),
                        name=f"executor-{node.hostname}"
                    )
                    threads.append(t)
                    t.start()
            
            # Wait for all threads
            for t in threads:
                t.join()
        
        # Retry failures on localhost
        if self.failed_jobs and self.max_retries > 0:
            self._retry_on_localhost()
        
        # Compile results
        runtime = time.time() - start_time
        successful = sum(1 for r in self.results if r.success)
        failed = len(self.results) - successful
        
        # Build results dict
        results = {
            "status": "complete" if failed == 0 else "partial",
            "run_id": self.run_id,
            "total_jobs": len(self.jobs),
            "successful": successful,
            "failed": failed,
            "runtime_seconds": round(runtime, 1),
            "timestamp": datetime.now().isoformat(),
            "output_dir": self.output_dir if not self.preserve_paths else self.output_base_dir,
            "preserve_paths": self.preserve_paths,
            "nodes": {
                n.hostname: {
                    "jobs": len(assignments.get(n.hostname, [])),
                    "successful": sum(1 for r in self.results if r.node == n.hostname and r.success),
                    "failed": sum(1 for r in self.results if r.node == n.hostname and not r.success),
                    "gpu_count": n.gpu_count,
                    "gpu_type": n.gpu_type
                }
                for n in self.nodes
            },
            "jobs": [asdict(r) for r in self.results]
        }
        
        # Write manifest (Team Beta Recommendation 2)
        if not self.preserve_paths:
            self._write_manifest(results)
        
        print("=" * 60)
        print("EXECUTION COMPLETE")
        print("=" * 60)
        print(f"  Run ID: {self.run_id}")
        print(f"  Total jobs: {len(self.jobs)}")
        print(f"  Successful: {successful}")
        print(f"  Failed: {failed}")
        print(f"  Runtime: {runtime:.1f}s")
        print(f"  Output: {self.output_dir if not self.preserve_paths else self.output_base_dir}")
        print("=" * 60)
        
        return results
    
    def _manifest_dir(self) -> Path:
        """[s36a B16] the local node's tree (the launch tree under --local-tree launch);
        nodes[0] is localhost in the committed config, so 'config' mode is unchanged.
        [s297a] factored out: run() claims this folder, _write_manifest writes into it."""
        _local = next((n for n in self.nodes if n.is_localhost), self.nodes[0])
        return Path(_local.script_path) / self.output_dir

    def _write_manifest(self, results: Dict[str, Any]):
        """Write run manifest for auditability (Team Beta Recommendation 2)"""
        manifest = {
            "manifest_version": MANIFEST_VERSION,
            "script_job_spec_version": SCRIPT_JOB_SPEC_VERSION,
            "run_id": self.run_id,
            "timestamp": datetime.now().isoformat(),
            "config_file": self.config_file,
            "jobs_file": self.jobs_file,
            "jobs_expected": len(self.jobs),
            "jobs_completed": results['successful'],
            "jobs_failed": results['failed'],
            "runtime_seconds": results['runtime_seconds'],
            "output_dir": self.output_dir,
            "outputs": [
                r['output_file'] for r in results['jobs'] if r['success']
            ],
            "failures": [
                {
                    "job_id": r['job_id'],
                    "failure_mode": r.get('failure_mode'),
                    "error": r.get('error')
                }
                for r in results['jobs'] if not r['success']
            ],
            "nodes": results['nodes']
        }
        # [B137] which job went to which machine, and the hashes of the two inputs that name them
        # (CLAUDE.md section 1 rule 9). The fields above keep their meaning.
        if self.job_record:
            manifest["jobs_file_sha256"] = self.jobs_file_sha256
            manifest["config_file_sha256"] = _sha256_file(self.config_file)
            manifest["job_log"] = JOB_LOG_NAME
            manifest["jobs"] = self.job_record
        
        # Write to run-scoped directory
        # [s36a B16] the local node's tree (the launch tree under --local-tree launch);
        # nodes[0] is localhost in the committed config, so 'config' mode is unchanged.
        manifest_path = self._manifest_dir() / "scripts_run_manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        
        write_json_atomic(manifest_path, manifest)     # [B137] temporary file, then rename
        
        print(f"  Manifest: {manifest_path}")
    
    # ------------------------------------------------------------------ [B137] job record
    def _job_log(self, line: Dict[str, Any]) -> None:
        """[B137] one line in job_nodes.jsonl, forced to disk, so the record survives a coordinator
        that dies half way (it is for tracing; such a run still stops)."""
        if self._job_log_path is None:
            return
        with open(self._job_log_path, 'a') as f:
            f.write(json.dumps(line, sort_keys=True) + '\n')
            f.flush()
            os.fsync(f.fileno())

    def _plan_record(self, assignments: Dict[str, List[Job]]) -> None:
        now = datetime.now().isoformat()
        for host, jobs in assignments.items():
            for job in jobs:
                rec = self.job_record.setdefault(job.job_id, {
                    "output_file": Path(job.expected_output).name,
                    "planned_node": host, "accepted_node": None, "attempts": []})
                self._job_log({"event": "plan", "phase": self._phase, "job_id": job.job_id,
                               "node": host, "output_file": rec["output_file"], "time": now})

    def _note_attempt(self, job: Job, result: JobResult, phase: Optional[str] = None) -> None:
        """[B137] the caller holds results_lock. The job's accepted machine is the machine of its
        last attempt when that attempt succeeded, else none."""
        rec = self.job_record.get(job.job_id)
        if rec is None:
            return
        att = {"phase": phase or self._phase, "node": result.node, "gpu_id": result.gpu_id,
               "success": bool(result.success), "failure_mode": result.failure_mode,
               "error": result.error[:500] if result.error else None,
               "runtime": round(float(result.runtime), 3), "ended": result.timestamp}
        rec["attempts"].append(att)
        rec["accepted_node"] = result.node if result.success else None
        self._job_log(dict(att, event="end", job_id=job.job_id))

    # ------------------------------------------------------------------ [B137] re-score
    def rescore(self, manifest_path: str, redo_nodes: List[str], time_left_s: Optional[float],
                margin_s: Optional[float] = None) -> Dict[str, Any]:
        """[B137; owner 2026-12-11 08:57 and 12:11] re-score on localhost every job whose result was
        to come from one of `redo_nodes` (rigs whose results run_step3_full_scoring.sh discarded),
        in this run's own results folder, and add the attempts to its manifest. Refused (RescoreError,
        nothing moved, no job run) when the manifest is not this run's or has no job record, when
        the job file or the config changed since the first pass (sha256), when localhost is not in
        the config, when `time_left_s` is not a finite number (None = no limit: WATCHER's Step 3
        limit is 0, s444a) or the margin is not a registered value, and (RescoreTooLongError) when
        the jobs would not fit in `time_left_s` minus the margin: the estimate is the slowest job
        localhost scored in this run, plus its stagger, per round of its workers (owner 2026-12-19
        12:55, point 3: else the slowest job any rig scored); with no such job there is no
        measurement, and the re-score is refused too. A file already at a re-scored job's localhost
        path is moved aside first (a failed re-score must not pass on an old file); every move is
        recorded "moving" before it and "moved" after it in job_nodes.jsonl (owner 2026-12-19 19:28,
        point 4)."""
        import math
        no_limit = time_left_s is None
        if not no_limit:
            try:
                ok_num = not isinstance(time_left_s, bool) and math.isfinite(float(time_left_s))
            except (TypeError, ValueError):
                ok_num = False
            if not ok_num:          # [s444a; owner 2026-12-19 19:28, point 6] nan/inf: refused
                raise RescoreError(f"--time-left-s is {time_left_s!r}, not a finite number of seconds")
            time_left_s = float(time_left_s)
        margin_from: Dict[str, Any] = {}
        margin = 0.0 if no_limit else rescore_margin_s(margin_s, margin_from)
        mpath = Path(manifest_path)
        try:
            with open(mpath) as f:
                man = json.load(f)
        except (OSError, ValueError) as e:
            raise RescoreError(f"the run manifest {mpath} cannot be read: {e}") from None
        rec = man.get("jobs") if isinstance(man, dict) else None
        if not isinstance(rec, dict) or not rec or not man.get("run_id"):
            raise RescoreError(f"{mpath} holds no per-job record (which job went to which machine)")
        redo = sorted(set(redo_nodes))
        if not redo or any(h in ('localhost', '127.0.0.1') for h in redo):
            raise RescoreError(f"--redo-nodes must name the discarded rigs, not localhost; got {redo}")
        self.config_file = man.get("config_file") or self.config_file
        if _sha256_file(self.config_file) != man.get("config_file_sha256"):
            raise RescoreError(f"the config {self.config_file} is not the one the jobs were sent with "
                               f"(sha256 recorded {man.get('config_file_sha256')})")
        self.run_id = man["run_id"]
        self.output_dir = f"{self.output_base_dir}/{self.run_id}"
        self.load_config()
        self.load_jobs()
        if self.jobs_file_sha256 != man.get("jobs_file_sha256"):
            raise RescoreError(f"the job file {self.jobs_file} changed since the jobs were sent "
                               f"(sha256 recorded {man.get('jobs_file_sha256')}, now {self.jobs_file_sha256})")
        mine = self._manifest_dir() / "scripts_run_manifest.json"
        if not mine.is_file() or mine.resolve() != mpath.resolve():
            raise RescoreError(f"{mpath} is not this run's manifest ({mine})")
        if set(rec) != {j.job_id for j in self.jobs}:
            raise RescoreError(f"the job record in {mpath} does not name this job file's jobs")
        loc = next((n for n in self.nodes if n.is_localhost), None)
        if loc is None:
            raise RescoreError(f"localhost is not in {self.config_file}; it is the checked machine")
        redo_jobs = [j for j in self.jobs if rec[j.job_id].get("accepted_node") in redo]
        workers = max(1, min(loc.gpu_count, loc.max_concurrent))      # as _node_executor
        # [owner 2026-12-19 12:55, point 3] the slowest job localhost scored in this run; when localhost
        # scored none, the slowest job any rig scored in this run (the rigs' own measured times), with
        # localhost's staggers either way. A measurement is a successful attempt with a runtime > 0.
        measured = {"localhost": [], "rigs": []}
        for jid, r in rec.items():
            for a in r.get("attempts", []):
                try:
                    secs = float(a.get("runtime"))
                except (TypeError, ValueError):
                    continue
                if a.get("success") and math.isfinite(secs) and secs > 0:
                    src = "localhost" if a.get("node") in (loc.hostname, 'localhost', '127.0.0.1') else "rigs"
                    measured[src].append((secs, jid, a.get("node")))
        source = "localhost" if measured["localhost"] else ("rigs" if measured["rigs"] else None)
        slowest = max(measured[source]) if source else None
        estimate = 0.0
        budget = None if no_limit else time_left_s - margin
        if redo_jobs and source is not None:
            rounds = math.ceil(len(redo_jobs) / workers)
            estimate = rounds * (slowest[0] + loc.stagger_delay) + (workers - 1) * loc.stagger_delay
        if redo_jobs and not no_limit:
            if source is None:
                raise RescoreTooLongError(
                    f"{len(redo_jobs)} job(s) to re-score, but no machine scored a job with a measured time "
                    f"in this run, so there is no measured time to tell whether they fit in the "
                    f"{time_left_s:.0f} s left")
            if estimate > budget:
                raise RescoreTooLongError(
                    f"{len(redo_jobs)} job(s) to re-score would take about {estimate:.0f} s on localhost "
                    f"({workers} worker(s), slowest job this run {slowest[0]:.1f} s, {slowest[1]} on "
                    f"{slowest[2]}, source: {source}), more than the {time_left_s:.0f} s this run has left "
                    f"less the {margin:.0f} s margin ({RESCORE_MARGIN_PARAM}, owner 2026-12-19 19:28)")
        # nothing was moved or run above this line
        self.job_record = rec
        self.nodes = [loc]
        self._phase = 'rescore'
        self._job_log_path = self._manifest_dir() / JOB_LOG_NAME
        set_aside = []
        aside_dir = self._manifest_dir() / "set_aside_before_rescore"
        for job in redo_jobs:
            p = self._local_result_path(loc, job)
            if p.exists():
                aside_dir.mkdir(exist_ok=True)
                dst = aside_dir / p.name
                n = 1
                while dst.exists():
                    dst = aside_dir / f"{p.name}.{n}"
                    n += 1
                set_aside.append(self._move_recorded(job.job_id, p, dst, "set_aside_before_rescore"))
        started = datetime.now().isoformat()
        # [owner 2026-12-19 12:55, point 3] the limit is also a stop while the re-score runs: the time
        # left is counted from this coordinator's start (main() builds it first). [owner 2026-12-19 19:28,
        # point 1] the stop comes `margin` seconds before it is used up, so that the stop's record and the
        # shell's ERROR line (or the tail after a re-score that ended in time) come before WATCHER's kill.
        t_run = time.monotonic()
        left_now = None if no_limit else float(time_left_s) - (t_run - self._started_mono)
        stop_in = None if no_limit else max(0.0, left_now - margin)
        # [B137 r3, Beta R1 Q3a] the deadline is fixed here, before the plan is written; the timer below
        # counts to it, so the plan's writing time does not move the stop later, and no job starts or is
        # taken after it (gpu_worker)
        deadline = None if no_limit else t_run + stop_in      # = coordinator start + time left - margin
        print(f"[B137] re-scoring {len(redo_jobs)} job(s) of {', '.join(redo)} on localhost "
              f"({workers} worker(s); estimate {estimate:.0f} s of "
              + ("no limit: WATCHER's Step 3 limit is 0" if no_limit else
                 f"{time_left_s:.0f} s left, stop in {stop_in:.0f} s ({margin:.0f} s margin)") + ")")
        self._plan_record({loc.hostname: redo_jobs})   # plan lines only: planned_node keeps the first plan
        stop = self._rescore_stop = threading.Event()
        self._rescore_deadline = deadline
        timer = None if no_limit else threading.Timer(max(0.0, deadline - time.monotonic()), self._stop_rescore_jobs)
        if timer is not None:
            timer.daemon = True
        if redo_jobs:
            if timer is not None:
                timer.start()
            try:
                self._node_executor(loc, redo_jobs)
            finally:
                if timer is not None:
                    timer.cancel()
        ran = time.monotonic() - t_run
        overran = stop.is_set()
        left = self._kill_rescore_procs() if overran else []
        ok = [j.job_id for j in redo_jobs if rec[j.job_id].get("accepted_node") == loc.hostname]
        failed = [j.job_id for j in redo_jobs if j.job_id not in ok]
        entry = {
            "nodes": redo, "machine": loc.hostname, "jobs": [j.job_id for j in redo_jobs],
            "failed": failed, "started": started, "ended": datetime.now().isoformat(),
            "estimate_seconds": round(estimate, 1),
            "time_left_seconds": None if no_limit else round(float(time_left_s), 1),
            "no_limit": no_limit, "margin_seconds": round(margin, 1), "margin_from": margin_from or None,
            "estimate_source": source,
            "estimate_slowest_job": ({"job_id": slowest[1], "node": slowest[2], "seconds": round(slowest[0], 3)}
                                     if slowest else None),
            "set_aside": set_aside, "overran": overran}
        if overran:
            # nothing of an overrun re-score is taken: every re-scored job's file at its result path
            # (finished in time, or half written by a stopped job) is moved out of the run folder's
            # results, renamed so no *.json reader takes it, and recorded with its sha256
            stopped_dir = self._manifest_dir() / "stopped_rescore"
            moved = []
            for job in redo_jobs:
                p = self._local_result_path(loc, job)
                if p.exists():
                    stopped_dir.mkdir(exist_ok=True)
                    dst = stopped_dir / (p.name + '.stopped')
                    n = 1
                    while dst.exists():
                        dst = stopped_dir / f"{p.name}.stopped.{n}"
                        n += 1
                    moved.append(self._move_recorded(job.job_id, p, dst, "stopped_rescore"))   # not a result
                rec[job.job_id]["accepted_node"] = None
            entry.update({"ran_seconds": round(ran, 1), "time_left_at_start_seconds": round(left_now, 1),
                          "stop_after_seconds": round(stop_in, 1),
                          "failed": [j.job_id for j in redo_jobs], "set_aside_after_stop": moved,
                          "processes_started": len(self._procs_started), "processes_left": left})
        man["jobs"] = rec
        man.setdefault("rescored", []).append(entry)
        write_json_atomic(mine, man)
        if overran:
            print(f"[B137] re-score STOPPED: it ran {ran:.0f} s, past the {left_now:.0f} s this run had left at its "
                  f"start less the {margin:.0f} s margin (estimate {estimate:.0f} s); {len(self._procs_started)} "
                  f"job process(es) stopped or ended, {len(entry['set_aside_after_stop'])} file(s) set aside, "
                  f"none taken")
            return {"rescored": len(redo_jobs), "successful": 0, "failed": len(redo_jobs), "overran": True,
                    "estimate_seconds": round(estimate, 1), "time_left_at_start_seconds": round(left_now, 1),
                    "margin_seconds": round(margin, 1),
                    "ran_seconds": round(ran, 1), "processes_left": left}
        print(f"[B137] re-score: {len(ok)} of {len(redo_jobs)} job(s) scored on localhost"
              + (f"; failed: {', '.join(failed)}" if failed else ""))
        return {"rescored": len(redo_jobs), "successful": len(ok), "failed": len(failed)}

    def _local_result_path(self, loc: NodeConfig, job: Job) -> Path:
        p = self._map_path_for_node(loc, job.expected_output)
        return Path(p if p.startswith('/') else f"{loc.script_path}/{p}")

    def _move_recorded(self, job_id: str, src: Path, dst: Path, kind: str) -> Dict[str, Any]:
        """[s444a; owner 2026-12-19 19:28, point 4] one move of a re-score, recorded twice in
        job_nodes.jsonl (each line forced to disk): "moving" (source, destination, sha256) before
        os.replace, "moved" after it. A coordinator killed between the two leaves "moving" without
        "moved"; os.replace is atomic, so the file is then at exactly one of the two paths, and the
        reader (utils/step3_results.py moves) checks which. Returns the manifest's entry."""
        digest = _sha256_file(src)
        line = {"job_id": job_id, "kind": kind, "from": str(src), "file": str(dst), "sha256": digest,
                "phase": self._phase}
        self._job_log(dict(line, event="moving", time=datetime.now().isoformat()))
        os.replace(src, dst)
        self._job_log(dict(line, event="moved", time=datetime.now().isoformat()))
        return {"job_id": job_id, "file": str(dst), "sha256": digest}

    # ------------------------------------------------------------------ [B137] re-score stop
    def _run_local(self, cmd, timeout, cwd=None, shell=True):
        """[B137] start a localhost job's process and wait for it. Outside the re-score this is the
        subprocess.run of _execute_job, unchanged. In the re-score (owner 2026-12-19 12:55, point 3) the
        process is registered, so the re-score's stop (_stop_rescore_jobs) can end it and every process
        it started; after the stop no process starts. [s444a; owner 2026-12-19 19:28, point 1] it stays
        in Step 3's process group (no new session), as a first-pass job does, so WATCHER's kill of Step 3
        reaches it; the coordinator's own stop ends it by pid and children (_kill_trees).
        Returns a CompletedProcess; raises subprocess.TimeoutExpired as subprocess.run does."""
        stop = self._rescore_stop
        if stop is None:
            return subprocess.run(cmd, shell=shell, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        with self.results_lock:
            if stop.is_set():
                return subprocess.CompletedProcess(cmd, -9, "", "not started: the re-score was stopped")
            proc = subprocess.Popen(cmd, shell=shell, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, cwd=cwd)
            self._live_procs[proc.pid] = proc
            self._procs_started.append(proc.pid)
            self._job_trees[proc.pid] = {}
            self._track_tree(proc.pid)
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            self._kill_trees([proc.pid])
            proc.communicate()
            raise
        finally:
            with self.results_lock:
                self._live_procs.pop(proc.pid, None)
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)

    @staticmethod
    def _proc_table() -> Dict[int, Tuple[int, str, str]]:
        """pid -> (parent pid, start time, state), read from /proc."""
        out = {}
        for d in os.listdir('/proc'):
            if not d.isdigit():
                continue
            try:
                with open(f'/proc/{d}/stat') as f:
                    rest = f.read().rsplit(')', 1)[1].split()
                out[int(d)] = (int(rest[1]), rest[19], rest[0])
            except (OSError, IndexError, ValueError):
                continue
        return out

    def _track_tree(self, leader: int, table=None) -> Dict[int, str]:
        """Add to the leader's tracked set every process now below the leader or below a tracked process
        that is still the same process (same start time). Returns the tracked set."""
        table = self._proc_table() if table is None else table
        tracked = self._job_trees.setdefault(leader, {})
        if not tracked and leader in table:
            tracked[leader] = table[leader][1]
        kids: Dict[int, List[int]] = {}
        for pid, (ppid, _st, _state) in table.items():
            kids.setdefault(ppid, []).append(pid)
        stack = [p for p, st in tracked.items() if p in table and table[p][1] == st]
        while stack:
            p = stack.pop()
            for c in kids.get(p, []):
                if c not in tracked:
                    tracked[c] = table[c][1]
                    stack.append(c)
        return tracked

    def _alive_in(self, leaders: List[int], table=None) -> List[int]:
        """Tracked processes of `leaders` still running (same start time, not a zombie)."""
        table = self._proc_table() if table is None else table
        out = []
        for leader in leaders:
            for pid, st in self._job_trees.get(leader, {}).items():
                t = table.get(pid)
                if t is not None and t[1] == st and t[2] != 'Z':
                    out.append(pid)
        return sorted(set(out))

    def _kill_trees(self, leaders: List[int]) -> bool:
        """[s444a] SIGTERM every process of each leader's tree (the job's process and its children, by pid),
        SIGKILL after RESCORE_KILL_GRACE_S whatever is left, then wait RESCORE_SIGKILL_WAIT_S. Children
        started meanwhile are found and signalled too. True when none is left."""
        import signal
        for sig, wait in ((signal.SIGTERM, RESCORE_KILL_GRACE_S), (signal.SIGKILL, RESCORE_SIGKILL_WAIT_S)):
            signalled = set()
            end = time.monotonic() + wait
            while True:
                table = self._proc_table()
                for leader in leaders:
                    self._track_tree(leader, table)
                alive = self._alive_in(leaders, table)
                for pid in alive:
                    if pid not in signalled:
                        try:
                            os.kill(pid, sig)
                        except (ProcessLookupError, PermissionError):
                            pass
                        signalled.add(pid)
                for leader in leaders:
                    proc = self._live_procs.get(leader)
                    if proc is not None:
                        proc.poll()                 # reap the leader
                if not alive:
                    return True
                if time.monotonic() >= end:
                    break
                time.sleep(0.05)
        return not self._alive_in(leaders)

    def _stop_rescore_jobs(self) -> None:
        """[owner 2026-12-19 12:55, point 3] the time left (less the margin, 19:28 point 1) is used up: no
        job starts any more, and every job process the re-score started is stopped with its children
        (only those: by pid)."""
        with self.results_lock:
            if self._rescore_stop is not None:
                self._rescore_stop.set()
            pids = list(self._live_procs)
            self._stopped_pids = list(pids)
        print(f"[B137] the time this run had left, less the margin, is used up: stopping {len(pids)} "
              f"re-score job process(es) and their children", flush=True)
        if pids:
            self._kill_trees(pids)

    def _past_rescore_deadline(self) -> bool:
        """[B137 r3, Beta R1 Q3a] True once the re-score's deadline has passed; it then also sets the stop, so
        the re-score is recorded as overran (the timer, counting to the same deadline, stops the processes)."""
        d = self._rescore_deadline
        if d is None or time.monotonic() < d:
            return False
        with self.results_lock:
            if self._rescore_stop is not None:
                self._rescore_stop.set()
        return True

    def _kill_rescore_procs(self) -> List[int]:
        """After the stop: the processes of the jobs that were running at the stop are checked again and
        ended; returns any still alive (pids)."""
        if self._alive_in(self._stopped_pids):
            self._kill_trees(self._stopped_pids)
        return self._alive_in(self._stopped_pids)

    def _node_executor(self, node: NodeConfig, jobs: List[Job]):
        """Execute jobs in PARALLEL on a node (one worker per GPU)"""
        
        # Pre-assign jobs to GPUs (round-robin)
        num_active_gpus = min(node.gpu_count, node.max_concurrent)
        gpu_jobs = {i: [] for i in range(num_active_gpus)}
        for i, job in enumerate(jobs):
            gpu_jobs[i % num_active_gpus].append(job)
        
        def gpu_worker(gpu_id: int, job_list: List[Job]):
            """Execute jobs sequentially on one GPU"""
            for i, job in enumerate(job_list):
                # Stagger delay between jobs on same GPU
                if i > 0:
                    if self._rescore_stop is not None:       # [B137 r3, Beta R1 Q3b] the stop ends the wait
                        self._rescore_stop.wait(node.stagger_delay)
                    else:
                        time.sleep(node.stagger_delay)
                
                # Execute job ([B137] not after the re-score's stop: recorded as not started)
                if self._rescore_stop is not None and not self._rescore_stop.is_set():
                    self._past_rescore_deadline()        # [B137 r3, Beta R1 Q3a] past the deadline: the stop
                if self._rescore_stop is not None and self._rescore_stop.is_set():
                    result = JobResult(job_id=job.job_id, success=False, node=node.hostname, gpu_id=gpu_id,
                                       runtime=0.0, error="not started: the re-score overran the time left "
                                       "(owner 2026-12-19 12:55)", failure_mode=FailureMode.TIMEOUT)
                else:
                    result = self._execute_job(node, job, gpu_id)
                    if self._rescore_stop is not None and result.success and self._past_rescore_deadline():
                        # [B137 r3, Beta R1 Q3a] ended after the deadline: not taken (the re-score overran)
                        result = JobResult(job_id=job.job_id, success=False, node=node.hostname, gpu_id=gpu_id,
                                           runtime=result.runtime, error="ended after the re-score's deadline: "
                                           "not taken (owner 2026-12-19 12:55)", failure_mode=FailureMode.TIMEOUT)
                
                with self.results_lock:
                    self.results.append(result)
                    if not result.success:
                        self.failed_jobs.append(job)
                    self._note_attempt(job, result)      # [B137]
                
                # Progress output
                status = "✓" if result.success else "✗"
                print(f"  {status} {job.job_id} → {node.hostname}:GPU{gpu_id} ({result.runtime:.1f}s)")
                
                if not result.success and self.verbose:
                    print(f"      FAIL: {result.failure_mode}: {result.error}")
        
        # Run GPUs in parallel, limited by max_concurrent
        active_gpus = [gid for gid, jlist in gpu_jobs.items() if jlist][:node.max_concurrent]
        max_workers = min(len(active_gpus), node.max_concurrent)
        
        # Debug: Show parallel execution mode
        jobs_per_gpu = {gid: len(gpu_jobs[gid]) for gid in active_gpus}
        print(f"  🔀 PARALLEL: {node.hostname} | {max_workers} GPU workers | {len(jobs)} jobs | distribution: {jobs_per_gpu}")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = []
            for i, gpu_id in enumerate(active_gpus):
                futures.append(executor.submit(gpu_worker, gpu_id, gpu_jobs[gpu_id]))
                # Stagger GPU worker startup to prevent HIP init collision
                # Uses existing node.stagger_delay (STAGGER_REMOTE=2.0s)
                if i < len(active_gpus) - 1:
                    if self._rescore_stop is not None:       # [B137 r3, Beta R1 Q3b] the stop ends this wait too
                        self._rescore_stop.wait(node.stagger_delay)
                    else:
                        time.sleep(node.stagger_delay)

            for future in as_completed(futures):
                try:
                    future.result()  # Raises if worker had exception
                except Exception as e:
                    print(f"  ✗ Worker exception on {node.hostname}: {e}")
    
    def _execute_job(self, node: NodeConfig, job: Job, gpu_id: int) -> JobResult:
        """Execute a single job and verify output file exists"""
        start_time = time.time()
        
        try:
            cmd = self._build_command(node, job, gpu_id)
            
            if node.is_localhost:
                # Local execution ([B137] through _run_local: unchanged outside the re-score)
                result = self._run_local(cmd, timeout=job.timeout, cwd=node.script_path)
                if self._rescore_stop is not None and self._rescore_stop.is_set():
                    return JobResult(job_id=job.job_id, success=False, node=node.hostname, gpu_id=gpu_id,
                                     runtime=time.time() - start_time,
                                     error="stopped: the re-score overran the time left (owner 2026-12-19 12:55)",
                                     failure_mode=FailureMode.TIMEOUT)
            else:
                # Remote execution via SSH
                result = subprocess.run(
                    ['ssh', f'{node.username}@{node.hostname}', cmd],
                    capture_output=True, text=True,
                    timeout=job.timeout
                )
            
            runtime = time.time() - start_time
            
            # DEBUG: Print SSH result for remote jobs
            if not node.is_localhost and result.returncode != 0:
                print(f"  [DEBUG] {job.job_id} SSH returncode: {result.returncode}")
                print(f"  [DEBUG] STDOUT: {result.stdout[:500]}")
                print(f"  [DEBUG] STDERR: {result.stderr[:500]}")
            
            # DEBUG: Also capture stderr when file check fails
            job_stderr = result.stderr if result else ""
            job_stdout = result.stdout if result else ""

            # File-based success detection (Team Beta Recommendation 3)
            success, error, failure_mode = self._check_output(node, job.expected_output)
            
            if success:
                return JobResult(
                    job_id=job.job_id,
                    success=True,
                    node=node.hostname,
                    gpu_id=gpu_id,
                    runtime=runtime,
                    output_file=job.expected_output
                )
            else:
                # DEBUG: Print stderr on job failure (Team Beta diagnostic)
                if job_stderr:
                    print(f"  [DEBUG] {job.job_id} failed - STDERR: {job_stderr[:500]}")
                if job_stdout:
                    print(f"  [DEBUG] {job.job_id} failed - STDOUT: {job_stdout[:500]}")
                return JobResult(
                    job_id=job.job_id,
                    success=False,
                    node=node.hostname,
                    gpu_id=gpu_id,
                    runtime=runtime,
                    error=error + (f" | stderr: {job_stderr[:200]}" if job_stderr else ""),
                    failure_mode=failure_mode
                )
                
        except subprocess.TimeoutExpired:
            return JobResult(
                job_id=job.job_id,
                success=False,
                node=node.hostname,
                gpu_id=gpu_id,
                runtime=job.timeout,
                error=f"Timeout after {job.timeout}s",
                failure_mode=FailureMode.TIMEOUT
            )
        except Exception as e:
            return JobResult(
                job_id=job.job_id,
                success=False,
                node=node.hostname,
                gpu_id=gpu_id,
                runtime=time.time() - start_time,
                error=str(e),
                failure_mode=FailureMode.EXECUTION_ERROR
            )
    
    def _build_command(self, node: NodeConfig, job: Job, gpu_id: int) -> str:
        """Build command with proper environment (ROCm/CUDA)"""
        
        # GPU environment variables
        if node.is_rocm:
            env_vars = ROCM_ENV_VARS + [
                f"CUDA_VISIBLE_DEVICES={gpu_id}",
                f"HIP_VISIBLE_DEVICES={gpu_id}"
            ]
        else:
            env_vars = [f"CUDA_VISIBLE_DEVICES={gpu_id}"]
        
        env_prefix = "env " + " ".join(env_vars) + " "
        
        # Job payload for distributed_worker.py
        # [s36a B16] paths mapped per node (identity except localhost under 'launch')
        job_payload = {
            'job_id': job.job_id,
            'script': job.script,
            'args': [self._map_path_for_node(node, a) for a in job.args],
            'expected_output': self._map_path_for_node(node, job.expected_output),
            'timeout': job.timeout,
            'analysis_type': 'script'
        }
        job_json = json.dumps(job_payload)
        job_filename = f"job_{job.job_id}.json"
        
        # Build command: write job JSON, execute, cleanup
        cmd = (
            f"cd '{node.script_path}' && "
            f"cat > {job_filename} <<'JSON'\n{job_json}\nJSON\n"
            f"{env_prefix}{node.python_env} -u distributed_worker.py "
            f"{job_filename} --gpu-id {gpu_id} ; "
            f"rm -f {job_filename} || true"
        )
        
        return cmd
    
    def _check_output(self, node: NodeConfig, filepath: str) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Strict file-based success detection (Team Beta Recommendation 3).
        
        Returns (success, error_message, failure_mode)
        
        Failure modes (explicit, no fallback):
        - File missing = FAIL
        - File empty (size=0) = FAIL
        - File not valid JSON = FAIL
        """
        # Handle absolute vs relative paths
        filepath = self._map_path_for_node(node, filepath)   # [s36a B16]
        if filepath.startswith('/'):
            full_path = filepath
        else:
            full_path = f"{node.script_path}/{filepath}"
        
        if node.is_localhost:
            p = Path(full_path)
            
            # Check 1: File exists
            if not p.exists():
                return False, f"File missing: {filepath}", FailureMode.MISSING
            
            # Check 2: File not empty
            if p.stat().st_size == 0:
                return False, f"File empty (0 bytes): {filepath}", FailureMode.EMPTY
            
            # Check 3: Valid JSON
            try:
                with open(p) as f:
                    data = json.load(f)
                if not isinstance(data, (list, dict)):
                    return False, f"Invalid JSON structure (expected list or dict): {filepath}", FailureMode.INVALID_JSON
                if isinstance(data, list) and len(data) == 0:
                    return False, f"Empty JSON array: {filepath}", FailureMode.INVALID_JSON
            except json.JSONDecodeError as e:
                return False, f"Invalid JSON: {e}", FailureMode.INVALID_JSON
            
            return True, None, None
        
        else:
            # Remote validation
            try:
                # Check file exists and has size > 0
                result = subprocess.run(
                    ['ssh', f'{node.username}@{node.hostname}',
                     f'test -s "{full_path}" && head -c 1 "{full_path}"'],
                    capture_output=True, text=True, timeout=10
                )
                
                # Check 1 & 2: File exists and not empty (test -s)
                if result.returncode != 0:
                    return False, f"File missing or empty: {filepath}", FailureMode.MISSING
                
                # Check 3: Starts with valid JSON marker (object or array)
                first_char = result.stdout.strip()[:1]
                if first_char not in ['{', '[']:
                    return False, f"Invalid JSON (doesn't start with '{{' or '['): {filepath}", FailureMode.INVALID_JSON
                
                return True, None, None
                
            except subprocess.TimeoutExpired:
                return False, f"Timeout checking file: {filepath}", FailureMode.TIMEOUT
            except Exception as e:
                return False, f"SSH error checking file: {e}", FailureMode.SSH_ERROR
    
    def _retry_on_localhost(self):
        """Retry failed jobs on localhost (guaranteed to work)"""
        if not self.failed_jobs:
            return
        
        print("")
        print(f"⚠️  Retrying {len(self.failed_jobs)} failed jobs on localhost...")
        print("-" * 60)
        
        localhost = next((n for n in self.nodes if n.is_localhost), None)
        if not localhost:
            print("  ERROR: No localhost node configured")
            return
        
        # Copy of failed jobs to retry
        jobs_to_retry = list(self.failed_jobs)
        self.failed_jobs.clear()
        
        gpu_id = 0
        for job in jobs_to_retry:
            # Apply stagger delay
            if gpu_id > 0:
                time.sleep(STAGGER_LOCALHOST)
            
            result = self._execute_job(localhost, job, gpu_id)
            
            with self.results_lock:
                # Remove original failed result
                self.results = [r for r in self.results if r.job_id != job.job_id]
                # Add retry result
                self.results.append(result)
                # [B137; to-do "_retry_on_localhost" row] the failed attempt stays in the job record
                self._note_attempt(job, result, 'retry')
                
                if not result.success:
                    self.failed_jobs.append(job)
            
            status = "✓" if result.success else "✗"
            print(f"  {status} RETRY {job.job_id} → localhost:GPU{gpu_id} ({result.runtime:.1f}s)")
            
            if not result.success and self.verbose:
                print(f"      FAIL: {result.failure_mode}: {result.error}")
            
            gpu_id = (gpu_id + 1) % localhost.gpu_count


# =============================================================================
# MAIN
# =============================================================================

def _time_left_arg(text):
    """[s444a; owner 2026-12-19 19:28, point 6] --time-left-s: a finite number of seconds, or 'none'
    (no limit). nan and inf are refused (argparse prints the error, rc 2)."""
    import math
    if str(text).strip().lower() == 'none':
        return 'none'
    v = float(text)
    if not math.isfinite(v):
        raise argparse.ArgumentTypeError(f"{text!r} is not a finite number of seconds")
    return v


def main():
    parser = argparse.ArgumentParser(
        description='Universal ML Script Job Orchestrator (Steps 3, 5)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
SCRIPT JOB SPEC v1.0:
  {
    "job_id": "string",
    "script": "worker_script.py",
    "args": ["--arg1", "value1", ...],
    "expected_output": "path/to/output.json",
    "timeout": 7200
  }

Examples:
  # Step 3 - Full Scoring (default)
  python3 scripts_coordinator.py --jobs-file scoring_jobs.json

  # Step 5 - Anti-Overfit Trials
  python3 scripts_coordinator.py --jobs-file anti_overfit_jobs.json \\
      --output-dir anti_overfit_results --preserve-paths

  # Dry run - see job distribution without execution
  python3 scripts_coordinator.py --jobs-file scoring_jobs.json --dry-run
        """
    )
    parser.add_argument('--jobs-file', required=True,
                        help='Job specifications JSON (SCRIPT JOB SPEC v1.0)')
    parser.add_argument('--config', default='distributed_config.json',
                        help='Cluster configuration file (default: distributed_config.json)')
    parser.add_argument('--output-dir', default='full_scoring_results',
                        help='Base output directory (default: full_scoring_results)')
    parser.add_argument('--preserve-paths', action='store_true',
                        help='Do not rewrite output paths in job args (for Step 5)')
    parser.add_argument('--max-retries', type=int, default=3,
                        help='Max retry attempts for failed jobs (default: 3)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print job distribution without execution')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Verbose output (show failure details)')
    # [s36a B16]
    parser.add_argument('--local-tree', choices=['auto', 'config', 'launch'], default='auto',
                        help="Where localhost jobs run: 'launch' = the directory this command "
                             "is started from (it must hold distributed_worker.py); 'config' = "
                             "the localhost node's script_path in --config (behaviour before "
                             "s36a); 'auto' (default) = 'launch' for run-scoped jobs, 'config' "
                             "under --preserve-paths or outside a TFM tree. Remote nodes always "
                             "use their configured script_path.")
    parser.add_argument('--job-base', default=None,
                        help="Tree the job files' absolute paths were written against "
                             "(default: the localhost node's script_path in --config). Under "
                             "--local-tree launch, localhost paths under it are mapped to the "
                             "launch tree.")
    # [s36a O-6]
    parser.add_argument('--rig-profile', default=None,
                        help="Node endpoints from the Resolved Execution Set: 'default' "
                             "(default_profile in rig_profiles_config.json), 'baremetal' or "
                             "'proxmox'; 'config' = OPT-OUT, the addresses in --config unchanged. "
                             "Default: the TFM_RIG_PROFILE environment variable; if that is unset "
                             "too, 'default' (the map's default_profile, as WATCHER and Step 1). "
                             "A missing map or resolver is an error (rc 2), not a fall back.")
    # [s42a W5b]
    parser.add_argument('--allow-unmapped-local-paths', action='store_true',
                        help="Deliberate hand run only: run even when a localhost job path, "
                             "after mapping to the launch tree, still names the configured tree "
                             "(otherwise the run stops with an ERROR, rc 2, before any directory "
                             "is made or job dispatched).")
    # [B137]
    parser.add_argument('--continue-manifest', default=None,
                        help="Re-score mode (run_step3_full_scoring.sh): the run manifest to continue. "
                             "Re-scores on localhost, in that run's results folder, every job whose "
                             "result was to come from a machine in --redo-nodes. The config is the one "
                             "the manifest names (sha256 checked).")
    parser.add_argument('--redo-nodes', default='',
                        help="With --continue-manifest: the discarded rigs, space or comma separated.")
    parser.add_argument('--time-left-s', type=_time_left_arg, default=None,
                        help="With --continue-manifest: seconds the run may still use; the re-score "
                             "is refused (rc 4) when its estimate is larger than them less the margin "
                             "(--rescore-margin-s), and stopped (rc 5) the margin before they are used up. "
                             "'none': no limit (WATCHER's Step 3 limit is 0, as WATCHER treats it). "
                             "A value that is not a finite number is refused (rc 2).")
    parser.add_argument('--rescore-margin-s', type=float, default=None,
                        help="With --continue-manifest: seconds the re-score's stop comes before the time "
                             "left is used up (owner 2026-12-19 19:28). Default and bounds: the registered "
                             "setting rescore_margin_s (agents/registry/parameter_registry.py).")
    parser.add_argument('--fleet-config', default='distributed_config.json',
                        help="Fleet definition the execution set is resolved against (default: "
                             "distributed_config.json); --config may be a subset of it.")
    
    args = parser.parse_args()
    
    # Validate input files exist
    if not Path(args.jobs_file).exists():
        print(f"ERROR: Jobs file not found: {args.jobs_file}")
        return 1
    
    if not Path(args.config).exists():
        print(f"ERROR: Config file not found: {args.config}")
        return 1
    
    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.WARNING
    logging.basicConfig(level=log_level, format='%(levelname)s: %(message)s')
    
    # [s36a O-6] resolve the set before anything reads the node list
    resolved_set = None
    _errs: Tuple[type, ...] = (LocalTreeError, RunDirExistsError, RescoreError)
    # [s42a] DEFAULT FOLLOW (owner ruling 2026-12-02, OWNER_RULING_step23_default_follow_20261202.txt):
    # --rig-profile beats TFM_RIG_PROFILE beats 'default' (the map's default_profile,
    # what WATCHER and Step 1 resolve). The one opt-out is the exact value 'config'
    # (step23_endpoints.CONFIG_TOKEN): the --config addresses as at 75dc413. Tested
    # here as a string, so under the opt-out step23_endpoints.py is not imported and
    # the coordinator still runs without it beside it ([s38f W1]). Without the opt-out
    # a missing helper, resolver or map is an ERROR, rc 2; nothing falls back.
    _raw_profile = (args.rig_profile or '').strip() or os.environ.get('TFM_RIG_PROFILE', '').strip()
    if _raw_profile == 'config' and os.environ.get('TFM_RIG_SET_ID', '').strip():
        # [s45f H1] WATCHER handed its frozen set down (TFM_RIG_SET_ID): the opt-out cannot leave it
        print("ERROR: TFM_RIG_PROFILE=config (or --rig-profile config) with TFM_RIG_SET_ID handed "
              "down by WATCHER; the --config addresses are not WATCHER's set. Refused.")
        return 2
    if _raw_profile != 'config':
        try:
            from step23_endpoints import (Step23EndpointError, requested_profile,
                                          resolve_for_steps23)
        except Exception as e:      # [s45f R1] any import failure: one ERROR line, rc 2
            print(f"ERROR: Steps 2-3 resolve the rig profile ({_raw_profile or 'default'}) through "
                  f"step23_endpoints.py, which cannot be imported: {type(e).__name__}: {e}. "
                  f"TFM_RIG_PROFILE=config uses the --config addresses on purpose.")
            return 2
        _errs = (LocalTreeError, RunDirExistsError, RescoreError, Step23EndpointError)
        _req = requested_profile(args.rig_profile)
        if _req is not None:
            try:
                resolved_set = resolve_for_steps23(
                    _req, consumer='scripts_coordinator',
                    fleet_config_path=os.path.abspath(args.fleet_config))
            except Step23EndpointError as e:
                print(f"ERROR: {e}")
                return 2

    try:
        coordinator = ScriptsCoordinator(
            config_file=args.config,
            jobs_file=args.jobs_file,
            output_dir=args.output_dir,
            preserve_paths=args.preserve_paths,
            max_retries=args.max_retries,
            verbose=args.verbose,
            dry_run=args.dry_run,
            local_tree=args.local_tree,
            job_base=args.job_base,
            resolved_set=resolved_set,
            allow_unmapped_local_paths=args.allow_unmapped_local_paths,
        )
        if args.continue_manifest:
            # [B137] the re-score of discarded rigs' jobs: localhost only, this run's folder
            if args.time_left_s is None or args.preserve_paths or args.dry_run:
                print("ERROR: --continue-manifest needs --time-left-s, and takes neither "
                      "--preserve-paths nor --dry-run")
                return 2
            out = coordinator.rescore(args.continue_manifest, args.redo_nodes.replace(',', ' ').split(),
                                      None if args.time_left_s == 'none' else args.time_left_s,
                                      margin_s=args.rescore_margin_s)
            if out.get("overran"):
                # [s444a; owner 2026-12-19 19:28, point 6] one ERROR line per stop: the shell's
                # (utils/step3_results.py overran, with "What to do"); this line is not an ERROR line
                print(f"[B137] the re-score overran the time this run had left (less the "
                      f"{out['margin_seconds']:.0f} s margin) and was stopped (estimate "
                      f"{out['estimate_seconds']:.0f} s, {out['time_left_at_start_seconds']:.0f} s left at its "
                      f"start, ran {out['ran_seconds']:.0f} s); nothing of it is taken (exit {RESCORE_OVERRAN_RC})")
                return RESCORE_OVERRAN_RC
            return 0 if out["failed"] == 0 else 1
        results = coordinator.run()
    except RescoreTooLongError as e:
        # [s444a] in the re-score the shell prints the one ERROR line of the stop
        print(f"[B137] re-score refused: {e}" if args.continue_manifest else f"ERROR: {e}")
        return 4
    except _errs as e:
        print(f"[B137] re-score refused: {e}" if args.continue_manifest and isinstance(e, RescoreError)
              else f"ERROR: {e}")
        return 2
    
    # Output results JSON for pipeline integration
    if not args.dry_run:
        print("")
        print("Results JSON:")
        print(json.dumps(results, indent=2))
    
    return 0 if results.get('failed', 0) == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
