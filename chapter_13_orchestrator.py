#!/usr/bin/env python3
"""
Chapter 13 Orchestrator â€” Phase 6
Main orchestration daemon for the live feedback loop

RESPONSIBILITIES:
1. Monitor for new draws (via flag file)
2. Run diagnostics on new data
3. Evaluate retrain triggers
4. Query LLM for analysis (optional)
5. Validate proposals through acceptance engine
6. Execute approved learning loop
7. Log all decisions for audit

VERSION: 1.0.0
DATE: 2026-01-12

AUTHORITY:
The Orchestrator coordinates all Chapter 13 modules but does NOT
override WATCHER policies. Human approval is required for v1.

USAGE:
    # Run daemon mode
    python3 chapter_13_orchestrator.py --daemon

    # Process single cycle (for testing)
    python3 chapter_13_orchestrator.py --once

    # Status check
    python3 chapter_13_orchestrator.py --status

INTEGRATION:
    Can be invoked by watcher_agent.py or run standalone.
"""

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
import signal
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional, List

# Chapter 13 module imports
from chapter_13_diagnostics import (
    GOVERNED_GRADING_UNAVAILABLE, PRE_RELEASE_UNAVAILABLE, _PreReleaseParser,
    _pre_release_requested, generate_diagnostics, save_diagnostics, load_json_safe,
    previous_diagnostics_lock, PreviousDiagnosticsError, look_up, storage, PREVIOUS_SAVES,
    PUT_BACK,
)
from chapter_13_triggers import (
    Chapter13TriggerManager, TriggerEvaluation, TriggerAction,
    read_trigger_policy, resolve_policy_path, select_trigger_approver, watcher_store_holds_request,
    AUDIT_ONLY_SCHEMA, AUDIT_ONLY_STATUS,
)
from chapter_13_llm_advisor import Chapter13LLMAdvisor
from llm_proposal_schema import LLMProposal, RecommendedAction
from chapter_13_acceptance import Chapter13AcceptanceEngine, ValidationResult

# Chapter 14 imports (Task 8.4 — post-draw root cause analysis)
import numpy as np
from per_survivor_attribution import per_survivor_attribution, compare_pool_tiers

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("Chapter13Orchestrator")


# =============================================================================
# CONFIGURATION
# =============================================================================

# Flag files
NEW_DRAW_FLAG = "new_draw.flag"
HALT_FLAG = "/tmp/agent_halt"
CHAPTER_13_HALT = ".chapter13_halt"

# Config files
DEFAULT_POLICIES = "watcher_policies.json"
DEFAULT_HISTORY = "lottery_history.json"
STEP1_DATABASE = "prng_analysis.db"     # [B161] in the working folder, like the files above

# Output files
ORCHESTRATOR_LOG = "chapter13_orchestrator.log"
CYCLE_HISTORY = "chapter13_cycle_history.jsonl"

# [LL-6] root-cause model loader setting
C13_MODEL_LOADERS = ("legacy", "canonical")


def _c13_model_input(bundle, features):
    """[LL-6] One survivor's model input through the canonical bundle: a name-keyed
    feature map (LL-5 ranked_predictions format) is read BY NAME. Then the training
    scaler (Blocker 4).
    [LL-7, Beta X-LL6-BUNDLE R1 Finding 2(a)] A positional list is refused, even at the
    sidecar's width: a same-width reordered list cannot be told apart from the right one
    (system map v1.2 §4.5). Only the canonical loader calls this; legacy is untouched."""
    if not isinstance(features, dict):
        raise ValueError(f"canonical root cause needs a name-keyed feature map, got "
                         f"{type(features).__name__} (positional input refused, LL-7)")
    x = bundle.vector(features)
    return bundle.transform(x.reshape(1, -1))[0]

# LLM server
LLM_SERVER_SCRIPT = "llm_services/start_llm_servers.sh"


# =============================================================================
# ORCHESTRATOR
# =============================================================================

def _b161_field_problem(field) -> Optional[str]:
    """[B161] Why a carried step1_generation field gives no write-back; None = bound and whole."""
    from chapter_13_diagnostics import STEP1_GENERATION_ABSENT

    def text(v):
        return isinstance(v, str) and v != ""

    def sha(v):
        return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)

    def count(v):
        return isinstance(v, int) and not isinstance(v, bool) and v >= 0

    if field == STEP1_GENERATION_ABSENT:
        return "the record was sealed before B161"
    if not isinstance(field, dict) or field.get("schema") != "tfm.e2e.pool_step1_generation.v1":
        return "malformed step1_generation: not a tfm.e2e.pool_step1_generation.v1 object"
    if field.get("state") == "none":
        return f"step1_generation none: {field.get('reason')}"
    if field.get("state") != "bound":
        return f"malformed step1_generation: state {field.get('state')!r}"
    if not text(field.get("generation_id")) or not all(sha(field.get(k)) for k in (
            "generation_artifact_sha256", "generation_sidecar_sha256",
            "step2_bound_artifact_sha256", "upstream_config_sha256", "model_sidecar_sha256")):
        return "malformed step1_generation: bound with a null or bad identity field"
    if field["generation_artifact_sha256"] != field["step2_bound_artifact_sha256"]:
        return "malformed step1_generation: bound with two values that disagree"
    cs = field.get("contributors")
    if not isinstance(cs, list) or not cs:
        return "malformed step1_generation: contributors is empty or not a list"
    for c in cs:
        # [B214] every key Step 6 writes is there (null is not absence), integers fit in SQLite
        if not (isinstance(c, dict) and {"run_id", "rows", "trial_number", "study_name", "generation_id",
                                         "generation_artifact_sha256"} <= set(c)
                and text(c["run_id"]) and count(c["rows"]) and 0 < c["rows"] < 2 ** 63
                and (c["trial_number"] is None or count(c["trial_number"]) and c["trial_number"] < 2 ** 63)
                and (c["study_name"] is None or isinstance(c["study_name"], str))
                and text(c["generation_id"]) and sha(c["generation_artifact_sha256"])):
            return "malformed step1_generation: a contributor is malformed"
    if not count(field.get("rows_total")) or field["rows_total"] != sum(c["rows"] for c in cs):
        return "malformed step1_generation: rows_total is not the sum of the contributors' rows"
    return None


class Chapter13Orchestrator:
    """
    Main orchestration daemon for Chapter 13 feedback loop.
    
    Coordinates:
    - Draw ingestion (monitors new_draw.flag)
    - Diagnostics (chapter_13_diagnostics.py)
    - Trigger evaluation (chapter_13_triggers.py)
    - LLM analysis (chapter_13_llm_advisor.py)
    - Proposal validation (chapter_13_acceptance.py)
    - Learning loop execution (Steps 3â†’5â†’6)
    
    v1 Behavior:
    - Human approval required for all executions
    - LLM is advisory only
    - Cooldowns enforced between actions
    """
    
    def __init__(
        self,
        policies_path: Optional[str] = None,
        use_llm: bool = True,
        auto_start_llm: bool = False,
        c13_model_loader: str = 'legacy',              # [LL-6] 'legacy' = unchanged | 'canonical'
        c13_models_dir: str = 'models/reinforcement',  # [LL-6] used by 'canonical'
        pool_source: str = 'legacy',                   # [grading link] 'legacy' = unchanged | 'sealed'
        dataset_pointer: Optional[str] = None,         # [grading link] sealed only
        sealed_arm: Optional[str] = None,              # [grading fix 4, F4] sealed only: primary arm
        outcome_known_log: Optional[str] = None,       # [K2] sealed only; None = grader default
        sealed_ledger: Optional[str] = None,           # [K2] sealed only; None = grader default
        pool_grades: Optional[str] = None,             # [K2] sealed only; None = grader default
        approval_requests: str = 'actionable',         # [item 6 G] 'actionable' = unchanged | 'audit_only'
        audit_request_path: Optional[str] = None,      # [item 6 G] audit_only: absolute record path
        loop_cycle_id: Optional[str] = None,           # [item 6 G] the caller's cycle id, echoed
        sealed_write_back: str = 'off',                # [B161] 'off' = unchanged | 'on', sealed only
        loop_cycle_retry: bool = False,                # [M1 item 16] a cut grade of this loop cycle goes on
    ):
        from chapter_13_diagnostics import POOL_SOURCES, DEFAULT_DATASET_POINTER
        if pool_source not in POOL_SOURCES:
            raise ValueError(f"pool_source={pool_source!r} not in {POOL_SOURCES}")
        if sealed_write_back not in ('off', 'on'):
            raise ValueError(f"sealed_write_back={sealed_write_back!r} not in ('off', 'on')")
        if sealed_write_back == 'on' and pool_source != 'sealed':
            raise ValueError("sealed_write_back='on' needs pool_source='sealed'")
        self.sealed_write_back = sealed_write_back
        self.pool_source = pool_source
        # legacy passes no argument at all, so generate_diagnostics() runs exactly as before
        self._diag_kwargs = ({} if pool_source == 'legacy' else
                             {"pool_source": pool_source,
                              "dataset_pointer": dataset_pointer or DEFAULT_DATASET_POINTER,
                              **({"sealed_arm": sealed_arm} if sealed_arm else {}),
                              # [K2, outcome-known plan §3] a separate stream's paths reach the
                              # grader; each is passed only when given (else the grader default)
                              **{k: v for k, v in (("outcome_known_log", outcome_known_log),
                                                   ("sealed_ledger", sealed_ledger),
                                                   ("pool_grades", pool_grades))
                                 if v is not None},
                              **({"carry_step1_generation": True}        # [B161]
                                 if sealed_write_back == 'on' else {}),
                              # [M1 item 16] only the loop's call has every new draw graded
                              **({"all_new_draws": True} if loop_cycle_id is not None else {})})
        if c13_model_loader not in C13_MODEL_LOADERS:
            raise ValueError(f"c13_model_loader={c13_model_loader!r} not in {C13_MODEL_LOADERS}")
        self.c13_model_loader = c13_model_loader
        self.c13_models_dir = c13_models_dir
        self.policies_path = resolve_policy_path(policies_path, __file__)
        self.use_llm = use_llm
        self.auto_start_llm = auto_start_llm
        
        # Load policies
        self.policies = self._load_policies()
        
        # [item 6 lane G] passed only when not the default, so the default call is unchanged
        self.loop_cycle_id = loop_cycle_id
        self.loop_cycle_retry = loop_cycle_retry
        _req_kwargs = ({} if approval_requests == 'actionable' and audit_request_path is None
                       and loop_cycle_id is None else
                       {"approval_requests": approval_requests,
                        "audit_request_path": audit_request_path,
                        "audit_context": {"loop_cycle_id": loop_cycle_id}})

        # Initialize sub-modules
        self.trigger_manager = Chapter13TriggerManager(
            watcher_agent=None,  # Standalone mode
            policies_path=self.policies_path,
            **_req_kwargs
        )
        
        self.acceptance_engine = Chapter13AcceptanceEngine(
            policies_path=self.policies_path
        )
        
        self.llm_advisor = None
        if use_llm:
            self.llm_advisor = Chapter13LLMAdvisor()
        
        # Runtime state
        self.running = False
        self.cycles_completed = 0
        self.last_cycle_time = None
        
        logger.info("Chapter13Orchestrator initialized")
        logger.info(f"  LLM: {'enabled' if use_llm else 'disabled'}")
        logger.info(f"  Policies: {policies_path if policies_path is not None else DEFAULT_POLICIES}")
    
    def _load_policies(self) -> Dict[str, Any]:
        """Load watcher policies."""
        if os.path.exists(self.policies_path):
            with storage(self.policies_path, broken=PUT_BACK), open(self.policies_path, 'r') as f:
                return json.load(f)
        return {}
    
    # =========================================================================
    # SAFETY CHECKS
    # =========================================================================
    
    def _check_safety(self) -> bool:
        """Check if it's safe to run."""
        # Check global halt
        from agents.safety.kill_switch import configured_halt, probe_halt

        if configured_halt():
            halt = probe_halt()
            if halt.blocked:
                logger.warning("Global halt: %s", halt.message)
                return False
        elif look_up(HALT_FLAG):       # a failed look raises: the daemon waits for the next poll
            logger.warning(f"Global halt file exists: {HALT_FLAG}")
            return False
        
        # Check chapter 13 specific halt
        if look_up(CHAPTER_13_HALT):
            logger.warning(f"Chapter 13 halt file exists: {CHAPTER_13_HALT}")
            return False
        
        # Check test mode
        if not self.policies.get("test_mode", False):
            # Production mode - extra caution
            logger.info("Running in production mode")
        
        return True
    
    def _check_llm_server(self) -> bool:
        """Check if LLM server is available."""
        if not self.use_llm:
            return True
        
        try:
            import requests
            response = requests.get("http://localhost:8080/health", timeout=2)
            return response.status_code == 200
        except:
            return False
    
    def _start_llm_server(self) -> bool:
        """Attempt to start LLM server."""
        if not os.path.exists(LLM_SERVER_SCRIPT):
            logger.warning(f"LLM server script not found: {LLM_SERVER_SCRIPT}")
            return False
        
        try:
            logger.info("Starting LLM server...")
            result = subprocess.run(
                ["bash", LLM_SERVER_SCRIPT],
                capture_output=True,
                timeout=60
            )
            
            # Wait for server to be ready
            time.sleep(5)
            return self._check_llm_server()
            
        except Exception as e:
            logger.error(f"Failed to start LLM server: {e}")
            return False
    
    # =========================================================================
    # FLAG MANAGEMENT
    # =========================================================================
    
    def _check_new_draw_flag(self) -> Optional[Dict[str, Any]]:
        """Check for new_draw.flag and return its contents."""
        try:
            with open(NEW_DRAW_FLAG, 'r') as f:
                content = f.read().strip()
            
            # Try to parse as JSON
            if content.startswith('{'):
                return json.loads(content)
            
            # Plain text flag
            return {"source": "flag", "content": content}
            
        except FileNotFoundError:
            return None
        except Exception as e:
            logger.warning(f"Error reading flag: {e}")
            return {"source": "flag", "error": str(e)}
    
    def _clear_new_draw_flag(self) -> None:
        """Remove the new_draw.flag after processing. A removal that fails raises."""
        if look_up(NEW_DRAW_FLAG):
            os.remove(NEW_DRAW_FLAG)
            logger.debug("Cleared new_draw.flag")
    
    def _advise_not_saved(self, daemon: bool) -> None:
        """A cycle stopped before it saved: say who counts its draw now, so that it is counted once.
        The daemon tries it again for as long as the flag is there."""
        at = os.path.abspath(NEW_DRAW_FLAG)
        by_hand = "Fix the cause named above, then run Chapter 13 again by hand before the next draw"
        waits = ("do nothing for this draw: the daemon tries it again by itself, at its next poll or, after "
                 "a stop, when it is started again; a run by hand as well would count a legacy draw twice")
        try:
            there, why = look_up(NEW_DRAW_FLAG) is not None, None
        except OSError as e:
            there, why = None, e
        if there is None:
            text = (f"It is not known whether {at} is still there ({why}). Look for it: if it is there and a "
                    f"daemon runs here, {waits}. If it is gone: {by_hand}")
        elif not there:
            text = by_hand
        elif daemon:
            text = f"{at} is still there, so {waits}. Fix the cause named above"
        else:
            text = (f"{at} is there. If a daemon runs here, {waits}. If none runs, remove that flag first. "
                    f"{by_hand}")
        logger.error(f"This cycle stopped before it saved: a legacy draw is not counted. {text}")

    def _create_halt(self, reason: str) -> None:
        """Create Chapter 13 halt file."""
        with open(CHAPTER_13_HALT, 'w') as f:
            f.write(f"{datetime.now(timezone.utc).isoformat()}: {reason}")
        logger.warning(f"Created halt file: {reason}")
    
    def _b161_write_back(self, sg: Dict[str, Any]) -> Dict[str, Any]:
        """[B161] Write this cycle's counted sealed grade to Step 1's database, one row per
        contributing trial (switch on only). Only a counted grade of the primary arm that this
        cycle wrote is written (OWNER P7). Every skip is logged. Never raises."""
        out = {"written": False, "reason": None, "rows_written": 0, "contributors_skipped": []}
        grade = {}
        try:
            grade = sg.get("due_grade") or {}
            if sg.get("counted_due_new") is not True:
                out["reason"] = ("no counted grade of the primary arm written this cycle "
                                 f"(due state {grade.get('state')})")
            elif "due_record_step1_generation" not in sg:
                out["reason"] = "the graded record could not be read"
            else:
                out["reason"] = _b161_field_problem(sg["due_record_step1_generation"])
            if out["reason"] is None and not os.path.exists(STEP1_DATABASE):
                out["reason"] = f"no {STEP1_DATABASE} in the working folder"    # never made here
            if out["reason"] is None:
                from database_system import DistributedPRNGDatabase
                field = sg["due_record_step1_generation"]
                res = DistributedPRNGDatabase(STEP1_DATABASE).write_sealed_grade(
                    grade={
                        "record_sha256": sg["due_record_sha256"],
                        "ledger_line": sg["due_record_ledger_line"],
                        "line_sha256": sg["due_record_line_sha256"],
                        "target_date": sg["due_target"]["date"],
                        "target_session": sg["due_target"]["session"],
                        **{k: sg[k] for k in ("grading_dataset_sha256", "grading_version_id")},
                        **{k: grade[k] for k in ("arm_id", "state", "membership_hit",
                                                 "k_distinct", "baseline_p")},
                        **{k: field[k] for k in ("generation_id", "generation_artifact_sha256")}},
                    contributors=field["contributors"], rows_total=field["rows_total"])
                out.update(written=res["rows_written"] > 0, **res)
        except Exception as e:
            out.update(written=False, reason=f"write-back failed: {type(e).__name__}: {e}")
        if out["written"]:
            logger.info("[B161] sealed write-back: %d row(s) record_sha256=%s",
                        out["rows_written"], grade.get("record_sha256"))
        else:
            logger.warning("[B161] sealed write-back skipped record_sha256=%s reason=%s",
                           grade.get("record_sha256"), out["reason"])
        return out

    # =========================================================================
    # MAIN CYCLE
    # =========================================================================
    
    def _request_approval(self, evaluation):
        from agents.watcher_dispatch import RETRAIN_STEPS, publish_request_binding

        manager = self.trigger_manager
        policy = self.policies.get("retrain_histories")
        if (isinstance(policy, dict) and policy.get("mode") == "on"
                and getattr(manager, "approval_requests", "actionable") == "actionable"
                and manager._get_steps_for_action(evaluation.action) == RETRAIN_STEPS):
            ref = publish_request_binding(self._last_sealed_grading, Path.cwd())
            if ref is not None:
                return manager.request_approval(evaluation, retrain_grade=ref)
        return manager.request_approval(evaluation)

    def run_cycle(self, held_lock: Optional[contextlib.ExitStack] = None) -> Dict[str, Any]:
        """
        Run a single Chapter 13 feedback cycle.
        
        Flow:
        1. Generate diagnostics from current state
        2. Evaluate retrain triggers
        3. If triggered, get LLM analysis (optional)
        4. Validate any proposals
        5. Execute if approved OR request human approval
        
        Args:
            held_lock: the Chapter 13 lock when the caller (the daemon) already holds it; this
                cycle releases it after the save. Default: the cycle takes the lock itself.
        
        Returns:
            Cycle result dict with all decisions
        """
        cycle_start = datetime.now(timezone.utc)
        cycle_id = f"cycle_{cycle_start.strftime('%Y%m%d_%H%M%S')}"
        
        logger.info(f"\n{'='*60}")
        logger.info(f"CHAPTER 13 CYCLE â€” {cycle_id}")
        logger.info(f"{'='*60}")
        
        result = {
            "cycle_id": cycle_id,
            "started_at": cycle_start.isoformat(),
            "steps": {},
            "outcome": None
        }
        self._last_sealed_grading = None   # [item 6 lane G] set from this cycle's diagnostics only
        self._read_failed = False          # a storage error stopped this legacy cycle before its grade
        saves = PREVIOUS_SAVES[0]

        # Another program may have recorded a retrain since the last cycle: read the cooldown again, so
        # that this cycle's trigger stands on it. An error stops here, before the grading; the flag stays.
        held = getattr(self.trigger_manager, "cooldown", None)
        if held is not None:
            self.trigger_manager.cooldown = held.newest()

        try:
            # Step 1: Generate diagnostics
            logger.info("\nðŸ“Š Step 1: Generating diagnostics...")
            # M1 item 20: one saving run at a time in this folder, from the read of the previous
            # diagnostics to the save; released before the triggers. Refused: this cycle is an error.
            with (held_lock or previous_diagnostics_lock()):
                # [grading link] legacy (and an object built without __init__) passes no argument
                diagnostics = generate_diagnostics(**getattr(self, "_diag_kwargs", {}))
                # [item 6 lane G] kept for --result-json (the selected sealed grade); not printed
                self._last_sealed_grading = diagnostics.get("sealed_grading")
                result["steps"]["diagnostics"] = {
                    "success": True,
                    "draw_id": diagnostics.get("draw_id"),
                    "flags": diagnostics.get("summary_flags", [])
                }
            
                # Save diagnostics
                try:
                    save_diagnostics(diagnostics)
                except Exception:
                    _sg = diagnostics.get("sealed_grading") or {}
                    if getattr(self, "sealed_write_back", "off") == "on" and _sg.get("counted_due_new") is True:
                        logger.warning("[B213] sealed write-back not reached record_sha256=%s: the grade was "
                                       "counted, then saving the diagnostics failed", _sg.get("due_record_sha256"))
                    raise

            # [grading fix 4, F5] a sealed cycle feeds no legacy performance consumer: S140b's
            # rank score (near hits included) is never written back (so parallel Step 1 cannot
            # warm-start from it), and triggers run only on a counted grade this cycle wrote.
            _sealed_cycle = getattr(self, "_diag_kwargs", {}).get("pool_source") == "sealed"
            _sg = diagnostics.get("sealed_grading") or {}

            # [S140b] DOWNSTREAM SCORE WRITE-BACK — annotation only
            if _sealed_cycle:
                result["steps"]["s140b"] = {
                    "written": False,
                    "reason": "sealed cycle: the S140b rank score is a legacy measure (near hits, "
                              "unavailable grades) and is not written back"}
                logger.info("[S140b] downstream write-back skipped (sealed cycle)")
                # [B161] the sealed grade itself, behind its own switch (default off)
                if getattr(self, "sealed_write_back", "off") == "on":
                    result["steps"]["s140b"] = self._b161_write_back(_sg)
            else:
                reason = "legacy_pool_missing_step1_run_id"
                result["steps"]["s140b"] = {"written": False, "reason": reason}
                # Reconstruct the old target for the skip log only.
                legacy_run_id = config_sha256 = "unavailable"
                config_error = "none"
                try:
                    raw_config = Path("optimal_window_config.json").read_bytes()
                    config_sha256 = hashlib.sha256(raw_config).hexdigest()
                    config = json.loads(raw_config.decode("utf-8"))
                    prng_type = config.get("prng_type", "java_lcg")
                    seed_start = config.get("seed_start", config.get("seed_range_start", 0))
                    legacy_run_id = f"step1_{prng_type}_{int(seed_start)}"
                except Exception as exc:
                    config_error = type(exc).__name__
                logger.warning(
                    "[S140b] downstream write-back skipped (legacy grading: no run id) "
                    "cause=%s legacy_run_id=%s config_sha256=%s config_error=%s",
                    reason, legacy_run_id, config_sha256, config_error,
                )

            # Step 1b: Post-draw root cause analysis (observe-only, Ch14 Task 8.4)
            # Runs if hit rate regression detected in diagnostics.
            # Does NOT affect trigger evaluation — classification logged only.
            root_cause = None
            hit_regression = self._detect_hit_regression(diagnostics)
            if hit_regression:
                logger.info("\n🔬 Step 1b: Hit regression detected — running root cause analysis...")
                predictions = self.load_predictions_from_disk(
                    expected_draw_id=diagnostics.get("draw_id"),
                )
                if predictions:
                    # Model loading deferred — root cause needs the trained model.
                    # For now, log that we would analyze. Full model loading
                    # requires Step 5 sidecar (best_model.meta.json).
                    model_info = self._load_best_model_if_available()
                    if model_info:
                        root_cause = self.post_draw_root_cause_analysis(
                            draw_result=diagnostics,
                            predictions=predictions,
                            model=model_info['model'],
                            model_type=model_info['model_type'],
                            feature_names=model_info.get('feature_names'),
                            bundle=model_info.get('bundle'),  # [LL-6] None for legacy
                        )
                    else:
                        logger.info("  Root cause skipped — no model available")
                else:
                    logger.info("  Root cause skipped — no predictions available")
            
            if root_cause:
                result["steps"]["root_cause"] = {
                    "diagnosis": root_cause.get("diagnosis"),
                    "divergence": root_cause.get("feature_divergence_ratio"),
                    "missed": root_cause.get("missed_count"),
                    "hit": root_cause.get("hit_count"),
                }
            
            # [grading fix 4, F5] sealed: an unavailable grade (ERROR_*, abstain, pending, missing,
            # stale, superseded), a grade of another arm or an old grade fires no trigger
            # [M1 item 16] a retry decides on the grade the cut run of this loop cycle wrote
            _retry = getattr(self, "loop_cycle_retry", False)
            if _sealed_cycle and not _sg.get("counted_due_new") and not (_retry and _sg.get("counted_due")):
                _dg = _sg.get("due_grade") or {}
                result["steps"]["triggers"] = {
                    "skipped": True, "should_trigger": False,
                    "reason": "sealed cycle without a counted grade written this cycle for the "
                              "primary arm",
                    "due_state": _dg.get("state"), "primary_arm": _sg.get("primary_arm")}
                logger.info("Triggers not evaluated: no counted sealed grade this cycle "
                            f"(due state {_dg.get('state')})")
                result["outcome"] = "no_counted_grade"
                self._log_cycle(result)
                return result

            _kept = self._request_of_this_cycle() if _retry else None
            if _kept is not None:                       # decided before the cut: no second request
                result["steps"]["triggers"] = _kept["evaluation"]
                result["approval_request_record_only"] = dict(self.trigger_manager.last_request,
                                                              approval_requested=False)
                result["outcome"] = "pending_approval"
                self._log_cycle(result)
                return result

            # Step 2: Evaluate triggers
            logger.info("\nðŸ” Step 2: Evaluating triggers...")
            trigger_eval = self.trigger_manager.evaluate_triggers(diagnostics)
            result["steps"]["triggers"] = trigger_eval.to_dict()
            
            # Increment run counter
            cooling = self.trigger_manager.increment_run_counter()
            if cooling:        # a retrain was recorded since the evaluation: no request during its cooldown
                logger.info(f"A retrain was recorded during this cycle. {cooling.reasoning}")
                trigger_eval = cooling
                result["steps"]["triggers"] = cooling.to_dict()
            
            if not trigger_eval.should_trigger:
                logger.info("âœ… No triggers fired - system healthy")
                result["outcome"] = "no_action_needed"
                self._log_cycle(result)
                return result
            
            logger.info(f"âš ï¸ Trigger fired: {trigger_eval.trigger_type.value}")
            
            # Step 3: LLM analysis (optional)
            proposal = None
            if self.use_llm and self.llm_advisor:
                logger.info("\nðŸ¤– Step 3: Getting LLM analysis...")
                
                # Check LLM availability
                if not self._check_llm_server():
                    if self.auto_start_llm:
                        self._start_llm_server()
                    else:
                        logger.warning("LLM server not available, skipping analysis")
                
                if self._check_llm_server():
                    proposal = self.llm_advisor.analyze_diagnostics(diagnostics)
                    result["steps"]["llm_analysis"] = proposal.to_dict()
                    logger.info(f"   LLM recommendation: {proposal.recommended_action.value}")
            else:
                logger.info("\nðŸ¤– Step 3: LLM analysis skipped (disabled)")
            
            manager = self.trigger_manager
            watcher_retrain = (
                getattr(manager, "approval_requests", "actionable") == "actionable"
                and getattr(trigger_eval.action, "value", None) == "learning_loop"
                and select_trigger_approver(read_trigger_policy(
                    getattr(self, "policies_path", None) or resolve_policy_path(None, __file__))) == "watcher"
            )

            def write_trigger_request(provenance):
                bind_draw = watcher_retrain or (
                    getattr(manager, "approval_requests", "actionable") == "actionable"
                    and getattr(trigger_eval.action, "value", None) == "learning_loop"
                    and _sealed_cycle
                    and watcher_store_holds_request()
                )
                if bind_draw:
                    from agents import watcher_trigger_approval as approval

                    binding_cycle = getattr(self, "loop_cycle_id", None) or result["started_at"]
                    manager.trigger_approval_context = {
                        "provenance": provenance,
                        "evidence": approval.grade_reference(binding_cycle, _sg) if _sealed_cycle else None,
                    }
                try:
                    self._request_approval(trigger_eval)
                finally:
                    if bind_draw:
                        del manager.trigger_approval_context

            # Step 4: Validate proposal (if we have one)
            if proposal:
                logger.info("\nâœ“ Step 4: Validating proposal...")
                validation = self.acceptance_engine.validate_proposal(proposal, diagnostics)
                result["steps"]["validation"] = validation.to_dict()
                
                if validation.result == ValidationResult.ACCEPT:
                    logger.info("âœ… Proposal ACCEPTED")
                    result["outcome"] = "proposal_accepted"
                    
                    # SOAK C PATCH: Skip v1 gate in test mode
                    _test_mode = self.policies.get("test_mode", False)
                    _auto_approve = self.policies.get("auto_approve_in_test_mode", False)
                    
                    _approval_route = self.policies.get("approval_route", "orchestrator")
                    if _approval_route not in ("orchestrator", "watcher"):
                        _approval_route = "orchestrator"

                    if watcher_retrain:
                        if proposal.recommended_action.value == RecommendedAction.WAIT.value:
                            result["outcome"] = "no_action_needed"
                        else:
                            provenance = ("accepted" if proposal.recommended_action.value
                                          == RecommendedAction.RETRAIN.value else "action_mismatch")
                            write_trigger_request(provenance)
                            result["outcome"] = "pending_approval"
                    elif _test_mode and _auto_approve and _approval_route == "orchestrator":
                        logger.info("ðŸ”„ Auto-executing (test mode, orchestrator route)")
                        result["outcome"] = "auto_executed_test_mode"
                    elif _approval_route == "watcher":
                        logger.info("ðŸ“‹ Routing to WATCHER daemon for approval")
                        write_trigger_request("accepted")
                        result["outcome"] = "pending_approval"
                    else:
                        # v1: Still require human approval even for accepted proposals
                        v1_approval = self.policies.get("v1_approval_required", {})
                        if v1_approval.get("retrain_execution", True):
                            logger.info("ðŸ“‹ v1 mode: Requesting human approval...")
                            write_trigger_request("accepted")
                            result["outcome"] = "pending_approval"
                        else:
                            result["outcome"] = "auto_execute_disabled"
                        
                elif validation.result == ValidationResult.ESCALATE:
                    logger.info("âš ï¸ Proposal ESCALATED to human review")
                    write_trigger_request("escalated")
                    result["outcome"] = "escalated"
                    
                else:  # REJECT
                    logger.info(f"âŒ Proposal REJECTED: {validation.reason}")
                    result["outcome"] = "proposal_rejected"
            else:
                # No LLM proposal, use trigger-based action
                logger.info("\nâœ“ Step 4: Using trigger-based action (no LLM proposal)")
                
                # Request approval for trigger-based action
                write_trigger_request("human_check_unavailable" if watcher_retrain else "trigger_only")
                result["outcome"] = "pending_approval"
            
        except Exception as e:
            logger.error(f"Cycle error: {e}")
            # generate_diagnostics() did not return, and on the legacy route it writes nothing
            self._read_failed = (isinstance(e, OSError) and "diagnostics" not in result["steps"]
                                 and getattr(self, "_diag_kwargs", {}).get("pool_source") != "sealed")
            if PREVIOUS_SAVES[0] == saves:     # the daemon says it itself, once it is done with the flag
                if held_lock is None and not isinstance(e, PreviousDiagnosticsError):
                    self._advise_not_saved(daemon=False)
            else:
                logger.error(
                    "This cycle had already saved: do not run Chapter 13 again for this draw, a legacy "
                    "draw would count twice. Fix the cause named above; its triggers may be missing")
            result["outcome"] = "error"
            result["error"] = str(e)
            import traceback
            traceback.print_exc()
        
        # [item 6 lane G] audit_only: the outcome string stays as today (plan v4 §3.5); the cycle
        # record says the request is a record only (S179 §2.1: approval_requested = false)
        _tm = getattr(self, "trigger_manager", None)
        if (getattr(_tm, "approval_requests", "actionable") == "audit_only"
                and getattr(_tm, "last_request", None)):
            result["approval_request_record_only"] = dict(_tm.last_request, approval_requested=False)

        # Finalize
        result["completed_at"] = datetime.now(timezone.utc).isoformat()
        result["duration_seconds"] = (
            datetime.now(timezone.utc) - cycle_start
        ).total_seconds()
        
        self._log_cycle(result)
        self.cycles_completed += 1
        self.last_cycle_time = cycle_start
        
        return result
    
    def _request_of_this_cycle(self) -> Optional[Dict[str, Any]]:
        """[M1 item 16] The audit request a cut grade of this same loop cycle left behind, or None.
        Another cycle's file is an error, as it is without a retry."""
        tm = self.trigger_manager
        path = tm.audit_request_path
        if path is None or not os.path.lexists(path):
            return None
        raw = Path(path).read_bytes()
        old = json.loads(raw)
        if (old.get("schema"), old.get("status"), old.get("audit_context")) != (
                AUDIT_ONLY_SCHEMA, AUDIT_ONLY_STATUS, {"loop_cycle_id": self.loop_cycle_id}):
            raise ValueError("the audit request that is there already is not of this loop cycle")
        tm.last_request = {"mode": AUDIT_ONLY_STATUS, "path": path, "sha256": hashlib.sha256(raw).hexdigest(),
                           "request_id": old["request_id"], "status": AUDIT_ONLY_STATUS}
        return old

    def _log_cycle(self, result: Dict[str, Any]) -> None:
        """Log cycle to history file."""
        with storage(CYCLE_HISTORY, f"The line of {result.get('cycle_id')} may be missing there or cut "
                     f"short, and no later cycle writes it. Fix the permission or the disk fault"):
            with open(CYCLE_HISTORY, 'a') as f:
                f.write(json.dumps(result) + "\n")
    
    # =========================================================================
    # DAEMON MODE
    # =========================================================================
    
    def run_daemon(self, poll_interval: int = None):
        """
        Run as daemon, watching for new draws.
        
        Args:
            poll_interval: Seconds between flag checks (default from policies)
        """
        # Get poll interval from policies if not specified
        if poll_interval is None:
            daemon_settings = self.policies.get("daemon_settings", {})
            poll_interval = daemon_settings.get("poll_interval_seconds", 30)
        
        logger.info(f"\n{'='*60}")
        logger.info("CHAPTER 13 DAEMON STARTING")
        logger.info(f"{'='*60}")
        logger.info(f"Poll interval: {poll_interval}s")
        logger.info(f"LLM enabled: {self.use_llm}")
        logger.info(f"Press Ctrl+C to stop")
        logger.info(f"{'='*60}\n")
        
        self.running = True
        
        # Handle graceful shutdown. Only the mark: a log line written here fails with "reentrant call"
        # when the signal lands inside another one, and the running draw is lost
        stopped_by = []
        def signal_handler(sig, frame):
            self.running = False
            stopped_by.append(sig)
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        counted = None     # the flag whose draw is already counted but which is still in place
        while self.running:
            unsaved = False    # a cycle ran and stopped before it saved its draw
            try:
                # Safety check
                try:
                    safe = self._check_safety()
                except OSError as e:
                    raise OSError(f"{e}. A halt cannot be ruled out, so no cycle runs until this look "
                                  f"works. A draw that waits is not counted if a newer one comes first: "
                                  f"a cycle grades the newest draw only") from e
                if not safe:
                    logger.warning("Safety check failed, waiting...")
                    time.sleep(poll_interval)
                    continue
                
                # Check for new draw flag. Raised again, it has another time: that is a new draw.
                flag_st = look_up(NEW_DRAW_FLAG)
                flag = flag_st and (flag_st.st_ino, flag_st.st_mtime_ns, flag_st.st_size)
                if counted and flag == counted:
                    self._clear_new_draw_flag()
                    logger.info("new_draw.flag removed; its cycle was already saved, no new cycle")
                    flag = None
                counted = None
                flag_data = flag and self._check_new_draw_flag()
                
                if flag_data:
                    logger.info(f"ðŸš¨ New draw detected!")
                    
                    # M1 item 20: take the lock before the cycle starts. While it cannot be had, no
                    # cycle starts, so new_draw.flag stays and the next poll tries this draw again.
                    with contextlib.ExitStack() as lock:
                        try:
                            lock.enter_context(previous_diagnostics_lock())
                        except (PreviousDiagnosticsError, OSError) as e:
                            logger.warning(f"New draw kept, trying again in {poll_interval}s: {e}. The daemon does "
                                           f"this by itself, so do nothing for this draw")
                            time.sleep(poll_interval)
                            continue
                        
                        # Run cycle
                        saves = PREVIOUS_SAVES[0]
                        try:
                            result = self.run_cycle(lock)
                        finally:       # also when it fails after the save (the cycle history)
                            unsaved = PREVIOUS_SAVES[0] == saves
                            if not unsaved:
                                counted = flag
                    
                    # Clear flag after processing; it stays, for the next poll, only where nothing was written
                    if not self._read_failed:
                        self._clear_new_draw_flag()
                    counted = None
                    if unsaved:
                        unsaved = False
                        self._advise_not_saved(daemon=True)
                    
                    logger.info(f"Cycle complete: {result.get('outcome', 'unknown')}")
                
                # Sleep before next check
                time.sleep(poll_interval)
                
            except Exception as e:
                logger.error(f"Daemon error: {e}")
                if counted:
                    at = os.path.abspath(NEW_DRAW_FLAG)
                    logger.error(
                        (f"The draw of {at} is already counted" if self.pool_source == "legacy" else
                         f"The cycle of {at} is already saved. If it logged 'no counted sealed grade', no "
                         f"grade was counted: once the dataset has the outcome, remove the flag and raise "
                         f"it again")
                        + ". The next poll tries to remove the flag and does not repeat its cycle. If this "
                          "repeats, fix the permission or the disk fault. Do not touch or rewrite the flag: "
                          "with another time or size it is taken for a new draw and counted, with the same "
                          "ones it is not. Before restarting the daemon, remove the flag by hand, or its "
                          "cycle runs again (a legacy draw then counts twice)")
                elif unsaved:
                    self._advise_not_saved(daemon=True)
                time.sleep(poll_interval)
        
        if stopped_by:
            logger.info("\nShutdown signal received...")
        logger.info("Daemon stopped")
    
    # =========================================================================
    # POST-DRAW ROOT CAUSE HELPERS (Chapter 14, Task 8.4)
    # =========================================================================

    def _detect_hit_regression(self, diagnostics: Dict[str, Any]) -> bool:
        """
        Check if current diagnostics show a hit rate regression.

        Looks for hit_at_20 drop compared to recent history.
        This is the gate that decides whether root cause analysis runs.

        Returns True if regression detected, False otherwise.
        """
        try:
            # Check diagnostics for hit rate flags
            flags = diagnostics.get("summary_flags", [])
            if any("hit_rate" in str(f).lower() and "drop" in str(f).lower()
                   for f in flags):
                return True

            # Check explicit hit metrics if present
            current_hit = diagnostics.get("hit_at_20")
            previous_hit = diagnostics.get("previous_hit_at_20")
            if current_hit is not None and previous_hit is not None:
                if current_hit < previous_hit:
                    return True

            return False
        except Exception:
            return False

    def _load_best_model_if_available(self) -> Optional[Dict[str, Any]]:
        # [LL-6] declared setting; 'legacy' (default) runs the body below unchanged
        if getattr(self, 'c13_model_loader', 'legacy') == 'canonical':
            return self._load_model_canonical()
        """
        Attempt to load the best model from Step 5 output for attribution.

        Reads best_model.meta.json sidecar to determine model type,
        then loads the corresponding checkpoint.

        Returns dict with 'model', 'model_type', 'feature_names' or None.
        Non-fatal — returns None if model unavailable.
        """
        meta_path = "models/reinforcement/best_model.meta.json"
        if not os.path.isfile(meta_path):
            return None

        try:
            with open(meta_path, 'r') as f:
                meta = json.load(f)

            model_type = meta.get("model_type")
            feature_names = meta.get("feature_names")

            if not model_type:
                return None

            # Load model based on type
            model = None
            model_dir = "models/reinforcement"

            if model_type == "neural_net":
                import torch
                model_path = os.path.join(model_dir, "best_model.pth")
                if os.path.isfile(model_path):
                    # Load to CPU — attribution will move to correct device
                    model = torch.load(model_path, map_location="cpu",
                                       weights_only=False)
                    model.eval()

            elif model_type == "xgboost":
                import xgboost as xgb
                model_path = os.path.join(model_dir, "best_model.json")
                if os.path.isfile(model_path):
                    model = xgb.Booster()
                    model.load_model(model_path)

            elif model_type == "lightgbm":
                import lightgbm as lgb
                model_path = os.path.join(model_dir, "best_model.txt")
                if os.path.isfile(model_path):
                    model = lgb.Booster(model_file=model_path)

            elif model_type == "catboost":
                from catboost import CatBoostRegressor
                model_path = os.path.join(model_dir, "best_model.cbm")
                if os.path.isfile(model_path):
                    model = CatBoostRegressor()
                    model.load_model(model_path)

            if model is None:
                return None

            # Fallback: extract feature_names from model if sidecar lacks them
            if feature_names is None:
                try:
                    if hasattr(model, "feature_name"):
                        feature_names = model.feature_name()  # LightGBM
                    elif hasattr(model, "feature_names_in_"):
                        feature_names = list(model.feature_names_in_)  # sklearn-style
                    elif hasattr(model, "feature_names"):
                        feature_names = model.feature_names  # XGBoost
                    if feature_names:
                        logger.info("Extracted %d feature names from model object", len(feature_names))
                except Exception as e:
                    logger.warning("Could not extract feature names from model: %s", e)

            logger.info("Loaded %s model for root cause attribution", model_type)
            return {
                "model": model,
                "model_type": model_type,
                "feature_names": feature_names,
            }

        except Exception as e:
            logger.warning("Failed to load model for root cause: %s", e)
            return None

    def _load_model_canonical(self) -> Optional[Dict[str, Any]]:
        """[LL-6] Load the model the way Step 6 does, as one inference bundle
        (models/inference_bundle.py; system map v1.2 Blocker 3 ruling). Non-fatal
        like the legacy loader: returns None, with the reason logged."""
        try:
            from models.inference_bundle import load_inference_bundle
            bundle = load_inference_bundle(getattr(self, 'c13_models_dir', 'models/reinforcement'),
                                           device="cpu")
        except Exception as e:
            logger.warning("Canonical model load for root cause failed: %s", e)
            return None
        logger.info("Loaded %s model for root cause attribution (canonical bundle, %d features)",
                    bundle.model_type, bundle.feature_count)
        return {"model": bundle.attribution_model, "model_type": bundle.model_type,
                "feature_names": list(bundle.feature_names), "bundle": bundle,
                "loader": "canonical"}

    # =========================================================================
    # POST-DRAW ROOT CAUSE ANALYSIS (Chapter 14, Task 8.4)
    # =========================================================================

    def post_draw_root_cause_analysis(
        self,
        draw_result: Dict[str, Any],
        predictions: List[Dict[str, Any]],
        model,
        model_type: str,
        feature_names: Optional[List[str]] = None,
        bundle=None,  # [LL-6] canonical inference bundle; None = legacy behaviour
    ) -> Optional[Dict[str, Any]]:
        """
        Called when Chapter 13 detects Hit@20 dropped after a new draw.

        Uses per-survivor attribution to determine if:
        A) Top survivors relied on features that are now stale (regime shift)
        B) Model training was poor (training diagnostics issue)
        C) Random variance (wait for more draws)

        Args:
            draw_result: Actual draw outcome dict (must have 'draw_id')
            predictions: Ranked predictions list, each with 'hit', 'features',
                         'seed', 'rank' keys
            model: Trained model from last Step 5
            model_type: str — 'neural_net', 'xgboost', 'lightgbm', 'catboost'
            feature_names: List[str] of feature names (uses self.feature_names
                           if not provided)

        Returns:
            Analysis dict with diagnosis, or None on error
        """
        _feature_names = feature_names or getattr(self, 'feature_names', None)
        if not _feature_names:
            logger.warning("post_draw_root_cause: no feature_names available, skipping")
            return None

        if not predictions:
            logger.warning("post_draw_root_cause: empty predictions list, skipping")
            return None

        try:
            # — Step 1: Get attribution for Top 20 survivors that MISSED —
            missed_top = [p for p in predictions[:20] if not p.get('hit')]

            if not missed_top:
                logger.info("post_draw_root_cause: all Top 20 hit — no analysis needed")
                return None

            missed_attributions = []
            for survivor in missed_top:
                features = survivor.get('features')
                if features is None:
                    continue
                attr = per_survivor_attribution(
                    model=model,
                    model_type=model_type,
                    features=(_c13_model_input(bundle, features) if bundle is not None
                              else np.asarray(features, dtype=np.float32)),  # [LL-6]
                    feature_names=_feature_names,
                )
                if attr:  # non-empty (best-effort invariant)
                    missed_attributions.append({
                        'seed': survivor.get('seed'),
                        'rank': survivor.get('rank'),
                        'top_3_features': sorted(
                            attr.items(), key=lambda x: x[1], reverse=True
                        )[:3],
                    })

            # — Step 2: Get attribution for Top 20 that HIT —
            hit_top = [p for p in predictions[:20] if p.get('hit')]

            hit_attributions = []
            for survivor in hit_top:
                features = survivor.get('features')
                if features is None:
                    continue
                attr = per_survivor_attribution(
                    model=model,
                    model_type=model_type,
                    features=(_c13_model_input(bundle, features) if bundle is not None
                              else np.asarray(features, dtype=np.float32)),  # [LL-6]
                    feature_names=_feature_names,
                )
                if attr:
                    hit_attributions.append({
                        'seed': survivor.get('seed'),
                        'rank': survivor.get('rank'),
                        'top_3_features': sorted(
                            attr.items(), key=lambda x: x[1], reverse=True
                        )[:3],
                    })

            # — Step 3: Classify the miss pattern —
            # If missed survivors relied on DIFFERENT features than hits → regime shift
            # If missed survivors relied on SAME features → random variance
            missed_features = set()
            for m in missed_attributions:
                for feat_name, _ in m['top_3_features']:
                    missed_features.add(feat_name)

            hit_features = set()
            for h in hit_attributions:
                for feat_name, _ in h['top_3_features']:
                    hit_features.add(feat_name)

            union_size = len(missed_features | hit_features)
            overlap = missed_features & hit_features
            divergence_ratio = 1.0 - (len(overlap) / max(union_size, 1))

            # Determine diagnosis
            if not hit_attributions:
                # No hits at all in Top 20 — can't compare, likely training issue
                diagnosis = 'training_issue'
            elif divergence_ratio > 0.5:
                diagnosis = 'regime_shift'
            else:
                diagnosis = 'random_variance'

            analysis = {
                'type': 'post_draw_root_cause',
                'draw_id': draw_result.get('draw_id'),
                'timestamp': datetime.now(timezone.utc).isoformat(),
                'missed_count': len(missed_top),
                'hit_count': len(hit_top),
                'attribution_success': {
                    'missed': len(missed_attributions),
                    'hit': len(hit_attributions),
                },
                'feature_divergence_ratio': round(divergence_ratio, 4),
                'missed_relied_on': sorted(missed_features),
                'hits_relied_on': sorted(hit_features),
                'feature_overlap': sorted(overlap),
                'diagnosis': diagnosis,
                'missed_details': missed_attributions[:5],
                'hit_details': hit_attributions[:5],
            }

            logger.info(
                "Post-draw root cause: divergence=%.2f diagnosis=%s "
                "missed=%d/%d hit=%d/%d",
                divergence_ratio, diagnosis,
                len(missed_attributions), len(missed_top),
                len(hit_attributions), len(hit_top),
            )

            # — Step 4: If regime shift detected, trigger LLM + tier analysis —
            if diagnosis == 'regime_shift':
                logger.warning(
                    "REGIME SHIFT detected — feature divergence %.2f",
                    divergence_ratio,
                )
                self._run_regime_shift_analysis(
                    analysis, model, model_type, predictions, _feature_names,
                    bundle=bundle,  # [LL-7] Q3: the tiers use the same input as above
                )

            # Archive
            self._archive_post_draw_analysis(analysis)
            return analysis

        except Exception as e:
            logger.error("post_draw_root_cause_analysis failed: %s", e)
            import traceback
            traceback.print_exc()
            return None

    def _run_regime_shift_analysis(
        self,
        analysis: Dict[str, Any],
        model,
        model_type: str,
        predictions: List[Dict[str, Any]],
        feature_names: List[str],
        bundle=None,  # [LL-7] canonical inference bundle; None = legacy behaviour
    ) -> None:
        """
        On regime shift: write tier comparison and optionally request LLM analysis.
        Mutates analysis dict in-place to add tier/LLM results.
        Non-fatal — failures are logged but don't break the caller.
        [LL-7, Beta X-LL6-BUNDLE R1 Q3] With a bundle (canonical loader), every tier input is
        built by _c13_model_input, the same as the root-cause attribution path. With no
        bundle the call is today's.
        """
        try:
            tier_kw = ({} if bundle is None
                       else {"model_input": (lambda f: _c13_model_input(bundle, f))})
            tier_comparison = compare_pool_tiers(
                model, model_type, predictions, feature_names, **tier_kw,
            )
            tier_path = "diagnostics_outputs/tier_comparison.json"
            os.makedirs("diagnostics_outputs", exist_ok=True)
            with open(tier_path, 'w') as f:
                json.dump(tier_comparison, f, indent=2, default=str)
            analysis['tier_comparison_path'] = tier_path

            # Request LLM analysis if diagnostics file exists
            diag_path = "diagnostics_outputs/training_diagnostics.json"
            if os.path.isfile(diag_path):
                try:
                    from parameter_advisor import StrategyAdvisor
                    advisor = StrategyAdvisor()
                    llm_result = advisor.request_diagnostics_analysis(
                        diagnostics_path=diag_path,
                        tier_comparison_path=tier_path,
                    )
                    if llm_result:
                        analysis['llm_analysis'] = (
                            llm_result.model_dump()
                            if hasattr(llm_result, 'model_dump')
                            else llm_result
                        )
                except ImportError:
                    logger.debug("Strategy Advisor not available for LLM analysis")
                except Exception as e:
                    logger.warning("LLM diagnostics analysis failed (non-fatal): %s", e)

        except Exception as e:
            logger.warning("Regime shift analysis failed (non-fatal): %s", e)

    def _archive_post_draw_analysis(self, analysis: Dict[str, Any]) -> None:
        """Archive post-draw root cause analysis to diagnostics_outputs/history/."""
        try:
            archive_dir = "diagnostics_outputs/history"
            os.makedirs(archive_dir, exist_ok=True)
            ts = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
            archive_path = os.path.join(
                archive_dir, f"root_cause_{ts}.json"
            )
            with open(archive_path, 'w') as f:
                json.dump(analysis, f, indent=2, default=str)
            logger.info("Root cause analysis archived: %s", archive_path)
        except Exception as e:
            logger.warning("Failed to archive root cause analysis: %s", e)

    @staticmethod
    def load_predictions_from_disk(
        predictions_path: str = "predictions/ranked_predictions.json",
        expected_draw_id: Optional[str] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Load ranked predictions from Step 6 output for root cause analysis.

        This bridges the gap between Chapter 13 (file-based diagnostics)
        and post_draw_root_cause_analysis (which needs in-memory predictions).

        Args:
            predictions_path: Path to Step 6 ranked predictions
            expected_draw_id: If provided, validates predictions correspond
                              to this draw (prevents stale-data analysis)

        Returns:
            List of prediction dicts, or None if file missing/corrupt/stale
        """
        if not os.path.isfile(predictions_path):
            logger.warning("Predictions file not found: %s", predictions_path)
            return None
        try:
            with open(predictions_path, 'r') as f:
                data = json.load(f)

            # Handle both list format and dict-with-metadata format
            if isinstance(data, dict):
                # Check draw_id staleness if metadata present
                file_draw_id = data.get('draw_id')
                if expected_draw_id and file_draw_id and file_draw_id != expected_draw_id:
                    logger.warning(
                        "Predictions stale: file draw_id=%s != expected=%s",
                        file_draw_id, expected_draw_id,
                    )
                    return None
                predictions = data.get('predictions', data.get('ranked', []))
            elif isinstance(data, list):
                predictions = data
            else:
                logger.warning("Predictions file unexpected type: %s", type(data))
                return None

            if not predictions:
                logger.warning("Predictions file empty: %s", predictions_path)
                return None

            # Minimal schema check on first 5 entries
            sample = predictions[:min(5, len(predictions))]
            if not all('features' in p for p in sample):
                logger.warning(
                    "Predictions missing 'features' key in sample — "
                    "file may be corrupt: %s", predictions_path,
                )
                return None

            logger.info(
                "Loaded %d predictions from %s", len(predictions), predictions_path
            )
            return predictions
        except Exception as e:
            logger.warning("Failed to load predictions: %s", e)
            return None

    # =========================================================================
    # STATUS & CONTROL
    # =========================================================================
    
    def get_status(self) -> Dict[str, Any]:
        """Get orchestrator status."""
        # Count recent cycles
        recent_cycles = []
        if os.path.exists(CYCLE_HISTORY):
            with open(CYCLE_HISTORY, 'r') as f:
                for line in f:
                    try:
                        recent_cycles.append(json.loads(line))
                    except:
                        pass
        
        # Outcome summary
        outcomes = {}
        for c in recent_cycles[-20:]:
            outcome = c.get("outcome", "unknown")
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
        
        return {
            "running": self.running,
            "cycles_completed": self.cycles_completed,
            "last_cycle": self.last_cycle_time.isoformat() if self.last_cycle_time else None,
            "new_draw_flag_present": look_up(NEW_DRAW_FLAG) is not None,    # a failed look raises
            "halt_active": look_up(CHAPTER_13_HALT) is not None,
            "llm_enabled": self.use_llm,
            "llm_server_available": self._check_llm_server() if self.use_llm else None,
            "total_cycles_logged": len(recent_cycles),
            "recent_outcomes": outcomes,
            "pending_approval": self.trigger_manager.check_approval() is not None,
            "trigger_manager": self.trigger_manager.get_status(),
            "acceptance_engine": self.acceptance_engine.get_status()
        }


# =============================================================================
# CLI
# =============================================================================

# =============================================================================
# [item 6 lane G] MACHINE-READABLE RESULT OF ONE --once INVOCATION (--result-json)
# =============================================================================
# A file written for this invocation only (the path must not exist at start; the write never
# overwrites), so nothing printed to stdout can corrupt it. Bound to the caller's cycle id
# (--loop-cycle-id) and to the pinned dataset the grade used. Carries the selected sealed due
# grade (diagnostics' sealed_grading) and the grading identity. Holds no draw value.
ONCE_RESULT_SCHEMA = "tfm.c13.once_result.v1"


def _canonical_sha256(obj: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     default=str).encode("utf-8")).hexdigest()


def build_once_result(orchestrator: "Chapter13Orchestrator", result: Dict[str, Any],
                      invocation: Dict[str, Any]) -> Dict[str, Any]:
    """The --result-json payload for one finished run_cycle() (with payload_sha256)."""
    sg = getattr(orchestrator, "_last_sealed_grading", None)
    dk = getattr(orchestrator, "_diag_kwargs", {}) or {}
    tm = getattr(orchestrator, "trigger_manager", None)
    identity = None
    if isinstance(sg, dict):
        identity = {k: sg.get(k) for k in ("dataset_pointer", "grading_version_id",
                                            "grading_dataset_sha256", "due_target",
                                            "primary_arm", "primary_arm_source",
                                            "sealed_ledger", "pool_grades", "outcome_known_log")}
    payload = {
        "schema": ONCE_RESULT_SCHEMA,
        "loop_cycle_id": getattr(orchestrator, "loop_cycle_id", None),
        "c13_cycle_id": result.get("cycle_id"),
        "outcome": result.get("outcome"),
        "error": result.get("error"),
        "invocation": invocation,
        "inputs": {
            "pool_source": getattr(orchestrator, "pool_source", None),
            "dataset_pointer": dk.get("dataset_pointer"),
            "sealed_arm": dk.get("sealed_arm"),
            "sealed_ledger": dk.get("sealed_ledger"),
            "pool_grades": dk.get("pool_grades"),
            "outcome_known_log": dk.get("outcome_known_log"),
            "use_llm": getattr(orchestrator, "use_llm", None),
            "approval_requests": getattr(tm, "approval_requests", "actionable"),
            "audit_request_path": getattr(tm, "audit_request_path", None),
        },
        "sealed": sg,
        "grading_identity": identity,
        "approval_request": getattr(tm, "last_request", None),
        "result": result,
    }
    payload = json.loads(json.dumps(payload, default=str))
    payload["payload_sha256"] = _canonical_sha256(payload)
    return payload


def read_once_result(path: str, *, loop_cycle_id: Optional[str] = None) -> Dict[str, Any]:
    """Read and check a --result-json file. Raises ValueError (naming the fault) when the file is
    missing, empty, not one JSON object, of another schema, fails its payload_sha256, or (when
    loop_cycle_id is given) belongs to another cycle. Returns the payload."""
    try:
        raw = Path(path).read_bytes()
    except OSError as e:
        raise ValueError(f"result file unreadable: {e}")
    if not raw.strip():
        raise ValueError("result file empty")
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        raise ValueError(f"result file malformed: {e}")
    if not isinstance(obj, dict):
        raise ValueError("result file is not a JSON object")
    if obj.get("schema") != ONCE_RESULT_SCHEMA:
        raise ValueError(f"result schema {obj.get('schema')!r} != {ONCE_RESULT_SCHEMA!r}")
    want = obj.get("payload_sha256")
    got = _canonical_sha256({k: v for k, v in obj.items() if k != "payload_sha256"})
    if want != got:
        raise ValueError(f"result payload_sha256 mismatch: file {want}, computed {got}")
    if loop_cycle_id is not None and obj.get("loop_cycle_id") != loop_cycle_id:
        raise ValueError(f"result is for cycle {obj.get('loop_cycle_id')!r}, not {loop_cycle_id!r}")
    return obj


def write_once_result(path: str, payload: Dict[str, Any]) -> str:
    """Write the payload once (temp, fsync, no-clobber link, dir fsync). Returns its sha256."""
    from chapter_13_triggers import write_json_once
    return write_json_once(path, payload)


WITHHELD = "the graded version is not released yet; its draw and its grade are not shown"


def _is_staged(pointer: Optional[str]) -> bool:
    """[M1 item 16] The stream's staged pointer names a version that is not released (or it cannot be told)."""
    if os.path.basename(pointer or "") != "daily3_candidate.json":
        return False
    from utils.dataset_release import PointerIdentityError, read_pointer_identity, release_status
    try:
        sha = read_pointer_identity(pointer).sha256
    except PointerIdentityError:
        return True
    return release_status(sha, root=os.path.dirname(os.path.abspath(pointer))).released is not True


@contextlib.contextmanager
def _silence():
    """Nothing this process prints or logs goes out; an error's text stands in the result file."""
    before = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with open(os.devnull, "w") as null, contextlib.redirect_stdout(null), contextlib.redirect_stderr(null):
            yield
    finally:
        logging.disable(before)


def main():
    pre_release = _pre_release_requested(sys.argv[1:])
    parser_class = _PreReleaseParser if pre_release else argparse.ArgumentParser
    parser = parser_class(
        description="Chapter 13 Orchestrator â€” Live feedback loop daemon",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  --daemon           Run as daemon, watching for new draws
  --once             Run a single cycle (for testing)
  --status           Show orchestrator status
  --clear-halt       Clear Chapter 13 halt file
  --approve          Approve pending request
  --reject           Reject pending request

Examples:
  python3 chapter_13_orchestrator.py --daemon
  python3 chapter_13_orchestrator.py --once
  python3 chapter_13_orchestrator.py --status
  python3 chapter_13_orchestrator.py --approve
        """
    )
    
    # Mode selection
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--daemon", action="store_true",
                           help="Run as daemon")
    mode_group.add_argument("--once", action="store_true",
                           help="Run single cycle")
    mode_group.add_argument("--status", action="store_true",
                           help="Show status")
    mode_group.add_argument("--clear-halt", action="store_true",
                           help="Clear halt file")
    mode_group.add_argument("--approve", action="store_true",
                           help="Approve pending request")
    mode_group.add_argument("--reject", action="store_true",
                           help="Reject pending request")
    
    # Options
    parser.add_argument("--no-llm", action="store_true",
                       help="Disable LLM analysis")
    parser.add_argument("--auto-start-llm", action="store_true",
                       help="Auto-start LLM server if not running")
    parser.add_argument("--poll-interval", type=int, default=None,
                       help="Poll interval in seconds (default: from policies)")
    parser.add_argument("--policies", type=str, default=None,
                       help=f"Policies file (default: {DEFAULT_POLICIES})")
    parser.add_argument("--reason", type=str, default="Manually rejected",
                       help="Rejection reason (for --reject)")
    parser.add_argument("--c13-model-loader", choices=["legacy", "canonical"], default="legacy",
                        help="[LL-6] root-cause model loader: 'legacy' (default, unchanged) or "
                             "'canonical' (the Step 6 loader as one inference bundle, with the NN scaler)")
    parser.add_argument("--c13-models-dir", default="models/reinforcement",
                        help="[LL-6] models dir for --c13-model-loader canonical")
    parser.add_argument("--pool-source", choices=["legacy", "sealed"], default="legacy",
                        help="[grading link] 'legacy' (default, unchanged: prediction_pool.json and "
                             "lottery_history.json draws[-1]) or 'sealed' (grade Step 6's sealed "
                             "ledger predictions/sealed_pools.jsonl against the dataset pointer)")
    parser.add_argument("--dataset-pointer", default=None,
                        help="[grading link] dataset pointer for --pool-source sealed "
                             "(default: daily3_current.json)")
    parser.add_argument("--sealed-arm", default=None,
                        help="[grading fix 4] the predeclared primary arm for --pool-source sealed "
                             "(default: the ledger's only arm; several arms and none declared: "
                             "nothing is counted)")
    parser.add_argument("--outcome-known-log", default=None,
                        help="[K2] outcome-known log for --pool-source sealed (default: the "
                             "grader's, predictions/outcome_known.jsonl)")
    parser.add_argument("--sealed-ledger", default=None,
                        help="[K2] Step 6 sealed ledger for --pool-source sealed (default: the "
                             "grader's, predictions/sealed_pools.jsonl)")
    parser.add_argument("--pool-grades", default=None,
                        help="[K2] append-only grade file for --pool-source sealed (default: the "
                             "grader's, predictions/pool_grades.jsonl)")
    parser.add_argument("--sealed-write-back", choices=["off", "on"], default="off",
                        help="[B161] with --pool-source sealed: 'on' appends each counted due grade "
                             "to step1_sealed_grade in prng_analysis.db, one row per Step 1 trial "
                             "that contributed rows (default: off, nothing is written)")
    parser.add_argument("--json", action="store_true",
                       help="Output as JSON")
    parser.add_argument("--approval-requests", choices=["actionable", "audit_only"],
                        default="actionable",
                        help="[item 6 G] 'actionable' (default, unchanged: a request is written to "
                             "pending_approval.json with status pending) or 'audit_only' (a request "
                             "is written once to --audit-request-path with status audit_only; "
                             "pending_approval.json is never created; nothing can approve it)")
    parser.add_argument("--audit-request-path", default=None,
                        help="[item 6 G] absolute file for --approval-requests audit_only; must "
                             "not exist and must not be named pending_approval.json")
    parser.add_argument("--result-json", default=None,
                        help="[item 6 G] with --once: write this invocation's machine-readable "
                             "result (outcome, selected sealed grade, grading identity) to this "
                             "absolute path; refused if the path exists")
    parser.add_argument("--loop-cycle-id", default=None,
                        help="[item 6 G] the caller's cycle id, echoed in --result-json and in an "
                             "audit-only request")
    parser.add_argument("--loop-cycle-retry", action="store_true",
                        help="[M1 item 16] the loop starts the grade of this same cycle again: a grade "
                             "written before the cut still gets its trigger decision, and an audit "
                             "request of this cycle that is there already is kept")

    if pre_release:
        parser.add_argument("--pre-release", action="store_true",
                            help="request the governed pre-release mode")
    args = parser.parse_args()
    if pre_release:
        # The restricted WATCHER handoff must be approved before a governed cycle.
        if args.status:
            print(PRE_RELEASE_UNAVAILABLE)
            return 0
        print(GOVERNED_GRADING_UNAVAILABLE)
        return 2

    # [item 6 lane G] the new settings are checked before anything runs or is written
    if args.approval_requests == "audit_only":
        from chapter_13_triggers import check_audit_request_path
        try:
            check_audit_request_path(args.audit_request_path)
        except ValueError as e:
            parser.error(str(e))
        if os.path.lexists(args.audit_request_path) and not args.loop_cycle_retry:
            parser.error(f"--audit-request-path already exists: {args.audit_request_path}")
        if not args.once:
            parser.error("--approval-requests audit_only is only used with --once")
    elif args.audit_request_path is not None:
        parser.error("--audit-request-path is only used with --approval-requests audit_only")
    if args.result_json is not None:
        if not args.once:
            parser.error("--result-json is only used with --once")
        if not os.path.isabs(args.result_json):
            parser.error(f"--result-json must be absolute: {args.result_json!r}")
        if os.path.lexists(args.result_json):
            parser.error(f"--result-json already exists (it is written for one invocation "
                         f"only): {args.result_json}")
        if (args.audit_request_path is not None
                and os.path.abspath(args.result_json) == os.path.abspath(args.audit_request_path)):
            parser.error("--result-json and --audit-request-path are the same file")
    if args.loop_cycle_id is not None and args.result_json is None and args.approval_requests != "audit_only":
        parser.error("--loop-cycle-id is only used with --result-json or --approval-requests audit_only")
    if args.loop_cycle_retry and args.loop_cycle_id is None:
        parser.error("--loop-cycle-retry is only used with --loop-cycle-id")
    _invocation = {"pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat(),
                   "argv": list(sys.argv), "cwd": os.getcwd()}

    # Handle halt file clearing
    if args.clear_halt:
        if os.path.exists(CHAPTER_13_HALT):
            os.remove(CHAPTER_13_HALT)
            print("âœ… Chapter 13 halt file cleared")
        else:
            print("No halt file present")
        return 0
    
    # Create orchestrator
    orchestrator = Chapter13Orchestrator(
        policies_path=args.policies,
        use_llm=not args.no_llm,
        auto_start_llm=args.auto_start_llm,
        c13_model_loader=args.c13_model_loader,  # [LL-6]
        c13_models_dir=args.c13_models_dir,      # [LL-6]
        pool_source=args.pool_source,            # [grading link]
        dataset_pointer=args.dataset_pointer,    # [grading link]
        sealed_arm=args.sealed_arm,              # [grading fix 4]
        outcome_known_log=args.outcome_known_log,  # [K2]
        sealed_ledger=args.sealed_ledger,          # [K2]
        pool_grades=args.pool_grades,              # [K2]
        **({} if args.approval_requests == "actionable" and args.audit_request_path is None
           and args.loop_cycle_id is None else
           {"approval_requests": args.approval_requests,         # [item 6 G]
            "audit_request_path": args.audit_request_path,
            "loop_cycle_id": args.loop_cycle_id}),
        **({"loop_cycle_retry": True} if args.loop_cycle_retry else {}),
        **({"sealed_write_back": "on"} if args.sealed_write_back == "on" else {}),  # [B161]
    )
    
    try:
        if args.status:
            status = orchestrator.get_status()
            if args.json:
                print(json.dumps(status, indent=2))
            else:
                print(f"\n{'='*60}")
                print("CHAPTER 13 ORCHESTRATOR â€” Status")
                print(f"{'='*60}")
                print(f"\nðŸ”„ Runtime:")
                print(f"   Running: {status['running']}")
                print(f"   Cycles completed: {status['cycles_completed']}")
                print(f"   Last cycle: {status['last_cycle'] or 'Never'}")
                print(f"\nðŸ“Š State:")
                print(f"   New draw flag: {status['new_draw_flag_present']}")
                print(f"   Halt active: {status['halt_active']}")
                print(f"   Pending approval: {status['pending_approval']}")
                print(f"\nðŸ¤– LLM:")
                print(f"   Enabled: {status['llm_enabled']}")
                print(f"   Server available: {status['llm_server_available']}")
                print(f"\nðŸ“œ History:")
                print(f"   Total cycles: {status['total_cycles_logged']}")
                if status['recent_outcomes']:
                    print(f"   Recent outcomes:")
                    for outcome, count in status['recent_outcomes'].items():
                        print(f"      {outcome}: {count}")
                print()
            return 0
        
        if args.approve:
            success = orchestrator.trigger_manager.approve_request()
            return 0 if success else 1
        
        if args.reject:
            return 1 if orchestrator.trigger_manager.reject_request(args.reason) is False else 0
        
        if args.once:
            withheld = args.pool_source == "sealed" and _is_staged(args.dataset_pointer)
            with _silence() if withheld else contextlib.nullcontext():
                result = orchestrator.run_cycle()
            if args.result_json is not None:    # [item 6 lane G]
                write_once_result(args.result_json,
                                  build_once_result(orchestrator, result, _invocation))
            if withheld:
                print(json.dumps({"cycle_id": result.get("cycle_id"),
                                  "outcome": "error" if result.get("outcome") == "error" else "finished",
                                  "withheld": WITHHELD}))
            elif args.json:
                print(json.dumps(result, indent=2))
            else:
                print(f"\n{'='*60}")
                print("CHAPTER 13 CYCLE RESULT")
                print(f"{'='*60}")
                print(f"Cycle ID: {result.get('cycle_id')}")
                print(f"Outcome: {result.get('outcome')}")
                print(f"Duration: {result.get('duration_seconds', 0):.2f}s")
                if result.get('steps'):
                    print(f"Steps executed: {list(result['steps'].keys())}")
                print()
            return 0
        
        if args.daemon:
            orchestrator.run_daemon(poll_interval=args.poll_interval)
            return 0
        
        # Default: show help
        parser.print_help()
        return 0
        
    except KeyboardInterrupt:
        print("\nInterrupted")
        return 0
    except Exception as e:
        print(f"\nâŒ Error: {e}")
        import traceback
        traceback.print_exc()
        return 99


if __name__ == "__main__":
    sys.exit(main())
