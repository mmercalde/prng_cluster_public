#!/usr/bin/env python3
"""
Chapter 13 Retrain Triggers — Phase 3
Evaluates diagnostic outputs and determines when to trigger learning loop

RESPONSIBILITIES:
1. Evaluate retrain trigger conditions from diagnostics
2. Enforce cooldown periods to prevent thrashing
3. Execute partial pipeline reruns (Steps 3→5→6)
4. Gate execution on human approval (v1 requirement)
5. Track trigger history for audit

VERSION: 1.0.0
DATE: 2026-01-12
DEPENDS ON: chapter_13_diagnostics.py, watcher_policies.json, watcher_agent.py

INTEGRATION:
    This module is designed to be imported by watcher_agent.py:
    
    from chapter_13_triggers import Chapter13TriggerManager
    
    # In WatcherAgent.__init__:
    self.trigger_manager = Chapter13TriggerManager(self)
    
    # In daemon loop after new draw:
    if self.trigger_manager.should_retrain():
        self.trigger_manager.request_learning_loop()
"""

import json
import os
import sys
import time
import logging
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field, asdict
from enum import Enum

from chapter_13_diagnostics import PUT_BACK, RUN_AGAIN, look_up, storage

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("Chapter13Triggers")

# =============================================================================
# CONFIGURATION
# =============================================================================

DEFAULT_DIAGNOSTICS = "post_draw_diagnostics.json"
DEFAULT_POLICIES = "watcher_policies.json"


def resolve_policy_path(path, program_file):
    if path is None:
        path = Path(program_file).absolute().with_name(DEFAULT_POLICIES)
    return os.path.abspath(path)


def select_trigger_approver(policies):
    """Read the policy without loading WATCHER or its dependencies."""
    block = policies.get("trigger_approver")
    value = block.get("retrain") if isinstance(block, dict) else None
    if value in ("person", "watcher"):
        return value
    logger.error("Missing or invalid trigger_approver.retrain; using person")
    return "person"


def read_trigger_policy(path):
    try:
        with open(path) as policy_file:
            policies = json.load(policy_file)
    except RecursionError:
        logger.error("Policy nesting is too deep in %s", path)
        return {}
    except (OSError, ValueError):
        return {}
    return policies if isinstance(policies, dict) else {}

TRIGGER_HISTORY_FILE = "retrain_history.json"
COOLDOWN_STATE_FILE = ".chapter13_cooldown_state.json"
APPROVAL_REQUEST_FILE = "pending_approval.json"
WATCHER_APPROVAL_DIRECTORY = "watcher_trigger_approvals"


def read_retrain_histories_policy(root=".", *, settings=None, policy_path=None):
    """Return enabled retrain settings, checking malformed policies explicitly."""
    if settings is None:
        path = Path(policy_path) if policy_path is not None else Path(root) / DEFAULT_POLICIES
        try:
            settings = json.loads(path.read_bytes())
            if not isinstance(settings, dict):
                raise ValueError("expected a JSON object")
        except FileNotFoundError as exc:
            if policy_path is not None:
                raise ValueError(f"cannot read retrain policy {path}: {exc}") from exc
            return None
        except (OSError, ValueError, RecursionError) as exc:
            raise ValueError(f"cannot read retrain policy {path}: {exc}") from exc
    policy = settings.get("retrain_histories", {})
    if not isinstance(policy, dict) or policy.get("mode", "off") not in ("off", "on"):
        raise ValueError("retrain_histories.mode must be 'off' or 'on'")
    return policy if policy.get("mode") == "on" else None


def watcher_store_holds_request():
    root = Path(APPROVAL_REQUEST_FILE).resolve().parent
    try:
        (root / WATCHER_APPROVAL_DIRECTORY).lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    from agents.watcher_trigger_approval import holds_request_or_approval

    return holds_request_or_approval(root)

# [item 6 lane G, owner Q12 2026-11-30] How request_approval writes a request.
#   actionable (default): today, unchanged: pending_approval.json in the cwd, status "pending".
#   audit_only: a record-only file at the given absolute path, status "audit_only", written once
#     (temp, fsync, no-clobber link, dir fsync). pending_approval.json is never opened, and the
#     record carries no "steps_to_run" key, so no approval reader (this module's check_approval,
#     the orchestrator's --approve, WATCHER's pending-file poll and --approve, which all act only
#     on status "pending" at pending_approval.json) can act on it.
APPROVAL_REQUEST_MODES = ("actionable", "audit_only")
AUDIT_ONLY_STATUS = "audit_only"
AUDIT_ONLY_SCHEMA = "tfm.c13.audit_only_request.v1"


def check_audit_request_path(path: str) -> str:
    """The audit-only path rule: absolute, its file name is not pending_approval.json, and it is
    not a directory. Returns the path; raises ValueError naming the rule."""
    if not isinstance(path, str) or not path:
        raise ValueError("audit_only needs --audit-request-path (an absolute file path)")
    if not os.path.isabs(path):
        raise ValueError(f"--audit-request-path must be absolute: {path!r}")
    if os.path.basename(path) == APPROVAL_REQUEST_FILE:
        raise ValueError(f"--audit-request-path may not be named {APPROVAL_REQUEST_FILE} "
                         "(an approval reader would read it)")
    if os.path.isdir(path):
        raise ValueError(f"--audit-request-path is a directory: {path!r}")
    return path


def write_json_once(path: str, obj: Dict[str, Any]) -> str:
    """Write obj as JSON to path exactly once: temp file in the same directory, fsync, hard link
    to the final name (fails if it exists: never overwrites), directory fsync, temp removed.
    Returns the sha256 of the bytes written. Raises FileExistsError if path exists."""
    import hashlib
    data = (json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8")
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f".{os.path.basename(path)}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.link(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
    dfd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    return hashlib.sha256(data).hexdigest()


class TriggerType(str, Enum):
    """Types of retrain triggers."""
    N_DRAWS = "n_draws_accumulated"
    CONFIDENCE_DRIFT = "confidence_drift"
    CONSECUTIVE_MISSES = "consecutive_misses"
    HIT_RATE_COLLAPSE = "hit_rate_collapse"
    REGIME_SHIFT = "regime_shift"
    LLM_PROPOSED = "llm_proposed"
    MANUAL = "manual"
    SELFPLAY_RETRAIN = "selfplay_retrain"  # Phase 9A.3 (enum only, no auto-dispatch)


class TriggerAction(str, Enum):
    """Actions that can be triggered."""
    LEARNING_LOOP = "learning_loop"      # Steps 3→5→6
    FULL_PIPELINE = "full_pipeline"       # Steps 1→6
    STEP_6_ONLY = "step_6_only"          # Just Step 6
    SELFPLAY = "selfplay"                 # Phase 9A.3 (enum only, WATCHER dispatches)


@dataclass
class TriggerEvaluation:
    """Result of evaluating retrain triggers."""
    should_trigger: bool
    trigger_type: Optional[TriggerType]
    action: Optional[TriggerAction]
    confidence: float
    reasoning: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    requires_approval: bool = True  # v1: always True
    cooldown_remaining: int = 0  # Runs until cooldown expires
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "should_trigger": self.should_trigger,
            "trigger_type": self.trigger_type.value if self.trigger_type else None,
            "action": self.action.value if self.action else None,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "metrics": self.metrics,
            "requires_approval": self.requires_approval,
            "cooldown_remaining": self.cooldown_remaining
        }


@dataclass
class CooldownState:
    """Tracks cooldown state to prevent thrashing."""
    last_retrain_at: Optional[str] = None
    runs_since_retrain: int = 0
    last_parameter_change_at: Optional[str] = None
    runs_since_param_change: int = 0
    consecutive_triggers_blocked: int = 0
    # Marks in memory, no fields, never written to the file:
    cut_short = None       # what this object's own failed save left: _stamp() of the file, noted at once
    whole = False          # read from a file that holds both fields that every writer writes
    told = None            # what the last "held values stay" line was about, so that it is said once
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CooldownState':
        return cls(**data)
    
    @classmethod
    def load(cls) -> 'CooldownState':
        """Only a file that is truly absent means "no cooldown". One that cannot be looked up or read
        stops the run before it grades: taken for absent, a trigger could fire early."""
        stopped = "The cooldown is not known, so this run stopped before it graded anything. "
        keep = f"{RUN_AGAIN}. Do not remove the file: that forgets the cooldown"
        with storage(COOLDOWN_STATE_FILE, f"{stopped}Fix the permission or the disk fault, {keep}",
                     f"{stopped}Make it hold the right values by hand (a failed save logs them), {keep}"):
            if look_up(COOLDOWN_STATE_FILE) is None:
                return cls()
            with open(COOLDOWN_STATE_FILE, 'r') as f:
                data = json.load(f)
            state = cls.from_dict(data)
            state._order()                 # a value of a wrong kind is damage too
            state.whole = {"last_retrain_at", "runs_since_retrain"} <= set(data)
            return state

    def _order(self) -> Tuple[str, int]:
        """Which of two states is older: the earlier last retrain (none is the earliest; every writer
        writes UTC in one form), then, after the same retrain, the smaller count."""
        return (self.last_retrain_at or "") + "", self.runs_since_retrain + 0

    def _reset_after(self, held: 'CooldownState') -> bool:
        """The clock was ahead when `held` was recorded: this retrain is the later one although its time
        is the earlier. A reset starts the count over, so a larger count is an older copy."""
        try:
            at, ahead = (datetime.fromisoformat(s.last_retrain_at) for s in (self, held))
            return (at <= datetime.now(timezone.utc) < ahead
                    and self.runs_since_retrain <= held.runs_since_retrain)
        except (TypeError, ValueError):    # no retrain, or a time that no writer writes
            return False

    @staticmethod
    def _stamp() -> Optional[tuple]:
        """Same file, size and time; () when it is absent, None when it cannot be looked up."""
        try:
            st = look_up(COOLDOWN_STATE_FILE)
        except OSError:
            return None
        return (st.st_ino, st.st_size, st.st_mtime_ns) if st else ()

    def newest(self) -> 'CooldownState':
        """The file's state, or this one where the file is gone, not whole or older: a process never
        forgets a retrain it knew. A storage error raises, and so does a damaged file, unless it is
        still exactly what this object's own failed save left."""
        path = os.path.abspath(COOLDOWN_STATE_FILE)
        try:
            now = self.load()
        except ValueError as e:
            if self.cut_short is None or self.cut_short != self._stamp():
                raise
            now = self.cut_short
            text = f"{path} is cut short by this process's own save that failed ({e.__cause__})"
        else:
            if now.whole and (now._order() >= self._order() or now._reset_after(self)):
                return now
            if now == self:                # nothing differs, for example a first start without a file
                return self
            text = (f"{path} holds an older state, {json.dumps(now.to_dict())}" if now.whole else
                    f"{path} is gone or lacks last_retrain_at or runs_since_retrain")
        if now != self.told:
            self.told = now
            logger.warning(f"{text}. The values this process holds stay, and its next save writes them, with "
                           f"the draws counted by then: {json.dumps(self.to_dict())}. If they are right, do "
                           f"nothing. If not, stop this process, correct the file and start it again")
        return self
    
    def save(self) -> None:
        try:
            with storage(COOLDOWN_STATE_FILE, "The file may now be cut short or hold older values, and every "
                         "run and every daemon cycle reads it again. Fix the permission or the disk fault; "
                         "before the next draw, unless the file was written again since, make it hold this "
                         f"by hand: {json.dumps(self.to_dict())}"):
                with open(COOLDOWN_STATE_FILE, 'w') as f:
                    json.dump(self.to_dict(), f, indent=2)
        except OSError:
            self.cut_short = self._stamp()
            raise
        self.told = None


# =============================================================================
# TRIGGER MANAGER
# =============================================================================

class Chapter13TriggerManager:
    """
    Manages Chapter 13 retrain triggers and learning loop execution.
    
    This class evaluates diagnostics against policy thresholds and
    determines when the learning loop (Steps 3→5→6) should run.
    
    v1 Behavior:
    - Triggers are evaluated automatically
    - Execution requires human approval
    - Cooldowns are enforced between retrains
    """
    
    def __init__(
        self,
        watcher_agent=None,  # Reference to WatcherAgent for pipeline execution
        policies_path: Optional[str] = None,
        diagnostics_path: str = DEFAULT_DIAGNOSTICS,
        approval_requests: str = "actionable",           # [item 6 G] default = today
        audit_request_path: Optional[str] = None,        # [item 6 G] audit_only only
        audit_context: Optional[Dict[str, Any]] = None,  # [item 6 G] e.g. the loop cycle id
    ):
        if approval_requests not in APPROVAL_REQUEST_MODES:
            raise ValueError(f"approval_requests={approval_requests!r} not in {APPROVAL_REQUEST_MODES}")
        if approval_requests == "audit_only":
            check_audit_request_path(audit_request_path)
        elif audit_request_path is not None:
            raise ValueError("--audit-request-path is only used with --approval-requests audit_only")
        self.approval_requests = approval_requests
        self.audit_request_path = audit_request_path
        self.audit_context = dict(audit_context or {})
        self.last_request: Optional[Dict[str, Any]] = None   # [item 6 G] this process's request
        self.watcher_agent = watcher_agent
        self.policies_path = resolve_policy_path(policies_path, __file__)
        self.diagnostics_path = diagnostics_path

        self.policies = self._load_policies()
        self.cooldown = CooldownState.load()
        self.trigger_history: List[Dict[str, Any]] = self._load_trigger_history()
        
        logger.info("Chapter13TriggerManager initialized")
    
    def _load_policies(self) -> Dict[str, Any]:
        """Load watcher policies."""
        if os.path.exists(self.policies_path):
            with storage(self.policies_path, broken=PUT_BACK), open(self.policies_path, 'r') as f:
                return json.load(f)
        logger.warning(f"Policies not found at {self.policies_path}, using defaults")
        return {}
    
    def _load_diagnostics(self) -> Optional[Dict[str, Any]]:
        """Load current diagnostics."""
        if os.path.exists(self.diagnostics_path):
            with open(self.diagnostics_path, 'r') as f:
                return json.load(f)
        return None
    
    def _load_trigger_history(self) -> List[Dict[str, Any]]:
        """Load trigger history."""
        if os.path.exists(TRIGGER_HISTORY_FILE):
            with storage(TRIGGER_HISTORY_FILE, broken=PUT_BACK), open(TRIGGER_HISTORY_FILE, 'r') as f:
                data = json.load(f)
                return data.get("triggers", [])
        return []
    
    def _save_trigger_history(self, *, durable=False) -> None:
        """Save trigger history."""
        record = {
            "triggers": self.trigger_history,
            "last_updated": datetime.now(timezone.utc).isoformat()
        }
        with storage(TRIGGER_HISTORY_FILE, "Fix the permission or the disk fault"):
            if durable:
                from agents.watcher_loop import write_bytes_atomic

                write_bytes_atomic(TRIGGER_HISTORY_FILE, json.dumps(record, indent=2).encode("ascii"))
                return
            with open(TRIGGER_HISTORY_FILE, 'w') as f:
                json.dump(record, f, indent=2)
    
    # =========================================================================
    # TRIGGER EVALUATION
    # =========================================================================
    
    def evaluate_triggers(
        self,
        diagnostics: Optional[Dict[str, Any]] = None
    ) -> TriggerEvaluation:
        """
        Evaluate all retrain triggers against current diagnostics.
        
        Args:
            diagnostics: Diagnostics dict (loads from file if None)
        
        Returns:
            TriggerEvaluation with decision
        """
        # Load diagnostics if not provided
        if diagnostics is None:
            diagnostics = self._load_diagnostics()
        
        if diagnostics is None:
            return TriggerEvaluation(
                should_trigger=False,
                trigger_type=None,
                action=None,
                confidence=0.0,
                reasoning="No diagnostics available",
                requires_approval=True
            )
        
        # Check cooldown first
        cooldown_check = self._check_cooldown()
        if cooldown_check.cooldown_remaining > 0:
            return cooldown_check
        
        # Get thresholds from policies
        triggers = self.policies.get("retrain_triggers", {})
        regime_triggers = self.policies.get("regime_shift_triggers", {})
        
        # Extract metrics from diagnostics
        pipeline_health = diagnostics.get("pipeline_health", {})
        confidence_cal = diagnostics.get("confidence_calibration", {})
        prediction_val = diagnostics.get("prediction_validation", {})
        summary_flags = diagnostics.get("summary_flags", [])
        
        # Evaluate each trigger condition
        triggered = []
        
        # 1. Consecutive misses
        consecutive_misses = pipeline_health.get("consecutive_misses", 0)
        max_misses = triggers.get("max_consecutive_misses", 5)
        if consecutive_misses >= max_misses:
            triggered.append((
                TriggerType.CONSECUTIVE_MISSES,
                TriggerAction.LEARNING_LOOP,
                0.9,
                f"Consecutive misses ({consecutive_misses}) >= threshold ({max_misses})"
            ))
        
        # 2. Confidence drift
        correlation = confidence_cal.get("predicted_vs_actual_correlation", 1.0)
        drift_threshold = triggers.get("confidence_drift_threshold", 0.2)
        if correlation < drift_threshold:
            triggered.append((
                TriggerType.CONFIDENCE_DRIFT,
                TriggerAction.LEARNING_LOOP,
                0.85,
                f"Confidence correlation ({correlation:.2f}) < threshold ({drift_threshold})"
            ))
        
        # 3. Hit rate collapse
        hit_rate = pipeline_health.get("current_hit_rate", 1.0)
        collapse_threshold = triggers.get("hit_rate_collapse_threshold", 0.01)
        if hit_rate < collapse_threshold:
            triggered.append((
                TriggerType.HIT_RATE_COLLAPSE,
                TriggerAction.LEARNING_LOOP,
                0.95,
                f"Hit rate ({hit_rate:.4f}) < collapse threshold ({collapse_threshold})"
            ))
        
        # 4. N draws accumulated (periodic retrain)
        draws_since_retrain = self.cooldown.runs_since_retrain
        n_draws_threshold = triggers.get("retrain_after_n_draws", 10)
        if draws_since_retrain >= n_draws_threshold:
            triggered.append((
                TriggerType.N_DRAWS,
                TriggerAction.LEARNING_LOOP,
                0.7,
                f"Draws since retrain ({draws_since_retrain}) >= threshold ({n_draws_threshold})"
            ))
        
        # 5. Regime shift (full pipeline)
        window_decay = pipeline_health.get("window_decay", 0)
        survivor_churn = pipeline_health.get("survivor_churn", 0)
        decay_threshold = regime_triggers.get("window_decay_threshold", 0.5)
        churn_threshold = regime_triggers.get("survivor_churn_threshold", 0.4)
        
        if window_decay > decay_threshold and survivor_churn > churn_threshold:
            triggered.append((
                TriggerType.REGIME_SHIFT,
                TriggerAction.FULL_PIPELINE,
                0.8,
                f"Regime shift: decay={window_decay:.2f}, churn={survivor_churn:.2f}"
            ))
        
        # 6. Summary flags
        if "RETRAIN_RECOMMENDED" in summary_flags:
            triggered.append((
                TriggerType.LLM_PROPOSED,
                TriggerAction.LEARNING_LOOP,
                0.75,
                "Diagnostics flagged RETRAIN_RECOMMENDED"
            ))
        
        if "REGIME_SHIFT_POSSIBLE" in summary_flags:
            triggered.append((
                TriggerType.REGIME_SHIFT,
                TriggerAction.FULL_PIPELINE,
                0.7,
                "Diagnostics flagged REGIME_SHIFT_POSSIBLE"
            ))
        
        # No triggers fired
        if not triggered:
            return TriggerEvaluation(
                should_trigger=False,
                trigger_type=None,
                action=None,
                confidence=1.0,
                reasoning="No trigger conditions met - system healthy",
                metrics={
                    "consecutive_misses": consecutive_misses,
                    "correlation": correlation,
                    "hit_rate": hit_rate,
                    "draws_since_retrain": draws_since_retrain
                },
                requires_approval=False
            )
        
        # Select highest priority trigger
        # Priority: REGIME_SHIFT > HIT_RATE_COLLAPSE > CONSECUTIVE_MISSES > CONFIDENCE_DRIFT > N_DRAWS
        priority_order = [
            TriggerType.REGIME_SHIFT,
            TriggerType.HIT_RATE_COLLAPSE,
            TriggerType.CONSECUTIVE_MISSES,
            TriggerType.CONFIDENCE_DRIFT,
            TriggerType.N_DRAWS,
            TriggerType.LLM_PROPOSED
        ]
        
        triggered.sort(key=lambda x: (
            priority_order.index(x[0]) if x[0] in priority_order else 99,
            -x[2]  # Higher confidence first
        ))
        
        best = triggered[0]
        
        return TriggerEvaluation(
            should_trigger=True,
            trigger_type=best[0],
            action=best[1],
            confidence=best[2],
            reasoning=best[3],
            metrics={
                "consecutive_misses": consecutive_misses,
                "correlation": correlation,
                "hit_rate": hit_rate,
                "draws_since_retrain": draws_since_retrain,
                "all_triggers": [t[0].value for t in triggered]
            },
            requires_approval=True  # v1: always require approval
        )
    
    def _check_cooldown(self) -> TriggerEvaluation:
        """
        Check if cooldown period is active.
        
        Returns:
            TriggerEvaluation with cooldown info (should_trigger=False if cooling down)
        """
        acceptance = self.policies.get("acceptance_rules", {})
        cooldown_runs = acceptance.get("cooldown_runs", 3)
        
        runs_remaining = cooldown_runs - self.cooldown.runs_since_retrain
        
        if runs_remaining > 0 and self.cooldown.last_retrain_at is not None:
            return TriggerEvaluation(
                should_trigger=False,
                trigger_type=None,
                action=None,
                confidence=1.0,
                reasoning=f"Cooldown active: {runs_remaining} runs remaining",
                cooldown_remaining=runs_remaining,
                requires_approval=False
            )
        
        return TriggerEvaluation(
            should_trigger=False,  # Will be overwritten by caller
            trigger_type=None,
            action=None,
            confidence=0.0,
            reasoning="Cooldown check passed",
            cooldown_remaining=0,
            requires_approval=True
        )
    
    def should_retrain(self) -> bool:
        """
        Quick check if retrain should be triggered.
        
        Returns:
            True if any trigger condition is met (still requires approval in v1)
        """
        evaluation = self.evaluate_triggers()
        return evaluation.should_trigger
    
    # =========================================================================
    # APPROVAL HANDLING (v1)
    # =========================================================================
    
    def request_approval(self, evaluation: TriggerEvaluation, *, retrain_grade=None) -> str:
        """
        Create approval request for human review.
        
        v1: All trigger executions require human approval.
        
        Args:
            evaluation: The trigger evaluation to approve
        
        Returns:
            Path to approval request file
        """
        # [item 6 lane G, owner Q12] audit_only: a record, never a request a reader can act on
        if getattr(self, "approval_requests", "actionable") == "audit_only":
            return self._write_audit_only_request(evaluation)
        request = {
            "request_id": f"ch13_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "pending",
            "evaluation": evaluation.to_dict(),
            "diagnostics_file": self.diagnostics_path,
            "action_required": evaluation.action.value if evaluation.action else None,
            "steps_to_run": self._get_steps_for_action(evaluation.action),
            "approval_instructions": self._get_approval_instructions(evaluation)
        }
        
        if retrain_grade is not None and request["steps_to_run"] == [3, 5, 6]:
            request["retrain_grade"] = retrain_grade

        if evaluation.action == TriggerAction.LEARNING_LOOP:
            context = getattr(self, "trigger_approval_context", {})
            policies = read_trigger_policy(getattr(self, "policies_path", None) or resolve_policy_path(None, __file__))
            if select_trigger_approver(policies) == "watcher":
                from agents import watcher_trigger_approval as approval

                root = Path(APPROVAL_REQUEST_FILE).resolve().parent
                path, bound, sha = approval.write_bound(root, request, context, policies)
                self.last_request = {"mode": "actionable", "path": str(path), "sha256": sha,
                                     "request_id": bound["request_id"], "status": "pending"}
                logger.info("Bound WATCHER retrain request recorded at %s", path)
                return str(path)
            if watcher_store_holds_request():
                from agents.watcher_trigger_approval import person_draw

                request["draw"] = person_draw(context.get("person_evidence", context.get("evidence")))

        with storage(APPROVAL_REQUEST_FILE, "Fix the permission or the disk fault"):
            self._write_person_request(request)
        
        logger.info(f"Approval request created: {APPROVAL_REQUEST_FILE}")
        self._display_approval_request(request)
        self.last_request = {"mode": "actionable", "path": os.path.abspath(APPROVAL_REQUEST_FILE),
                             "request_id": request["request_id"], "status": request["status"]}

        return APPROVAL_REQUEST_FILE

    def _write_audit_only_request(self, evaluation: TriggerEvaluation) -> str:
        """[item 6 lane G, owner Q12] Write the request as a record only, at creation. The record
        keeps what would have been requested (steps_requested, action_requested) under names no
        approval reader uses; status is "audit_only"; pending_approval.json is never opened."""
        path = check_audit_request_path(self.audit_request_path)
        now = datetime.now(timezone.utc)
        record = {
            "schema": AUDIT_ONLY_SCHEMA,
            "request_id": f"ch13_{now.strftime('%Y%m%d_%H%M%S')}",
            "created_at": now.isoformat(),
            "status": AUDIT_ONLY_STATUS,
            "record_only": True,
            # owner Q12, 2026-11-30, amended 2026-12-25; the words are Beta's (X-M1-JOIN R1, Q7)
            "record_only_reason": ("Chapter 13 records this request only. In authorized synthetic practice "
                                   "the loop may submit a separate bound retrain request to WATCHER."),
            "evaluation": evaluation.to_dict(),
            "diagnostics_file": self.diagnostics_path,
            "action_requested": evaluation.action.value if evaluation.action else None,
            "steps_requested": self._get_steps_for_action(evaluation.action),
            "audit_context": getattr(self, "audit_context", {}),
            "pid": os.getpid(),
        }
        sha = write_json_once(path, record)
        self.last_request = {"mode": AUDIT_ONLY_STATUS, "path": path, "sha256": sha,
                             "request_id": record["request_id"], "status": AUDIT_ONLY_STATUS}
        logger.info(f"Audit-only request recorded (not actionable): {path}")
        return path

    def _get_steps_for_action(self, action: Optional[TriggerAction]) -> List[int]:
        """Get pipeline steps for an action."""
        if action == TriggerAction.LEARNING_LOOP:
            return [3, 5, 6]
        elif action == TriggerAction.FULL_PIPELINE:
            return [1, 2, 3, 4, 5, 6]
        elif action == TriggerAction.STEP_6_ONLY:
            return [6]
        return []
    
    def _get_approval_instructions(self, evaluation: TriggerEvaluation) -> str:
        """Generate human-readable approval instructions."""
        steps = self._get_steps_for_action(evaluation.action)
        step_names = {
            1: "Window Optimizer",
            2: "Scorer Meta-Optimizer", 
            3: "Full Scoring",
            4: "ML Meta-Optimizer",
            5: "Anti-Overfit Training",
            6: "Prediction Generator"
        }
        
        step_list = ", ".join([f"Step {s} ({step_names.get(s, '?')})" for s in steps])
        
        return f"""
CHAPTER 13 RETRAIN REQUEST
==========================

Trigger: {evaluation.trigger_type.value if evaluation.trigger_type else 'unknown'}
Confidence: {evaluation.confidence:.2f}
Reason: {evaluation.reasoning}

Proposed Action: Run {step_list}

To APPROVE and execute:
    python3 chapter_13_triggers.py --approve

To REJECT:
    python3 chapter_13_triggers.py --reject

To view full diagnostics:
    cat {self.diagnostics_path}
"""
    
    def _display_approval_request(self, request: Dict[str, Any]) -> None:
        """Display approval request to console."""
        print("\n" + "=" * 60)
        print("⚠️  CHAPTER 13 RETRAIN APPROVAL REQUIRED")
        print("=" * 60)
        print(request["approval_instructions"])
        print("=" * 60 + "\n")
    
    def check_approval(self) -> Optional[Dict[str, Any]]:
        """
        Check if there's a pending approval request.
        
        Returns:
            Approval request dict if pending, None otherwise
        """
        if os.path.exists(APPROVAL_REQUEST_FILE):
            with open(APPROVAL_REQUEST_FILE, 'r') as f:
                request = json.load(f)
            if request.get("status") == "pending":
                return request
        return None
    
    def _manual_retrain_blocked(self, request):
        policies = read_trigger_policy(getattr(self, "policies_path", None) or resolve_policy_path(None, __file__))
        if request is None:
            return select_trigger_approver(policies) == "watcher"
        if request.get("asked_by_watcher") is True:  # [item 26] WATCHER handed it back to the person
            return False
        return (request.get("bound_schema") is not None
                or (select_trigger_approver(policies) == "watcher"
                    and request.get("action_required", "learning_loop") == "learning_loop"))

    def _write_person_request(self, request):
        if "draw" in request:
            from agents.watcher_loop import write_bytes_atomic

            write_bytes_atomic(APPROVAL_REQUEST_FILE, json.dumps(request, indent=2).encode("ascii"))
            return
        with open(APPROVAL_REQUEST_FILE, 'w') as f:
            json.dump(request, f, indent=2)

    def _bind_person_answer(self, request):
        if (request.get("action_required") == "learning_loop" and "draw" not in request
                and watcher_store_holds_request()):
            request["draw"] = None

    def approve_request(self) -> bool:
        """
        Approve pending request and execute learning loop.
        
        Returns:
            True if executed successfully
        """
        request = self.check_approval()
        if self._manual_retrain_blocked(request):
            print("Retrain approval and rejection require person mode and a Chapter 13 pending request")
            return False
        if not request:
            print("No pending approval request")
            return False

        steps = request.get("steps_to_run", [3, 5, 6])
        try:
            bind_histories = (steps == [3, 5, 6] and read_retrain_histories_policy(
                policy_path=getattr(self, "policies_path", None)) is not None)
        except ValueError as exc:
            logger.warning("Retrain request %s refused: %s", request.get("request_id"), exc)
            return False
        
        # Update request status
        self._bind_person_answer(request)
        request["status"] = "approved"
        request["approved_at"] = datetime.now(timezone.utc).isoformat()
        
        self._write_person_request(request)
        
        # Execute the learning loop
        if bind_histories:
            from agents.watcher_dispatch import RepairableRefusal, RetrainHalted

            try:
                success = self.execute_learning_loop(steps, approval_request=request)
            except (RepairableRefusal, RetrainHalted) as exc:
                request["status"] = "pending"
                request.pop("approved_at", None)
                self._write_person_request(request)
                print(str(exc))
                return False
        else:
            success = self.execute_learning_loop(steps)
        
        # Update request with result
        request["status"] = "completed" if success else "failed"
        request["completed_at"] = datetime.now(timezone.utc).isoformat()
        
        self._write_person_request(request)
        
        # Archive to history
        self._record_trigger(request)
        
        return success
    
    def reject_request(self, reason: str = "Manually rejected") -> Optional[bool]:
        """
        Reject pending approval request.
        
        Args:
            reason: Rejection reason
        """
        request = self.check_approval()
        if self._manual_retrain_blocked(request):
            print("Retrain approval and rejection require person mode and a Chapter 13 pending request")
            return False
        if not request:
            print("No pending approval request")
            return
        
        self._bind_person_answer(request)
        request["status"] = "rejected"
        request["rejected_at"] = datetime.now(timezone.utc).isoformat()
        request["rejection_reason"] = reason
        
        self._write_person_request(request)
        
        # Archive to history
        self._record_trigger(request)
        
        print(f"✅ Request rejected: {reason}")
    
    # =========================================================================
    # LEARNING LOOP EXECUTION
    # =========================================================================
    
    def execute_learning_loop(
        self,
        steps: List[int] = None,
        params: Dict[str, Any] = None,
        *,
        approval_request=None
    ) -> bool:
        """
        Execute the learning loop (partial pipeline rerun).
        
        Default: Steps 3→5→6 (label refresh → retrain → predict)
        
        Args:
            steps: List of steps to run (default: [3, 5, 6])
            params: Optional parameter overrides
        
        Returns:
            True if all steps completed successfully
        """
        if steps is None:
            steps = [3, 5, 6]
        
        print(f"\n{'='*60}")
        print(f"🔄 CHAPTER 13 LEARNING LOOP — Steps {steps}")
        print(f"{'='*60}\n")
        
        if self.watcher_agent is None:
            logger.error("No WatcherAgent reference - cannot execute pipeline")
            print("❌ Error: WatcherAgent not connected")
            print("   Run learning loop via watcher_agent.py instead:")
            print(f"   python3 watcher_agent.py --run-pipeline --start-step {steps[0]} --end-step {steps[-1]}")
            return False
        
        # Execute via WatcherAgent
        try:
            start_step = min(steps)
            end_step = max(steps)
            
            logger.info(f"Executing learning loop: steps {start_step} to {end_step}")
            if approval_request is None:
                outcome = self.watcher_agent.run_pipeline(start_step, end_step, params)
            else:
                from agents.watcher_dispatch import RepairableRefusal, run_pending

                outcome = run_pending(self.watcher_agent, steps, approval_request, params, manager=True,
                                      policy_path=getattr(self, "policies_path", None))
                if isinstance(outcome, dict) and outcome.get("retrain_approval_refused"):
                    raise RepairableRefusal(outcome["error"])
            if not isinstance(outcome, dict) or outcome.get("success") is not True:
                logger.warning("Learning loop did not complete: %s", outcome)
                return False
            
            # Update cooldown state
            self.cooldown.last_retrain_at = datetime.now(timezone.utc).isoformat()
            self.cooldown.runs_since_retrain = 0
            self.cooldown.save()
            
            logger.info("Learning loop completed successfully")
            return True
            
        except Exception as e:
            if approval_request is not None:
                from agents.watcher_dispatch import RepairableRefusal, RetrainHalted

                if isinstance(e, (RepairableRefusal, RetrainHalted)):
                    raise
            logger.error(f"Learning loop failed: {e}")
            return False
    
    def execute_standalone(self, steps: List[int]) -> bool:
        """
        Execute learning loop without WatcherAgent (standalone mode).
        
        Uses subprocess to call pipeline scripts directly.
        
        Args:
            steps: List of steps to run
        
        Returns:
            True if all steps completed
        """
        import subprocess
        
        STEP_SCRIPTS = {
            1: "window_optimizer.py",
            2: "run_scorer_meta_optimizer.sh",
            3: "run_step3_full_scoring.sh",
            4: "adaptive_meta_optimizer.py",
            5: "meta_prediction_optimizer_anti_overfit.py",
            6: "prediction_generator.py"
        }
        
        print(f"\n{'='*60}")
        print(f"🔄 STANDALONE LEARNING LOOP — Steps {steps}")
        print(f"{'='*60}\n")
        
        for step in sorted(steps):
            script = STEP_SCRIPTS.get(step)
            if not script:
                logger.error(f"Unknown step: {step}")
                return False
            
            print(f"\n--- Step {step}: {script} ---")
            
            # Determine command
            if script.endswith(".sh"):
                cmd = ["bash", script]
            else:
                cmd = ["python3", script]
            
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=False,  # Stream output
                    timeout=7200  # 2 hour timeout
                )
                
                if result.returncode != 0:
                    logger.error(f"Step {step} failed with code {result.returncode}")
                    return False
                    
            except subprocess.TimeoutExpired:
                logger.error(f"Step {step} timed out")
                return False
            except Exception as e:
                logger.error(f"Step {step} error: {e}")
                return False
        
        # Update cooldown
        self.cooldown.last_retrain_at = datetime.now(timezone.utc).isoformat()
        self.cooldown.runs_since_retrain = 0
        self.cooldown.save()
        
        print(f"\n{'='*60}")
        print("✅ Learning loop completed")
        print(f"{'='*60}\n")
        
        return True
    
    # =========================================================================
    # STATE MANAGEMENT
    # =========================================================================
    
    def increment_run_counter(self) -> Optional[TriggerEvaluation]:
        """
        Increment the runs-since-retrain counter.
        
        Call this after each new draw is processed. The state is read once more just before the save, so
        that a retrain recorded during the cycle is kept.

        Returns:
            The cooldown such a retrain started: it replaces the evaluation made before. Else None
        """
        held, failed, cooling = self.cooldown, None, None
        try:
            self.cooldown = held.newest()
        except (OSError, ValueError) as e:
            failed = e.__cause__ or e      # the loader's own advice is for a run that graded nothing yet
        if self.cooldown.last_retrain_at != held.last_retrain_at:
            cooling = self._check_cooldown()
        self.cooldown.runs_since_retrain += 1
        self.cooldown.runs_since_param_change += 1
        if failed:
            then = ("The draw is counted, but this file was not written: it may hold a retrain that this "
                    "process does not know. Fix the permission or the disk fault; before the next draw, "
                    "unless the file holds a later last_retrain_at, make it hold this by hand: "
                    f"{json.dumps(self.cooldown.to_dict())}")
            with storage(COOLDOWN_STATE_FILE, then, then):
                raise failed
        self.cooldown.save()
        
        logger.debug(f"Run counter: {self.cooldown.runs_since_retrain} since retrain")
        return cooling if cooling and cooling.cooldown_remaining > 0 else None
    
    def _record_trigger(self, request: Dict[str, Any]) -> None:
        """Record trigger to history."""
        row = {
            "request_id": request.get("request_id"),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "trigger_type": request.get("evaluation", {}).get("trigger_type"),
            "action": request.get("action_required"),
            "status": request.get("status"),
            "steps": request.get("steps_to_run", [])
        }
        store_holds = request.get("action_required") == "learning_loop" and watcher_store_holds_request()
        durable = "draw" in request or store_holds
        if durable:
            row["draw"] = request.get("draw")
        if durable:
            self.trigger_history = self._load_trigger_history()
        self.trigger_history.append(row)
        
        # Keep last 100 triggers
        self.trigger_history = self.trigger_history[-100:]
        self._save_trigger_history(durable=durable)
    
    def get_status(self) -> Dict[str, Any]:
        """Get current trigger manager status."""
        pending = self.check_approval()
        
        return {
            "cooldown": self.cooldown.to_dict(),
            "pending_approval": pending is not None,
            "pending_request_id": pending.get("request_id") if pending else None,
            "trigger_history_count": len(self.trigger_history),
            "last_trigger": self.trigger_history[-1] if self.trigger_history else None,
            "policies_loaded": bool(self.policies),
            "watcher_connected": self.watcher_agent is not None
        }


# =============================================================================
# CLI
# =============================================================================

    # =========================================================================
    # Phase 9A.3: Selfplay Retrain Trigger
    # =========================================================================
    #
    # PHASE 9A.3 ONLY:
    # This method creates a retrain request artifact.
    # It does NOT evaluate learning quality.
    # It does NOT trigger execution.
    # WATCHER remains the sole execution authority.
    #
    # =========================================================================
    
    def request_selfplay(
        self, 
        reason: str,
        source_policy: Optional[str] = None,
        priority: str = "normal"
    ) -> Dict[str, Any]:
        """
        Request selfplay exploration via WATCHER.
        
        Phase 9A.3: Chapter 13 can request selfplay retraining, but:
        - Does NOT directly invoke selfplay_orchestrator.py
        - WATCHER is the gate that authorizes execution
        - Selfplay decides its own exploration strategy
        
        Args:
            reason: Why selfplay is being requested
            source_policy: Policy ID that triggered this (if any)
            priority: "normal" or "high"
            
        Returns:
            Request record for audit
        """
        request_id = f"selfplay_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        
        request = {
            "request_id": request_id,
            "request_type": TriggerType.SELFPLAY_RETRAIN.value,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "pending",
            "reason": reason,
            "source_policy": source_policy,
            "priority": priority,
            "requested_by": "chapter_13_triggers",
            "requires_watcher_approval": True  # WATCHER must authorize
        }
        
        # FIX #1: Unique request files (append-only audit)
        requests_dir = Path("watcher_requests")
        requests_dir.mkdir(exist_ok=True)
        request_file = requests_dir / f"{request_id}.json"
        
        with open(request_file, 'w') as f:
            json.dump(request, f, indent=2)
        
        logger.info(f"Selfplay retrain requested: {reason}")
        logger.info(f"   Request file: {request_file}")
        logger.info(f"   Source policy: {source_policy or 'none'}")
        logger.info(f"   ⚠️  Awaiting WATCHER authorization")
        
        # Record in trigger history with consistent type
        self._record_trigger({
            "type": TriggerType.SELFPLAY_RETRAIN.value,
            "request": request
        })
        
        return request
    
    def should_request_selfplay(self, diagnostics: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Evaluate whether to request selfplay retraining.
        
        Phase 9A.3: Only gate on EXPLICIT signals, not analysis.
        Policy interpretation belongs in Phase 9B or WATCHER.
        
        Returns:
            (should_request, reason)
        """
        # FIX #2: Only explicit triggers, no policy heuristics
        
        # Check for explicit flag from diagnostics
        summary_flags = diagnostics.get("summary_flags", [])
        if "SELFPLAY_RECOMMENDED" in summary_flags:
            return True, "Diagnostics flagged SELFPLAY_RECOMMENDED"
        
        # Check for explicit flag from recommended_actions
        recommended = diagnostics.get("recommended_actions", {})
        if recommended.get("request_selfplay", False):
            return True, "Recommended actions included request_selfplay"
        
        # No explicit trigger
        return False, "No explicit selfplay trigger"



def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Chapter 13 Retrain Triggers — Evaluate and execute learning loop",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  --evaluate         Evaluate triggers against current diagnostics (default)
  --approve          Approve pending request and execute learning loop
  --reject           Reject pending request
  --execute          Execute learning loop immediately (bypasses approval)
  --status           Show current trigger manager status

Examples:
  python3 chapter_13_triggers.py --evaluate
  python3 chapter_13_triggers.py --approve
  python3 chapter_13_triggers.py --reject --reason "Not ready for retrain"
  python3 chapter_13_triggers.py --execute --steps 3 5 6
  python3 chapter_13_triggers.py --status
        """
    )
    
    # Mode selection
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--evaluate", action="store_true", default=True,
                           help="Evaluate triggers (default)")
    mode_group.add_argument("--approve", action="store_true",
                           help="Approve pending request")
    mode_group.add_argument("--reject", action="store_true",
                           help="Reject pending request")
    mode_group.add_argument("--execute", action="store_true",
                           help="Execute learning loop immediately")
    mode_group.add_argument("--status", action="store_true",
                           help="Show status")
    
    # Options
    parser.add_argument("--reason", type=str, default="Manually rejected",
                       help="Rejection reason (for --reject)")
    parser.add_argument("--steps", type=int, nargs="+", default=[3, 5, 6],
                       help="Steps to run (for --execute, default: 3 5 6)")
    parser.add_argument("--diagnostics", type=str, default=DEFAULT_DIAGNOSTICS,
                       help=f"Diagnostics file (default: {DEFAULT_DIAGNOSTICS})")
    parser.add_argument("--policies", type=str, default=None,
                       help=f"Policies file (default: {DEFAULT_POLICIES})")
    parser.add_argument("--request-approval", action="store_true",
                       help="Create approval request if trigger fires")
    
    args = parser.parse_args()
    
    # Create manager
    manager = Chapter13TriggerManager(
        watcher_agent=None,  # Standalone mode
        policies_path=args.policies,
        diagnostics_path=args.diagnostics
    )
    
    try:
        if args.status:
            status = manager.get_status()
            print(f"\n{'='*60}")
            print("CHAPTER 13 TRIGGER MANAGER — Status")
            print(f"{'='*60}")
            print(f"\n📊 Cooldown State:")
            print(f"   Runs since retrain: {status['cooldown']['runs_since_retrain']}")
            print(f"   Last retrain: {status['cooldown']['last_retrain_at'] or 'Never'}")
            print(f"\n📋 Approval:")
            print(f"   Pending: {status['pending_approval']}")
            if status['pending_request_id']:
                print(f"   Request ID: {status['pending_request_id']}")
            print(f"\n📜 History:")
            print(f"   Triggers recorded: {status['trigger_history_count']}")
            if status['last_trigger']:
                print(f"   Last trigger: {status['last_trigger']['trigger_type']} ({status['last_trigger']['status']})")
            print()
            return 0
        
        if args.approve:
            success = manager.approve_request()
            return 0 if success else 1
        
        if args.reject:
            return 1 if manager.reject_request(args.reason) is False else 0
        
        if args.execute:
            success = manager.execute_standalone(args.steps)
            return 0 if success else 1
        
        # Keep the evaluated diagnostics available when this CLI can write a person draw.
        diagnostics = None
        if args.request_approval and watcher_store_holds_request():
            diagnostics = manager._load_diagnostics()
        evaluation = manager.evaluate_triggers() if diagnostics is None else manager.evaluate_triggers(diagnostics)
        
        print(f"\n{'='*60}")
        print("CHAPTER 13 TRIGGER EVALUATION")
        print(f"{'='*60}")
        print(f"\n📊 Result:")
        print(f"   Should trigger: {evaluation.should_trigger}")
        print(f"   Trigger type: {evaluation.trigger_type.value if evaluation.trigger_type else 'N/A'}")
        print(f"   Action: {evaluation.action.value if evaluation.action else 'N/A'}")
        print(f"   Confidence: {evaluation.confidence:.2f}")
        print(f"   Reasoning: {evaluation.reasoning}")
        
        if evaluation.metrics:
            print(f"\n📈 Metrics:")
            for key, value in evaluation.metrics.items():
                print(f"   {key}: {value}")
        
        if evaluation.cooldown_remaining > 0:
            print(f"\n⏳ Cooldown: {evaluation.cooldown_remaining} runs remaining")
        
        # Create approval request if triggered and requested
        if evaluation.should_trigger and args.request_approval:
            if diagnostics is not None:
                from agents.watcher_trigger_approval import grade_reference

                manager.trigger_approval_context = {
                    "person_evidence": grade_reference(None, diagnostics.get("sealed_grading") or {})
                }
            manager.request_approval(evaluation)
        elif evaluation.should_trigger:
            print(f"\n⚠️  Trigger fired! Run with --request-approval to create approval request")
        
        print()
        return 0
        
    except FileNotFoundError as e:
        print(f"\n❌ File not found: {e}")
        return 1
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 99


if __name__ == "__main__":
    sys.exit(main())
