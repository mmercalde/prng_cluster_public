#!/usr/bin/env python3
"""
WATCHER Dispatch Module — Phase 7 Part B
=========================================
Version: 1.0.0
Date: 2026-02-03
Session: 58

PURPOSE:
    Dispatch functions for WatcherAgent — bridges WATCHER to Selfplay
    and Learning Loop execution. Closes the autonomous operation gap.

    Functions are bound to WatcherAgent at import time via bind_to_watcher().
    This module does NOT modify any existing method behavior.

ARCHITECTURE:
    Chapter 13 Triggers → watcher_requests/ → WATCHER → Selfplay/Learning Loop
           ↑                                                        ↓
           └──────────────── Diagnostics ← Reality ←────────────────┘

GUARDRAILS:
    #1: All LLM context assembly goes through build_llm_context() ONLY.
        No inline prompt construction. No ad-hoc context dicts.
    #2: No baked-in token assumptions. bundle_factory owns prompt structure.

AUTHORITY CONTRACT (CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md):
    - Selfplay explores. Chapter 13 decides. WATCHER enforces.
    - WATCHER may start/stop selfplay jobs.
    - WATCHER must NOT decide promotion.
    - WATCHER must NOT trust selfplay output without Chapter 13 validation.
    - GPU sieving work MUST use coordinator.py / scripts_coordinator.py.

LLM LIFECYCLE:
    stop() before GPU-heavy dispatch → brief start() for evaluation → stop() again
    Frees BOTH 3080 Ti GPUs (~12GB VRAM) during selfplay and learning loops.

DEPENDENCIES:
    - agents/contexts/bundle_factory.py (build_llm_context)  — Part B0, commit ffe397a
    - llm_services/llm_lifecycle.py                          — Session 57
    - llm_services/grammar_loader.py                         — Session 57
    - selfplay_orchestrator.py                               — Phase 9B.2
    - agents/watcher_agent.py (WatcherAgent, STEP_MANIFESTS) — Chapter 12

BINDING:
    Called from watcher_agent.py:
        from agents.watcher_dispatch import bind_to_watcher
        bind_to_watcher(WatcherAgent)

    Or from patch_watcher_dispatch.py for automated installation.
"""

import hashlib
import json
import glob
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tempfile
from datetime import datetime
from typing import Optional

from miner.dataset_authority import DatasetAuthorityError
from utils import dataset_histories as histories
from utils.step2_config import Step2ConfigError

logger = logging.getLogger("watcher_dispatch")

RETRAIN_STEPS = [3, 5, 6]


class Refused(RuntimeError):
    """The request has no verified history handoff."""


class RepairableRefusal(Refused):
    """The same request can run after its workspace is repaired."""


class RetrainHalted(RuntimeError):
    """A person can submit the same approval after the stop is lifted."""

    def __init__(self, words="No step ran. Give the request again after the safety halt is lifted."):
        super().__init__(words)


def _retrain_refusals():
    # Loaded where it is used: a stand-in put in place after this module was loaded still counts.
    from utils.gate_reservation import ReservationError

    return (Refused, OSError, ValueError, KeyError, TypeError, DatasetAuthorityError,
            histories.HistoryBuildError, ReservationError, Step2ConfigError)


# ---------------------------------------------------------------------------
# Lazy import for bundle_factory — avoids circular imports at module load
# ---------------------------------------------------------------------------
_build_llm_context = None

def _get_build_llm_context():
    """Lazy-load build_llm_context from bundle_factory."""
    global _build_llm_context
    if _build_llm_context is None:
        try:
            from agents.contexts.bundle_factory import build_llm_context
            _build_llm_context = build_llm_context
        except ImportError as e:
            logger.error(f"Failed to import build_llm_context: {e}")
            logger.error("Ensure agents/contexts/bundle_factory.py exists (Part B0)")
            raise
    return _build_llm_context


# ---------------------------------------------------------------------------
# [R-3 WATCHER SAFETY 2026-11-11] One halt authority for the dispatch paths.
# --halt, create_halt, escalation and check_safety all use the kill switch's
# halt file; the dispatch paths used to check only a legacy flag file in the
# working directory, which no tracked code writes, so a halt stopped the
# pipeline and the daemon but not selfplay / learning-loop dispatch.
# ---------------------------------------------------------------------------

def _halt_requested(self) -> Optional[str]:
    """Return the path of the halt file that is present, or None.

    Checks (1) the agent's own kill-switch halt file — `self.kill_switch.
    halt_file_path`, falling back to `self.config.halt_file` (no new literal) —
    and (2) the legacy `watcher_halt.flag` in the working directory. Existence
    only: KillSwitch.check_all() is NOT called (it mutates the switch's
    checks/level and runs disk, memory and runtime probes).
    """
    from agents.safety.kill_switch import configured_halt, probe_halt

    # >>> R3_HALT_HELPER_BODY_BEGIN
    _ks = getattr(self, "kill_switch", None)
    _ks_path = getattr(_ks, "halt_file_path", None) or getattr(
        getattr(self, "config", None), "halt_file", None)
    if configured_halt():
        status = probe_halt(_ks_path)
        if status.blocked:
            logger.warning("%s", status.message)
            return status.path
        _ks_path = None
    # [item 26] while a training runs in a clone, a relative stop file is still the live folder's
    _live_root = getattr(self, "_live_root", None) or ""
    for _path in (_ks_path, "watcher_halt.flag"):
        if _path and os.path.exists(os.path.join(_live_root, _path)):
            return _path
    return None
    # <<< R3_HALT_HELPER_BODY_END


# [s109h R1-7 2026-12-05] --no-llm covers dispatch too (owner ruling 22:15, q3). Same source as the
# evaluation gates in this file and agents/watcher_agent.py: `config.use_llm`, set from --no-llm in
# watcher_agent.py main() (`use_llm=not args.no_llm`). Default False here, as the existing gates in this
# file (`getattr(self.config, 'use_llm', False)`). Every LLM server start in this file checks it.
def _llm_enabled(self) -> bool:
    """True only when this WATCHER run may use the LLM (not --no-llm)."""
    return bool(getattr(getattr(self, "config", None), "use_llm", False))  # S109H_LLM_GATE


# ===========================================================================
# B1: dispatch_selfplay()  (~70 lines)
# ===========================================================================

def dispatch_selfplay(self, request: dict, dry_run: bool = False) -> bool:
    """Execute selfplay_orchestrator.py with policy conditioning.

    Authority: WATCHER executes; Chapter 13 decides promotion.
    Contract:  Selfplay outputs are HYPOTHESES until Chapter 13 promotes.
    Invariant 4: GPU work via coordinators (selfplay handles this internally).

    Guardrail #1: Uses build_llm_context() for all LLM evaluation.
    Guardrail #2: No baked-in token assumptions.

    LLM Lifecycle:
        stop() → selfplay (GPU-heavy) → start() → evaluate candidate → done

    Args:
        request:  Dict with selfplay parameters.
                  Optional keys: episodes (int), survivors_file (str).
        dry_run:  If True, log intended actions without executing.

    Returns:
        True if selfplay completed successfully, False otherwise.
    """
    build_llm_context = _get_build_llm_context()
    run_id = f"selfplay_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    episodes = request.get("episodes", 5)
    survivors_file = request.get("survivors_file", "survivors_with_scores.json")

    logger.info(f"[{run_id}] dispatch_selfplay: episodes={episodes}, "
                f"survivors={survivors_file}, dry_run={dry_run}")

    if dry_run:
        logger.info(f"[{run_id}] DRY RUN — would stop LLM, run "
                     f"selfplay_orchestrator.py --episodes {episodes} "
                     f"--policy-conditioned, then restart LLM for evaluation")
        _log_dispatch_decision(self, run_id, "selfplay", "DRY_RUN_OK",
                               {"episodes": episodes})
        return True

    # ── Safety gate ──────────────────────────────────────────────
    _halt = _halt_requested(self)
    if _halt:
        logger.warning(f"[{run_id}] Halt flag present ({_halt}) — aborting selfplay dispatch")
        return False

    # ── Pre-dispatch: free VRAM ──────────────────────────────────
    if hasattr(self, 'llm_lifecycle') and self.llm_lifecycle:
        logger.info(f"[{run_id}] Stopping LLM server (freeing VRAM for selfplay)")
        self.llm_lifecycle.stop()

    success = False
    candidate = None
    candidate_path = "learned_policy_candidate.json"

    try:
        # ── Spawn selfplay orchestrator ──────────────────────────
        cmd = [
            sys.executable, "selfplay_orchestrator.py",
            "--survivors", survivors_file,
            "--episodes", str(episodes),
            "--policy-conditioned",

        ]

        # ── Apply Strategy Advisor overrides to CLI args ─────────
        overrides = request.get("selfplay_overrides", {})
        if overrides.get("min_fitness_threshold"):
            cmd.extend(["--min-fitness", str(overrides["min_fitness_threshold"])])
        if overrides.get("max_episodes"):
            # Override episode count from advisor recommendation
            for i, arg in enumerate(cmd):
                if arg == "--episodes":
                    cmd[i + 1] = str(overrides["max_episodes"])
                    break

        logger.info(f"[{run_id}] Spawning: {' '.join(cmd)}")
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3600,  # 1-hour safety timeout
            cwd=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."),
        )

        if result.returncode != 0:
            logger.error(f"[{run_id}] Selfplay failed (rc={result.returncode})")
            if result.stderr:
                # Truncate to prevent log flooding
                logger.error(f"[{run_id}] stderr (first 500 chars): "
                             f"{result.stderr[:500]}")
            _log_dispatch_decision(self, run_id, "selfplay", "FAILED",
                                   {"returncode": result.returncode})
            return False

        logger.info(f"[{run_id}] Selfplay completed (rc=0)")
        success = True

        # ── Check for emitted candidate ──────────────────────────
        full_candidate_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", candidate_path
        )
        if os.path.exists(full_candidate_path):
            with open(full_candidate_path) as f:
                candidate = json.load(f)
            logger.info(f"[{run_id}] Candidate emitted — awaits Chapter 13 review")
        else:
            logger.info(f"[{run_id}] No candidate emitted (normal for early episodes)")

    except subprocess.TimeoutExpired:
        logger.error(f"[{run_id}] Selfplay timed out after 3600 s")
        _log_dispatch_decision(self, run_id, "selfplay", "TIMEOUT", {})
    except Exception as e:
        logger.error(f"[{run_id}] Selfplay exception: {e}")
        _log_dispatch_decision(self, run_id, "selfplay", "EXCEPTION",
                               {"error": str(e)})
    finally:
        # ── Post-dispatch: restart LLM for evaluation ────────────
        if not _llm_enabled(self):  # [s109h R1-7]
            logger.info(f"[{run_id}] Not restarting LLM server: LLM disabled (--no-llm)")
        elif hasattr(self, 'llm_lifecycle') and self.llm_lifecycle:
            logger.info(f"[{run_id}] Restarting LLM server")
            self.llm_lifecycle.ensure_running()

    # ── Post-dispatch: LLM evaluation of candidate (advisory) ────
    if success and candidate:
        try:
            prompt, grammar_name, bundle = build_llm_context(
                step_id=13,
                is_chapter_13=True,
                run_id=run_id,
                results={"candidate": candidate, "source": "selfplay"},
                state_paths=[candidate_path],
            )

            if getattr(self.config, 'use_llm', False):
                llm_response = _evaluate_step_via_bundle(self, prompt, grammar_name)
                logger.info(f"[{run_id}] LLM advisory on candidate: {llm_response}")
            else:
                logger.info(f"[{run_id}] LLM disabled — candidate awaits "
                            f"manual Chapter 13 review")

        except Exception as e:
            # Non-fatal: candidate still exists for Chapter 13
            logger.warning(f"[{run_id}] Post-selfplay LLM evaluation failed: {e}")

    _log_dispatch_decision(self, run_id, "selfplay",
                           "COMPLETED" if success else "FAILED",
                           {"episodes": episodes,
                            "candidate_emitted": candidate is not None})
    return success


# ===========================================================================
# B2: dispatch_learning_loop()  (~65 lines)
# ===========================================================================

def read_object(path):
    obj = json.loads(Path(path).read_bytes())
    if not isinstance(obj, dict):
        raise Refused(f"{path} must contain a JSON object")
    return obj


def enabled_policy(root=".", *, settings=None, policy_path=None):
    from chapter_13_triggers import read_retrain_histories_policy

    try:
        return read_retrain_histories_policy(root, settings=settings, policy_path=policy_path)
    except ValueError as exc:
        raise Refused(str(exc)) from exc


def _request_input_path(path, root, field):
    if not isinstance(path, (str, Path)) or not path:
        raise Refused(f"{field} must name a file")
    path = Path(path)
    if not path.is_absolute() or not path.resolve().is_relative_to(root):
        raise Refused(f"{field}: {path} must resolve inside {root}")
    return path


def _check_requested_draw(frozen, ref):
    from pool_contract import draw_key, load_rows

    if (ref.get("version_id"), ref.get("dataset_sha256")) != (frozen.version_id, frozen.sha256):
        raise Refused("request binding is for a different frozen version")
    target = ref.get("target")
    if not isinstance(target, dict) or not all(
            isinstance(target.get(key), str) and target[key] for key in ("date", "session")):
        raise Refused("target must contain date and session strings")
    date, session = target["date"], target["session"]
    if not any(draw_key(row) == (date, session) for row in load_rows(frozen.path)):
        raise Refused(f"{frozen.version_id} does not contain requested draw {date}:{session}")


def publish_request_binding(source, root):
    """Snapshot the dataset pointer for the version and draw named by Chapter 13."""
    from agents.watcher_loop import write_json_atomic
    from miner import dataset_authority as DA

    if not source:
        return None
    try:
        pointer_value = source.get("dataset_pointer")
        if not isinstance(pointer_value, str) or not pointer_value:
            raise Refused("dataset_pointer must name a file")
        pointer = _request_input_path(Path(pointer_value).absolute(), root, "dataset_pointer")
        with tempfile.NamedTemporaryFile(dir=pointer.parent, prefix="retrain_snapshot_",
                                         suffix=".json", delete=False) as dst:
            snapshot = Path(dst.name)
        try:
            write_json_atomic(snapshot, read_object(pointer))
            frozen = DA.resolve_pointer(str(snapshot))
            _request_input_path(frozen.path, root, "frozen dataset")
            ref = {"snapshot_pointer": {"path": str(snapshot), "sha256": frozen.manifest_sha256},
                   "version_id": source.get("grading_version_id"),
                   "dataset_sha256": source.get("grading_dataset_sha256"),
                   "target": source.get("due_target")}
            _check_requested_draw(frozen, ref)
        except _retrain_refusals():
            snapshot.unlink(missing_ok=True)
            raise
        return ref
    except _retrain_refusals() as exc:
        logger.warning("Chapter 13 retrain request has no version binding: %s", exc)
        return None


def _request_dataset(request, root):
    from miner import dataset_authority as DA

    ref = request.get("retrain_grade") if isinstance(request, dict) else None
    if not isinstance(ref, dict):
        raise Refused("enabled retrain requires a version binding in retrain_grade")
    snap = ref.get("snapshot_pointer")
    if not isinstance(snap, dict) or not isinstance(snap.get("sha256"), str):
        raise Refused("snapshot_pointer must contain path and sha256 strings")
    pointer = _request_input_path(snap.get("path"), root, "snapshot_pointer.path")
    frozen = DA.resolve_pointer(str(pointer))
    if frozen.manifest_sha256 != snap["sha256"]:
        raise Refused("snapshot hash does not match the request")
    _request_input_path(frozen.path, root, "frozen dataset")
    _check_requested_draw(frozen, ref)
    return frozen


def run_pending(watcher, steps, request, params=None, *, manager=False, policy_path=None):
    """Keep the legacy pipeline call when the request route is disabled."""
    from chapter_13_triggers import select_trigger_approver

    path = Path(policy_path) if policy_path is not None else Path("watcher_policies.json")
    try:
        enabled = False
        if steps == RETRAIN_STEPS:
            try:
                settings = read_object(path)
            except FileNotFoundError:
                if policy_path is not None:
                    raise
                settings = {}
            enabled = enabled_policy(settings=settings) is not None
            # [item 26] a retrain that WATCHER handed back to the person is his to approve
            if (enabled and select_trigger_approver(settings) == "watcher"
                    and (request or {}).get("asked_by_watcher") is not True):
                raise Refused("Retrain approval requires the WATCHER approval store in watcher mode")
    except (Refused, OSError, ValueError, RecursionError) as exc:
        logger.warning("Retrain request %s refused: %s", (request or {}).get("request_id"), exc)
        return {"success": False, "error": str(exc), "retrain_approval_refused": True}

    if enabled:
        from agents.safety import check_safety
        try:
            if _halt_requested(watcher) or not check_safety():
                raise RetrainHalted()
            return {"success": watcher.dispatch_learning_loop(
                scope="steps_3_5_6", request=request, _person_approval=True,
                _policy_path=policy_path)}
        except RetrainHalted as exc:
            if manager:
                raise
            logger.warning("%s", exc)
            return {"success": False, "safety_start_blocked": True, "error": str(exc)}
    if params is None and not manager:
        return watcher.run_pipeline(min(steps), max(steps))
    return watcher.run_pipeline(min(steps), max(steps), params)


def _step_defaults(watcher):
    from agents.watcher_agent import STEP_MANIFESTS

    found = {}
    for step in RETRAIN_STEPS:
        manifest = Path(watcher.config.manifests_dir) / STEP_MANIFESTS[step]
        found[step] = read_object(manifest).get("default_params")
        if not isinstance(found[step], dict):
            raise Refused(f"Step {step} {manifest}: default_params must be an object")
    return found


def _request_step_params(watcher, frozen, folder, practice=False):
    from agents.watcher_agent import STEP_MANIFESTS
    from utils.step2_config import load_pinned

    paths = {part: str(folder / name) for part, name in
             (("train", histories.TRAIN_NAME), ("holdout", histories.HOLDOUT_NAME))}
    # step2_apply=on carries histories at non-default paths to the workers. The request's own
    # command says so; the manifests keep their value for every other run.
    params = {
        3: {"train_history": paths["train"], "holdout_history": paths["holdout"], "step2_apply": "on"},
        5: {"lottery_data": paths["train"], "holdout_history": paths["holdout"], "step2_apply": "on"},
        6: {"lottery_history": frozen.path},
    }
    defaults_by_step = _step_defaults(watcher)
    for step, overrides in params.items():
        missing = overrides.keys() - defaults_by_step[step].keys()
        if missing:
            manifest = Path(watcher.config.manifests_dir) / STEP_MANIFESTS[step]
            raise Refused(f"Step {step} {manifest} lacks {', '.join(sorted(missing))}")
    if practice:        # [B128 c] the whole training history, in made-up draws only
        params[5]["training_curves"] = True
    score_defaults, fit_defaults = defaults_by_step[3], defaults_by_step[5]
    for field in ("config", "survivors"):
        if not isinstance(score_defaults.get(field), str) or not score_defaults[field]:
            raise Refused(f"Step 3 default_params.{field} must name a file")
    score_pin = load_pinned(score_defaults["config"], expect_npz=score_defaults["survivors"])
    fit_config = fit_defaults.get("step2_config")
    if fit_config is None:
        fit_config = "optimal_scorer_config.json"  # Step 5's CLI default
    try:
        fit_pin = load_pinned(fit_config)
    except (Step2ConfigError, OSError, ValueError, TypeError) as exc:
        raise Refused(f"Step 5 step2_config: {exc}") from exc
    if fit_pin.digest != score_pin.digest:
        raise Refused("Step 5 step2_config pin differs from Step 3 config")
    return params


def _is_practice_request(request):
    from agents.watcher_loop import is_practice_workspace

    return is_practice_workspace(Path.cwd(), request.get("evidence"))


def _workspace_kind():
    """[Beta R2 Q1] One read of the loop marker, its answer used to the end: ("pair", what was read) where none is
    or load_workspace verifies a real one; ("single", ...) where it verifies a replay one; ("unknown", why) else."""
    from agents.watcher_loop import MARKER_NAME, LoopRefusal, load_workspace

    path = Path.cwd() / MARKER_NAME
    try:
        try:
            path.lstat()
        except FileNotFoundError: # [Beta R3 Q1] absent only when the name is truly missing; a failed look is "unknown"
            return "pair", "absent"
        data = path.read_bytes()
        marker, seen = json.loads(data.decode("utf-8")), {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}
        if load_workspace(Path.cwd()).marker != marker:     # the existing check of a workspace decides, replay too
            raise ValueError("the marker changed while it was read")
        return ("single" if marker.get("mode") == "replay" else "pair"), seen
    except (LoopRefusal, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return "unknown", f"{path} cannot be told for a workspace: {type(exc).__name__}: {exc}"


def _verify_request_histories(folder, frozen, built):
    from miner.dataset_authority import sha256_file

    if sha256_file(frozen.path) != frozen.sha256:
        raise Refused(f"{frozen.path}: frozen dataset hash changed after preparation")
    check = histories.verify_histories(str(folder), frozen.sha256)
    if not check.ok:
        raise Refused(check.reason)
    if check.record != built:
        raise Refused(f"{folder}: history build record changed after preparation")


def _dispatch_checked_request(watcher, request, scope, run_id, build_context, hook):
    """[item 26] The held-back check, the last training and going live, for one approved request."""
    from agents import retrain_check
    from miner import dataset_authority as DA
    from utils.gate_reservation import check_range
    from window_optimizer import step1_holdout_split_point

    previous_force = getattr(watcher.config, "force_steps", None)
    previous_freeze = DA.get_frozen_dataset()
    defaults = {5: {}}
    try:
        frozen = _request_dataset(request, Path.cwd())
        practice = _is_practice_request(request)        # asked here: the training runs in a clone
        workspace = _workspace_kind() if (hook.policies["retrain_swap"].get("refit_on_all_draws") is True
                                           and request.get("provenance") == "accepted") else None
        check_range(step1_holdout_split_point(frozen.record_count), frozen.record_count,
                    purpose="step1_split", dataset_path=frozen.path, dataset_sha256=frozen.sha256)
        try:
            _request_step_params(watcher, frozen, Path.cwd())
            defaults = _step_defaults(watcher)
            DA.freeze_run_dataset(frozen, run_label=run_id)
        except _retrain_refusals() as exc:
            raise RepairableRefusal(str(exc)) from exc
        if workspace and workspace[0] == "unknown":      # never a single model in place of the pair
            raise Refused(f"{workspace[1]}; with refit_on_all_draws on, no training starts")
        watcher.config.force_steps = set(RETRAIN_STEPS)

        def steps(numbers, params, verify):
            return _dispatch_learning_steps(watcher, numbers, scope, run_id, build_context, params,
                                            verify=verify, _approval_hook=hook)

        return retrain_check.run(watcher, hook, frozen, steps, manifest_defaults=defaults,
                                 workspace=workspace,
                                 step_params=lambda folder: _request_step_params(
                                     watcher, frozen, folder, practice))
    except _retrain_refusals() as exc:
        if not hook.first:
            raise retrain_check.CheckRefused(f"{exc}; the live model stays") from exc
        if not retrain_check.has_live_model(Path.cwd(), defaults[5]):
            raise
        raise retrain_check.CheckRefused(
            f"No comparison at {hook.policies['retrain_swap']['k_worse']} numbers was possible: {exc}. "
            "Nothing was trained; the live model stays.") from exc
    finally:
        watcher.config.force_steps = previous_force
        if previous_freeze is None:
            DA.clear_frozen_dataset()


def _dispatch_bound_request(watcher, request, steps, scope, run_id, build_context, approval_hook):
    from miner import dataset_authority as DA

    root = Path.cwd()
    folder = None
    started = False
    try:
        frozen = _request_dataset(request, root)
        requests = root / "watcher_requests"
        if approval_hook is not None:
            from utils.gate_reservation import check_range
            from window_optimizer import step1_holdout_split_point

            # The builder uses the same range. Refuse before allocating a
            # folder on paths where the existing approval will be retried.
            check_range(step1_holdout_split_point(frozen.record_count), frozen.record_count,
                        purpose="step1_split", dataset_path=frozen.path, dataset_sha256=frozen.sha256)
            try:
                _request_step_params(watcher, frozen, requests)
            except _retrain_refusals() as exc:
                raise RepairableRefusal(str(exc)) from exc
        requests.mkdir(exist_ok=True)
        folder = Path(tempfile.mkdtemp(dir=requests, prefix=f"{run_id}_"))
        built = histories.build_from_frozen(frozen, str(folder))
        try:
            _verify_request_histories(folder, frozen, built)
            params = _request_step_params(watcher, frozen, folder, _is_practice_request(request))
            previous_force = getattr(watcher.config, "force_steps", None)
            previous_freeze = DA.get_frozen_dataset()
            DA.freeze_run_dataset(frozen, run_label=run_id)
        except _retrain_refusals() as exc:
            detail = str(exc).replace(str(folder), "prepared histories")
            raise RepairableRefusal(detail) from exc
        try:
            watcher.config.force_steps = set(steps)
            result = _dispatch_learning_steps(
                watcher, steps, scope, run_id, build_context, params,
                verify=lambda: _verify_request_histories(folder, frozen, built),
                _approval_hook=approval_hook)
            started = (approval_hook is None or not approval_hook.first)
            return result
        finally:
            watcher.config.force_steps = previous_force
            if previous_freeze is None:
                DA.clear_frozen_dataset()
    except _retrain_refusals():
        if _halt_requested(watcher):
            raise RetrainHalted() from None
        raise
    finally:
        if folder is not None and not started and (approval_hook is None or approval_hook.first):
            shutil.rmtree(folder)


def _needs_check(hook):
    """True when this approved retrain is checked on held-back draws before it goes live."""
    block = hook.policies.get("retrain_swap")
    evidence = hook.request.get("evidence")
    if block is None and not (isinstance(evidence, dict) and evidence.get("pool_grades")):
        return False  # Requests used before the counted-grade handoff cannot use the new check.
    from agents.retrain_swap import missing_thresholds, settings_error

    settings = block if isinstance(block, dict) else {}
    missing = missing_thresholds(settings.get("loss_margin"), settings.get("broken_floor"))
    if missing:
        raise Refused("RETRAIN_SWAP_UNDECIDED: missing " + " and ".join(missing))
    wrong = settings_error(settings)
    if wrong:
        raise Refused(f"RETRAIN_SWAP_UNDECIDED: in watcher_policies.json, retrain_swap: {wrong}. "
                      "Nothing was trained; the live model stays.")
    if enabled_policy(settings=hook.policies) is None:
        raise Refused("RETRAIN_SWAP_UNDECIDED: the check needs retrain_histories.mode=on")
    return True


def dispatch_learning_loop(self, scope: str = "steps_3_5_6",
                           request: Optional[dict] = None,
                           dry_run: bool = False, *, _approval_hook=None,
                           _person_approval=False, _policy_path=None) -> bool:
    """Execute partial or full pipeline rerun.

    Default scope is Steps 3→5→6 (scoring → anti-overfit → prediction).
    Full scope runs Steps 1→6.

    For each step:
      1. Stop LLM if step is GPU-heavy (3, 4, 5)
      2. Execute step via existing run_step()
      3. Restart LLM
      4. Evaluate via build_llm_context() — Guardrail #1
      5. If not "proceed", abort the loop

    Args:
        scope:    "steps_3_5_6" | "full" | "steps_X_Y_Z" (custom).
        request:  Optional dict with additional parameters from Chapter 13.
        dry_run:  If True, log intended actions without executing.

    Returns:
        True if all steps completed successfully, False otherwise.
    """
    build_llm_context = _get_build_llm_context()
    run_id = f"learning_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # ── Parse step sequence ──────────────────────────────────────
    if scope == "steps_3_5_6":
        steps = [3, 5, 6]
    elif scope == "full":
        steps = [1, 2, 3, 4, 5, 6]
    elif scope.startswith("steps_"):
        try:
            steps = [int(s) for s in scope.replace("steps_", "").split("_")]
            if not all(1 <= s <= 6 for s in steps):
                raise ValueError("Steps must be 1-6")
        except ValueError as e:
            logger.error(f"[{run_id}] Invalid scope '{scope}': {e}")
            return False
    else:
        logger.error(f"[{run_id}] Unknown scope: {scope}")
        return False

    logger.info(f"[{run_id}] dispatch_learning_loop: steps={steps}, "
                f"dry_run={dry_run}")
    if not _llm_enabled(self):  # [s109h R1-7]
        logger.info(f"[{run_id}] LLM disabled (--no-llm): the LLM server is not restarted after "
                    f"GPU-heavy steps; steps are judged by the heuristic")

    if dry_run:
        logger.info(f"[{run_id}] DRY RUN — would execute Steps {steps} "
                     f"sequentially with per-step LLM evaluation")
        _log_dispatch_decision(self, run_id, "learning_loop", "DRY_RUN_OK",
                               {"scope": scope, "steps": steps})
        return True

    # ── Safety gate ──────────────────────────────────────────────
    _halt = _halt_requested(self)
    if _halt:
        logger.warning(f"[{run_id}] Halt flag present ({_halt}) — aborting learning loop")
        if _approval_hook is not None:
            _approval_hook.prevented = "HALTED_AT_DISPATCH"
        elif _person_approval:
            raise RetrainHalted()
        return False

    if steps == RETRAIN_STEPS:
        try:
            if _approval_hook is None:
                from agents.retrain_check import going_live
                from agents.watcher_trigger_approval import DIRECTORY

                if going_live(Path.cwd() / DIRECTORY):
                    raise RetrainHalted("No step ran. Another retrain is still going live; WATCHER finishes it "
                                        "at its next look. Give the request again after that.")
            if _approval_hook is not None and _needs_check(_approval_hook):
                from agents.retrain_check import CheckRefused, Unfinished, WaitsForPerson

                try:
                    return _dispatch_checked_request(self, _approval_hook.request, scope, run_id,
                                                     build_llm_context, _approval_hook)
                except (CheckRefused, WaitsForPerson) as exc:
                    _log_dispatch_decision(self, run_id, "learning_loop", "NOT_PUT_LIVE",
                                           {"reason": str(exc)})
                    _approval_hook.retrain_refusal = (str(exc), False)
                    _approval_hook.asked_person = isinstance(exc, WaitsForPerson)
                    _approval_hook.unfinished = exc.action if isinstance(exc, Unfinished) else None
                    return False
            settings = None if _approval_hook is None else _approval_hook.policies
            if enabled_policy(settings=settings, policy_path=_policy_path) is not None:
                if _approval_hook is not None:
                    request = _approval_hook.request
                return _dispatch_bound_request(self, request, steps, scope, run_id,
                                               build_llm_context, _approval_hook)
            if request is not None:
                raise Refused("retrain_histories.mode changed before dispatch")
        except RetrainHalted as exc:
            if _approval_hook is not None:
                _approval_hook.prevented = "HALTED_BEFORE_STEP"
            elif _person_approval:
                raise
            else:
                logger.warning("%s", exc)
            return False
        except _retrain_refusals() as exc:
            name = request.get("request_id") if isinstance(request, dict) else None
            _log_dispatch_decision(self, run_id, "learning_loop", "STEP_FAILED", {"error": str(exc)})
            if _approval_hook is not None and _approval_hook.first:
                from utils.gate_reservation import ReservationError

                retryable = isinstance(exc, (RepairableRefusal, ReservationError, OSError))
                _approval_hook.retrain_refusal = (str(exc), retryable)
            else:
                logger.warning("[%s] Retrain request %s refused: %s", run_id, name or run_id, exc)
            return False
        except Exception as exc:
            if _approval_hook is None or not _approval_hook.first:
                raise
            _approval_hook.retrain_refusal = (f"{type(exc).__name__}: {exc}", False)
            return False
    return _dispatch_learning_steps(self, steps, scope, run_id, build_llm_context,
                                    _approval_hook=_approval_hook)


def _dispatch_learning_steps(self, steps, scope, run_id, build_llm_context,
                             params=None, *, verify=None, _approval_hook=None):
    from agents.watcher_agent import STEP_MANIFESTS

    completed_steps = []
    gpu_heavy_steps = {3, 4, 5}  # Steps that benefit from freed VRAM

    for step in steps:
        if verify is not None:
            verify()
            halt = _halt_requested(self)
            if halt:
                logger.warning("[%s] Halt flag present (%s) before Step %s", run_id, halt, step)
                if _approval_hook is not None:
                    _approval_hook.prevented = "HALTED_BEFORE_STEP"
                elif not completed_steps:
                    raise RetrainHalted()
                return False

        logger.info(f"[{run_id}] ═══ Step {step} starting ═══")
        is_gpu_heavy = step in gpu_heavy_steps

        # ── Free VRAM for GPU-heavy steps ────────────────────────
        if is_gpu_heavy and hasattr(self, 'llm_lifecycle') and self.llm_lifecycle:
            self.llm_lifecycle.stop()

        # ── Execute step ─────────────────────────────────────────
        raised = ""
        try:
            args = (step,) if params is None else (step, params[step])
            results = (self.run_step(*args) if _approval_hook is None
                       else self.run_step(*args, _loop=_approval_hook))
        except Exception as e:
            logger.error(f"[{run_id}] Step {step} exception: {e}")
            results, raised = None, f" ({type(e).__name__}: {e})"

        if results is None:
            if _approval_hook is not None and _approval_hook.first and not _approval_hook.prevented:
                _approval_hook.retrain_refusal = (f"Step {step} returned no result before launch.", False)
            if _approval_hook is not None:
                _approval_hook.step_failure = f"Step {step} returned no result{raised}"
            logger.error(f"[{run_id}] Step {step} returned no results — "
                         f"aborting loop")
            _log_dispatch_decision(self, run_id, "learning_loop",
                                   "STEP_FAILED",
                                   {"failed_step": step,
                                    "completed": completed_steps})
            # Ensure LLM is restarted before returning
            if is_gpu_heavy and _llm_enabled(self) and hasattr(self, 'llm_lifecycle') and self.llm_lifecycle:  # [s109h R1-7]
                self.llm_lifecycle.ensure_running()
            return False

        # [F-2 WATCHER FOLLOW-UP 2026-11-11] An explicit step failure stops the
        # loop exactly as a missing result does. Neither evaluation path below
        # reads results["success"], so a {"success": False} result used to go
        # on to evaluation and the next step.
        # >>> F2_STEP_FAILED_BEGIN
        if isinstance(results, dict) and results.get("success") is False:
            if _approval_hook is not None and _approval_hook.first and not _approval_hook.prevented:
                detail = str(results.get("error") or "step failed before launch")
                _approval_hook.retrain_refusal = (f"Step {step}: {detail}", False)
            if _approval_hook is not None:      # the last line of the step's own log
                lines = results.get("reason_lines") or [results.get("error") or "no reason was given"]
                _approval_hook.step_failure = f"Step {step}: {lines[-1]}"
            logger.error(f"[{run_id}] Step {step} reported success=False "
                         f"(return_code={results.get('return_code')}, "
                         f"error={str(results.get('error', ''))[:200]}) — aborting loop")
            _log_dispatch_decision(self, run_id, "learning_loop",
                                   "STEP_FAILED",
                                   {"failed_step": step,
                                    "completed": completed_steps})
            if is_gpu_heavy and _llm_enabled(self) and hasattr(self, 'llm_lifecycle') and self.llm_lifecycle:  # [s109h R1-7]
                self.llm_lifecycle.ensure_running()
            return False
        # <<< F2_STEP_FAILED_END

        # ── Restart LLM for evaluation ───────────────────────────
        if is_gpu_heavy and _llm_enabled(self) and hasattr(self, 'llm_lifecycle') and self.llm_lifecycle:  # [s109h R1-7]
            self.llm_lifecycle.ensure_running()

        # ── Evaluate step via bundle factory (Guardrail #1) ──────
        try:
            manifest_name = STEP_MANIFESTS.get(step)
            manifest_path = None
            if manifest_name:
                manifests_dir = getattr(self.config, 'manifests_dir',
                                        'agent_manifests')
                manifest_path = os.path.join(manifests_dir, manifest_name)

            prompt, grammar_name, bundle = build_llm_context(
                step_id=step,
                run_id=run_id,
                results=results,
                manifest_path=manifest_path,
            )

            if getattr(self.config, 'use_llm', False):
                decision = _evaluate_step_via_bundle(self, prompt, grammar_name)
                action = decision.get("decision", "proceed")
                confidence = decision.get("confidence", 0.7)

                logger.info(f"[{run_id}] Step {step} LLM evaluation: "
                            f"{action} (conf={confidence:.2f})")

                if action != "proceed":
                    logger.warning(f"[{run_id}] Step {step}: {action} — "
                                   f"stopping learning loop")
                    if _approval_hook is not None:
                        _approval_hook.step_failure = f"Step {step} was judged: {action}"
                    _log_dispatch_decision(
                        self, run_id, "learning_loop", "STEP_HALTED",
                        {"halted_step": step, "action": action,
                         "confidence": confidence,
                         "completed": completed_steps})
                    return False
            else:
                # Heuristic fallback
                heuristic_decision, _ = self.evaluate_results(step, results)
                # [F-2] AgentDecision's field is `recommended_action`; it has no
                # `action`, so the old getattr default made every verdict proceed.
                action = heuristic_decision.recommended_action  # F2_HEURISTIC_ACTION_READ
                logger.info(f"[{run_id}] Step {step} heuristic: {action}")
                if action not in ("proceed",):
                    logger.warning(f"[{run_id}] Step {step} heuristic: "
                                   f"{action} — stopping")
                    if _approval_hook is not None:
                        _approval_hook.step_failure = f"Step {step} was judged: {action}"
                    _log_dispatch_decision(
                        self, run_id, "learning_loop", "STEP_HALTED",
                        {"halted_step": step, "action": action,
                         "confidence": getattr(heuristic_decision, 'confidence', None),
                         "completed": completed_steps})
                    return False

        except Exception as e:
            # Permissive: if evaluation fails but step succeeded, continue
            logger.warning(f"[{run_id}] Step {step} evaluation failed: {e} "
                           f"— continuing (step output exists)")

        completed_steps.append(step)

        # ── Check halt flag between steps ────────────────────────
        _halt = _halt_requested(self)
        if _halt:
            logger.warning(f"[{run_id}] Halt flag detected between steps ({_halt}) — "
                           f"stopping after Step {step}")
            _log_dispatch_decision(self, run_id, "learning_loop", "HALTED",
                                   {"completed": completed_steps})
            if _approval_hook is not None:
                _approval_hook.prevented = "HALTED_BETWEEN_STEPS"
            return False

    _log_dispatch_decision(self, run_id, "learning_loop", "COMPLETED",
                           {"scope": scope, "steps_completed": completed_steps})
    logger.info(f"[{run_id}] Learning loop completed: Steps {completed_steps}")
    return True


# ===========================================================================
# B3: process_chapter_13_request()  (~75 lines)
# ===========================================================================

def _project_root():
    return Path(os.path.abspath(__file__)).parent / ".."


def _trigger_approval(self, request_path=None, *, practice=None):
    """`practice` comes from the practice loop only: it says why no retrain may start, or None."""
    from agents.watcher_loop import LoopRefusal, require_practice_running
    from chapter_13_triggers import read_trigger_policy, select_trigger_approver

    policy_path = _project_root().resolve() / "watcher_policies.json"
    from agents import watcher_trigger_approval as approval

    from agents import retrain_check

    if (select_trigger_approver(read_trigger_policy(policy_path)) != "watcher"
            and not approval.has_kept(Path.cwd())
            and not retrain_check.unfinished(Path.cwd() / approval.DIRECTORY)):
        if request_path is not None:
            logger.info("Queue request waits for person mode approval through a fresh Chapter 13 request: %s",
                        request_path)
            return "WAITING_FOR_PERSON"
        return 0

    pending = getattr(self.config, "pending_approval_file", None) or "pending_approval.json"
    root = Path.cwd()       # a retrain works in its clone meanwhile

    def halted():
        if practice is not None:        # the run's STOP and the main stop, as between the loop's own steps
            try:
                require_practice_running(root)
            except LoopRefusal as exc:
                return exc.detail
        return _halt_requested(self)

    def launch(hook):
        why = practice() if practice is not None else None
        if why:
            hook.retrain_refusal = (why, False)
            return False, None
        ok = dispatch_learning_loop(self, scope=approval.SCOPE, _approval_hook=hook)
        recorder = getattr(self, "_n1_record", None)
        return ok, getattr(recorder, "run_id", None)

    def cap_text(notice):
        from agents import watcher_agent as WA     # looked up at the call, so a test's stand-in holds
        asks = notice["active"] and practice is None
        return WA.notify_telegram(WA.safe_text(lambda: (
            f"[WATCHER][RETRAIN CAP]{'[ACTION REQUIRED]' if asks else ''} run {WA.watcher_run_name()}"
            + (" (practice run, made-up draws)" if practice is not None else "")
            + f"\n{notice['streak']} retrains in a row without a hit in the pool that counts."
            + ("\nWith the present settings WATCHER approves no more retrains until a counted hit."
               " This limit stops neither predicting nor grading." if notice["active"] else
               "\nWATCHER held retrains; a counted hit has ended this hold since. Nothing to do for this hold."
                + (" A newer hold of the same look has its own text." if notice.get("later") else ""))
            + ("\nA person opens a new search with watcher_agent.py --step1-search-open ..." if asks else
               "\nNothing to do in practice." if notice["active"] else ""))))

    return approval.process(Path.cwd(), pending, request_path=request_path, policy_path=policy_path,
                            halted=halted, notify=cap_text,
                            busy=lambda: getattr(self, "_pipeline_running", False),
                            launch=launch,
                            recover=lambda root, directory, state: retrain_check.recover(
                                self, root, directory, state, halted))


def process_chapter_13_request(self, request_path: str,
                               dry_run: bool = False) -> str:
    """Process a request file from watcher_requests/ directory.

    Retrain and full-rerun files go through B129. Selfplay uses its existing
    validation and dispatch.

    Authority: WATCHER validates and executes; Chapter 13 originates.

    Supported request_types:
        "selfplay_retrain"  → dispatch_selfplay()
        "learning_loop"     → person wait or B129 retrain approval
        "pipeline_rerun"    → person wait or B129 refusal

    Args:
        request_path: Absolute or relative path to a JSON request file.
        dry_run:      If True, validate and log without executing.

    Returns:
        Status string: COMPLETED | FAILED | REJECTED | DRY_RUN_OK |
                        INVALID | UNKNOWN_TYPE
    """
    run_id = f"ch13req_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    logger.info(f"[{run_id}] Processing Chapter 13 request: {request_path}")

    # ── Load request ─────────────────────────────────────────────
    try:
        with open(request_path) as f:
            request = json.load(f)
        if not isinstance(request, dict):
            raise ValueError("request is not a JSON object")
    except OSError as e:
        logger.warning("[%s] Will retry unreadable request %s: %s", run_id, request_path, e)
        return "REQUEST_UNAVAILABLE"
    except (ValueError, RecursionError) as e:
        logger.error(f"[{run_id}] Failed to load request: {e}")
        if not dry_run:
            _archive_request(self, request_path, "INVALID")
        return "INVALID"

    request_type = request.get("request_type")
    source = request.get("source", "unknown")
    logger.info(f"[{run_id}] type={request_type}, source={source}")

    audit_only = request.get("status") == "audit_only" or request.get("record_only") is True
    if request_type == "selfplay_retrain" and audit_only:
        if dry_run:
            return "DRY_RUN_OK"
        _archive_request(self, request_path, "REJECTED")
        _log_dispatch_decision(self, run_id, f"ch13_request_{request_type}",
                               "REJECTED", {"request_path": request_path,
                                            "source": source})
        return "REJECTED"

    audit_artifact = False
    if audit_only:
        from chapter_13_triggers import AUDIT_ONLY_SCHEMA

        audit_artifact = request.get("schema") == AUDIT_ONLY_SCHEMA
    if request_type in ("learning_loop", "pipeline_rerun") or audit_artifact:
        if dry_run:
            return "DRY_RUN_OK"
        return _trigger_approval(self, request_path)

    # ── Pre-execution LLM validation (Guardrail #1) ─────────────
    build_llm_context = _get_build_llm_context()
    try:
        prompt, grammar_name, bundle = build_llm_context(
            step_id=13,
            is_chapter_13=True,
            run_id=run_id,
            results={"request": request, "request_type": request_type},
        )

        if getattr(self.config, 'use_llm', False) and not dry_run:
            validation = _evaluate_step_via_bundle(self, prompt, grammar_name)
            val_decision = validation.get("decision", "proceed")
            logger.info(f"[{run_id}] LLM pre-validation: {val_decision}")

            if val_decision == "escalate":
                logger.warning(f"[{run_id}] LLM recommends escalation — "
                               f"rejecting request")
                _archive_request(self, request_path, "REJECTED_BY_LLM")
                _log_dispatch_decision(self, run_id,
                                       f"ch13_request_{request_type}",
                                       "REJECTED",
                                       {"reason": "LLM escalation",
                                        "source": source})
                return "REJECTED"

    except Exception as e:
        logger.warning(f"[{run_id}] Pre-validation failed: {e} — "
                       f"proceeding with heuristic safety checks")

    # ── Strategy Advisor enrichment (before dispatch) ────────────
    # [s109h R1-7] StrategyAdvisor.analyze() starts the LLM server itself (parameter_advisor.py
    # lifecycle.ensure_running()) and may call the backup LLM: not under --no-llm.
    if request_type == "selfplay_retrain" and not _llm_enabled(self):
        logger.info(f"[{run_id}] Strategy Advisor skipped: LLM disabled (--no-llm); "
                    f"selfplay runs without advisor overrides")
    elif request_type == "selfplay_retrain":
        try:
            from parameter_advisor import StrategyAdvisor
            advisor = StrategyAdvisor(
                state_dir=os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), ".."
                )
            )
            rec = advisor.analyze()
            if rec and rec.selfplay_overrides:
                overrides = rec.selfplay_overrides.model_dump()
                logger.info(
                    f"[{run_id}] Strategy Advisor: focus={rec.focus_area.value}, "
                    f"action={rec.recommended_action.value}, "
                    f"mode={rec.advisor_model}"
                )
                # Merge overrides into request for dispatch_selfplay()
                request.setdefault("selfplay_overrides", {}).update(overrides)
            elif rec:
                logger.info(
                    f"[{run_id}] Strategy Advisor: action={rec.recommended_action.value} "
                    f"(no selfplay overrides)"
                )
            else:
                logger.info(f"[{run_id}] Strategy Advisor: gate not passed, skipping")
        except Exception as e:
            logger.warning(
                f"[{run_id}] Strategy Advisor failed: {e} — "
                f"proceeding without strategic guidance"
            )


    # ── Route by request type ────────────────────────────────────
    status = "UNKNOWN_TYPE"

    if request_type == "selfplay_retrain":
        if not _validate_selfplay_request(self, request):
            logger.warning(f"[{run_id}] Selfplay request validation failed")
            status = "REJECTED"
        elif dry_run:
            logger.info(f"[{run_id}] DRY RUN — would dispatch selfplay "
                        f"(episodes={request.get('episodes', 5)})")
            status = "DRY_RUN_OK"
        else:
            ok = dispatch_selfplay(self, request)
            status = "COMPLETED" if ok else "FAILED"

    else:
        logger.warning(f"[{run_id}] Unknown request_type: {request_type}")

    # ── Archive processed request ────────────────────────────────
    _archive_request(self, request_path, status)

    _log_dispatch_decision(self, run_id, f"ch13_request_{request_type}",
                           status, {"request_path": request_path,
                                    "source": source})
    logger.info(f"[{run_id}] Request result: {status}")
    return status


# ===========================================================================
# B4: _scan_watcher_requests()  (~25 lines)
# ===========================================================================

def _scan_watcher_requests(self, dry_run: bool = False) -> int:
    """Scan watcher_requests/ for pending Chapter 13 request files.

    Called by the daemon loop on each polling cycle.

    Args:
        dry_run: If True, validate without executing.

    Returns:
        Number of requests processed.
    """
    processed = 0 if dry_run else _trigger_approval(self)
    requests_dir = _project_root() / "watcher_requests"

    if not os.path.isdir(requests_dir):
        return processed

    # Sorted for deterministic processing order
    request_files = sorted(glob.glob(os.path.join(requests_dir, "*.json")))
    # Exclude archive subdirectory
    request_files = [f for f in request_files
                     if os.sep + "archive" + os.sep not in f]

    if not request_files:
        return processed

    logger.info(f"Found {len(request_files)} pending request(s)")
    for request_file in request_files:
        status = process_chapter_13_request(self, request_file,
                                            dry_run=dry_run)
        processed += status not in ("WAITING_FOR_PERSON", "ALREADY_DECIDED", "CLAIM_BUSY",
                                    "PENDING", "REQUEST_UNAVAILABLE", "POLICY_UNAVAILABLE")
        logger.info(f"Request {os.path.basename(request_file)}: {status}")

    return processed


# ===========================================================================
# Support Methods
# ===========================================================================

def _validate_selfplay_request(self, request: dict) -> bool:
    """Validate a selfplay request has required fields and sane values."""
    episodes = request.get("episodes", 5)
    if not isinstance(episodes, int) or not (1 <= episodes <= 50):
        logger.warning(f"Invalid episodes count: {episodes} (must be 1–50)")
        return False

    survivors_file = request.get("survivors_file",
                                 "survivors_with_scores.json")
    # Resolve relative to project root
    project_root = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), ".."
    )
    full_path = os.path.join(project_root, survivors_file)
    if not os.path.exists(full_path):
        logger.warning(f"Survivors file not found: {full_path}")
        return False

    return True


def _evaluate_step_via_bundle(self, prompt: str,
                              grammar_name: str) -> dict:
    """Evaluate using a bundle-factory-produced prompt and grammar.

    Bridges the bundle_factory output format with the existing
    LLM evaluation infrastructure.

    Fallback chain:
        1. LLM router with grammar constraint
        2. HTTP direct call with grammar
        3. Heuristic default (proceed, conf=0.50)
    """
    # ── Try 1: Grammar-constrained via LLM router ────────────────
    # Router public API only supports watcher_decision.gbnf.
    # For all other grammars, fall through to Try 2 (HTTP direct).
    if (hasattr(self, 'llm_router') and self.llm_router
            and getattr(self.config, 'use_grammar', True)
            and grammar_name == 'watcher_decision.gbnf'):
        try:
            result = self.llm_router.evaluate_watcher_decision(prompt)
            return result
        except Exception as e:
            logger.warning(f"LLM router evaluation failed: {e}")

    # ── Try 2: HTTP direct with grammar ──────────────────────────
    try:
        import requests as http_requests
        llm_port = getattr(self.config, 'llm_port', 8080)
        llm_url = f"http://localhost:{llm_port}/completion"
        payload = {
            "prompt": prompt,
            "n_predict": 512,
            "temperature": 0.1,
        }
        # Attach grammar if available
        grammar_path = _resolve_grammar_path(grammar_name)
        if grammar_path and os.path.exists(grammar_path):
            with open(grammar_path) as gf:
                payload["grammar"] = gf.read()

        resp = http_requests.post(llm_url, json=payload, timeout=60)
        if resp.status_code == 200:
            content = resp.json().get("content", "")
            return _parse_llm_response(content)
    except Exception as e:
        logger.warning(f"HTTP LLM evaluation failed: {e}")

    # ── Fallback: proceed with low confidence ────────────────────
    return {
        "decision": "proceed",
        "confidence": 0.50,
        "reasoning": "LLM evaluation unavailable — heuristic default",
    }


def _resolve_grammar_path(grammar_name: str) -> Optional[str]:
    """Resolve a grammar name to its .gbnf file path."""
    if not grammar_name:
        return None
    try:
        from llm_services.grammar_loader import GrammarLoader
        loader = GrammarLoader()
        return loader.get_grammar_path(grammar_name)
    except Exception:
        # Manual fallback
        project_root = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), ".."
        )
        candidates = [
            os.path.join(project_root, "agent_grammars",
                         f"{grammar_name}.gbnf"),
            os.path.join(project_root, "agent_grammars", grammar_name),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
    return None


def _parse_llm_response(response) -> dict:
    """Parse an LLM response (string or dict) into a decision dict."""
    if isinstance(response, dict):
        return response
    if isinstance(response, str):
        # Strip markdown fences if present
        cleaned = response.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass
    return {
        "decision": "proceed",
        "confidence": 0.50,
        "reasoning": f"Could not parse LLM response: {str(response)[:100]}",
    }


def _archive_request(self, request_path: str, status: str):
    """Move a processed request file to watcher_requests/archive/."""
    archive_dir = os.path.join(os.path.dirname(request_path), "archive")
    os.makedirs(archive_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    basename = os.path.basename(request_path)
    archive_name = f"{status}_{timestamp}_{basename}"
    archive_path = os.path.join(archive_dir, archive_name)

    try:
        shutil.move(request_path, archive_path)
        logger.info(f"Archived request → {archive_path}")
    except Exception as e:
        logger.warning(f"Failed to archive request: {e}")


def _log_dispatch_decision(self, run_id: str, dispatch_type: str,
                           status: str, details: dict):
    """Append a dispatch decision to watcher_decisions.jsonl."""
    decision = {
        "timestamp": datetime.now().isoformat(),
        "run_id": run_id,
        "dispatch_type": dispatch_type,
        "status": status,
        "details": details,
    }

    try:
        decisions_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..",
            "watcher_decisions.jsonl"
        )
        with open(decisions_path, "a") as f:
            f.write(json.dumps(decision) + "\n")
    except Exception as e:
        logger.warning(f"Failed to log dispatch decision: {e}")


# ===========================================================================
# Method Binding
# ===========================================================================

def bind_to_watcher(watcher_cls):
    """Bind all dispatch methods to WatcherAgent class.

    Called once at import time.  Does NOT override existing methods.

    Usage:
        from agents.watcher_dispatch import bind_to_watcher
        bind_to_watcher(WatcherAgent)
    """
    methods = {
        "dispatch_selfplay": dispatch_selfplay,
        "dispatch_learning_loop": dispatch_learning_loop,
        "process_chapter_13_request": process_chapter_13_request,
        "_scan_watcher_requests": _scan_watcher_requests,
        "_validate_selfplay_request": _validate_selfplay_request,
        "_evaluate_step_via_bundle": _evaluate_step_via_bundle,
        "_archive_request": _archive_request,
        "_log_dispatch_decision": _log_dispatch_decision,
    }

    bound = []
    skipped = []
    for name, func in methods.items():
        if hasattr(watcher_cls, name):
            skipped.append(name)
        else:
            setattr(watcher_cls, name, func)
            bound.append(name)

    if bound:
        logger.info(f"Dispatch methods bound to {watcher_cls.__name__}: "
                     f"{', '.join(bound)}")
    if skipped:
        logger.warning(f"Skipped (already exist): {', '.join(skipped)}")

    return bound


# ===========================================================================
# Standalone CLI (for independent testing)
# ===========================================================================

def retrain_option_error(path, scope, dry_run):
    if path is None:
        return None
    if dry_run:
        return "cannot be used with --dry-run"
    if scope != "steps_3_5_6":
        return "requires --dispatch-learning-loop with scope steps_3_5_6"
    try:
        if enabled_policy() is None:
            return "requires retrain_histories.mode=on"
        from chapter_13_triggers import read_trigger_policy, select_trigger_approver

        if select_trigger_approver(read_trigger_policy(Path("watcher_policies.json"))) == "watcher":
            return "requires the WATCHER approval store in watcher mode"
    except Refused as exc:
        return str(exc)
    return None


def dispatch_learning_entry(watcher, scope, dry_run, request_path, parser):
    if request_path is None:
        return watcher.dispatch_learning_loop(scope=scope, dry_run=dry_run)
    reason = retrain_option_error(request_path, scope, dry_run)
    if reason:
        print(f"ERROR: --retrain-request {reason}", flush=True)
        return False
    try:
        request = read_object(request_path)
    except (OSError, ValueError, Refused) as exc:
        if Path(request_path).is_file():
            _archive_request(None, request_path, "FAILED")
        parser.error(f"cannot read retrain request {request_path}: {exc}")
    if request.get("bound_schema") is not None or request.get("status") != "pending":
        print("ERROR: --retrain-request requires a pending person-mode request", flush=True)
        return False
    try:
        ok = watcher.dispatch_learning_loop(scope=scope, dry_run=dry_run, request=request,
                                            _person_approval=True)
    except RetrainHalted as exc:
        print(str(exc), flush=True)
        return False
    _archive_request(watcher, request_path, "COMPLETED" if ok else "FAILED")
    return ok


def _standalone_cli():
    """Standalone CLI for testing dispatch without modifying watcher_agent.py.

    Usage:
        cd ~/distributed_prng_analysis
        PYTHONPATH=. python3 agents/watcher_dispatch.py --help
        PYTHONPATH=. python3 agents/watcher_dispatch.py --dispatch-selfplay --dry-run
        PYTHONPATH=. python3 agents/watcher_dispatch.py --dispatch-learning-loop steps_3_5_6 --dry-run
        PYTHONPATH=. python3 agents/watcher_dispatch.py --process-requests --dry-run
        PYTHONPATH=. python3 agents/watcher_dispatch.py --self-test
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="WATCHER Dispatch — Phase 7 Part B (standalone)"
    )
    parser.add_argument("--dispatch-selfplay", action="store_true",
                        help="Dispatch selfplay orchestrator")
    parser.add_argument("--dispatch-learning-loop", type=str, nargs="?",
                        const="steps_3_5_6", metavar="SCOPE",
                        help="Dispatch learning loop "
                             "(default: steps_3_5_6)")
    parser.add_argument("--retrain-request", metavar="JSON_FILE",
                        help="Already version-bound request for --dispatch-learning-loop")
    parser.add_argument("--process-requests", action="store_true",
                        help="Process pending watcher_requests/*.json")
    parser.add_argument("--episodes", type=int, default=5,
                        help="Selfplay episodes (default: 5)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Log actions without executing")
    parser.add_argument("--self-test", action="store_true",
                        help="Run self-test (verify imports + binding)")
    args = parser.parse_args()
    reason = retrain_option_error(args.retrain_request, args.dispatch_learning_loop, args.dry_run)
    if args.retrain_request is not None and (args.dispatch_selfplay or args.process_requests or args.self_test):
        reason = "cannot be combined with another command"
    if reason:
        print(f"ERROR: --retrain-request {reason}", flush=True)
        sys.exit(2)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    if args.self_test:
        _run_self_test()
        return

    # Import and bind to WatcherAgent
    try:
        from agents.watcher_agent import WatcherAgent, WatcherConfig
        bind_to_watcher(WatcherAgent)
    except ImportError as e:
        logger.error(f"Cannot import WatcherAgent: {e}")
        logger.error("Run from project root with PYTHONPATH=.")
        sys.exit(1)

    # Create a minimal watcher instance
    config = WatcherConfig(use_llm=False)
    watcher = WatcherAgent(config)

    if args.dispatch_selfplay:
        request = {"episodes": args.episodes}
        ok = watcher.dispatch_selfplay(request, dry_run=args.dry_run)
        print(f"dispatch_selfplay: {'OK' if ok else 'FAILED'}")

    elif args.dispatch_learning_loop:
        ok = dispatch_learning_entry(
            watcher, args.dispatch_learning_loop, args.dry_run, args.retrain_request, parser)
        print(f"dispatch_learning_loop: {'OK' if ok else 'FAILED'}")

    elif args.process_requests:
        count = watcher._scan_watcher_requests(dry_run=args.dry_run)
        print(f"Processed {count} request(s)")

    else:
        parser.print_help()


def _run_self_test():
    """Verify imports and binding work correctly."""
    print("=" * 60)
    print("WATCHER Dispatch — Self-Test")
    print("=" * 60)

    # Test 1: Module imports
    print("\n[Test 1] Module imports... ", end="")
    try:
        _get_build_llm_context()
        print("✅ build_llm_context imported")
    except ImportError as e:
        print(f"⚠️  build_llm_context not available: {e}")
        print("         (Expected if bundle_factory not yet deployed)")

    # Test 2: Method binding
    print("[Test 2] Method binding... ", end="")
    try:
        from agents.watcher_agent import WatcherAgent
        bound = bind_to_watcher(WatcherAgent)
        print(f"✅ {len(bound)} methods bound")
    except ImportError:
        print("⚠️  WatcherAgent not importable (run with PYTHONPATH=.)")

    # Test 3: Request directory
    print("[Test 3] watcher_requests/ directory... ", end="")
    requests_dir = _project_root() / "watcher_requests"
    if os.path.isdir(requests_dir):
        pending = glob.glob(os.path.join(requests_dir, "*.json"))
        pending = [f for f in pending if "archive" not in f]
        print(f"✅ exists ({len(pending)} pending)")
    else:
        print(f"⚠️  not found — creating")
        os.makedirs(requests_dir, exist_ok=True)
        print(f"         Created: {requests_dir}")

    # Test 4: Grammar resolution
    print("[Test 4] Grammar resolution... ", end="")
    grammar = _resolve_grammar_path("agent_decision")
    if grammar and os.path.exists(grammar):
        print(f"✅ {grammar}")
    else:
        print(f"⚠️  agent_decision.gbnf not found")

    # Test 5: Standalone functions are callable
    print("[Test 5] Function signatures... ", end="")
    required = [dispatch_selfplay, dispatch_learning_loop,
                process_chapter_13_request, _scan_watcher_requests]
    all_ok = all(callable(f) for f in required)
    print(f"✅ {len(required)} dispatch functions verified" if all_ok
          else "❌ Some functions missing")

    print("\n" + "=" * 60)
    print("Self-test complete")
    print("=" * 60)


if __name__ == "__main__":
    _standalone_cli()
