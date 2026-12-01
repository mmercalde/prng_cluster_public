"""[ITEM 6 LANE C] Step 0 switch a: `--regime-step0 off|on` (plan v4 section 4, F31).

A hook for the loop's regime route (lane A, agents/watcher_loop.py). It starts nothing by
itself: it only says which steps run and how Step 0 is forced.

`off` (default): the step list, force set and params come back unchanged.
`on`, regime route only (Chapter 13 action FULL_PIPELINE, steps [1..6]): Step 0 is put in
front ([0..6]) and is FORCED twice over, because two separate freshness checks would
otherwise skip it on a fresh prior artifact:
  1. WATCHER's own check (agents/watcher_agent.py run_step, F31): bypassed by putting 0 in
     `force_steps`;
  2. trse_step0.py's own check (trse_step0.py main, `if not args.force`): bypassed only by
     `--force`. WATCHER passes `force` only if agent_manifests/trse.json declares it in
     `default_params` (run_step drops undeclared keys). With the key absent the hook
     REFUSES rather than dispatch a Step 0 that would print "Context is fresh" and
     recompute nothing (fail closed). The manifest key is owner-landed
     (docs/drafts/item6_v1/lane_C/manifest_fragments/trse.json.fragment.json.txt).
Any other action (routine [6], learning loop [3,5,6]) is unchanged under `on`.

The regime route waits for item 7 (OWNER_RULING_no_manual_approval_20261130.txt item 1), so
in item 6 v1 this stays default off; only its plumbing and gates land.

`step0_snapshot` / `step0_handoff` give the loop the evidence that Step 0 really ran: the
context file's sha256 and `context_identity` before and after, for cycle.json.
"""

import hashlib
import json
import os
from typing import Any, Dict, Iterable, Mapping, Optional

REGIME_STEP0_OFF = "off"
REGIME_STEP0_ON = "on"
REGIME_STEP0_CHOICES = (REGIME_STEP0_OFF, REGIME_STEP0_ON)
REGIME_STEP0_DEFAULT = REGIME_STEP0_OFF
# chapter_13_triggers.TriggerAction.FULL_PIPELINE.value; equality is pinned by
# tests/test_step0_switches_item6c.py (C-A1), so it cannot drift silently
FULL_PIPELINE_ACTION = "full_pipeline"
STEP0_FORCE_PARAM = "force"          # trse_step0.py --force (WATCHER bool -> flag)


class RegimeStep0Error(RuntimeError):
    """The switch is on for a regime route but Step 0 cannot be forced to recompute."""


def add_regime_step0_argument(parser) -> None:
    """For lane A's --loop argparse (agents/watcher_agent.py)."""
    parser.add_argument(
        "--regime-step0", choices=list(REGIME_STEP0_CHOICES), default=REGIME_STEP0_DEFAULT,
        help="[ITEM 6 LANE C, Step 0 switch a] off (default): the regime route runs "
             "Steps 1-6 as Chapter 13 asks. on: it runs Step 0 first and forces it to "
             "recompute even when its last context looks fresh. Routine cycles are "
             "unchanged. Needs agent_manifests/trse.json default_params.force")


def validate_regime_step0(value: Any, where: str = "regime_step0") -> str:
    if value is None:
        return REGIME_STEP0_DEFAULT
    if isinstance(value, str) and value in REGIME_STEP0_CHOICES:
        return value
    raise RegimeStep0Error(f"{where}: regime_step0 must be 'off' or 'on', got {value!r}")


def _action_name(action: Any) -> Any:
    return getattr(action, "value", action)


def _trse_manifest_path(manifests_dir: str) -> str:
    from agents.watcher_agent import STEP_MANIFESTS      # no hardcoded file name
    return os.path.join(manifests_dir, STEP_MANIFESTS[0])


def step0_force_declared(manifests_dir: str) -> bool:
    """True when the Step 0 manifest declares `force` in default_params, so WATCHER's
    step-scoped merge lets `force: True` through and emits `--force`."""
    p = _trse_manifest_path(manifests_dir)
    with open(p) as f:
        m = json.load(f)
    return STEP0_FORCE_PARAM in (m.get("default_params") or {})


def plan_regime_steps(steps: Iterable[int], *, action: Any, regime_step0: Any,
                      manifests_dir: str) -> Dict[str, Any]:
    """The hook. Returns {"steps", "force_steps", "step_params", "record"}.

    off, or any action but FULL_PIPELINE: steps unchanged, force_steps empty, step_params
    empty, record {"regime_step0": <setting>, "applied": False, ...}.
    on + FULL_PIPELINE: 0 is put in front (once), force_steps {0}, step_params
    {0: {"force": True}}, after checking the Step 0 manifest declares `force`."""
    setting = validate_regime_step0(regime_step0, where="plan_regime_steps")
    steps = [int(s) for s in steps]
    out = {"steps": list(steps), "force_steps": set(), "step_params": {},
           "record": {"regime_step0": setting, "applied": False,
                      "action": _action_name(action)}}
    if setting == REGIME_STEP0_OFF:
        out["record"]["reason"] = "switch off"
        return out
    if _action_name(action) != FULL_PIPELINE_ACTION:
        out["record"]["reason"] = "not a regime route (action is not full_pipeline)"
        return out
    if not step0_force_declared(manifests_dir):
        raise RegimeStep0Error(
            f"--regime-step0 on: {_trse_manifest_path(manifests_dir)} default_params has no "
            f"'{STEP0_FORCE_PARAM}' key, so WATCHER cannot pass --force and trse_step0.py "
            f"would skip a fresh context without recomputing; refused (owner lands the key, "
            f"docs/drafts/item6_v1/lane_C/manifest_fragments/trse.json.fragment.json.txt)")
    if 0 not in steps:
        steps = [0] + steps
    out.update(steps=steps, force_steps={0},
               step_params={0: {STEP0_FORCE_PARAM: True}})
    out["record"].update(applied=True, reason="regime route, Step 0 forced",
                         force_steps=[0], step0_params={STEP0_FORCE_PARAM: True})
    return out


def _sha256(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def step0_snapshot(context_path: str) -> Dict[str, Any]:
    """The Step 0 context as it is now (call before Step 0 runs)."""
    ident = None
    sha = _sha256(context_path)
    if sha is not None:
        try:
            with open(context_path) as f:
                ident = json.load(f).get("context_identity")
        except Exception:                                   # recorded, never raised
            ident = None
    return {"path": os.path.abspath(context_path), "sha256": sha,
            "context_identity": ident}


def step0_handoff(before: Mapping[str, Any], context_path: str) -> Dict[str, Any]:
    """After Step 0: did it write a new context? `recomputed` is True only when the file
    changed AND its context_identity.generated_utc changed (a fresh-skip writes nothing).
    The loop records this in cycle.json and stops the regime route when it is False."""
    after = step0_snapshot(context_path)
    b_at = (before.get("context_identity") or {}).get("generated_utc")
    a_at = (after.get("context_identity") or {}).get("generated_utc")
    recomputed = (after["sha256"] is not None and after["sha256"] != before.get("sha256")
                  and a_at is not None and a_at != b_at)
    return {"before": dict(before), "after": after, "recomputed": bool(recomputed)}
