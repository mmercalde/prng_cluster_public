#!/usr/bin/env python3
"""step23_endpoints.py - Steps 2-3 read the Resolved Execution Set (Ch9 audit O-6).

Steps 2-3 (`run_scorer_meta_optimizer.sh`, `run_step3_full_scoring.sh`,
`ramdisk_preload.sh`, `scripts_coordinator.py`) used to read node addresses
straight from `distributed_config.json` / `ml_coordinator_config.json`, which
hold the bare-metal addresses by design (CLAUDE.md section 3). WATCHER and
Step 1 resolve the run's endpoints through `execution_set.resolve_execution_set`
(the rig profile join table `rig_profiles_config.json`). This module makes the
Step 2-3 scripts use that same resolver.

How the profile is selected (first that is set wins):
  1. an explicit `--rig-profile` argument (scripts_coordinator.py, this CLI);
  2. the environment variable `TFM_RIG_PROFILE`;
  3. [s42a] nothing set: `default`.
Values: `default` = the `default_profile` declared in rig_profiles_config.json
(what WATCHER and Step 1 resolve when no profile is passed to them, which is
always the case under WATCHER today); `baremetal` / `proxmox` = that profile;
`config` = the OPT-OUT: no set, the addresses written in the node config file
are used exactly as at 75dc413 (for the baseline-identity gates and a deliberate
hand run against the raw config).

[s42a] DEFAULT FOLLOW (owner ruling 2026-12-02 07:19, "# 1 yes.",
logs/e2e_session/OWNER_RULING_step23_default_follow_20261202.txt): with no
variable and no flag, Steps 2-3 resolve the map's default_profile, as WATCHER
and Step 1 do. If the map or the resolver (execution_set.py) is missing or
invalid, this is an ERROR (Step23EndpointError, CLI exit 2); there is no silent
fall back to the config addresses. Only the explicit `config` value gives those.

Under WATCHER, [s42a] WATCHER hands down the NAME of its frozen set's profile
(e.g. `proxmox`) to the Step 2 and Step 3 children as TFM_RIG_PROFILE
(agents/watcher_agent.py `_run_step_streaming`), so a child resolves the same
profile WATCHER froze even if the map's default_profile is edited after the
freeze. [s45f H1] WATCHER also hands down TFM_RIG_SET_ID, the frozen set's id
(`handdown_set_id`), and every resolve here refuses a set whose id differs, so an
endpoint edited after the freeze stops Steps 2-3 instead of reaching the new address.
With no TFM_RIG_SET_ID (a hand run) nothing is compared. `--params` cannot carry it: `rig_profile` is not declared in any step
manifest, and WATCHER drops undeclared keys (`agents/watcher_agent.py:2210-2216`).

distributed_config.json is READ ONLY here. Its addresses are never rewritten
on disk.

CLI (for the shell scripts):
  python3 step23_endpoints.py hosts         # every node, re-pointed
  python3 step23_endpoints.py remote-hosts  # every non-localhost node, re-pointed
  python3 step23_endpoints.py map           # "<config hostname> <endpoint>" per node
  python3 step23_endpoints.py describe      # one line: profile and endpoints, or "none"
  python3 step23_endpoints.py profile       # [s38f W4] the RESOLVED profile name; [s42a] "config" for the opt-out
  options: --config PATH (node list; default distributed_config.json)
           --fleet-config PATH (what the resolver cross-checks; default distributed_config.json)
           --rig-profile P (overrides TFM_RIG_PROFILE)
Exit 2 on an unresolvable set (fail closed: a run that cannot resolve its set
does not fall back to the bare-metal addresses).
"""

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger("step23_endpoints")

ENV_VAR = "TFM_RIG_PROFILE"
# [s45f H1] the frozen set's id, handed down by WATCHER beside the profile name
SET_ID_ENV_VAR = "TFM_RIG_SET_ID"
DEFAULT_TOKEN = "default"
# [s42a] the one explicit opt-out: no set, the node config's own addresses (HEAD
# 75dc413 behaviour). scripts_coordinator.py and the shell scripts test for this
# exact string without importing this module (so they run without it beside them).
CONFIG_TOKEN = "config"
LOCALHOST_NAMES = ("localhost", "127.0.0.1")


class Step23EndpointError(RuntimeError):
    """A profile was asked for and the set could not be resolved."""


def requested_profile(cli_value: Optional[str] = None,
                      env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The profile request, or None for the opt-out (config addresses).

    [s42a] CLI beats env beats DEFAULT_TOKEN: with nothing set the map's
    default_profile is followed. Only CONFIG_TOKEN returns None. Validation of
    a profile name is the resolver's (unknown = ExecutionSetError there).
    """
    v = str(cli_value).strip() if cli_value is not None else ""
    if not v:
        env = os.environ if env is None else env
        v = str(env.get(ENV_VAR, "") or "").strip()
    if not v:
        return DEFAULT_TOKEN
    return None if v == CONFIG_TOKEN else v


def handdown_set_id(resolved) -> str:
    """[s45f H1] The id WATCHER hands down and Steps 2-3 compare: `set_id()` of the
    set as Steps 2-3 resolve it. Steps 2-3 always resolve backend `legacy` with no
    admission count, while WATCHER's frozen set carries Step 1's backend and admission
    (`agents/watcher_agent.py` `_ensure_execution_set`), which are in `set_id` but
    choose no address. So those three fields are put to the Steps 2-3 values and every
    other deciding field (profile, nodes, endpoints, config hostnames, users, GPUs,
    partial, resolver version) is compared as is. For a legacy WATCHER run with no
    admission count this equals the frozen set's own `set_id()`."""
    import dataclasses
    return dataclasses.replace(resolved, backend="legacy", admission_count=None,
                               requested_admission_count=None).set_id()


def _check_handed_down_set(resolved, *, consumer: str, request: str) -> None:
    """[s45f H1] a set_id handed down by WATCHER must equal the set resolved here."""
    want = str(os.environ.get(SET_ID_ENV_VAR, "") or "").strip()
    if not want:
        return                                   # hand run: nothing handed down
    got = handdown_set_id(resolved)
    if got != want:
        raise Step23EndpointError(
            f"{consumer}: the rig set resolved here ({resolved.describe()}; Steps 2-3 id "
            f"{got[:12]}) differs from the set WATCHER froze and handed down "
            f"({SET_ID_ENV_VAR}={want[:12]}, {ENV_VAR}={request!r}). The rig map or the node "
            f"config changed after the freeze. Refused: Steps 2-3 run only on WATCHER's set")


def resolve_for_steps23(request: str, *, consumer: str,
                        fleet_config_path: Optional[str] = None,
                        profile_map_path: Optional[str] = None,
                        provisioning_manifest_path: Optional[str] = None,
                        repo_root: Optional[str] = None):
    """Resolve the full set with the same resolver WATCHER and Step 1 call.

    The full declared fleet is resolved (no declared_nodes): WATCHER never
    declares a partial set for Steps 1-6 (`execution_set_nodes` is not a
    declared Step 1 manifest key). Backend `legacy`: Steps 2-3 dispatch over
    ssh through scripts_coordinator.py. The backend changes `set_id`, not the
    nodes or endpoints.
    """
    try:
        from execution_set import ExecutionSetError, resolve_execution_set
    except Exception as e:       # [s45f R1] any import failure, not only ImportError
        # [s42a] the resolver is missing: an ERROR, never a fall back to the config
        raise Step23EndpointError(
            f"{consumer}: the resolver execution_set.py cannot be imported ({e}); "
            f"Steps 2-3 follow rig_profiles_config.json through it. Set "
            f"{ENV_VAR}={CONFIG_TOKEN} only to use the config's own addresses on purpose") from e
    try:
        resolved = resolve_execution_set(
            backend="legacy",
            invoked_by=f"step23:{consumer}",
            rig_profile=None if request == DEFAULT_TOKEN else request,
            config_path=fleet_config_path,
            profile_map_path=profile_map_path,
            provisioning_manifest_path=provisioning_manifest_path,
            repo_root=repo_root,
        )
    except ExecutionSetError as e:
        raise Step23EndpointError(f"{consumer}: execution set not resolved "
                                  f"({ENV_VAR}/--rig-profile = {request!r}; unset = "
                                  f"{DEFAULT_TOKEN!r}): {e}") from e
    except Exception as e:       # [s45f R1] a broken resolver: still one ERROR, rc 2
        raise Step23EndpointError(f"{consumer}: the resolver execution_set.py failed "
                                  f"({type(e).__name__}: {e})") from e
    _check_handed_down_set(resolved, consumer=consumer, request=request)   # [s45f H1]
    return resolved


def repoint(node_dicts: Sequence[Dict[str, Any]], resolved, *,
            consumer: str) -> List[Tuple[Dict[str, Any], str]]:
    """(re-pointed node dict, its config hostname) for each node in the set.

    resolved=None: the list is returned untouched (no set, legacy addresses).
    Otherwise the set is frozen for this process (`freeze_execution_set`;
    re-freezing the identical set is a no-op) and the nodes go through
    `execution_set.filter_config_nodes`, the consumer helper coordinator.py,
    the PWC and the WATCHER preflight already use: nodes outside the set are
    dropped, `hostname` becomes the profile endpoint. The config hostname is
    kept beside each node so callers still recognise it (ROCm detection).
    """
    if resolved is None:
        return [(dict(n), str(n.get("hostname", ""))) for n in node_dicts]
    try:                         # [s45f R1] any resolver failure is Step23EndpointError
        from execution_set import filter_config_nodes, freeze_execution_set
        freeze_execution_set(resolved)
        nodes = filter_config_nodes(node_dicts, consumer=consumer)
    except Exception as e:
        raise Step23EndpointError(f"{consumer}: {type(e).__name__}: {e}") from e
    _warn_dropped(node_dicts, resolved, consumer=consumer)
    cfg_of = {rn.endpoint: rn.config_hostname for rn in resolved.nodes}
    return [(d, cfg_of.get(str(d.get("hostname", "")), str(d.get("hostname", ""))))
            for d in nodes]


def dropped_config_nodes(node_dicts: Sequence[Dict[str, Any]], resolved) -> List[str]:
    """[s38f W7] config hostnames that filter_config_nodes drops: in the node
    list, not in the resolved set (the same test, execution_set.py:906-913)."""
    in_set = {rn.config_hostname for rn in resolved.nodes}
    return [str(n.get("hostname", "")) or "<unnamed>" for n in node_dicts
            if str(n.get("hostname", "")) not in in_set]


def _warn_dropped(node_dicts, resolved, *, consumer: str) -> None:
    """[s38f W7] execution_set.filter_config_nodes logs each drop at INFO
    (shared with Step 1; not changed here). Steps 2-3 say it at WARNING, once,
    so a rig in the config but not in the profile map is visible."""
    dropped = dropped_config_nodes(node_dicts, resolved)
    if dropped:
        logger.warning("%s: %d config node(s) not in the resolved execution set "
                       "(profile=%s), given no Step 2-3 work: %s", consumer, len(dropped),
                       resolved.rig_profile, ", ".join(dropped))


def _load_nodes(path: str) -> List[Dict[str, Any]]:
    with open(path) as f:
        return list(json.load(f).get("nodes", []))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["hosts", "remote-hosts", "map", "describe", "profile"])
    ap.add_argument("--config", default="distributed_config.json")
    ap.add_argument("--fleet-config", default="distributed_config.json")
    ap.add_argument("--rig-profile", default=None)
    ap.add_argument("--profile-map", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--provisioning-manifest", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    req = requested_profile(a.rig_profile)
    try:
        resolved = None
        if req is not None:
            resolved = resolve_for_steps23(
                req, consumer=f"step23_endpoints {a.what}",
                fleet_config_path=os.path.abspath(a.fleet_config),
                profile_map_path=a.profile_map,
                provisioning_manifest_path=a.provisioning_manifest)
            # [s45f M1] no repo_root: the map (and provisioning manifest) are read next
            # to the imported execution_set.py, the rule WATCHER (_ensure_execution_set)
            # and Step 1 (window_optimizer.py) use, and scripts_coordinator.py too.
        elif os.environ.get(SET_ID_ENV_VAR, "").strip():
            # [s45f H1] WATCHER handed a set down: the opt-out cannot leave it
            raise Step23EndpointError(
                f"step23_endpoints {a.what}: {ENV_VAR}={CONFIG_TOKEN} with {SET_ID_ENV_VAR} "
                f"handed down by WATCHER; the config addresses are not WATCHER's set")
        pairs = repoint(_load_nodes(a.config), resolved,
                        consumer=f"step23_endpoints {a.what}")
    except (Step23EndpointError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    if a.what == "profile":
        # [s38f W4] the shell scripts export this name, so every later consumer in
        # the run (and its children) resolves the same profile even if the map's
        # default_profile changes mid-run.
        # [s42a] the opt-out prints its own token, so a caller can export it as is
        print(CONFIG_TOKEN if resolved is None else resolved.rig_profile)
        return 0
    if a.what == "describe":
        if resolved is None:
            print(f"none ({ENV_VAR}={CONFIG_TOKEN}: addresses from {a.config})")
        else:
            print(f"profile={resolved.rig_profile} endpoints="
                  + ",".join(f"{cfg}->{d['hostname']}" for d, cfg in pairs))
        return 0
    for d, cfg in pairs:
        if a.what == "hosts":
            print(d["hostname"])
        elif a.what == "remote-hosts":
            if cfg not in LOCALHOST_NAMES:
                print(d["hostname"])
        else:
            print(f"{cfg} {d['hostname']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
