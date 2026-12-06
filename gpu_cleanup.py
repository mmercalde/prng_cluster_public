#!/usr/bin/env python3
"""
GPU Cleanup Module
==================
Version: 1.1.0
Date: January 24, 2026 (1.1.0: December 5, 2026)
Team Beta Approved: Item C (Conditional - bugs fixed)

Changes in v1.1.0 (run-1 fix list row R1-3, 2026-12-05):
- cleanup_all_nodes() no longer reads node addresses straight from
  distributed_config.json (bare-metal by design, CLAUDE.md section 3). It uses
  the run's frozen execution set (execution_set.filter_config_nodes, the helper
  PreflightChecker and coordinator.py use), or, with no set frozen, the same
  resolver Steps 2-3 use (step23_endpoints; TFM_RIG_PROFILE / --rig-profile;
  `config` is the explicit opt-out to the config addresses).
- Each node now reports status CLEANED, UNAVAILABLE (not reached: ssh exit 255,
  timeout, ssh not runnable) or FAILED (reached, cleanup command failed). An
  unreachable node is never counted as cleaned. Results carry nodes_cleaned
  (the key WATCHER logs), nodes_unavailable, nodes_failed and an overall status.
- Still non-blocking: "success" stays True (Team Beta Item C).

Changes in v1.0.1:
- Use bash -lc for SSH commands (safer venv activation)
- Hardened GPU count parsing
- Explicit: Cleanup failures are WARNINGS, never block the run

Purpose: Clean up GPU state after job batches to prevent:
- HIP context accumulation
- SMU polling issues
- Memory fragmentation

Design Notes (Team Beta approved):
- Cleanup failures → warnings, never fail the run
- No forced resets by default (conservative)
- Only touches caches + temp files

Integration with scripts_coordinator.py:
    from gpu_cleanup import post_batch_cleanup
    
    # After batch completes:
    post_batch_cleanup(nodes=["192.168.3.120", "192.168.3.154"])

Standalone Usage:
    python3 gpu_cleanup.py --all
    python3 gpu_cleanup.py --node 192.168.3.120
"""

import json
import subprocess
import logging
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

# ════════════════════════════════════════════════════════════════════════════════
# CONFIGURATION CONSTANTS (Team Beta: tunable timeouts)
# ════════════════════════════════════════════════════════════════════════════════

SSH_TIMEOUT_SECONDS = 5
CLEANUP_TIMEOUT_SECONDS = 30
RESET_TIMEOUT_SECONDS = 60
GPU_CHECK_TIMEOUT_SECONDS = 15

# [R1-3] per-node and overall outcomes
CLEANUP_CLEANED = "CLEANED"
CLEANUP_UNAVAILABLE = "UNAVAILABLE"   # the node was not reached — NOT cleaned
CLEANUP_FAILED = "FAILED"             # reached; the cleanup command failed
CLEANUP_PASS = "PASS"                 # overall: every node cleaned
CLEANUP_NOTHING = "NO_NODES"          # overall: the resolved set has no remote node

# ssh(1) exits 255 when it could not connect or authenticate.
SSH_CONNECT_FAILURE_RC = 255


def _classify_cleanup_rc(rc: int) -> str:
    """CLEANED for 0; UNAVAILABLE for ssh's own failure code; FAILED otherwise."""
    if rc == 0:
        return CLEANUP_CLEANED
    if rc == SSH_CONNECT_FAILURE_RC:
        return CLEANUP_UNAVAILABLE
    return CLEANUP_FAILED


class CleanupNodeResolutionError(RuntimeError):
    """The run's cleanup nodes could not be resolved; nothing was contacted."""


def resolve_cleanup_nodes(config_file: str = "distributed_config.json",
                          rig_profile: Optional[str] = None):
    """[R1-3] The remote endpoints to clean, and where they came from.

    Returns (hostnames, source). Raises CleanupNodeResolutionError — never falls
    back to the config's bare-metal addresses on an error.

    1. A set is frozen in this process (every WATCHER run: run_step freezes it
       before preflight, agents/watcher_agent.py:2112): the config node list goes
       through execution_set.filter_config_nodes — the one helper PreflightChecker
       (_parse_nodes), coordinator.py and the PWC use. Nodes outside the set are
       dropped; each address becomes the set's profile endpoint.
    2. No set frozen (a hand run of this CLI): the profile is chosen the way
       Steps 2-3 choose it (step23_endpoints.requested_profile: --rig-profile,
       then TFM_RIG_PROFILE, then the map's default) and resolved with the same
       resolver (step23_endpoints.resolve_for_steps23). The set is NOT frozen
       here; the endpoints are read from it the way filter_config_nodes reads
       them (config hostname -> endpoint, nodes outside the set dropped).
    3. The explicit opt-out `config` (TFM_RIG_PROFILE=config or
       --rig-profile config): the config's own addresses, on purpose.
    """
    try:
        with open(config_file) as f:
            cfg_nodes = list(json.load(f).get("nodes", []))
    except Exception as e:
        raise CleanupNodeResolutionError(f"node config {config_file} unreadable: {e}")

    def _remote(hosts):
        return [h for h in hosts if h and h not in ("localhost", "127.0.0.1")]

    try:
        from execution_set import active_execution_set, filter_config_nodes
    except Exception as e:
        active_execution_set = None
        import_error = e
    else:
        import_error = None

    if active_execution_set is not None:
        s = active_execution_set()
        if s is not None:
            try:
                nodes = filter_config_nodes(cfg_nodes, consumer="gpu_cleanup")
            except Exception as e:
                raise CleanupNodeResolutionError(f"execution set filter failed: {e}")
            return (_remote([str(n.get("hostname", "")) for n in nodes]),
                    f"execution_set:{s.set_id()[:12]}:{s.rig_profile}")

    try:
        import step23_endpoints as s23
    except Exception as e:
        raise CleanupNodeResolutionError(
            f"step23_endpoints cannot be imported ({e}); set TFM_RIG_PROFILE=config "
            f"to clean the config addresses on purpose")
    request = s23.requested_profile(rig_profile)
    if request is None:                        # the explicit `config` opt-out
        return (_remote([str(n.get("hostname", "")) for n in cfg_nodes]),
                "config_opt_out")
    if import_error is not None:
        raise CleanupNodeResolutionError(f"execution_set cannot be imported: {import_error}")
    try:
        resolved = s23.resolve_for_steps23(request, consumer="gpu_cleanup",
                                           fleet_config_path=config_file)
    except Exception as e:
        raise CleanupNodeResolutionError(str(e))
    by_cfg = {rn.config_hostname: rn for rn in resolved.nodes}
    hosts = [by_cfg[str(n.get("hostname", ""))].endpoint for n in cfg_nodes
             if str(n.get("hostname", "")) in by_cfg
             and not by_cfg[str(n.get("hostname", ""))].local]
    return _remote(hosts), f"resolved:{resolved.set_id()[:12]}:{resolved.rig_profile}"


def cleanup_single_node(hostname: str, timeout: int = CLEANUP_TIMEOUT_SECONDS) -> Dict:
    """
    Run GPU cleanup on a single remote node.
    
    Actions performed:
    1. Clear HIP cache files
    2. Clear ROCm temp files
    3. Sync filesystem
    
    Note: Cleanup failures are WARNINGS, not errors.
    """
    result = {
        "hostname": hostname,
        "success": False,
        "status": CLEANUP_UNAVAILABLE,   # [R1-3] until a reply proves otherwise
        "actions": [],
        "errors": []
    }
    
    # Conservative cleanup - no clock resets by default
    cleanup_commands = [
        "rm -rf ~/.cache/hip_* 2>/dev/null || true",
        "rm -rf /tmp/rocm_* 2>/dev/null || true",
        "sync"
    ]
    
    combined_cmd = " && ".join(cleanup_commands)
    
    try:
        # Team Beta FIX: Use bash -lc for safe venv activation
        cmd = [
            "ssh", "-o", f"ConnectTimeout={SSH_TIMEOUT_SECONDS}", "-o", "BatchMode=yes",
            hostname,
            "bash", "-lc",
            f"source ~/rocm_env/bin/activate 2>/dev/null; {combined_cmd}"
        ]
        
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
        result["status"] = _classify_cleanup_rc(proc.returncode)
        
        if result["status"] == CLEANUP_CLEANED:
            result["success"] = True
            result["actions"] = ["hip_cache_clear", "rocm_temp_clear", "sync"]
            logger.debug(f"[CLEANUP] {hostname}: ✅ Completed")
        else:
            # Cleanup failures are warnings, not fatal errors
            result["errors"].append(f"Exit code {proc.returncode}")
            stderr = proc.stderr.decode(errors="replace").strip()
            if stderr:
                result["errors"].append(stderr[:200])  # Truncate long errors
            logger.warning(f"[CLEANUP] {hostname}: ⚠️ {result['status']} "
                           f"rc={proc.returncode}")
            
    except subprocess.TimeoutExpired:
        result["errors"].append("Timeout")
        logger.warning(f"[CLEANUP] {hostname}: ⚠️ {CLEANUP_UNAVAILABLE} (timeout)")
    except Exception as e:
        result["errors"].append(str(e))
        logger.warning(f"[CLEANUP] {hostname}: ⚠️ {CLEANUP_UNAVAILABLE} ({e})")
    
    return result


def cleanup_all_nodes(
    nodes: Optional[List[str]] = None,
    config_file: str = "distributed_config.json",
    rig_profile: Optional[str] = None,
) -> Dict:
    """
    Run GPU cleanup on all remote nodes.
    
    Args:
        nodes: List of hostnames. If None, the run's nodes are resolved by
               resolve_cleanup_nodes() (frozen execution set / rig profile).
        config_file: Path to distributed_config.json
        rig_profile: Only used when no execution set is frozen (see
               resolve_cleanup_nodes); `config` = the config's own addresses.
        
    Returns:
        Dict: success (always True: non-blocking), status (PASS / UNAVAILABLE /
        FAILED / NO_NODES), nodes {host: per-node result}, nodes_cleaned,
        nodes_unavailable, nodes_failed, node_source.
        
    Note: Cleanup failures are informational only and never block the run,
          but an unreachable node is reported UNAVAILABLE, never as cleaned.
    """
    node_source = "explicit"
    if nodes is None:
        try:
            nodes, node_source = resolve_cleanup_nodes(config_file, rig_profile)
        except CleanupNodeResolutionError as e:
            logger.warning(f"[CLEANUP] {CLEANUP_UNAVAILABLE}: cleanup nodes not resolved, "
                           f"no node contacted: {e}")
            return {"success": True, "status": CLEANUP_UNAVAILABLE, "error": str(e),
                    "nodes": {}, "nodes_cleaned": 0, "nodes_unavailable": [],
                    "nodes_failed": [], "node_source": None}
    
    if not nodes:
        logger.info("[CLEANUP] No remote nodes to clean")
        return {"success": True, "status": CLEANUP_NOTHING, "nodes": {},
                "nodes_cleaned": 0, "nodes_unavailable": [], "nodes_failed": [],
                "node_source": node_source}
    
    logger.info(f"[CLEANUP] Cleaning {len(nodes)} nodes ({node_source})...")
    
    results = {"success": True, "nodes": {}, "node_source": node_source}
    
    for hostname in nodes:
        node_result = cleanup_single_node(hostname)
        results["nodes"][hostname] = node_result
        # Note: We don't set success=False even if node cleanup fails
        # Cleanup failures are warnings, never blockers
    
    by_status = {st: [h for h, r in results["nodes"].items() if r.get("status") == st]
                 for st in (CLEANUP_CLEANED, CLEANUP_UNAVAILABLE, CLEANUP_FAILED)}
    results["nodes_cleaned"] = len(by_status[CLEANUP_CLEANED])
    results["nodes_unavailable"] = by_status[CLEANUP_UNAVAILABLE]
    results["nodes_failed"] = by_status[CLEANUP_FAILED]
    if results["nodes_unavailable"]:
        results["status"] = CLEANUP_UNAVAILABLE
    elif results["nodes_failed"]:
        results["status"] = CLEANUP_FAILED
    else:
        results["status"] = CLEANUP_PASS
    logger.info(f"[CLEANUP] Complete: {results['nodes_cleaned']}/{len(nodes)} nodes cleaned")
    if results["nodes_unavailable"]:
        logger.warning(f"[CLEANUP] {CLEANUP_UNAVAILABLE} (not reached, NOT cleaned): "
                       f"{results['nodes_unavailable']}")
    if results["nodes_failed"]:
        logger.warning(f"[CLEANUP] {CLEANUP_FAILED} (reached, cleanup command failed): "
                       f"{results['nodes_failed']}")
    
    return results


def cleanup_with_gpu_reset(hostname: str, timeout: int = RESET_TIMEOUT_SECONDS) -> Dict:
    """
    More aggressive cleanup including GPU clock reset.
    
    Use sparingly - clock reset can take time and may disrupt running jobs.
    """
    result = {
        "hostname": hostname,
        "success": False,
        "actions": [],
        "errors": []
    }
    
    commands = [
        "rm -rf ~/.cache/hip_* 2>/dev/null || true",
        "rm -rf /tmp/rocm_* 2>/dev/null || true",
        "rocm-smi --resetclocks 2>/dev/null || true",
        "sync",
        "sleep 2"
    ]
    
    combined_cmd = " && ".join(commands)
    
    try:
        # Team Beta FIX: Use bash -lc for safe venv activation
        cmd = [
            "ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes",
            hostname,
            "bash", "-lc",
            f"source ~/rocm_env/bin/activate && {combined_cmd}"
        ]
        
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
        
        if proc.returncode == 0:
            result["success"] = True
            result["actions"] = ["hip_cache_clear", "rocm_temp_clear", "clock_reset", "sync"]
            logger.info(f"[CLEANUP+RESET] {hostname}: ✅ Completed")
        else:
            result["errors"].append(f"Exit code {proc.returncode}")
            logger.warning(f"[CLEANUP+RESET] {hostname}: ⚠️ rc={proc.returncode}")
            
    except subprocess.TimeoutExpired:
        result["errors"].append("Timeout (clock reset may be slow)")
        logger.warning(f"[CLEANUP+RESET] {hostname}: ⚠️ Timeout")
    except Exception as e:
        result["errors"].append(str(e))
        logger.warning(f"[CLEANUP+RESET] {hostname}: ⚠️ {e}")
    
    return result


def verify_gpu_health_after_cleanup(hostname: str) -> Dict:
    """Verify GPUs are healthy after cleanup.

    [s109f F-3, 2026-12-05] Uses the preflight GPU probe (preflight_check
    _build_gpu_probe_script / _parse_gpu_probe), not its own
    `rocm-smi ... 2>/dev/null | grep -c ... || echo 0` under `bash -lc`. That
    form is the one measured on 2026-08-09 as reporting 0/8 on healthy CTs:
    rocm-smi is on PATH only from ~/.bashrc past its non-interactive guard, and
    `|| echo 0` turned "could not look" into a count of zero
    (preflight_check.py, block above _build_gpu_probe_script).

    `status` is one of OK / UNAVAILABLE / ERROR (preflight_check.GPU_PROBE_*).
    `gpu_count` is a number only when status is OK; otherwise None, never 0.
    `healthy` is True only for OK with at least one GPU. Still advisory:
    nothing here blocks (Team Beta Item C)."""
    from preflight_check import (GPU_PROBE_ERROR, GPU_PROBE_OK, GPU_PROBE_UNAVAILABLE,
                                 _build_gpu_probe_script, _parse_gpu_probe)
    result = {
        "hostname": hostname,
        "healthy": False,
        "status": GPU_PROBE_UNAVAILABLE,   # until a probe reply says otherwise
        "gpu_count": None,
        "reason": None,
        "errors": []
    }

    try:
        cmd = [
            "ssh", "-o", f"ConnectTimeout={SSH_TIMEOUT_SECONDS}", "-o", "BatchMode=yes",
            hostname,
            _build_gpu_probe_script(),     # ONE argument, parsed once by the remote shell
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=GPU_CHECK_TIMEOUT_SECONDS)
        stderr = proc.stderr.decode(errors="replace").strip()
        if proc.returncode != 0:
            result["reason"] = f"ssh_exit_{proc.returncode}"
            result["errors"].append(f"GPU probe not run on {hostname}: ssh exit "
                                    f"{proc.returncode}{': ' + stderr if stderr else ''}")
            return result
        parsed = _parse_gpu_probe(proc.stdout.decode(errors="replace"))
        result["status"] = parsed["status"]
        result["reason"] = parsed["reason"]
        if parsed["status"] == GPU_PROBE_OK:
            result["gpu_count"] = parsed["gpu_count"]
            result["healthy"] = parsed["gpu_count"] > 0
        else:
            result["errors"].append(f"GPU probe {parsed['status']} on {hostname}: "
                                    f"{parsed['reason']}{': ' + stderr if stderr else ''}")
    except subprocess.TimeoutExpired:
        result["reason"] = "timeout"
        result["errors"].append(f"GPU probe timed out on {hostname}")
    except Exception as e:      # ssh would not start, etc.: status stays as it was (not OK)
        result["healthy"] = False
        result["reason"] = result["reason"] or f"exception:{type(e).__name__}"
        result["errors"].append(str(e))

    return result


def _health_text(health: Dict) -> str:
    """[s109f F-3] '8 GPUs' only for an observed count; otherwise the status and reason."""
    if health.get("status") == "OK" and health.get("gpu_count") is not None:
        return f"{health['gpu_count']} GPUs"
    return f"{health.get('status')} ({health.get('reason')})"


# ════════════════════════════════════════════════════════════════════════════════
# Integration helper for scripts_coordinator.py
# ════════════════════════════════════════════════════════════════════════════════

def post_batch_cleanup(nodes: List[str], verify: bool = False) -> bool:
    """
    Convenience function for scripts_coordinator.py integration.
    
    Call after a batch of jobs completes:
    
        from gpu_cleanup import post_batch_cleanup
        
        # After batch:
        post_batch_cleanup(["192.168.3.120", "192.168.3.154"])
    
    Args:
        nodes: List of node hostnames
        verify: If True, verify GPU health after cleanup
        
    Returns:
        True always - cleanup failures are warnings, never blockers
    """
    results = cleanup_all_nodes(nodes=nodes)
    
    if verify:
        logger.info("[CLEANUP] Verifying GPU health...")
        for hostname in nodes:
            health = verify_gpu_health_after_cleanup(hostname)
            if not health["healthy"]:
                logger.warning(f"[CLEANUP] {hostname}: GPU health check found issues "
                               f"(non-blocking): {_health_text(health)}")
    
    # Always return True - cleanup failures never block the pipeline
    return True


# ════════════════════════════════════════════════════════════════════════════════
# CLI Interface
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="GPU cleanup for remote nodes")
    parser.add_argument("--all", action="store_true", help="Clean all nodes from config")
    parser.add_argument("--node", type=str, help="Clean specific node")
    parser.add_argument("--reset", action="store_true", help="Include GPU clock reset (slower)")
    parser.add_argument("--verify", action="store_true", help="Verify GPU health after cleanup")
    parser.add_argument("--config", default="distributed_config.json")
    parser.add_argument("--rig-profile", default=None,
                        help="baremetal | proxmox | default | config (opt-out: the "
                             "config's own addresses). Unset: TFM_RIG_PROFILE, then default")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )
    
    if args.node:
        # Single node
        if args.reset:
            result = cleanup_with_gpu_reset(args.node)
        else:
            result = cleanup_single_node(args.node)
        
        if args.verify:
            health = verify_gpu_health_after_cleanup(args.node)
            result["health_check"] = health
        
        print(f"\nResult: {'✅ Success' if result['success'] else '⚠️ Issues (non-blocking)'}")
        print(f"Actions: {result.get('actions', [])}")
        if result.get("errors"):
            print(f"Warnings: {result['errors']}")
            
    elif args.all:
        # All nodes
        results = cleanup_all_nodes(config_file=args.config, rig_profile=args.rig_profile)
        
        print(f"\nCleanup Complete: {results.get('status')} "
              f"(nodes from {results.get('node_source')})")
        if results.get("error"):
            print(f"  ⚠️ {results['error']}")
        for hostname, r in results.get("nodes", {}).items():
            status = "✅" if r["success"] else "⚠️"
            print(f"  {status} {hostname}: {r.get('status')}")
            
        if args.verify:
            print("\nGPU Health Check:")
            nodes = list(results.get("nodes", {}))
            for hostname in nodes:
                health = verify_gpu_health_after_cleanup(hostname)
                status = "✅" if health["healthy"] else "⚠️"
                print(f"  {status} {hostname}: {_health_text(health)}")   # [s109f F-3]
    else:
        parser.print_help()
