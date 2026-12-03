#!/bin/bash
# ============================================================================
# ramdisk_preload.sh - Unified Ramdisk Infrastructure for Distributed Steps
# ============================================================================
# Version: 2.1.0 (Team Beta Approved)
# 
# Changes from v2.0.0:
#   - FIX: Only create .ready sentinel if files were actually copied
#   - FIX: Fail loudly if source files don't exist
#   - ADD: Count verification before marking complete
#
# Usage:
#   export RAMDISK_STEP_ID=3
#   source ramdisk_preload.sh
#   preload_ramdisk file1.npz file2.json file3.json
#
# Team Beta Requirements: A1 (per-step dirs), A2 (cached nodes), A3 (non-fatal), B1 (headroom)
# ============================================================================

RAMDISK_BASE="/dev/shm/prng"
RAMDISK_STEP_ID="${RAMDISK_STEP_ID:-unknown}"
RAMDISK_DIR="${RAMDISK_BASE}/step${RAMDISK_STEP_ID}"
RAMDISK_SENTINEL="${RAMDISK_DIR}/.ready"

# [s57f W-1a] the opt-out cannot leave a set WATCHER handed down (TFM_RIG_SET_ID): refused here,
# at source time, before any ssh, scp or rm; same message and rc as scripts_coordinator.py.
_RAMDISK_SET_ID="${TFM_RIG_SET_ID:-}"   # set -u safe (Step 2 sources this under set -u): unset = no id
if [ "${TFM_RIG_PROFILE:-}" = "config" ] && [ -n "${_RAMDISK_SET_ID//[[:space:]]/}" ]; then
    echo "ERROR: TFM_RIG_PROFILE=config (or --rig-profile config) with TFM_RIG_SET_ID handed down by WATCHER; the --config addresses are not WATCHER's set. Refused." >&2
    return 2 2>/dev/null || exit 2
fi

# A2: Cache node list - resolve ONCE at source time
# [s43r N1] cached as the plain string _RAMDISK_NODE_LIST (bash does not export arrays, so a
# child shell saw the flag and no list); flag set but list empty = resolve again.
# [s50c C1] the cached list is keyed on TFM_RIG_PROFILE and TFM_RIG_SET_ID; a list inherited under
# another key (or with no key) is dropped here and resolved again for this shell's profile.
_RAMDISK_KEY="${TFM_RIG_PROFILE:-}|${TFM_RIG_SET_ID:-}"
[ "${_RAMDISK_NODES_KEY-<none>}" = "$_RAMDISK_KEY" ] || _RAMDISK_NODE_LIST=""
if { [ -z "${_RAMDISK_NODES_CACHED:-}" ] || [ -z "${_RAMDISK_NODE_LIST:-}" ]; } && [ "${TFM_RIG_PROFILE:-}" != "config" ]; then
    # [s36a O-6] node addresses from the Resolved Execution Set (step23_endpoints.py, the
    # resolver WATCHER and Step 1 use). [s42a] DEFAULT FOLLOW: TFM_RIG_PROFILE unset = the
    # map's default_profile; only TFM_RIG_PROFILE=config takes the old snippet below (config
    # addresses). A set that cannot be resolved stops the caller; it does not fall back.
    if ! _RAMDISK_RESOLVED=$(python3 step23_endpoints.py hosts --config distributed_config.json); then
        echo "[ERROR] ramdisk_preload: node endpoints not resolved (TFM_RIG_PROFILE='${TFM_RIG_PROFILE:-}', unset = default; TFM_RIG_PROFILE=config = config addresses)"
        return 1 2>/dev/null || exit 1
    fi
    _RAMDISK_CLUSTER_NODES=(${_RAMDISK_RESOLVED})
    export _RAMDISK_NODES_CACHED=1
    export _RAMDISK_NODE_LIST="${_RAMDISK_CLUSTER_NODES[*]}"
    export _RAMDISK_NODES_KEY="$_RAMDISK_KEY"           # [s50c C1]
elif [ -z "${_RAMDISK_NODES_CACHED:-}" ] || [ -z "${_RAMDISK_NODE_LIST:-}" ]; then
    _RAMDISK_CLUSTER_NODES=($(python3 -c "
import json
try:
    with open('distributed_config.json') as f:
        cfg = json.load(f)
    for node in cfg['nodes']:
        print(node['hostname'])
except:
    print('localhost')
" 2>/dev/null))
    export _RAMDISK_NODES_CACHED=1
    export _RAMDISK_NODE_LIST="${_RAMDISK_CLUSTER_NODES[*]}"
    export _RAMDISK_NODES_KEY="$_RAMDISK_KEY"           # [s50c C1]
fi
CLUSTER_NODES=(${_RAMDISK_NODE_LIST})

# B1: Pre-flight headroom check
check_ramdisk_headroom() {
    local node="$1"
    local usage
    if [ "$node" = "localhost" ]; then
        usage=$(df /dev/shm 2>/dev/null | awk 'NR==2 {gsub(/%/,""); print $5}')
    else
        usage=$(ssh "$node" "df /dev/shm 2>/dev/null | awk 'NR==2 {gsub(/%/,\"\"); print \$5}'" 2>/dev/null)
    fi
    usage="${usage:-0}"
    
    if [ "$usage" -ge 80 ]; then
        echo "    ❌ ABORT: /dev/shm at ${usage}%"
        return 1
    elif [ "$usage" -ge 50 ]; then
        echo "    ⚠️  WARNING: /dev/shm at ${usage}%"
    fi
    return 0
}

# B2: Verify required files: [s43r] .ready AND every ramdisk copy has the sha256 of its source
# file (a name alone is not enough); one ssh per remote node.
_ramdisk_want() {
    local f
    for f in "$@"; do printf '%s  %s\n' "$(sha256sum < "$f" | cut -c1-64)" "$(basename "$f")"; done
}
verify_ramdisk_files() {
    local node="$1"
    shift
    local files=("$@") names=() f got
    local want="${_RAMDISK_WANT:-$(_ramdisk_want "${files[@]}")}"
    for f in "${files[@]}"; do names+=("$(basename "$f")"); done
    if [ "$node" = "localhost" ]; then
        got=$(cd "$RAMDISK_DIR" 2>/dev/null && [ -f .ready ] && sha256sum -- "${names[@]}" 2>/dev/null)
    else
        got=$(ssh "$node" "cd $RAMDISK_DIR && [ -f .ready ] && sha256sum -- ${names[*]}" 2>/dev/null)
    fi
    [ -n "$want" ] && [ "$got" = "$want" ]
}

# [s43r] after a copy (or a skipped one): a node is usable only if its copies verify
_ramdisk_mark() {
    local node="$1"
    shift
    if verify_ramdisk_files "$node" "$@"; then
        _RAMDISK_VERIFIED_NODES="$_RAMDISK_VERIFIED_NODES $node"
    else
        echo "WARNING: ramdisk copies on $node do not match the source files (sha256); no jobs go to $node"
        _RAMDISK_DOWN_NODES="$_RAMDISK_DOWN_NODES $node"
    fi
}

# [s43r] SRC less every node in _RAMDISK_DOWN_NODES (endpoints, mapped back to SRC hostnames),
# written to OUT; prints OUT. Callers use it only when that list is not empty.
ramdisk_dispatch_config() {
    python3 - "$1" "$2" <<'RD_EOF'
import json, os, subprocess, sys
down = os.environ.get("_RAMDISK_DOWN_NODES", "").split()
with open(sys.argv[1]) as f:
    cfg = json.load(f)
names = set(down)
if os.environ.get("TFM_RIG_PROFILE", "").strip() != "config":
    m = dict(l.split() for l in subprocess.run(
        [sys.executable, "step23_endpoints.py", "map", "--config", sys.argv[1]],
        check=True, capture_output=True, text=True).stdout.splitlines())
    names |= {c for c, e in m.items() if e in down}
cfg["nodes"] = [n for n in cfg["nodes"] if n["hostname"] not in names]
cfg["ramdisk_dispatch"] = {"source": sys.argv[1], "excluded_nodes": down,
                           "reason": "ramdisk copies not verified (sha256), ramdisk_preload.sh"}
with open(sys.argv[2], "w") as f:
    json.dump(cfg, f, indent=2)
print(f"WARNING: ramdisk not verified on {down}; dispatch nodes {[n['hostname'] for n in cfg['nodes']]}", file=sys.stderr)
print(sys.argv[2])
RD_EOF
}

# [s57f B-1] allow-list (owner 2026-12-02 13:04, "lets check the rigs"): of the nodes given, print
# only those whose copies verified in THIS run's preload_ramdisk (_RAMDISK_VERIFIED_NODES). A node in
# the down list was already named by a WARNING above; a node in neither list was never checked by
# this run (for example the map's endpoints changed after the node list was resolved) and is named
# here. Callers push, dispatch and pull only to what this prints.
ramdisk_verified_only() {
    local n out=""
    for n in "$@"; do
        if [[ " ${_RAMDISK_VERIFIED_NODES:-} " == *" $n "* ]]; then
            out="$out $n"
        elif [[ " ${_RAMDISK_DOWN_NODES:-} " != *" $n "* ]]; then
            echo "WARNING: ramdisk copies on $n were not checked by this run's preload (neither verified nor down); no jobs, push or pull go to $n" >&2
        fi
    done
    echo "${out# }"
}

# Main preload function
preload_ramdisk() {
    local files=("$@")
    _RAMDISK_VERIFIED_NODES=""; _RAMDISK_DOWN_NODES=""      # [s43r] this call's lists only
    [ ${#files[@]} -eq 0 ] && { echo "[ERROR] No files specified"; return 1; }
    
    echo "[INFO] Ramdisk preload for Step ${RAMDISK_STEP_ID} (${#files[@]} files)..."
    echo "[INFO] Target: ${RAMDISK_DIR}"
    
    local watcher_managed="${WATCHER_MANAGED_RAMDISK:-}"
    [ -z "$watcher_managed" ] && echo "[INFO] Standalone mode" || echo "[INFO] WATCHER-managed mode"
    
    # v2.1.0: Verify source files exist before attempting any copies
    local missing_sources=0
    for f in "${files[@]}"; do
        if [ ! -f "$f" ]; then
            echo "[ERROR] Source file not found: $f"
            missing_sources=$((missing_sources+1))
        fi
    done
    if [ $missing_sources -gt 0 ]; then
        echo "[ERROR] Cannot proceed - $missing_sources source file(s) missing"
        return 1
    fi
    
    local expected_count=${#files[@]}
    local _RAMDISK_WANT
    _RAMDISK_WANT=$(_ramdisk_want "${files[@]}")
    
    for NODE in "${CLUSTER_NODES[@]}"; do
        echo "  → $NODE"
        check_ramdisk_headroom "$NODE" || { _ramdisk_mark "$NODE" "${files[@]}"; continue; }
        
        if [ "$NODE" = "localhost" ]; then
            mkdir -p "$RAMDISK_DIR"
            if verify_ramdisk_files "localhost" "${files[@]}"; then
                echo "    ✓ Already loaded (verified)"
                _RAMDISK_VERIFIED_NODES="$_RAMDISK_VERIFIED_NODES $NODE"
                continue
            fi
            rm -f "$RAMDISK_SENTINEL" 2>/dev/null || true   # [s43r] .ready goes before any byte changes
            [ -z "$watcher_managed" ] && rm -rf "${RAMDISK_DIR:?}"/* 2>/dev/null || true
            local copied=0
            for f in "${files[@]}"; do
                if [ -f "$f" ] && cp "$f" "$RAMDISK_DIR/"; then
                    copied=$((copied+1))
                fi
            done
            # v2.1.0 FIX: Only create .ready if ALL files were copied
            if [ $copied -eq $expected_count ]; then
                touch "$RAMDISK_SENTINEL"
                echo "    ✓ Preloaded ($copied files)"
                _ramdisk_mark "$NODE" "${files[@]}"
            else
                echo "    ❌ INCOMPLETE: Only $copied/$expected_count files copied"
                rm -f "$RAMDISK_SENTINEL" 2>/dev/null  # Remove stale sentinel
                return 1
            fi
        else
            ssh "$NODE" "mkdir -p $RAMDISK_DIR" 2>/dev/null || true
            if verify_ramdisk_files "$NODE" "${files[@]}"; then
                echo "    ✓ Already loaded (verified)"
                _RAMDISK_VERIFIED_NODES="$_RAMDISK_VERIFIED_NODES $NODE"
                continue
            fi
            if ! ssh "$NODE" "rm -f $RAMDISK_SENTINEL" 2>/dev/null; then   # [s43r] .ready goes first
                echo "WARNING: ramdisk .ready on $NODE could not be removed; nothing copied, no jobs go to $NODE"
                _RAMDISK_DOWN_NODES="$_RAMDISK_DOWN_NODES $NODE"
                continue
            fi
            [ -z "$watcher_managed" ] && ssh "$NODE" "rm -rf ${RAMDISK_DIR:?}/*" 2>/dev/null || true
            local copied=0
            for f in "${files[@]}"; do
                if [ -f "$f" ] && scp -q "$f" "$NODE:$RAMDISK_DIR/" 2>/dev/null; then
                    copied=$((copied+1))
                fi
            done
            # v2.1.0 FIX: Only create .ready if ALL files were copied
            if [ $copied -eq $expected_count ]; then
                ssh "$NODE" "touch $RAMDISK_SENTINEL" 2>/dev/null || true
                echo "    ✓ Preloaded ($copied files)"
            else
                echo "    ❌ INCOMPLETE: Only $copied/$expected_count files copied to $NODE"
                # [s57f N-6] || true: a node that died mid-copy cannot stop the caller under set -e
                ssh "$NODE" "rm -f $RAMDISK_SENTINEL" 2>/dev/null || true  # Remove stale sentinel
                # Don't return 1 here - continue to other nodes (A3: non-fatal for remotes);
                # .ready was removed before the copy, so _ramdisk_mark below puts the node in
                # the down list (WARNING; no jobs, push or pull go to it)
            fi
            _ramdisk_mark "$NODE" "${files[@]}"
        fi
    done
    # [s43r] callers dispatch only to verified nodes (plain strings: they reach child shells)
    export _RAMDISK_VERIFIED_NODES _RAMDISK_DOWN_NODES
    if [ -z "${_RAMDISK_VERIFIED_NODES// /}" ]; then
        echo "[ERROR] ramdisk preload: no node holds verified copies (nodes: ${CLUSTER_NODES[*]:-none})"
        return 1
    fi
    if [[ " $_RAMDISK_DOWN_NODES " == *" localhost "* ]]; then
        echo "[ERROR] ramdisk preload: localhost copies not verified (localhost runs every retried job)"
        return 1
    fi
    echo "[INFO] Ramdisk preload complete"
}

# A3: Clear ramdisk - non-fatal
clear_ramdisk() {
    local step_id="${1:-all}"
    [ "$step_id" = "all" ] && target="${RAMDISK_BASE}/step*" || target="${RAMDISK_BASE}/step${step_id}"
    echo "[INFO] Clearing ramdisk${step_id:+ for Step $step_id}..."
    for NODE in "${CLUSTER_NODES[@]}"; do
        if [ "$NODE" = "localhost" ]; then
            rm -rf $target 2>/dev/null || true
        else
            ssh "$NODE" "rm -rf $target" 2>/dev/null || true
        fi
        echo "  → $NODE: cleared"
    done
}

get_ramdisk_path() { echo "${RAMDISK_DIR}/${1}"; }

export -f preload_ramdisk clear_ramdisk get_ramdisk_path check_ramdisk_headroom 2>/dev/null || true
