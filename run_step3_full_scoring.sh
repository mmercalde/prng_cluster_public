#!/bin/bash
# ============================================================================
# Run Full Scoring - Step 3 Orchestration Script
# ============================================================================
# 
# Version: 2.0.0 - Uses scripts_coordinator.py (v1.3.0)
#
# CHANGES FROM v1.x:
# - Phase 3 now uses scripts_coordinator.py instead of coordinator.py
# - Run ID scoping: results in full_scoring_results/{run_id}/
# - Manifest file for validation: scripts_run_manifest.json
# - File-based success detection (no stdout parsing)
#
# Usage:
#   ./run_step3_full_scoring.sh [options]
#
# Options:
#   --survivors FILE      Bidirectional survivors JSON (required)
#   --train-history FILE  Training history JSON (required)
#   --config FILE         Optimal scorer config (optional)
#   --chunk-size N        Seeds per chunk (default: auto)
#   --forward-survivors FILE  Forward sieve survivors for metadata merge
#   --reverse-survivors FILE  Reverse sieve survivors for metadata merge
#   --dry-run             Generate jobs only, don't execute
#   --step2-apply off|on  [item 4] Step 2 tuned scorer settings reach Step 3 (owner
#                         2026-11-28). off (default) = today's behaviour exactly. on = the
#                         generator refuses a config not pinned to --survivors
#                         (optimal_scorer_config.pin.json, utils/step2_config.py) and every
#                         worker builds its feature scorer with the seven settings; the label
#                         keeps default settings. Runs with on should also set Step 6
#                         schema_check fail until W2 lands (plan item 4, section 4).
#                         [item 4b] on also binds each job to its chunk sha256 and
#                         the pin digest: a node whose chunk transfer fails gets no jobs
#                         (its jobs go to the nodes that took the chunks, localhost
#                         included; item 4b fix 1), the worker refuses other bytes, and
#                         the aggregate refuses a missing, stale or foreign result before
#                         it is written.
#                         [item 4c] on also binds each job to the sha256 of the train and
#                         holdout files named on the CLI: the worker refuses other bytes, Phase 2
#                         copies those files to every dispatch node's ramdisk (it does not trust
#                         a file there by name or by the .ready sentinel; a node it cannot copy
#                         to gets no jobs, a localhost failure stops the run), the aggregate
#                         checks the TRAIN_HISTORY bytes it reads, the sidecar records both
#                         hashes, and the old sidecar is removed when a real on run starts.
#                         [item 4c fix 2] on: the record is published only after Phase 6
#                         accepts the output (temp file + rename, with step3_result = status
#                         validated and the run's paths and digests); a refused Phase 6 leaves
#                         none.
#                         [item 4c fix 3] on copies the CLI histories only into an on-only dir
#                         of the ramdisk ($RAMDISK_DIR/step2_on_history/<train sha>_<holdout sha>/),
#                         which the on jobs name; it never writes the default names the preload
#                         loads and the off jobs read.
#                         [item 4c fix 4] on leaves the default cache and its .ready sentinel
#                         alone on every node (the fix-2 sentinel removal is gone), so the next
#                         off preload acts exactly as at base 2eb65de.
#                         [s81b, 2026-12-03] off also drops a node whose chunk copy fails (one
#                         WARNING naming the node; the copy's error text is kept), every off
#                         job carries --chunk-sha256 and the worker refuses other bytes, and
#                         the aggregate refuses scored rows or a seed set that differ from
#                         the NPZ. On: job binding, input hashes, transfer exclusion and publication are unchanged; its failure handling is new ([s83b], [s85a], [s89a] below; Beta X-STEP3-STALE-CHUNK R1 Q6).
#                         [s83b, 2026-12-03] the Phase 5 merge refuses on any scored row (a row with a seed) that carries an error key (both
#                         arms, no tolerance): "STEP3 MERGE REFUSED: N error row(s)" with the
#                         count per chunk file and the first error text; survivors_with_scores.json
#                         is not written (owner rulings 2026-12-03 12:04/12:07).
#
# ============================================================================

set -e  # Exit on error

# [s57f W-1a] the opt-out cannot leave a set WATCHER handed down (TFM_RIG_SET_ID): refused first,
# before any ssh, scp or rm (the item 4c removal below included); same message and rc as
# scripts_coordinator.py.
_S57F_SET_ID="${TFM_RIG_SET_ID:-}"     # set -u safe: unset = no id
if [[ "${TFM_RIG_PROFILE:-}" == "config" && -n "${_S57F_SET_ID//[[:space:]]/}" ]]; then
    echo "ERROR: TFM_RIG_PROFILE=config (or --rig-profile config) with TFM_RIG_SET_ID handed down by WATCHER; the --config addresses are not WATCHER's set. Refused." >&2
    exit 2
fi

# [item 4c fix 1, B1] on (not --dry-run): this run replaces the Step 3 result, so the last
# run's binding record goes first, before anything that can stop the run (the preload below,
# the interpreter check, the argument checks). A run that stops before its aggregate is
# written leaves none, and Step 5 (on) refuses to train without it (Beta X-ITEM4-STEP2 R2 :49,
# "stop the handoff on a refused Step 3"). This loop only reads the arguments, with the same
# shape as the parse loop below (it prints nothing and changes nothing else; off is untouched).
_I4C_APPLY="off"
_I4C_DRY=false
_I4C_ARGS=("$@")
_I4C_N=0
while [[ $_I4C_N -lt ${#_I4C_ARGS[@]} ]]; do
    case "${_I4C_ARGS[$_I4C_N]}" in
        --survivors|--train-history|--holdout-history|--config|--chunk-size|--forward-survivors|--reverse-survivors)
            _I4C_N=$((_I4C_N + 2))
            ;;
        --step2-apply)
            _I4C_APPLY="${_I4C_ARGS[$((_I4C_N + 1))]:-}"
            _I4C_N=$((_I4C_N + 2))
            ;;
        --dry-run)
            _I4C_DRY=true
            _I4C_N=$((_I4C_N + 1))
            ;;
        *)
            _I4C_N=$((_I4C_N + 1))
            ;;
    esac
done
if [[ "$_I4C_APPLY" == "on" && "$_I4C_DRY" != "true" ]]; then
    rm -f survivors_with_scores.step2_binding.json
    rm -f survivors_with_scores.step2_binding.json.pending     # [item 4c fix 2, F2] an unpublished one
fi
unset _I4C_APPLY _I4C_DRY _I4C_ARGS _I4C_N

# ============================================================================
# Ramdisk Preload (Step 3 - Unified v2.0)
# ============================================================================
# [s38f W4] BEGIN pin: resolve the rig profile ONCE here and export the RESOLVED name
# (e.g. "default" -> "proxmox"), so every later consumer in this run and its children
# (ramdisk preload, node lists, map-back, scripts_coordinator.py, Step 2 collection) resolves
# the same profile even if rig_profiles_config.json changes mid-run.
# [s42a] DEFAULT FOLLOW (owner ruling 2026-12-02, OWNER_RULING_step23_default_follow_20261202.txt):
# unset = "default", the map's default_profile (as WATCHER and Step 1). Under WATCHER the value
# arrives already pinned (the frozen set's profile name). TFM_RIG_PROFILE=config is the one
# opt-out: the distributed_config.json addresses, as at 75dc413; nothing is resolved or printed.
# A map or resolver that is missing or invalid stops the run (rc 2); nothing falls back.
if [[ "${TFM_RIG_PROFILE:-}" != "config" ]]; then
    if ! _S23_PROFILE=$(python3 step23_endpoints.py profile --config distributed_config.json); then
        echo "ERROR: [s42a] rig profile not resolved (TFM_RIG_PROFILE='${TFM_RIG_PROFILE:-}', unset = default; rig_profiles_config.json + execution_set.py + step23_endpoints.py are required; TFM_RIG_PROFILE=config uses the config addresses on purpose)" >&2
        exit 2
    fi
    if [[ "$_S23_PROFILE" != "${TFM_RIG_PROFILE:-}" ]]; then
        echo "[INFO] TFM_RIG_PROFILE='${TFM_RIG_PROFILE:-}' (unset = default) resolved to '${_S23_PROFILE}'; pinned for this run"
    fi
    export TFM_RIG_PROFILE="$_S23_PROFILE"
    unset _S23_PROFILE
fi
# [s38f W4] END pin
# [s57f B-1, attack s54x option 3] the node list is resolved for THIS run: a list inherited from
# a shell that sourced the preload earlier is dropped (the C1 key names the profile, not its addresses)
unset _RAMDISK_NODES_CACHED _RAMDISK_NODE_LIST _RAMDISK_NODES_KEY
export RAMDISK_STEP_ID=3
source ramdisk_preload.sh

preload_ramdisk \
    bidirectional_survivors_binary.npz \
    optimal_scorer_config.json \
    train_history.json \
    holdout_history.json

# ============================================================================
# Python Interpreter Binding (MANDATORY)
# ============================================================================
PYTHON_LOCAL=$(python3 - << 'EOF'
import json
with open("distributed_config.json") as f:
    cfg = json.load(f)
for node in cfg["nodes"]:
    if node["hostname"] == "localhost":
        print(node["python_env"])
        break
EOF
)

if [ -z "$PYTHON_LOCAL" ] || [ ! -x "$PYTHON_LOCAL" ]; then
    echo "❌ Failed to resolve local Python interpreter"
    exit 1
fi

export PYTHON_LOCAL
echo "[INFO] Using Python interpreter: $PYTHON_LOCAL"


# Default values
SURVIVORS_FILE="bidirectional_survivors_binary.npz"
TRAIN_HISTORY="train_history.json"
HOLDOUT_HISTORY="holdout_history.json"
CONFIG_FILE="optimal_scorer_config.json"
CHUNK_SIZE=1000
FORWARD_SURVIVORS=""
REVERSE_SURVIVORS=""
DRY_RUN=false
STEP2_APPLY="off"
REMOTE_NODES=$("$PYTHON_LOCAL" -c "
import json
with open('distributed_config.json') as f:
    cfg = json.load(f)
for node in cfg['nodes']:
    if node['hostname'] != 'localhost':
        print(node['hostname'])
")
# [s36a O-6] the remote node addresses come from the Resolved Execution Set
# (step23_endpoints.py, the resolver WATCHER and Step 1 use), with the profile pinned above.
# [s42a] Only TFM_RIG_PROFILE=config (opt-out) keeps the distributed_config.json hostnames
# above. A set that cannot be resolved stops the run; it does not fall back.
if [[ "${TFM_RIG_PROFILE:-}" != "config" ]]; then
    if ! REMOTE_NODES=$("$PYTHON_LOCAL" step23_endpoints.py remote-hosts --config distributed_config.json); then
        echo "ERROR: [s36a] remote node endpoints not resolved (TFM_RIG_PROFILE='${TFM_RIG_PROFILE}')"
        exit 2
    fi
    echo "[INFO] Execution set: $("$PYTHON_LOCAL" step23_endpoints.py describe --config distributed_config.json)"
fi
REMOTE_USER="michael"
# [s36a B16] REMOTE_BASE is the REMOTE nodes' tree (their script_path in distributed_config.json
# has the same value). Localhost jobs do not use it: scripts_coordinator.py (--local-tree auto)
# maps it to the tree this script runs in.
REMOTE_BASE="/home/michael/distributed_prng_analysis"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --survivors)
            SURVIVORS_FILE="$2"
            shift 2
            ;;
        --train-history)
            TRAIN_HISTORY="$2"
            shift 2
            ;;
        --holdout-history)
            HOLDOUT_HISTORY="$2"
            shift 2
            ;;
        --config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        --chunk-size)
            CHUNK_SIZE="$2"
            shift 2
            ;;
        --forward-survivors)
            FORWARD_SURVIVORS="$2"
            shift 2
            ;;
        --reverse-survivors)
            REVERSE_SURVIVORS="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --step2-apply)
            STEP2_APPLY="$2"
            shift 2
            ;;
        *)
            echo "Note: Ignoring unknown option: $1"
            shift
            ;;
    esac
done

echo "============================================================"
echo "STEP 3: FULL DISTRIBUTED SCORING (v2.0.0)"
echo "============================================================"
echo "  Survivors: $SURVIVORS_FILE"
echo "  Train History: $TRAIN_HISTORY"
echo "  Config: $CONFIG_FILE"
echo "  Chunk Size: $CHUNK_SIZE"
echo "  Dry Run: $DRY_RUN"
if [[ "$STEP2_APPLY" != "off" ]]; then
    echo "  Step 2 apply: $STEP2_APPLY"
fi
echo "============================================================"

if [[ "$STEP2_APPLY" != "off" && "$STEP2_APPLY" != "on" ]]; then
    echo "ERROR: --step2-apply must be off or on, got '$STEP2_APPLY'"
    exit 2
fi

# [item 4c] on (not --dry-run): the last run's binding record was removed at the top of this
# script (item 4c fix 1, B1), before the preload, so no stop between there and the aggregate
# leaves it behind.

# Validate input files
if [[ ! -f "$SURVIVORS_FILE" ]]; then
    echo "ERROR: Survivors file not found: $SURVIVORS_FILE"
    exit 1
fi

if [[ ! -f "$TRAIN_HISTORY" ]]; then
    echo "ERROR: Training history file not found: $TRAIN_HISTORY"
    exit 1
fi

# Create directories
mkdir -p scoring_chunks
mkdir -p full_scoring_results

# ============================================================================
# Phase 1: Generate Job Specifications
# ============================================================================
echo ""
echo "Phase 1: Generating job specifications..."
echo "------------------------------------------------------------"

# Build generate command
GEN_CMD=""$PYTHON_LOCAL" generate_step3_scoring_jobs.py \
    --survivors $SURVIVORS_FILE \
    --train-history $TRAIN_HISTORY \
    --holdout-history $HOLDOUT_HISTORY \
    --chunk-size $CHUNK_SIZE \
    --output-file scoring_jobs.json"

if [[ "$STEP2_APPLY" == "on" ]]; then
    # on: always pass the config, so a missing one is refused by the generator (no defaults)
    GEN_CMD="$GEN_CMD --config $CONFIG_FILE --step2-apply on"
elif [[ -f "$CONFIG_FILE" ]]; then
    GEN_CMD="$GEN_CMD --config $CONFIG_FILE"
fi
if [[ -n "$FORWARD_SURVIVORS" ]]; then
    GEN_CMD="$GEN_CMD --forward-survivors $FORWARD_SURVIVORS"
fi
if [[ -n "$REVERSE_SURVIVORS" ]]; then
    GEN_CMD="$GEN_CMD --reverse-survivors $REVERSE_SURVIVORS"
fi

echo "Running: $GEN_CMD"
eval $GEN_CMD

if [[ ! -f "scoring_jobs.json" ]]; then
    echo "ERROR: Job generation failed - scoring_jobs.json not created"
    exit 1
fi

NUM_JOBS=$("$PYTHON_LOCAL" -c "import json; print(len(json.load(open('scoring_jobs.json'))))")
echo "✓ Generated $NUM_JOBS jobs"

if [[ "$DRY_RUN" == "true" ]]; then
    echo ""
    echo "DRY RUN - Stopping before execution"
    echo "Review scoring_jobs.json and scoring_chunks/ before running again"
    exit 0
fi

# ============================================================================
# Phase 2: Distribute Chunk Files to Remote Nodes (static files via ramdisk)
# ============================================================================
echo ""
echo "Phase 2: Distributing chunk files to remote nodes..."
echo "------------------------------------------------------------"
echo "  (Static files preloaded via ramdisk - skipping SCP)"

# [item 4c] on: the jobs read the train and holdout files at $RAMDISK_DIR/<on-only dir>/<basename>
# (generate_step3_scoring_jobs.py remote paths + utils/step2_config.bind_history, item 4c fix 3;
# ramdisk_preload.sh RAMDISK_DIR). The preload above loaded the default names and may have kept
# old files by name and sentinel. Copy the CLI-named files to the on-only dir now; the default
# names and the sentinel stay as the preload left them (item 4c fix 4).
# localhost: a failed copy or a hash mismatch stops the run (exit 3). Remote nodes: below.
if [[ "$STEP2_APPLY" == "on" ]]; then
    if [[ -z "${RAMDISK_DIR:-}" ]]; then
        echo "ERROR: [item 4c] RAMDISK_DIR unset (ramdisk_preload.sh); stopping before dispatch"
        exit 3
    fi
    mkdir -p "$RAMDISK_DIR"
    # [item 4c fix 4; Beta X-ITEM4C R3 Q3, finding 2] the default cache and its .ready sentinel
    # are not touched by an on run (the fix-2 removal is gone): an on run writes only the on-only
    # dir below, so the next off preload sees the cache exactly as base 2eb65de leaves it. A
    # removed sentinel made that preload reload; if the default history sources had changed
    # (Step 1, window_optimizer.py:1272-1278) and one node's reload was skipped (headroom,
    # ramdisk_preload.sh:106) or incomplete (WATCHER-managed, :136/:148-150), the off run mixed
    # new histories on one node with old ones on another.
    # [item 4c fix 3; attack s12t B-1] the CLI-named files go to the on-only dir the on jobs
    # name (utils/step2_config.on_history_layout: $RAMDISK_DIR/step2_on_history/<train sha256>_
    # <holdout sha256>/<basename>), never over the default names: an off run that the preload
    # skips (ramdisk_preload.sh:106 headroom, :136/:148-150 WATCHER-managed partial remote copy)
    # then still reads the default bytes, as at d1dfa3f.
    if ! STEP2_HIST_SUB=$("$PYTHON_LOCAL" -c "
import json, sys
from utils.step2_config import Step2ConfigError, on_history_layout
try:
    print(on_history_layout(json.load(open('scoring_jobs.json')))['subdir'])
except (Step2ConfigError, OSError, KeyError, ValueError, TypeError) as e:
    print(f'ERROR: [item 4c] {e}', file=sys.stderr)
    sys.exit(1)
"); then
        echo "ERROR: [item 4c] the on jobs do not name the on-only history dir; stopping before dispatch"
        exit 3
    fi
    STEP2_HIST_DIR="$RAMDISK_DIR/$STEP2_HIST_SUB"
    if ! mkdir -p "$STEP2_HIST_DIR" \
            || ! cp "$TRAIN_HISTORY" "$STEP2_HIST_DIR/$(basename "$TRAIN_HISTORY")" \
            || ! cp "$HOLDOUT_HISTORY" "$STEP2_HIST_DIR/$(basename "$HOLDOUT_HISTORY")"; then
        echo "ERROR: [item 4c] history copy to localhost $RAMDISK_DIR failed; stopping before dispatch"
        exit 3
    fi
    if ! "$PYTHON_LOCAL" -c "
import json, sys
from pathlib import Path
from utils.step2_config import HIST_FIELDS, Step2ConfigError, read_verified_history
j = json.load(open('scoring_jobs.json'))[0]
try:
    for which, field, _ in HIST_FIELDS:
        a = j['args']
        name = Path(a[a.index('--' + which + '-history') + 1]).name
        read_verified_history(Path(sys.argv[1]) / name, j[field], which)
except (Step2ConfigError, OSError, KeyError, ValueError) as e:
    print(f'ERROR: [item 4c] {e}')
    sys.exit(1)
print('  [item 4c] localhost on-only history dir holds the CLI-named train and holdout bytes')
" "$STEP2_HIST_DIR"; then
        echo "ERROR: [item 4c] localhost history check failed; stopping before dispatch"
        exit 3
    fi
fi

# [s57f B-1] allow-list (owner 2026-12-02 13:04, "lets check the rigs"): off, Phase 2 push, Phase 3
# dispatch and Phase 4 pull go only to the remote nodes whose ramdisk copies verified in this run's
# preload (ramdisk_preload.sh ramdisk_verified_only; a node neither verified nor down is named in a
# WARNING); scripts_coordinator.py gets the same list (TFM_STEP23_VERIFIED_NODES) and drops any other
# node it resolves. On (--step2-apply on) is not filtered here: its jobs read no default-name
# ramdisk copy (their histories are the on-only dir, utils/step2_config.on_history_layout, and the
# chunks; the worker checks both by hash on every node), and a node that did not take them is
# already left out below (item 4b fix 1, item 4c).
if [[ "$STEP2_APPLY" != "on" ]]; then
    REMOTE_NODES=$(ramdisk_verified_only $REMOTE_NODES)
fi
# [item 4b fix 1] on only: nodes that took the chunk files (dispatch and pull go only to these)
STEP2_GOOD_NODES=""
STEP2_DOWN_NODES=""
for NODE in $REMOTE_NODES; do
    echo "  → $NODE"
    
    # Create directories
    ssh ${REMOTE_USER}@${NODE} "mkdir -p ${REMOTE_BASE}/scoring_chunks" 2>/dev/null || true
    ssh ${REMOTE_USER}@${NODE} "mkdir -p ${REMOTE_BASE}/full_scoring_results" 2>/dev/null || true
    
    # Copy only chunk files (static files via ramdisk)
    echo "    Copying chunk files..."
    if [[ "$STEP2_APPLY" == "on" ]]; then
        # [item 4b] on: a failed chunk transfer stops dispatch to that node only (fix 1): it
        # is left out of the dispatch config, so its jobs go to the nodes that took the chunks.
        # A stale chunk at its path is never scored; the worker also refuses bytes that do not
        # match the job's --chunk-sha256 on every node, the reroute targets included.
        if ! scp -q scoring_chunks/*.json ${REMOTE_USER}@${NODE}:${REMOTE_BASE}/scoring_chunks/; then
            echo "WARNING: [item 4b] chunk transfer to $NODE failed (--step2-apply on); no jobs go to $NODE"
            STEP2_DOWN_NODES="$STEP2_DOWN_NODES $NODE"
            continue
        fi
        # [item 4c] the CLI-named histories to the node's ramdisk; a failed copy = no jobs there.
        # The worker checks the bytes on every node (and on the localhost retry).
        # [item 4c fix 3] into the on-only dir the jobs name ($STEP2_HIST_SUB, set above), never
        # over the node's default names.
        ssh ${REMOTE_USER}@${NODE} "mkdir -p ${RAMDISK_DIR}/${STEP2_HIST_SUB}" 2>/dev/null || true
        # [item 4c fix 4] the node's default cache and .ready are left alone (see localhost above).
        if ! scp -q "$TRAIN_HISTORY" "$HOLDOUT_HISTORY" ${REMOTE_USER}@${NODE}:${RAMDISK_DIR}/${STEP2_HIST_SUB}/; then
            echo "WARNING: [item 4c] history transfer to $NODE failed (--step2-apply on); $NODE left out of dispatch"
            STEP2_DOWN_NODES="${STEP2_DOWN_NODES} ${NODE}"
            continue
        fi
        STEP2_GOOD_NODES="$STEP2_GOOD_NODES $NODE"
    else
        # [s81b] off: the same drop as the on arm (item 4b fix 1): a node whose chunk copy
        # fails gets no jobs for this run, the log says so in one WARNING naming the node,
        # and the copy's error text is kept (it was thrown away: 2>/dev/null || true).
        if ! _S81B_ERR=$(scp -q scoring_chunks/*.json ${REMOTE_USER}@${NODE}:${REMOTE_BASE}/scoring_chunks/ 2>&1); then
            echo "WARNING: [s81b] chunk transfer to $NODE failed (--step2-apply off); no jobs go to $NODE: ${_S81B_ERR}"
            STEP2_DOWN_NODES="$STEP2_DOWN_NODES $NODE"
            continue
        fi
        STEP2_GOOD_NODES="$STEP2_GOOD_NODES $NODE"
    fi

    echo "    ✓ Chunks distributed to $NODE"
done
echo "✓ Chunk distribution complete"

# [s81b] a dispatch config left in this tree by an earlier run must never gate this run's
# dispatch: Phase 3 uses it only when it was rebuilt below (after the copy loop).
rm -f step3_dispatch_nodes.json
# [item 4b fix 1] on, [s81b] off with a failed copy: the coordinator gets
# distributed_config.json less the nodes whose transfer failed. Off with no failure:
# distributed_config.json as before, nothing written.
STEP2_DISPATCH_CONFIG="step3_dispatch_nodes.json"
if [[ "$STEP2_APPLY" == "on" || -n "${STEP2_DOWN_NODES// /}" ]]; then
    STEP2_GOOD_NODES="$STEP2_GOOD_NODES" STEP2_DOWN_NODES="$STEP2_DOWN_NODES" \
        STEP2_APPLY="$STEP2_APPLY" "$PYTHON_LOCAL" - "$STEP2_DISPATCH_CONFIG" << 'DISPATCH_EOF'
import json, os, sys
good = os.environ["STEP2_GOOD_NODES"].split()
down = os.environ["STEP2_DOWN_NODES"].split()
apply = os.environ.get("STEP2_APPLY", "off")
with open("distributed_config.json") as f:
    cfg = json.load(f)
if os.environ.get("TFM_RIG_PROFILE", "").strip() != "config":
    # [s42a] every value but the opt-out "config" resolved a set above (pin block).
    # [s36a O-6] good/down hold the endpoints Phase 2 used; name them by config hostname so the
    # filter below matches the config's nodes. scripts_coordinator.py re-points them again.
    import subprocess
    _m = dict(l.split() for l in subprocess.run(
        [sys.executable, "step23_endpoints.py", "map", "--config", "distributed_config.json"],
        check=True, capture_output=True, text=True).stdout.splitlines())
    _cfg_of = {e: c for c, e in _m.items()}
    good = [_cfg_of.get(h, h) for h in good]
    down = [_cfg_of.get(h, h) for h in down]
cfg["nodes"] = [n for n in cfg["nodes"]
                if n["hostname"] == "localhost" or (n["hostname"] in good and n["hostname"] not in down)]
cfg["step2_dispatch"] = {"source": "distributed_config.json", "excluded_nodes": down,
                         "reason": ("chunk transfer failed (--step2-apply on, item 4b fix 1)"
                                    if apply == "on"
                                    else "chunk transfer failed (--step2-apply off, s81b)")}
with open(sys.argv[1], "w") as f:
    json.dump(cfg, f, indent=2)
_tag = "item 4b" if apply == "on" else "s81b"
print(f"  [{_tag}] dispatch nodes: {[n['hostname'] for n in cfg['nodes']]}; left out: {down}")
DISPATCH_EOF
fi

# [s109f Q3] off: use-time re-check of the /dev/shm/prng/step3 copies the off jobs read
# (generate_step3_scoring_jobs.py: --train-history/--holdout-history at /dev/shm/prng/step3/),
# after the preload's and Phase 2's ssh/scp sessions have closed (the Step 2 run-1 failure:
# logind removed the copies when the copying session closed). The four files preload_ramdisk
# took above are re-read by sha256 on every verified node; a node whose copies are missing or
# differ is named in a WARNING and moved to the down list, which every off dispatch branch
# below and the Phase 4 pull already obey (ramdisk_use_recheck, defined below). localhost refused or no node
# left: exit 3, before dispatch. On is not re-checked here: its jobs read the on-only history
# dir and the chunks, which the worker checks by hash on every node (comment above the
# allow-list).
# >>> s109f ramdisk_use_recheck (identical in both step scripts)
# ============================================================================
# ramdisk_use_recheck - use-time re-check of the ramdisk copies (s109f, 2026-12-05)
# The same block is inlined in run_scorer_meta_optimizer.sh and run_step3_full_scoring.sh
# (byte-identical between the markers; tests/test_step2_recheck_inputs_s109f.py R-SAME). It is
# inlined, not a sourced file, so every harness that copies a step script still runs it.
# ============================================================================
# Call AFTER ramdisk_preload.sh and preload_ramdisk, as late as possible before jobs are
# dispatched:
#
#     ramdisk_use_recheck <step label> file1 file2 ...      (the files preload_ramdisk took)
#
# Why: preload_ramdisk checks each node's copies by sha256 right after copying
# (verify_ramdisk_files). In run 1 (2026-12-05) the Step 2 copies in /dev/shm/prng/step2 on
# every CT were then deleted by logind when the copying ssh session closed, and 75 trials ran
# against missing files (survivors_sha256 None; ~/run06r1_20261205/logs/
# gate12_20261205_192947.log:1797-1932). Owner ruling 2026-12-05 21:56
# (logs/e2e_session/OWNER_RULING_s109c_3q_20261205.txt, point 3): re-read the sha256 of the
# copies just before dispatch.
#
# What it does: for each node in _RAMDISK_VERIFIED_NODES (localhost included), ONE probe
# (ssh for a remote node, a local shell for localhost) re-reads .ready and the sha256 of every
# copy in $RAMDISK_DIR and compares them with the source files here. A node is refused when the
# probe gives no complete reply, .ready is gone, or any copy is missing or differs. A refused
# node gets one WARNING naming the node and every bad file, and moves from
# _RAMDISK_VERIFIED_NODES to _RAMDISK_DOWN_NODES: the same lists every existing consumer
# already obeys (ramdisk_verified_only, ramdisk_dispatch_config, TFM_STEP23_VERIFIED_NODES for
# scripts_coordinator.py and the collection / pull), so no job, push or pull goes to it.
#
# Returns 1 (callers stop before dispatch) when localhost is refused (localhost runs every
# retried job; the same rule as preload_ramdisk) or when no node is left. Prints nothing about
# file contents; only names and the first 12 hex of the digests.
#
# Limit (see report): this narrows the window, it does not close it. The probe is itself an
# ssh session; if the node's user has no logind linger, closing it can remove the copies again.
# The guard for that cause is the preflight linger check (preflight_check.py
# check_login_linger, Steps 1-3, blocks on no / unreadable).
# ============================================================================

_RECHECK_TAG="[s109f ramdisk re-check]"

# The probe run on the node: prints S109F_READY|S109F_NOREADY|S109F_NODIR, then per file
# "S109F_SHA <sha256> <name>" or "S109F_MISSING <name>", then S109F_END.
_ramdisk_recheck_probe() {
    local dir="$1"; shift
    local q n
    q=$(printf '%q' "$dir")
    printf 'cd %s 2>/dev/null || { echo S109F_NODIR; echo S109F_END; exit 0; }; ' "$q"
    printf 'if [ -f .ready ]; then echo S109F_READY; else echo S109F_NOREADY; fi; '
    for n in "$@"; do
        q=$(printf '%q' "$n")
        printf 'if [ -f %s ] && h=$(sha256sum -- %s 2>/dev/null); then echo "S109F_SHA ${h%%%% *} %s"; else echo "S109F_MISSING %s"; fi; ' \
            "$q" "$q" "$q" "$q"
    done
    printf 'echo S109F_END'
}

# _ramdisk_recheck_node NODE DIR NAMES... ; uses the associative array _RC_WANT (name -> sha).
# Prints the problems (one per line, empty = node OK). Exit status always 0.
_ramdisk_recheck_node() {
    local node="$1" dir="$2"; shift 2
    local names=("$@") probe out rc=0 line n got ready=0 nodir=0 ended=0
    local -A seen=()
    probe=$(_ramdisk_recheck_probe "$dir" "${names[@]}")
    if [ "$node" = "localhost" ]; then
        out=$(bash -c "$probe" 2>/dev/null) || rc=$?
    else
        # same call shape as ramdisk_preload.sh verify_ramdisk_files (ssh NODE "CMD"), so every
        # harness that models the preload's ssh also models this probe
        out=$(ssh "$node" "$probe" 2>/dev/null) || rc=$?
    fi
    # parsed in bash, no pipes: under the callers' set -o pipefail an early-exiting reader
    # (grep -q, awk exit) can fail a pipeline and turn a good reply into a refusal
    while IFS= read -r line; do
        case "$line" in
            S109F_END)     ended=1 ;;
            S109F_READY)   ready=1 ;;
            S109F_NODIR)   nodir=1 ;;
            "S109F_SHA "*) line=${line#S109F_SHA }; seen[${line#* }]=${line%% *} ;;
        esac
    done <<< "$out"
    if [ "$rc" -ne 0 ] || [ "$ended" -ne 1 ]; then
        echo "UNAVAILABLE: no complete reply from the node (exit $rc); copies not re-read"
        return 0
    fi
    if [ "$nodir" -eq 1 ]; then
        echo "$dir: directory missing (all copies gone)"
        return 0
    fi
    [ "$ready" -eq 1 ] || echo "$dir/.ready: missing"
    for n in "${names[@]}"; do
        got="${seen[$n]:-}"
        if [ -z "$got" ]; then
            echo "$dir/$n: missing"
        elif [ "$got" != "${_RC_WANT[$n]}" ]; then
            echo "$dir/$n: sha256 ${got:0:12} != source ${_RC_WANT[$n]:0:12}"
        fi
    done
    return 0
}

ramdisk_use_recheck() {
    local label="$1"; shift
    local files=("$@") names=() f n node problems kept="" refused=""
    if [ ${#files[@]} -eq 0 ]; then
        echo "[ERROR] $_RECHECK_TAG $label: no files given" >&2
        return 1
    fi
    # Runs only behind the real ramdisk_preload.sh, which defines verify_ramdisk_files and whose
    # preload_ramdisk calls it (a preload without it fails before this point). Test harnesses that
    # replace the preload with a stub that copies nothing get a NOTE and no re-check; there is no
    # copy for this check to re-read in that case.
    if ! declare -F verify_ramdisk_files >/dev/null; then
        echo "[NOTE] $_RECHECK_TAG $label: ramdisk_preload.sh loaded without verify_ramdisk_files (a test stub); use-time re-check skipped"
        return 0
    fi
    if [ -z "${RAMDISK_DIR:-}" ]; then
        echo "[ERROR] $_RECHECK_TAG $label: RAMDISK_DIR unset (source ramdisk_preload.sh first)" >&2
        return 1
    fi
    declare -gA _RC_WANT=()
    for f in "${files[@]}"; do
        if [ ! -f "$f" ]; then
            echo "[ERROR] $_RECHECK_TAG $label: source file $f not found here; nothing to compare with" >&2
            return 1
        fi
        n=$(basename "$f")
        names+=("$n")
        _RC_WANT[$n]=$(sha256sum < "$f" | cut -c1-64)
    done
    echo "[INFO] $_RECHECK_TAG $label: re-reading the sha256 of ${#names[@]} copies in $RAMDISK_DIR on: ${_RAMDISK_VERIFIED_NODES:-<none>}"
    for node in ${_RAMDISK_VERIFIED_NODES:-}; do
        problems=$(_ramdisk_recheck_node "$node" "$RAMDISK_DIR" "${names[@]}")
        if [ -z "$problems" ]; then
            kept="$kept $node"
            echo "  ✓ $_RECHECK_TAG $label: $node: ${#names[@]} copies match the source files"
        else
            refused="$refused $node"
            echo "WARNING: $_RECHECK_TAG $label: ramdisk copies on $node failed the use-time re-check; no jobs go to $node: ${problems//$'\n'/; }"
        fi
    done
    _RAMDISK_VERIFIED_NODES="${kept# }"
    if [ -n "${refused// /}" ]; then
        _RAMDISK_DOWN_NODES="${_RAMDISK_DOWN_NODES:-}$refused"
    fi
    export _RAMDISK_VERIFIED_NODES _RAMDISK_DOWN_NODES
    if [[ " $refused " == *" localhost "* ]]; then
        echo "[ERROR] $_RECHECK_TAG $label: localhost copies failed the re-check (localhost runs every retried job); stopping before dispatch" >&2
        return 1
    fi
    if [ -z "${_RAMDISK_VERIFIED_NODES// /}" ]; then
        echo "[ERROR] $_RECHECK_TAG $label: no node holds verified copies at dispatch time; stopping before dispatch" >&2
        return 1
    fi
    echo "[INFO] $_RECHECK_TAG $label: dispatch nodes: $_RAMDISK_VERIFIED_NODES${refused:+ (refused:$refused)}"
    return 0
}
# <<< s109f ramdisk_use_recheck
if [[ "$STEP2_APPLY" != "on" ]]; then
    if ! ramdisk_use_recheck "Step 3" \
            bidirectional_survivors_binary.npz \
            optimal_scorer_config.json \
            train_history.json \
            holdout_history.json; then
        echo "ERROR: Step 3 ramdisk copies failed the use-time re-check; no jobs dispatched."
        exit 3
    fi
fi

# ============================================================================
# Phase 3: Execute Distributed Jobs (UPDATED: uses scripts_coordinator.py)
# ============================================================================
echo ""
echo "Phase 3: Executing distributed jobs..."
echo "------------------------------------------------------------"

# UPDATED: Use scripts_coordinator.py instead of coordinator.py
if [[ "$STEP2_APPLY" == "on" ]]; then
    "$PYTHON_LOCAL" scripts_coordinator.py --jobs-file scoring_jobs.json --config "$STEP2_DISPATCH_CONFIG"
elif [[ -f "$STEP2_DISPATCH_CONFIG" ]]; then
    # [s81b] off: a node's chunk copy failed; dispatch the config without it. The ramdisk
    # allow-list still applies through TFM_STEP23_VERIFIED_NODES (a node whose ramdisk copies
    # did not verify is dropped by scripts_coordinator.py itself).
    TFM_STEP23_VERIFIED_NODES="$_RAMDISK_VERIFIED_NODES" "$PYTHON_LOCAL" scripts_coordinator.py --jobs-file scoring_jobs.json --config "$STEP2_DISPATCH_CONFIG"
elif [[ "${_RAMDISK_DOWN_NODES:-}" =~ [^[:space:]] ]]; then
    # [s43r] off: no jobs for a node whose ramdisk copies did not verify (ramdisk_preload.sh)
    STEP3_OFF_CONFIG=$(ramdisk_dispatch_config distributed_config.json "$STEP2_DISPATCH_CONFIG")
    TFM_STEP23_VERIFIED_NODES="$_RAMDISK_VERIFIED_NODES" "$PYTHON_LOCAL" scripts_coordinator.py --jobs-file scoring_jobs.json --config "$STEP3_OFF_CONFIG"
else
    TFM_STEP23_VERIFIED_NODES="$_RAMDISK_VERIFIED_NODES" "$PYTHON_LOCAL" scripts_coordinator.py --jobs-file scoring_jobs.json --config distributed_config.json
fi

echo "✓ Job execution complete"

# ============================================================================
# Phase 4: Pull Results from Remote Nodes
# ============================================================================
echo ""
echo "Phase 4: Pulling results from remote nodes..."
echo "------------------------------------------------------------"

# Find the latest run directory (scripts_coordinator creates run-scoped dirs)
LATEST_RUN=$(ls -td full_scoring_results/full_scoring_results_* 2>/dev/null | head -1)

if [[ -z "$LATEST_RUN" ]]; then
    echo "ERROR: No run directory found in full_scoring_results/"
    exit 1
fi

echo "  Latest run: $LATEST_RUN"
RUN_NAME=$(basename "$LATEST_RUN")

# [item 4b fix 1] on: pull only from the nodes that were sent jobs.
# [s81b] off: pull from the nodes that took the chunks (a node whose copy failed gets no pull)
# and, as before, not from a node whose ramdisk copies did not verify [s43r].
PULL_NODES="$REMOTE_NODES"
if [[ "$STEP2_APPLY" == "on" ]]; then
    PULL_NODES="$STEP2_GOOD_NODES"
elif [[ -n "${STEP2_DOWN_NODES// /}" || "${_RAMDISK_DOWN_NODES:-}" =~ [^[:space:]] ]]; then
    PULL_NODES=$(for N in $REMOTE_NODES; do
        [[ " $_RAMDISK_DOWN_NODES " == *" $N "* || " $STEP2_DOWN_NODES " == *" $N "* ]] || echo "$N"
    done)
fi
for NODE in $PULL_NODES; do
    echo "  ← $NODE"
    
    # Create local run directory if not exists
    mkdir -p "$LATEST_RUN"
    
    # Pull result files from run-scoped directory
    scp -q ${REMOTE_USER}@${NODE}:${REMOTE_BASE}/full_scoring_results/${RUN_NAME}/*.json \
        "$LATEST_RUN/" 2>/dev/null || echo "    (no results from $NODE)"
    
done

# Also include local results (from zeus GPUs)
if [[ -d "$LATEST_RUN" ]]; then
    echo "  ← localhost (already local)"
fi

echo "✓ Results pulled"

# ============================================================================
# Phase 5: Aggregate Results
# ============================================================================
echo ""
echo "Phase 5: Aggregating results..."
echo "------------------------------------------------------------"

# Aggregation script (Python inline for portability)
LATEST_RUN="$LATEST_RUN" TRAIN_HISTORY="$TRAIN_HISTORY" STEP2_APPLY="$STEP2_APPLY" \
    SURVIVORS_FILE="$SURVIVORS_FILE" "$PYTHON_LOCAL" << 'AGGREGATE_EOF'
import json
import sys
import os
from pathlib import Path

# ============================================================================
# Global Features Integration (Team Beta Approved - Dec 26, 2025)
# ============================================================================
# Add 14 global features from GlobalStateTracker to each survivor.
# Features are prefixed with "global_" to prevent namespace collision.
# These are identical for all survivors (computed from lottery history).
# ============================================================================

# Import GlobalStateTracker
sys.path.insert(0, '.')
try:
    from models.global_state_tracker import GlobalStateTracker, GLOBAL_FEATURE_NAMES
    GLOBAL_TRACKER_AVAILABLE = True
except ImportError as e:
    print(f"  ⚠️  GlobalStateTracker not available: {e}")
    GLOBAL_TRACKER_AVAILABLE = False
    GLOBAL_FEATURE_NAMES = []

# [s89a] a refused merge must leave no survivors_with_scores.json: remove an earlier run's
# file before anything is read, so a later --start-step 4 cannot read it. Both arms.
try:
    Path("survivors_with_scores.json").unlink()
except FileNotFoundError:
    pass

# [s50c C5] Phase 5 uses the run directory Phase 4 chose (LATEST_RUN), not a second pick by name
run_dirs = [Path(os.environ["LATEST_RUN"])] if os.environ.get("LATEST_RUN") else []
if not run_dirs:
    print("ERROR: No run directories found")
    sys.exit(1)

results_dir = run_dirs[0]
output_file = Path("survivors_with_scores.json")

print(f"Scanning {results_dir} for result files...")

# Check manifest first
manifest_path = results_dir / "scripts_run_manifest.json"
if manifest_path.exists():
    with open(manifest_path) as f:
        manifest = json.load(f)
    print(f"  Run ID: {manifest.get('run_id', 'unknown')}")
    print(f"  Jobs expected: {manifest.get('jobs_expected', '?')}")
    print(f"  Jobs completed: {manifest.get('jobs_completed', '?')}")
    if manifest.get('jobs_failed', 0) > 0:
        print(f"  ⚠️  Jobs failed: {manifest.get('jobs_failed')}")

# [item 4b] step2_apply on: refuse a partial, stale or other generation's aggregate before
# anything is written (utils/step2_config.check_aggregate). Off: STEP2_APPLY is "off", nothing runs.
_step2_summary = None
_step2_train_bytes = None
if os.environ.get("STEP2_APPLY") == "on":
    from utils.step2_config import Step2ConfigError, check_aggregate
    from utils.step2_config import check_aggregate_history       # [item 4c]
    try:
        with open("scoring_jobs.json", "rb") as f:
            _step2_jobs_bytes = f.read()                           # [item 4c fix 2] hashed below
        _step2_jobs = json.loads(_step2_jobs_bytes)
        _step2_summary = check_aggregate(_step2_jobs, results_dir)
        # [item 4c] the train bytes read here are the jobs' train file; global features use them
        with open(os.environ.get('TRAIN_HISTORY', 'train_history.json'), 'rb') as f:
            _step2_train_bytes = f.read()
        _step2_summary.update(check_aggregate_history(_step2_jobs, results_dir, _step2_train_bytes))
    except (Step2ConfigError, OSError, ValueError, KeyError, TypeError) as e:
        print(f"ERROR: [item 4b] Step 3 aggregate refused (--step2-apply on): {e}")
        sys.exit(1)
    print(f"  [item 4b] {_step2_summary['jobs']} results bound to their chunks and pin "
          f"{_step2_summary['pin_digest']}")

# ============================================================================
# Compute Global Features (once for all survivors)
# ============================================================================
global_features_prefixed = {}
if GLOBAL_TRACKER_AVAILABLE:
    train_history_file = os.environ.get('TRAIN_HISTORY', 'train_history.json')
    try:
        if _step2_train_bytes is not None:
            lottery_data = json.loads(_step2_train_bytes)      # [item 4c] the checked bytes
        else:
            with open(train_history_file) as f:
                lottery_data = json.load(f)
        
        # Handle both formats: list of ints or list of dicts
        if lottery_data and isinstance(lottery_data[0], dict):
            lottery_history = [d.get('draw', d.get('number', 0)) for d in lottery_data]
        else:
            lottery_history = lottery_data
        
        print(f"  Loading lottery history: {len(lottery_history)} draws from {train_history_file}")
        
        # Compute global features
        global_tracker = GlobalStateTracker(lottery_history, {'mod': 1000})
        global_features = global_tracker.get_global_state()
        
        # Team Beta Fix #1: Prefix with "global_" to prevent namespace collision
        global_features_prefixed = {
            f"global_{k}": v for k, v in global_features.items()
        }
        
        # Team Beta Fix #2: Variance guardrail
        unique_values = len(set(global_features.values()))
        if unique_values <= 1:
            print(f"  ⚠️  WARNING: Global features have no variance ({unique_values} unique values)")
        
        print(f"  ✅ Global features computed: {len(global_features_prefixed)} features")
        
    except Exception as e:
        print(f"  ⚠️  Could not compute global features: {e}")
        global_features_prefixed = {}

all_survivors = []
error_count = 0
files_processed = 0
# [s83b] the merge refuses on any scored row (a row with a seed) carrying an error key (owner rulings 2026-12-03 12:04/12:07, lead
# decision: strict, no tolerance): the worker writes {'seed', 'score': 0.0, 'features': {},
# 'error': ...} when scoring one survivor fails (full_scoring_worker.py:528), and such a row
# must never reach Step 5, on either arm. (The on arm's check_aggregate passes a stamped error
# row -- the worker stamps every row, error rows included, full_scoring_worker.py:810-819 --
# so this check is what refuses it there too.)
_error_rows = []
_error_rows_by_file = {}

for result_file in sorted(results_dir.glob("chunk_*.json")):
    try:
        with open(result_file, 'r') as f:
            chunk_results = json.load(f)

        if isinstance(chunk_results, list):
            for survivor in chunk_results:
                if isinstance(survivor, dict) and 'seed' in survivor:
                    all_survivors.append(survivor)
                    if 'error' in survivor:
                        error_count += 1
                        _error_rows.append((result_file.name, survivor))
                        _error_rows_by_file[result_file.name] = \
                            _error_rows_by_file.get(result_file.name, 0) + 1

        files_processed += 1
        print(f"  ✓ {result_file.name}: {len(chunk_results)} survivors")

    except Exception as e:
        print(f"  ✗ {result_file.name}: {e}")
        error_count += 1

if _error_rows:
    _first_file, _first_row = _error_rows[0]
    print(f"STEP3 MERGE REFUSED: {len(_error_rows)} error row(s)")
    for _name in sorted(_error_rows_by_file):
        print(f"  {_name}: {_error_rows_by_file[_name]} error row(s)")
    print(f"  first error: seed {_first_row.get('seed')} ({_first_file}): {_first_row.get('error')}")
    print("  survivors_with_scores.json is NOT written")
    sys.exit(1)

if not all_survivors:
    print("")
    print("❌ ERROR: No survivors aggregated!")
    print("Check scripts_run_manifest.json for failure details")
    sys.exit(1)

# [s85a, s89a] a row seed must already be an int (the worker writes ints): a string, a float
# (11.9 would count as 11) or a bool is refused, never coerced. Both arms: under on,
# check_aggregate coerces with int() (utils/step2_config.py), so this runs before the off
# arm's seed-set check and before anything is written.
_s81b_bad = [s['seed'] for s in all_survivors
             if isinstance(s, dict) and 'seed' in s and type(s['seed']) is not int]
if _s81b_bad:
    print(f"ERROR: [s81b] Step 3 aggregate refused: "
          f"{len(_s81b_bad)} scored row seed(s) are not integers (first "
          f"{_s81b_bad[0]!r}, {type(_s81b_bad[0]).__name__}); refusing to coerce them")
    sys.exit(1)

# [s81b] off: the scored rows must be this run's: row count and seed set equal the NPZ's. A
# rig that scored an older chunk of the same name (a failed chunk copy used to be hidden)
# would otherwise put wrong rows into Step 5 with no error. On mode is already covered by
# check_aggregate (utils/step2_config.py), so nothing runs here under on.
if _step2_summary is None:
    from utils.survivor_loader import load_survivors
    try:
        _s81b_res = load_survivors(os.environ.get('SURVIVORS_FILE') or
                                   'bidirectional_survivors_binary.npz',
                                   return_format="array")
        _s81b_want = sorted(int(s) for s in _s81b_res.data['seeds'].tolist())
        _s81b_got = sorted(int(s['seed']) for s in all_survivors
                           if isinstance(s, dict) and 'seed' in s)
        if _s81b_got != _s81b_want:
            print(f"ERROR: [s81b] Step 3 aggregate refused (--step2-apply off): scored rows "
                  f"({len(_s81b_got)}) or their seed set differ from the NPZ "
                  f"({len(_s81b_want)} seeds); refusing to write wrong rows")
            sys.exit(1)
        print(f"  [s81b] scored rows equal the NPZ ({len(_s81b_want)} seeds)")
    except Exception as e:                                     # noqa: BLE001 -- any failure to check is a refusal

        print(f"ERROR: [s81b] Step 3 aggregate refused (--step2-apply off): cannot check the "
              f"scored rows against the NPZ: {e}")
        sys.exit(1)

# ============================================================================
# Merge Global Features into Each Survivor
# ============================================================================
# NOTE (Team Beta Fix #2): Global features are replicated per survivor.
# ML libraries don't know they're identical. This is intentional but
# may cause over-weighting in feature importance. Document for future.
# ============================================================================
if global_features_prefixed:
    print(f"  Merging {len(global_features_prefixed)} global features into {len(all_survivors)} survivors...")
    for survivor in all_survivors:
        if 'features' in survivor:
            survivor['features'].update(global_features_prefixed)
        else:
            survivor['features'] = dict(global_features_prefixed)

# Sort by score (highest first)
all_survivors.sort(key=lambda x: x.get('score', 0), reverse=True)

# Save aggregated results
with open(output_file, 'w') as f:
    json.dump(all_survivors, f, indent=2)

# [item 4b] on: the aggregate's record of its pin digest, config identity and chunks
# [item 4c fix 2, F2; Beta X-ITEM4C R1 Q2] written as PENDING only: Phase 6 has not checked
# the output yet. The record is published under its real name after Phase 6 passes
# (publish_step3_record, below Phase 6); a refused Phase 6 removes the pending file.
if _step2_summary is not None:
    import hashlib
    from utils.step2_config import pending_path_for
    _cs = sorted({str(((s.get('metadata') or {}).get('step2') or {}).get('config_sha256'))
                  for s in all_survivors})
    _step2_summary["config_sha256"] = _cs[0] if len(_cs) == 1 else _cs
    _step2_summary["aggregate_file"] = str(output_file)
    _step2_summary["aggregate_sha256"] = hashlib.sha256(output_file.read_bytes()).hexdigest()
    _step2_summary["results_dir"] = str(results_dir)                          # [item 4c fix 2]
    _step2_summary["scoring_jobs_sha256"] = hashlib.sha256(_step2_jobs_bytes).hexdigest()
    _side = pending_path_for(output_file)
    with open(_side, 'w') as f:
        json.dump(_step2_summary, f, indent=2, sort_keys=True)
    print(f"  [item 4b] binding record pending Phase 6: {_side}")

print("")
print("=" * 60)
print("AGGREGATION COMPLETE")
print("=" * 60)
print(f"  Run directory: {results_dir}")
print(f"  Files processed: {files_processed}")
print(f"  Total survivors: {len(all_survivors)}")
print(f"  Errors: {error_count}")
print(f"  Output: {output_file}")

# Validate output format
sample = all_survivors[0]
print("")
print("Sample survivor structure:")
print(f"  Keys: {list(sample.keys())}")
if 'features' in sample:
    # Separate per-seed and global feature counts
    per_seed_count = len([k for k in sample['features'] if not k.startswith('global_')])
    global_count = len([k for k in sample['features'] if k.startswith('global_')])
    print(f"  Per-seed features: {per_seed_count}")
    print(f"  Global features: {global_count}")
    print(f"  Total features: {len(sample['features'])}")
else:
    print("  WARNING: No 'features' key found!")

# Show top 5 by score
print("")
print("Top 5 survivors by score:")
for i, s in enumerate(all_survivors[:5], 1):
    print(f"  {i}. Seed {s['seed']}: score={s.get('score', 0):.4f}")

print("=" * 60)
AGGREGATE_EOF

# ============================================================================
# Phase 6: Validate Output
# ============================================================================
echo ""
echo "Phase 6: Validating output format..."
echo "------------------------------------------------------------"

# [item 4c fix 2, F2] the validator's exit code is kept (set -e would stop here without it),
# so an on run can drop its pending record before it stops; the exit code is unchanged.
_I4C_P6_RC=0
"$PYTHON_LOCAL" << 'VALIDATE_EOF' || _I4C_P6_RC=$?
import json
import sys

output_file = "survivors_with_scores.json"

try:
    with open(output_file) as f:
        data = json.load(f)
    
    if not data:
        print("❌ VALIDATION FAILED: Empty output file")
        sys.exit(1)
    
    sample = data[0]
    
    # Check required keys
    required_keys = ['seed', 'score', 'features']
    missing_keys = [k for k in required_keys if k not in sample]
    
    if missing_keys:
        print(f"❌ VALIDATION FAILED: Missing keys: {missing_keys}")
        sys.exit(1)
    
    # Check feature count (should be 50)
    feature_count = len(sample.get('features', {}))
    if feature_count < 46:
        print(f"❌ VALIDATION FAILED: Only {feature_count} features found (expected 46+)")
        sys.exit(1)
    
    print(f"✅ VALIDATION PASSED")
    print(f"   - {len(data)} survivors")
    print(f"   - {feature_count} features per survivor")
    print(f"   - All required keys present: {required_keys}")
    
except Exception as e:
    print(f"❌ VALIDATION FAILED: {e}")
    sys.exit(1)
VALIDATE_EOF
if [[ $_I4C_P6_RC -ne 0 ]]; then
    if [[ "$STEP2_APPLY" == "on" ]]; then
        rm -f survivors_with_scores.step2_binding.json.pending
        echo "ERROR: [item 4c] Phase 6 refused the output; no Step 3 binding record published (Step 5 on refuses)"
    fi
    exit $_I4C_P6_RC
fi

# [item 4c fix 2, F2; Beta X-ITEM4C R1 Q2] on: Phase 6 passed, so the record is published now,
# by temp file + rename in the same dir, with step3_result (status validated, the run's
# artifact paths and digests). Step 5 on refuses a record without it.
if [[ "$STEP2_APPLY" == "on" ]]; then
    if ! "$PYTHON_LOCAL" - << 'PUBLISH_EOF'
import sys
sys.path.insert(0, '.')
from utils.step2_config import Step2ConfigError, publish_step3_record
try:
    rec = publish_step3_record("survivors_with_scores.json")
except (Step2ConfigError, OSError, ValueError) as e:
    print(f"ERROR: [item 4c] binding record not published: {e}")
    sys.exit(1)
print(f"  [item 4c] binding record published after Phase 6: {rec['step3_result']['record_file']}")
PUBLISH_EOF
    then
        rm -f survivors_with_scores.step2_binding.json.pending
        exit 1
    fi
fi

# ============================================================================
# Done
# ============================================================================
echo ""
echo "============================================================"
echo "✅ STEP 3 COMPLETE: Full Distributed Scoring"
echo "============================================================"
echo "  Output: survivors_with_scores.json"
echo ""
echo "Next: Run Step 4 (Adaptive Meta-Optimizer)"
echo "  python3 adaptive_meta_optimizer.py --survivors survivors_with_scores.json"
echo "============================================================"
