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
_R3_TRAIN="train_history.json"         # [one-dataset guard] the two histories given, same defaults
_R3_HOLDOUT="holdout_history.json"     # as "Default values" below
while [[ $_I4C_N -lt ${#_I4C_ARGS[@]} ]]; do
    case "${_I4C_ARGS[$_I4C_N]}" in
        --train-history)
            _R3_TRAIN="${_I4C_ARGS[$((_I4C_N + 1))]:-}"
            _I4C_N=$((_I4C_N + 2))
            ;;
        --holdout-history)
            _R3_HOLDOUT="${_I4C_ARGS[$((_I4C_N + 1))]:-}"
            _I4C_N=$((_I4C_N + 2))
            ;;
        --survivors|--config|--chunk-size|--forward-survivors|--reverse-survivors)
            _I4C_N=$((_I4C_N + 2))
            ;;
        --step2-apply)
            _I4C_APPLY="${_I4C_ARGS[$((_I4C_N + 1))]:-}"
            _I4C_N=$((_I4C_N + 2))
            ;;
        --dry-run)
            _I4C_DRY=true
            _I4C_N=$((_I4C_N + 1))
            ;; --rescore-margin-s) _I4C_V="${_I4C_ARGS[$((_I4C_N + 1))]-}"; if [[ $((_I4C_N + 1)) -ge ${#_I4C_ARGS[@]} || -z "$_I4C_V" || "$_I4C_V" == -* ]]; then echo "ERROR: [B137] Step 3 refused: --rescore-margin-s needs a number of seconds, got ${_I4C_V:+the option }'${_I4C_V}'${_I4C_V:+ (a value that starts with - is taken as an option, never as the margin)}; nothing was removed, generated or sent. What to do: give the margin as --rescore-margin-s SECONDS, or leave it out to use the registered setting rescore_margin_s"; exit 2; fi; _I4C_N=$((_I4C_N + 2)) ;;   # [B137 r3, Beta R1 Q1] a missing or option-like value is refused here, before the lock, the trap and any removal, so a mistyped command can never drop --dry-run
        *)
            _I4C_N=$((_I4C_N + 1))
            ;;
    esac
done
# [s295a; attack s293a A2; Beta X-ONE-DATASET R1 Q2, Q3 (B-2)] one Step 3 at a time in a run folder.
# The lock is taken here, before anything is removed, copied, generated or sent, and held by this shell
# and every process it starts until they end. A second start in the same folder is refused at once
# (exit 1); it does not wait, and it leaves the running start's files alone. The lock file is
# .step3_run.lock.json in the run folder: empty, git-ignored (*.json), never a results folder.
_S3_LOCK="$PWD/.step3_run.lock.json"
if ! { exec 9>>"$_S3_LOCK"; } 2>/dev/null || ! flock -n 9; then
    echo "ERROR: Step 3 refused: another Step 3 is running in this run folder, or its lock file cannot be opened; nothing was removed, generated or sent. What to do: wait for the other Step 3 in this folder to end, or stop it, then start Step 3 again; if none runs, check that $_S3_LOCK can be written. Details: lock $_S3_LOCK"
    exit 1
fi
# [Beta R1 finding 3] Failed real runs remove the aggregate and history record. Dry runs preserve both.
_S3_KEEP_RESULT="$_I4C_DRY"
_S3_HISTORY_RECORD="survivors_with_scores.history_inputs.json"
_s3_on_exit() {
    local rc=$?
    if [[ $rc -ne 0 && "$_S3_KEEP_RESULT" != "true" ]]; then rm -f survivors_with_scores.json "$_S3_HISTORY_RECORD" "$_S3_HISTORY_RECORD.pending" || true; fi
}
_s3_on_signal() {     # killed: the same, then die by the same signal (the exit status is unchanged)
    trap - EXIT "$1"
    if [[ "$_S3_KEEP_RESULT" != "true" ]]; then rm -f survivors_with_scores.json "$_S3_HISTORY_RECORD" "$_S3_HISTORY_RECORD.pending" || true; fi
    kill -s "$1" "$$"
}
trap _s3_on_exit EXIT
trap '_s3_on_signal TERM' TERM
trap '_s3_on_signal INT' INT
trap '_s3_on_signal HUP' HUP
if [[ "$_S3_KEEP_RESULT" != "true" ]]; then
    rm -f "$_S3_HISTORY_RECORD" "$_S3_HISTORY_RECORD.pending" || exit 1
fi
# [s57f W-1a] the opt-out cannot leave a set WATCHER handed down (TFM_RIG_SET_ID): refused before any
# ssh, scp or rm (the item 4c removal below included); same message and rc as scripts_coordinator.py.
# [s300a; attack s299a B1] checked after the lock and the EXIT trap, so this refusal (exit 2) also
# leaves no earlier survivors_with_scores.json (a dry run keeps it), like every other non-zero stop.
_S57F_SET_ID="${TFM_RIG_SET_ID:-}"     # set -u safe: unset = no id
if [[ "${TFM_RIG_PROFILE:-}" == "config" && -n "${_S57F_SET_ID//[[:space:]]/}" ]]; then
    echo "ERROR: TFM_RIG_PROFILE=config (or --rig-profile config) with TFM_RIG_SET_ID handed down by WATCHER; the --config addresses are not WATCHER's set. Refused." >&2
    exit 2
fi
if [[ "$_I4C_APPLY" == "on" && "$_I4C_DRY" != "true" ]]; then
    rm -f survivors_with_scores.step2_binding.json
    rm -f survivors_with_scores.step2_binding.json.pending     # [item 4c fix 2, F2] an unpublished one
fi

# [one-dataset guard; s203a, s209a, s245a, s249a, s255a; docs/drafts/one_dataset_b2_20261210/]
# Default mode (--step2-apply off): every job reads its histories at /dev/shm/prng/step3/<file
# name> (generate_step3_scoring_jobs.py:240-241), and the preload below fills those copies from
# the default-named files of this folder, whatever was given on the command line. So the files
# given must hold the same bytes under the same file names; otherwise the workers would score with
# other draws than the merge (which reads the given train file), or look for a file no node has,
# and nothing would say so. Refused here, before the preload: no ssh, no scp, no job. A given
# history that is missing is refused too. On is not checked: its jobs are bound to the given files
# by sha256 (item 4c).
# Any later mismatch with the two hashes taken here fails the step, exit 3 (owner rulings 2026-12-02
# 10:57, Q3, and 2026-12-11 07:10: normal runs too). Every ERROR line of the guard holds one
# "What to do:" sentence, before the hashes: WATCHER's alert keeps 600 characters of a line.
_r3_sha() { local h=""; if [[ -f "$1" && -r "$1" ]]; then h=$(sha256sum < "$1" | cut -c1-64) || true; fi; echo "${h:-missing}"; }
_r3_or_step1() {   # Step 1 can make these files again only if they are this folder's own two
    local f
    for f in "$@"; do
        [[ "$(dirname -- "$f")" -ef . && "$(basename -- "$f")" =~ ^(train|holdout)_history.json$ ]] || return 0
    done
    echo " (or start again from Step 1, which writes both history files)"
}
_r3_guard() {   # given path, its sha256, the default name the preload copies
    local want what todo
    want=$(_r3_sha "$3")
    if [[ "$2" != "$want" || "$2" == "missing" || "$(basename -- "$1")" != "$3" ]]; then
        if [[ -z "$1" ]]; then
            what="is an empty name"
            todo="give the option a file name or leave it out, then start Step 3 again"
        elif [[ "$2" == "missing" ]]; then
            what="is missing, is not a file or cannot be read"
            todo="put that file back$(_r3_or_step1 "$1"), then start Step 3 again"
        elif [[ "$(basename -- "$1")" != "$3" ]]; then
            what="has another file name than $3, the file of the run folder that its jobs would read"
            todo="if the given file is the right one, copy it over $3 in the run folder and leave the option out, then start Step 3 again"
        elif [[ "$want" == "missing" ]]; then
            what="would not be read by its jobs: they read $3 of the run folder, which is missing or cannot be read"
            todo="copy the given file to $3 in the run folder, then start Step 3 again"
        else
            what="is not the $3 of the run folder, which its jobs would read"
            todo="decide which of the two is right, copy the given file over $3 in the run folder or leave the option out, then start Step 3 again"
        fi
        echo "ERROR: [one-dataset guard] the history given to Step 3, $1, $what; no job generated or sent. What to do: $todo. Details: given file sha256 $2; $PWD/$3 sha256 $want"
        exit 3
    fi
}
_r3_compare() {   # the train and the holdout file, and their sha256 now, against the hashes taken above:
    R3_CHANGED=""          # "" = both are still the same
    R3_CHANGED_SHA=""      # the hashes, for the details
    local name path was now
    while read -r name was now path; do
        [[ "$was" != "$now" ]] || continue
        R3_CHANGED="${R3_CHANGED:+$R3_CHANGED and }$name $([[ "$now" == "missing" ]] && echo "was removed or made unreadable" || echo "was changed")"
        R3_CHANGED_SHA="${R3_CHANGED_SHA:+$R3_CHANGED_SHA; }$path sha256 $was, now $now"
    done <<< "train_history.json $R3_TRAIN_SHA $3 $1
holdout_history.json $R3_HOLDOUT_SHA $4 $2"
}
# [s287a; Beta X-ONE-DATASET R1 Q9, open point 2 (B5); s295a, attack s293a A1, A2] this run's results
# folder: the one folder that did not exist before this run's jobs were sent. Exactly one, never "the
# newest by date", never a folder that was there before: a folder of an earlier start is never pulled
# into, read again, recorded or merged. A folder that was there before and whose manifest was written
# while the jobs ran stops the run (exit 1). [s297a; owner 2026-12-11 20:29] scripts_coordinator.py now
# gives each start its own folder (run id with a random part) and refuses, rc 2, before any job, when that
# folder already exists; so only something other than this run's coordinator can now write such a
# manifest. This check stays as the second line. One line per folder: its name, then its manifest's inode
# and change time.
_step3_run_dirs() {
    local d
    for d in full_scoring_results/full_scoring_results_*; do
        [[ -d "$d" ]] || continue
        echo "$d $(stat -c '%i %z' "$d/scripts_run_manifest.json" 2>/dev/null || echo -)"
    done
}
# [s287a; Beta R1 finding 3] a refused start leaves no earlier survivors_with_scores.json: [s295a] the
# EXIT trap at the top does it for every non-zero exit (it replaced the call at each refusal).
R3_RESTORE_TODO="make sure no other run is writing to the run folder and that both history files in it are the right ones, then start Step 3 again"
R3_TRAIN_SHA=""                        # stays empty on an on run
R3_HOLDOUT_SHA=""
if [[ "$_I4C_APPLY" != "on" ]]; then
    R3_TRAIN_SHA=$(_r3_sha "$_R3_TRAIN")
    R3_HOLDOUT_SHA=$(_r3_sha "$_R3_HOLDOUT")
    _r3_guard "$_R3_TRAIN" "$R3_TRAIN_SHA" train_history.json
    _r3_guard "$_R3_HOLDOUT" "$R3_HOLDOUT_SHA" holdout_history.json
fi
unset _I4C_APPLY _I4C_DRY _I4C_ARGS _I4C_N _R3_TRAIN _R3_HOLDOUT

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

# [one-dataset guard] off: the preload copied the default-named files as they are NOW. They must
# still be the files checked above. A change after this line is caught before dispatch: the use-time
# re-check compares the copies with the default-named files as they are then, and [s245a F1] below
# compares those with the hashes checked above.
if [[ -n "$R3_TRAIN_SHA" ]]; then
    _r3_compare "$PWD/train_history.json" "$PWD/holdout_history.json" "$(_r3_sha train_history.json)" "$(_r3_sha holdout_history.json)"
    if [[ -n "$R3_CHANGED" ]]; then
        echo "ERROR: [one-dataset guard] $R3_CHANGED while this run was starting; no job generated or sent. What to do: $R3_RESTORE_TODO. Details: $R3_CHANGED_SHA"
        exit 3
    fi
fi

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
            ;; --rescore-margin-s) B137_MARGIN_ARG="$2"; shift 2 ;;   # [s444a] registered setting rescore_margin_s (B137 re-score)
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
    local names=("$@") probe out rc=0 line n got ready=0 nodir=0 ended=0 odd="" short="" begun=0 eof eot="<s672a:end>" k=0 want wants=()   # [B137 r4, F5] odd: reply lines that fail the check without being whole; short: the same for lines without a full sha256; begun: the probe's first line was read; eot: put after the last byte received, eof=1: this line was still open there (cut); k: file lines so far; wants: the expected sha256 in the order the probe prints the files
    local -A seen=()
    probe=$(_ramdisk_recheck_probe "$dir" "${names[@]}"); for n in "${names[@]}"; do wants+=("${_RC_WANT[$n]:-}"); done
    if [ "$node" = "localhost" ]; then
        out=$(bash -c "$probe" 2>/dev/null || rc=$?; printf %s "$eot"; exit "$rc") || rc=$?
    else
        # same call shape as ramdisk_preload.sh verify_ramdisk_files (ssh NODE "CMD"), so every
        # harness that models the preload's ssh also models this probe
        out=$(ssh "$node" "$probe" 2>/dev/null || rc=$?; printf %s "$eot"; exit "$rc") || rc=$?
    fi
    # parsed in bash, no pipes: under the callers' set -o pipefail an early-exiting reader
    # (grep -q, awk exit) can fail a pipeline and turn a good reply into a refusal
    while IFS= read -r line; do eof=0; [[ "$line" != *"$eot" ]] || { eof=1; line=${line%"$eot"}; }
        [[ "$begun" -eq 1 || "$line" != S109F_@(READY|NOREADY|NODIR) ]] || { begun=1; k=0; short=""; }; case "$line" in   # [r4c] a line before the probe's first line is a login text: no file line, and no evidence unless it holds a full sha256
            S109F_END)     ended=1 ;;
            S109F_READY)   ready=1 ;;
            S109F_NODIR)   nodir=1 ;;
            *) [[ "$line" != "S109F_"@(SHA|MISSING)" "* ]] || k=$((k+1)); want="${wants[k>0?k-1:0]:-}"; n=${line#S109F_SHA }; got=${n%% *}; n=${n#* }; if [[ "$line" == "S109F_SHA $got $n" && -n "$n" && -n "${_RC_WANT[$n]:-}" ]]; then [[ "${seen[$n]:-}" =~ ^[0-9a-f]{64}$ && "${seen[$n]}" != "${_RC_WANT[$n]}" ]] || seen[$n]=$got; want="${_RC_WANT[$n]:-}"; [[ ! "$got" =~ ^[0-9a-f]{64}$ ]] || continue; fi; [[ ! "$line" =~ [[:xdigit:]]{64} ]] || odd="${odd:+$odd$'\n'}$dir: sha256 ${BASH_REMATCH[0]:0:12} in a reply line that is incomplete or unreadable"; [[ "$line" != "S109F_SHA "* || "$line" =~ [[:xdigit:]]{64} || ( "$eof" -eq 1 && "$want" == "${line#S109F_SHA }"* ) ]] || { [[ "$got" =~ ^[[:xdigit:]]* ]]; short="${short:+$short$'\n'}$dir: sha256 ${BASH_REMATCH[0]:0:12} (cut or damaged, and not how the source's ${want:0:12} goes) in a reply line that is incomplete or unreadable"; } ;;   # [B137 r4, F5; owner 2026-12-23 8:54 AM] whole = a full sha256 and a complete expected name; a line that is not whole fails the check when it holds a full sha256, or [r4b, r4c; rulings 2026-12-23 10:40 AM, 2:22 PM] when it starts "S109F_SHA " and what follows is not exactly the expected characters (a space, a line end or a name too early included); only a line the reply broke off in, with every character received right (or none), is no answer; any other line: as before
        esac
    done <<< "$out"; odd="$odd${short:+${odd:+$'\n'}$short}"
    if [ "$rc" -ne 0 ] || [ "$ended" -ne 1 ]; then
        echo "UNAVAILABLE: no complete reply from the node (exit $rc); copies not re-read"; for n in "${names[@]}"; do got="${seen[$n]:-}"; if [[ "$got" =~ ^[0-9a-f]{64}$ && "$got" != "${_RC_WANT[$n]}" ]]; then echo "$dir/$n: sha256 ${got:0:12} != source ${_RC_WANT[$n]:0:12} (in a reply that did not end, exit $rc)"; fi; done   # [B137 r3, Beta R1 Q6] a full digest of other bytes is still seen in a reply that did not end, listed after the UNAVAILABLE line (a digest of fewer than 64 hex is judged in the reader above)
        [ -z "$odd" ] || echo "$odd"; return 0
    fi
    [ -z "$odd" ] || echo "$odd"; if [ "$nodir" -eq 1 ]; then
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
        echo "ERROR: Step 3 ramdisk copies failed the use-time re-check; no jobs dispatched. What to do: see the re-check lines in this run's output for the file or machine, make sure no other run is writing to the run folder or to $RAMDISK_DIR, then start Step 3 again."
        exit 3
    fi
fi
# [s245a F1] off: the re-check above compared every node's copies with the default-named files as
# they were at that moment (_RC_WANT). Another start in this folder may have replaced both since the
# top of this script, so those hashes must also be the ones checked there. (Empty R3_TRAIN_SHA: on.)
_r3_mark() { stat -c '%n %i %s %z' "$RAMDISK_DIR/train_history.json" "$RAMDISK_DIR/holdout_history.json" 2>/dev/null || echo "no copies"; }
if [[ -n "${R3_TRAIN_SHA:-}" ]]; then
    declare -gA _RC_WANT                 # keeps its content; empty behind a preload stub
    _r3_compare "$PWD/train_history.json" "$PWD/holdout_history.json" \
        "${_RC_WANT[train_history.json]:-$(_r3_sha train_history.json)}" \
        "${_RC_WANT[holdout_history.json]:-$(_r3_sha holdout_history.json)}"
    if [[ -n "$R3_CHANGED" ]]; then
        echo "ERROR: [one-dataset guard] $R3_CHANGED after this run checked it, before any job was sent; no job sent. What to do: $R3_RESTORE_TODO. Details: $R3_CHANGED_SHA"
        exit 3
    fi
    # [s255a] localhost's two copies as they are now (inode, size, change time): a copy that is replaced
    # while the jobs run and put back before they end has the right hash again, but not the same mark.
    if declare -F verify_ramdisk_files >/dev/null; then R3_MARK=$(_r3_mark); fi
fi

# ============================================================================
# Phase 3: Execute Distributed Jobs (UPDATED: uses scripts_coordinator.py)
# ============================================================================
echo ""
echo "Phase 3: Executing distributed jobs..."
echo "------------------------------------------------------------"

# [s287a] the results folders as they are before the jobs are sent (Phase 4 takes the one made now)
STEP3_DIRS_BEFORE=$(_step3_run_dirs)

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

# [s287a; Beta X-ONE-DATASET R1 Q9; s295a, attack s293a A1, A2] this run's directory (scripts_coordinator
# creates run-scoped dirs): the one made since STEP3_DIRS_BEFORE. Not the newest by date (was ls -td), and
# never one that was there before. The EXIT trap removes any survivors_with_scores.json on these stops.
declare -A _S3_BEFORE=()
while IFS= read -r _S3_L; do [[ -z "$_S3_L" ]] || _S3_BEFORE[${_S3_L%% *}]="$_S3_L"; done <<< "${STEP3_DIRS_BEFORE:-}"
LATEST_RUN=""
_S3_MINE=""            # made since the snapshot
_S3_WRITTEN=""         # there before, its manifest written since (not counted as this run's: refused)
while IFS= read -r _S3_L; do
    [[ -n "$_S3_L" ]] || continue
    if [[ -z "${_S3_BEFORE[${_S3_L%% *}]+x}" ]]; then
        _S3_MINE="${_S3_MINE:+$_S3_MINE }${_S3_L%% *}"
    elif [[ "$_S3_L" != "${_S3_BEFORE[${_S3_L%% *}]}" && "$_S3_L" != *" -" ]]; then
        _S3_WRITTEN="${_S3_WRITTEN:+$_S3_WRITTEN }${_S3_L%% *}"
    fi
done <<< "$(_step3_run_dirs)"
if [[ "$_S3_MINE" == *" "* || ( -n "$_S3_MINE" && -n "$_S3_WRITTEN" ) ]]; then
    echo "ERROR: Step 3 FAILED, nothing merged: more than one results folder was made or written while this run's jobs ran, so which one is this run's is not proven. What to do: make sure no other Step 3 runs in this folder, then start Step 3 again. Details: made $_S3_MINE; written ${_S3_WRITTEN:-none}"
    exit 1
fi
if [[ -n "$_S3_WRITTEN" ]]; then     # [s300a; attack s299a B2] the names go in the Details, after "What to do"
    echo "ERROR: Step 3 FAILED, nothing merged: no new results folder was made; the results folder named in the Details was there before this run's jobs were sent and its manifest was written while they ran (this run's coordinator makes a new folder and refuses one that exists, so another process wrote it), so it may now hold files of two starts and is never taken as this run's. What to do: find what else wrote into full_scoring_results/ in this run folder and stop it, then start Step 3 again. Details: $_S3_WRITTEN"
    exit 1
fi
LATEST_RUN="$_S3_MINE"
unset _S3_BEFORE _S3_L _S3_MINE _S3_WRITTEN

if [[ -z "$LATEST_RUN" ]]; then
    echo "ERROR: No run directory found in full_scoring_results/ that this run made; a folder that was there before is never used. What to do: read what scripts_coordinator.py printed in this run's output, then start Step 3 again."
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
    
    # [B137] a holding folder per rig, never the folder the merge reads (utils/step3_results.py decide)
    mkdir -p "$LATEST_RUN/pulled/$NODE"
    
    # Pull result files from run-scoped directory; [B137] the decision takes only the files the job record gives it
    scp -q ${REMOTE_USER}@${NODE}:${REMOTE_BASE}/full_scoring_results/${RUN_NAME}/*.json \
        "$LATEST_RUN/pulled/$NODE/" 2>/dev/null || echo "    (no results from $NODE)"
    
done

# Also include local results (from zeus GPUs)
if [[ -d "$LATEST_RUN" ]]; then
    echo "  ← localhost (already local)"
fi

echo "✓ Results pulled"

# [one-dataset guard; CLAUDE.md section 1 rule 9; s245a F1, F2; s249a B2-B4, B6, B7; s255a] off: the
# jobs are done. Check that what this run used is still what it checked, record it, and fail the step
# if that is not proven (owner ruling 2026-12-11 07:10):
#   - the ramdisk copies, re-read against R3_TRAIN_SHA and R3_HOLDOUT_SHA. Localhost always; a remote
#     node only when it was sent jobs: the run manifest counts them per node (unreadable, or not this
#     run's job count: every node that took the chunks is read). One value per node in the record:
#       matched      right bytes
#       mismatch     other bytes were seen there
#       copies_gone  copies missing or incomplete; no other bytes seen (a rig that restarted)
#       ready_gone   both copies right, only the ready mark gone (a reload that stopped part way?) [s287a]
#       no_answer    silent after 3 tries; nothing was seen
#       rewritten    localhost only: right bytes, but written to since dispatch (R3_MARK)
#       no_jobs      not read, it scored nothing
#   - the given train file, which the merge reads next, and the given holdout file.
# The record (history_inputs): "matched" is true only when everything was read again and matched, false
# with the reason in "mismatch", and null when no other bytes were seen but something is not proven
# ("not_confirmed" says what). No record possible fails the step too. [s287a] Written here, it is never
# true: the merge (Phase 5) reads the train file once more and writes its own outcome, true only then;
# the step passes only after that write.
# On records both histories in its own binding record (item 4c).
R3_REREAD_TRIES=3
R3_REREAD_WAIT_S=5
_r3_names() {          # "a b c" as "a, b, c"; more than 6 names: the first 6 "and N more"
    local -a n=($1)
    local out
    out=$(printf '%s, ' "${n[@]:0:6}")
    out="${out%, }"
    if [[ ${#n[@]} -gt 6 ]]; then out="$out and $((${#n[@]} - 6)) more"; fi
    echo "$out"
}
_r3_failed() {         # what happened, what to do, details: one ERROR line per reason
    R3_ERRORS="${R3_ERRORS}ERROR: [one-dataset guard] Step 3 FAILED, nothing merged: $1. What to do: $2. Details: ${3//$'\n'/; }"$'\n'
}
if [[ "$STEP2_APPLY" != "on" ]]; then
    R3_MANIFEST="$LATEST_RUN/scripts_run_manifest.json"
    R3_ERRORS=""
    R3_COPIES=""            # "node=value ..." for the record
    R3_MISMATCH=""          # for the record: other bytes were seen
    R3_NOT_CONFIRMED=""     # for the record: not proven, no other bytes seen
    if declare -F verify_ramdisk_files >/dev/null; then      # a preload stub makes no copies
        # "known" and the nodes that were sent jobs, or nothing
        R3_SENT_JOBS=$("$PYTHON_LOCAL" - sent-jobs "$R3_MANIFEST" "$NUM_JOBS" << 'SENT_JOBS_EOF'
import json, sys
try:
    with open(sys.argv[2]) as f:
        jobs = {h: int(n["jobs"]) for h, n in json.load(f)["nodes"].items()}
    if sum(jobs.values()) == int(sys.argv[3]):
        print("known", *[h for h, n in jobs.items() if n])
except (OSError, ValueError, KeyError, TypeError, AttributeError):
    pass
SENT_JOBS_EOF
        ) || R3_SENT_JOBS=""
        declare -A R3_NODES=() R3_SAID=()                    # per value: the nodes, and what was seen there
        for NODE in $_RAMDISK_VERIFIED_NODES; do
            if [[ "$NODE" != "localhost" ]]; then            # localhost also runs every retried job
                if [[ " $STEP2_DOWN_NODES " == *" $NODE "* ]] ||
                   [[ "$R3_SENT_JOBS" == known* && " $R3_SENT_JOBS " != *" $NODE "* ]]; then
                    R3_COPIES="$R3_COPIES $NODE=no_jobs"
                    continue
                fi
            fi
            R3_CONFLICT=""; for (( R3_TRY = 1; ; R3_TRY++ )); do      # [B137 r3, Beta R1 Q6] R3_CONFLICT: other bytes seen in any try's reply, kept across tries
                R3_BAD=$(_ramdisk_recheck_node "$NODE" "$RAMDISK_DIR" train_history.json holdout_history.json); [[ "$R3_BAD" != "UNAVAILABLE:"*": sha256 "* ]] || R3_CONFLICT="${R3_CONFLICT:+$R3_CONFLICT$'\n'}${R3_BAD#*$'\n'}"
                [[ "$R3_BAD" == "UNAVAILABLE:"* && "$R3_TRY" -lt "$R3_REREAD_TRIES" ]] || break
                echo "  [one-dataset guard] $NODE did not answer (try $R3_TRY of $R3_REREAD_TRIES); asking again in ${R3_REREAD_WAIT_S}s"
                sleep "$R3_REREAD_WAIT_S"
            done; [[ "$R3_BAD" != "UNAVAILABLE:"* || -z "$R3_CONFLICT" ]] || R3_BAD="$R3_CONFLICT"   # [B137 r3, Beta R1 Q6 (i), (ii)] no complete answer, but other bytes were seen: a mismatch (stop), never "no answer" (which B137 discards and re-scores)
            R3_VALUE=matched
            if [[ "$R3_BAD" == "UNAVAILABLE:"* ]]; then
                R3_VALUE=no_answer
            elif [[ "$R3_BAD" == *": sha256 "* ]]; then
                R3_VALUE=mismatch
            elif [[ "$R3_BAD" == "$RAMDISK_DIR/.ready: missing" ]]; then
                R3_VALUE=ready_gone            # [s287a; Beta R1 Q5] both copies right, only the ready mark gone
            elif [[ -n "$R3_BAD" ]]; then
                R3_VALUE=copies_gone
            elif [[ "$NODE" == "localhost" && "$(_r3_mark)" != "$R3_MARK" ]]; then
                R3_VALUE=rewritten
                R3_BAD="right sha256, but written to since the jobs were sent"
            fi; if [[ -n "$R3_CONFLICT" && " mismatch no_answer " != *" $R3_VALUE "* ]]; then R3_VALUE=mismatch; R3_BAD="$R3_CONFLICT; a later reply did not show them, which does not clear them"; fi   # [B137 r3, Beta R1 Q6 (iii); changes the one-dataset guard as it was on main before B137] a complete answer after a try that showed other bytes does not clear them: still a mismatch (stop)
            R3_COPIES="$R3_COPIES $NODE=$R3_VALUE"
            [[ "$NODE" != "localhost" && " no_answer copies_gone ready_gone " == *" $R3_VALUE "* ]] || R3_NODES[$R3_VALUE]="${R3_NODES[$R3_VALUE]:-} $NODE"   # [B137] such a rig is discarded below, not failed
            R3_SAID[$R3_VALUE]="${R3_SAID[$R3_VALUE]:+${R3_SAID[$R3_VALUE]}; }$NODE: ${R3_BAD//$'\n'/; }"
        done
        if [[ -n "${R3_NODES[mismatch]:-}" ]]; then
            R3_WHAT="the history copies on $(_r3_names "${R3_NODES[mismatch]}") are not the ones the jobs were sent to"; if [[ "${R3_SAID[mismatch]}" == *"incomplete or unreadable"* ]]; then R3_WHAT="$R3_WHAT, or the reply was incomplete or unreadable, which counts the same"; fi   # [B137 r4, F5]
            R3_MISMATCH="$R3_WHAT (${R3_SAID[mismatch]})"
            _r3_failed "$R3_WHAT" "make sure no other run uses $RAMDISK_DIR on these machines, then start Step 3 again, which copies the files afresh" "${R3_SAID[mismatch]}"
        fi
        if [[ -n "${R3_NODES[copies_gone]:-}" ]]; then
            R3_WHAT="the history copies on $(_r3_names "${R3_NODES[copies_gone]}") are gone or incomplete after the jobs, so what the jobs there read is not proven; no other draws were seen"
            R3_NOT_CONFIRMED="$R3_WHAT (${R3_SAID[copies_gone]})"
            _r3_failed "$R3_WHAT" "check whether these machines restarted or their ramdisk was cleared, then start Step 3 again, which copies the files afresh" "${R3_SAID[copies_gone]}"
        fi
        if [[ -n "${R3_NODES[ready_gone]:-}" ]]; then
            R3_WHAT="the ready mark of the history copies on $(_r3_names "${R3_NODES[ready_gone]}") is gone after the jobs; both copies there still hold the right bytes, but a reload that stopped part way is not ruled out, so what the jobs there read is not proven"
            R3_NOT_CONFIRMED="${R3_NOT_CONFIRMED:+$R3_NOT_CONFIRMED; }$R3_WHAT (${R3_SAID[ready_gone]})"
            _r3_failed "$R3_WHAT" "see whether these machines restarted or their ramdisk was cleared or reloaded, then start Step 3 again to copy them afresh; a start by hand needs verified copies on localhost, not just another rig answering" "${R3_SAID[ready_gone]}"
        fi
        if [[ -n "${R3_NODES[no_answer]:-}" ]]; then
            R3_WHAT="no answer after the jobs from $(_r3_names "${R3_NODES[no_answer]}") ($R3_REREAD_TRIES tries), so what the jobs there read is not proven; no mismatch was seen"
            R3_NOT_CONFIRMED="${R3_NOT_CONFIRMED:+$R3_NOT_CONFIRMED; }$R3_WHAT (${R3_SAID[no_answer]})"
            _r3_failed "$R3_WHAT" "check these rigs, then start Step 3 again; WATCHER's preflight blocks Step 3 while a rig is silent unless the preflight is missing or stops on an error, and a start by hand leaves a silent rig out but goes ahead only while localhost holds verified copies; another rig answering is not enough" "${R3_SAID[no_answer]}"
        fi
        if [[ -n "${R3_NODES[rewritten]:-}" ]]; then
            R3_WHAT="the history copies on localhost were written to while the jobs ran; they hold the right draws again, but what the jobs read is not proven"
            R3_NOT_CONFIRMED="${R3_NOT_CONFIRMED:+$R3_NOT_CONFIRMED; }$R3_WHAT"
            _r3_failed "$R3_WHAT" "make sure no other run uses $RAMDISK_DIR on this machine, then start Step 3 again" "${R3_SAID[rewritten]}"
        fi
    fi
    R3_MERGE_SHA=$(_r3_sha "$TRAIN_HISTORY")
    _r3_compare "$TRAIN_HISTORY" "$HOLDOUT_HISTORY" "$R3_MERGE_SHA" "$(_r3_sha "$HOLDOUT_HISTORY")"
    if [[ -n "$R3_CHANGED" ]]; then
        R3_WHAT="$R3_CHANGED while the jobs ran ($R3_CHANGED_SHA)"
        if [[ "$R3_CHANGED" == *"was changed"* ]]; then      # a file that is only gone shows no other draws
            R3_MISMATCH="${R3_MISMATCH:+$R3_MISMATCH; }$R3_WHAT"
        else
            R3_NOT_CONFIRMED="${R3_NOT_CONFIRMED:+$R3_NOT_CONFIRMED; }$R3_WHAT"
        fi
    fi
    # [s277a] where the advice finds the hashes of the right files: WATCHER's alert can cut the details
    R3_PUT_BACK="history_inputs.train.sha256 and history_inputs.holdout.sha256 in $R3_MANIFEST"
    if [[ ! -f "$R3_MANIFEST" ]]; then
        R3_PUT_BACK="the earlier sha256 given for each under Details in this run's output"   # [s316a; Beta R2 Q4] affected files only
        _r3_failed "the history sha256s were not recorded: there is no run manifest" \
            "compare the manifest path scripts_coordinator.py printed in this run's output with $LATEST_RUN and read that output for why it is missing, then start Step 3 again" "$R3_MANIFEST"
    elif ! "$PYTHON_LOCAL" - "$R3_MANIFEST" "$TRAIN_HISTORY" "$R3_TRAIN_SHA" "$HOLDOUT_HISTORY" \
            "$R3_HOLDOUT_SHA" "$R3_MERGE_SHA" "$R3_MISMATCH" "$R3_NOT_CONFIRMED" "$R3_COPIES" << 'HISTORY_RECORD_EOF'
import json, os, sys
path, train, train_sha, holdout, holdout_sha, merge_sha, mismatch, not_confirmed, copies = sys.argv[1:10]
with open(path) as f:
    manifest = json.load(f)
manifest["history_inputs"] = {"train": {"path": train, "sha256": train_sha},
                              "holdout": {"path": holdout, "sha256": holdout_sha},
                              "train_at_merge_sha256": merge_sha,
                              "copies_after_jobs": dict(c.rsplit("=", 1) for c in copies.split()),
                              "matched": False if mismatch else None}
if mismatch:
    manifest["history_inputs"]["mismatch"] = mismatch
# [s287a; Beta R1 Q10] never true here: the merge reads the train file after this, and only the merge,
# after its own read matched, writes matched: true (Phase 5). Until then: not proven, and why.
if not_confirmed or not mismatch:
    manifest["history_inputs"]["not_confirmed"] = not_confirmed or "the merge has not read the train history yet"
tmp = path + ".tmp"
try:
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
finally:
    if os.path.isfile(tmp):              # a failed write leaves no half file behind
        os.unlink(tmp)
HISTORY_RECORD_EOF
    then
        R3_PUT_BACK="the earlier sha256 given for each under Details in this run's output"   # [s316a; Beta R2 Q4] affected files only
        _r3_failed "the history sha256s were not recorded: writing them to the run manifest failed" \
            "read the Python error in this run's output and remove its cause, for example a full disk, then start Step 3 again" "$R3_MANIFEST"
    fi
    if [[ -n "$R3_CHANGED" ]]; then
        _r3_failed "$R3_CHANGED while the jobs ran, so this run's history files are not the ones its jobs were sent" \
            "make sure no other run writes to these files, put back the ones with $R3_PUT_BACK$(_r3_or_step1 "$TRAIN_HISTORY" "$HOLDOUT_HISTORY"), then start Step 3 again" "$R3_CHANGED_SHA"
    fi
    if [[ -n "$R3_ERRORS" ]]; then        # [s295a] the EXIT trap removes survivors_with_scores.json [s89a]
        printf '%s' "$R3_ERRORS"
        exit 3
    fi
fi

# [B137; owner 2026-12-11 08:57 and 12:11 (all five answers of SIZE_B137_s269a.md section 5)] in the check
# above, a rig (never localhost, the checked machine) that is no_answer, copies_gone or ready_gone (owner
# 2026-12-19 12:55, point 1) is left out of R3_NODES, so it does not fail the step there; mismatch, localhost
# ready_gone, rewritten and a changed history file still stop the run (answer 1). The pulled
# files are sorted by the job record of the manifest (which job went to which machine): a rig whose check
# said matched (on, or no check: not asked) and whose files all arrived and parse is accepted, and only the
# files given to it move into this run's folder (B135); a rig that is silent, lost its copies, or whose files
# did not all arrive is discarded for this run (its files go to discarded/ with their sha256), and all its jobs
# are re-scored on localhost, once, by scripts_coordinator.py --continue-manifest, which refuses (rc 4) when
# they would not fit in what is left of WATCHER's Step 3 limit. Default mode then checks localhost's copies
# and both history files again (answer 4: not the rigs already accepted). The run finishes with a WARNING
# and the record (discarded, rescored, copies_after_rescore in the manifest); the Telegram text comes with
# the next WATCHER change (answer 5). history_inputs.matched: true (written by the merge) now means: every
# machine whose rows were merged was read again and matched.
B137_MANIFEST="$LATEST_RUN/scripts_run_manifest.json"
B137_STATES=()
if [[ "$STEP2_APPLY" != "on" && -n "${R3_COPIES// /}" ]]; then B137_STATES=(--states "$R3_COPIES"); fi
B137_RC=0
B137_OUT=$("$PYTHON_LOCAL" utils/step3_results.py decide --manifest "$B137_MANIFEST" --run-dir "$LATEST_RUN" \
    --pulled-nodes "$PULL_NODES" "${B137_STATES[@]}") || B137_RC=$?
printf '%s\n' "$B137_OUT" | grep -v '^REDO ' || true
if [[ $B137_RC -ne 0 ]]; then exit 3; fi
B137_REDO=$(printf '%s\n' "$B137_OUT" | sed -n 's/^REDO //p')
if [[ -n "$B137_REDO" && "$B137_REDO" != "-" ]]; then
    B137_LIMIT_S=$("$PYTHON_LOCAL" utils/step3_results.py limit-s 2>/dev/null) || B137_LIMIT_S=""
    if [[ ! "$B137_LIMIT_S" =~ ^[0-9]+$ ]]; then
        echo "ERROR: [B137] Step 3 FAILED, nothing merged: the results of $B137_REDO were discarded and WATCHER's Step 3 time limit cannot be read, so whether their jobs fit is not known. What to do: run python3 utils/step3_results.py limit-s in this folder and remove the cause of its error, then start Step 3 again. Details: ${B137_LIMIT_S:-no output}"
        exit 3
    fi
    # [s444a; owner 2026-12-19 19:28] the time left is WATCHER's limit less the seconds this shell has run
    # (a limit of 0 is no limit, as WATCHER treats it: agents/watcher_agent.py:3768); the coordinator's stop
    # comes the registered margin (rescore_margin_s; --rescore-margin-s overrides it) before that is used up.
    # Its refusals and its stop print no ERROR line: the one ERROR line of each stop is printed here.
    B137_LEFT="$((B137_LIMIT_S - SECONDS))"
    if [[ "$B137_LIMIT_S" == "0" ]]; then B137_LEFT=none; fi
    B137_MARGIN=()
    if [[ -n "${B137_MARGIN_ARG:-}" ]]; then B137_MARGIN=(--rescore-margin-s "$B137_MARGIN_ARG"); fi
    echo "  [B137] re-scoring the jobs of $B137_REDO on localhost (${SECONDS}s of ${B137_LIMIT_S}s used; time left passed: $B137_LEFT)"
    if [[ "$STEP2_APPLY" == "on" ]]; then
        "$PYTHON_LOCAL" scripts_coordinator.py --jobs-file scoring_jobs.json --continue-manifest "$B137_MANIFEST" \
            --redo-nodes "$B137_REDO" --time-left-s "$B137_LEFT" "${B137_MARGIN[@]}" || B137_RC=$?
    else
        TFM_STEP23_VERIFIED_NODES="$_RAMDISK_VERIFIED_NODES" "$PYTHON_LOCAL" scripts_coordinator.py --jobs-file scoring_jobs.json \
            --continue-manifest "$B137_MANIFEST" --redo-nodes "$B137_REDO" --time-left-s "$B137_LEFT" "${B137_MARGIN[@]}" || B137_RC=$?
    fi
    if [[ $B137_RC -eq 5 ]]; then           # [owner 2026-12-19 12:55, point 3] stopped while it ran
        "$PYTHON_LOCAL" utils/step3_results.py overran --manifest "$B137_MANIFEST" --rigs "$B137_REDO" --limit-s "$B137_LIMIT_S" || true   # always one ERROR line, exit 3
        exit 3
    elif [[ $B137_RC -eq 4 ]]; then
        echo "ERROR: [B137] Step 3 FAILED, nothing merged: the jobs of $B137_REDO, whose results were discarded, would not fit in WATCHER's Step 3 limit of ${B137_LIMIT_S}s on localhost, less the margin of the re-score's stop (owner 2026-12-11 12:11: the run stops). What to do: check these rigs, then start Step 3 again. Details: see the coordinator's \"[B137] re-score refused\" line above; record in $B137_MANIFEST"
        exit 3
    elif [[ $B137_RC -ne 0 ]]; then
        "$PYTHON_LOCAL" utils/step3_results.py moves --manifest "$B137_MANIFEST" || true   # where each file it moved really is
        echo "ERROR: [B137] Step 3 FAILED, nothing merged: the re-score on localhost of the jobs of $B137_REDO did not finish (coordinator exit $B137_RC). What to do: read the coordinator's lines above for the job or the refusal, then start Step 3 again. Details: $B137_MANIFEST"
        exit 3
    fi
fi
if [[ -n "$B137_REDO" && "$B137_REDO" != "-" && "$STEP2_APPLY" != "on" ]]; then
    B137_COPIES=()
    B137_WHAT=""
    if declare -F verify_ramdisk_files >/dev/null; then
        B137_BAD=$(_ramdisk_recheck_node localhost "$RAMDISK_DIR" train_history.json holdout_history.json)
        B137_VALUE=matched
        if [[ "$B137_BAD" == *": sha256 "* ]]; then
            B137_VALUE=mismatch
        elif [[ -n "$B137_BAD" ]]; then
            B137_VALUE=copies_gone
        elif [[ "$(_r3_mark)" != "$R3_MARK" ]]; then
            B137_VALUE=rewritten
            B137_BAD="right sha256, but written to since the jobs were sent"
        fi
        B137_COPIES=(--copies "localhost=$B137_VALUE")
        if [[ "$B137_VALUE" != "matched" ]]; then B137_WHAT="localhost's history copies are $B137_VALUE after the re-score (${B137_BAD//$'\n'/; })"; fi
    fi
    _r3_compare "$TRAIN_HISTORY" "$HOLDOUT_HISTORY" "$(_r3_sha "$TRAIN_HISTORY")" "$(_r3_sha "$HOLDOUT_HISTORY")"
    if [[ -n "$R3_CHANGED" ]]; then B137_WHAT="${B137_WHAT:+$B137_WHAT; }$R3_CHANGED while the re-score ran ($R3_CHANGED_SHA)"; fi
    "$PYTHON_LOCAL" utils/step3_results.py after-rescore --manifest "$B137_MANIFEST" --quiet "${B137_COPIES[@]}" || B137_RC=$?
    if [[ -n "$B137_WHAT" || $B137_RC -ne 0 ]]; then
        echo "ERROR: [B137] Step 3 FAILED, nothing merged: the after-jobs check, run again after the re-score, did not match: ${B137_WHAT:-the record could not be written}. What to do: make sure no other run uses $RAMDISK_DIR or writes to the history files in this folder, then start Step 3 again. Details: $B137_MANIFEST"
        exit 3
    fi
fi
"$PYTHON_LOCAL" utils/step3_results.py after-rescore --manifest "$B137_MANIFEST"   # the WARNING, if a rig was discarded

# ============================================================================
# Phase 5: Aggregate Results
# ============================================================================
echo ""
echo "Phase 5: Aggregating results..."
echo "------------------------------------------------------------"

# Aggregation script (Python inline for portability)
LATEST_RUN="$LATEST_RUN" TRAIN_HISTORY="$TRAIN_HISTORY" STEP2_APPLY="$STEP2_APPLY" \
    R3_BOUND_TRAIN_SHA="${R3_TRAIN_SHA:-}" R3_BOUND_HOLDOUT_SHA="${R3_HOLDOUT_SHA:-}" \
    S3_HISTORY_RECORD="$_S3_HISTORY_RECORD" \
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
# [s245a F2] off: the global features come from these checked bytes (empty on an on run)
if os.environ.get("R3_BOUND_TRAIN_SHA"):
    import hashlib

    def _r3_record(merge_sha, matched, key=None, text=None):
        """[s287a; Beta R1 Q10] the merge's own read, into history_inputs of this run's manifest. Returns the
        error text, or None when written."""
        path = results_dir / "scripts_run_manifest.json"
        tmp = path.with_name(path.name + ".tmp")
        try:
            with open(path) as f:
                man = json.load(f)
            rec = man["history_inputs"]
            rec["train_at_merge_sha256"] = merge_sha
            rec["matched"] = matched
            rec.pop("not_confirmed", None)
            if key:
                rec[key] = text
            with open(tmp, "w") as f:
                json.dump(man, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            return None
        except (OSError, ValueError, KeyError, TypeError) as e:
            return f"{path}: {type(e).__name__}: {e}"
        finally:
            if tmp.is_file():                # a failed write leaves no half file behind
                tmp.unlink()

    try:
        with open(os.environ["TRAIN_HISTORY"], "rb") as f:
            _step2_train_bytes = f.read()
    except OSError as e:
        _r3_record(None, None, "not_confirmed", f"the merge could not read {os.environ['TRAIN_HISTORY']}: {e}")
        print(f"ERROR: [one-dataset guard] Step 3 FAILED, nothing merged: the train history cannot be read for the "
              f"merge. What to do: put that file back, then start Step 3 again. Details: {e}")
        sys.exit(3)
    _r3_got = hashlib.sha256(_step2_train_bytes).hexdigest()
    if _r3_got != os.environ["R3_BOUND_TRAIN_SHA"]:
        _r3_record(_r3_got, False, "mismatch", f"{os.environ['TRAIN_HISTORY']} was changed just before the merge "
                                               f"read it (sha256 {os.environ['R3_BOUND_TRAIN_SHA']}, now {_r3_got})")
        print(f"ERROR: [one-dataset guard] Step 3 FAILED, nothing merged: the train history was changed just before "
              f"the merge read it. What to do: make sure no other run writes to that file, put back the one with the "
              f"first sha256 below, then start Step 3 again. Details: {os.environ['TRAIN_HISTORY']} sha256 "
              f"{os.environ['R3_BOUND_TRAIN_SHA']}, now {_r3_got}")
        sys.exit(3)
    _r3_err = _r3_record(_r3_got, True)              # the step passes only after this record is written
    if _r3_err:
        print(f"ERROR: [one-dataset guard] Step 3 FAILED, nothing merged: the merge's history record was not "
              f"written. What to do: read the Python error in this run's output and remove its cause, for example "
              f"a full disk, then start Step 3 again. Details: {_r3_err}")
        sys.exit(3)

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

# Record the verified histories at the merge. Phase 6 publishes this only after validation.
_history_record = os.environ.get("S3_HISTORY_RECORD")
if _history_record:
    from utils.step2_config import sha256_file
    _histories = _step2_summary if _step2_summary is not None else {
        "train_history_sha256": os.environ["R3_BOUND_TRAIN_SHA"],
        "holdout_history_sha256": os.environ["R3_BOUND_HOLDOUT_SHA"],
    }
    _provenance = {key: _histories[key] for key in ("train_history_sha256", "holdout_history_sha256")}
    _provenance["aggregate_sha256"] = sha256_file(output_file)
    Path(_history_record + ".pending").write_text(json.dumps(_provenance) + "\n")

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

# [B144] Publish freshness only for the exact aggregate that passed Phase 6.
if ! "$PYTHON_LOCAL" - "$_S3_HISTORY_RECORD" << 'HISTORY_PUBLISH_EOF'
import json
import sys
from pathlib import Path
from utils.step2_config import sha256_file

record = Path(sys.argv[1])
pending = Path(str(record) + ".pending")
if json.loads(pending.read_bytes())["aggregate_sha256"] != sha256_file("survivors_with_scores.json"):
    sys.exit("ERROR: Step 3 aggregate changed before its history record could be published")
pending.replace(record)
HISTORY_PUBLISH_EOF
then
    exit 1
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
