#!/bin/bash
# =============================================================================
# Step 2 input: fail-closed binding, NO conversion (Step 2 repair C1, 2026-11-22)
# =============================================================================
# The NPZ auto-conversion block (install_npz_auto_conversion.sh, 2026-01-19) is
# removed. It called the legacy converter on the summary JSON and mv'd a regular
# file over the finalizer-owned symlink (Ch3 audit F1, F2; BACKLOG.md §12 D3.0-B:
# "Do not invoke the legacy converter"). Step 2 now accepts its survivor input
# only if bidirectional_survivors_binary.npz is the finalizer's symlink into the
# current generation and the NPZ hashes to the sidecar's artifact_sha256
# (utils/step2_input_check.py). Anything else exits 3; nothing is converted,
# copied over or repaired here.
# =============================================================================

set -euo pipefail  # Fail-fast, no undefined vars, pipe failures
# [s57f] the venv's activate reads ${LD_LIBRARY_PATH} unguarded (activate:70): under set -u it
# stopped the run here when the variable was unset (ssh <host> cmd, su - michael -c, cron);
# owner 2026-12-02 12:14 "YES". Relaxed for the activate only.
set +u
source /home/michael/venvs/torch/bin/activate   # moved up from the v2.2 header (C1)
set -u
# TODO(step2-e2e): the venv path is hard-coded (pre-existing); take it from the environment or config.

SURVIVORS="bidirectional_survivors_binary.npz"
EXIT_INPUT_REFUSED=3
EXIT_COLLECTION_FAILED=4

# --- Parse Arguments ---
TRIALS=""
USE_LEGACY_SCORING=false
# TODO(step2-e2e): SAMPLE_SIZE default 5000 is set here, not by WATCHER (Ch3 audit F13; plan C4, O3).
SAMPLE_SIZE=5000
# --min-collected N: the fewest of this study's TRIALS trials that must come back for the
# run to succeed. Default: all of them (TRIALS). Configurable, not hard-coded (owner 20:46).
MIN_COLLECTED=""
# --step2-config-mode off|pin: Step 2 settings wiring, Stage 1. off (default) = write
# optimal_scorer_config.json exactly as before and nothing else (lead Q1, 2026-11-24: with the
# switch off nothing new is written). pin = also write optimal_scorer_config.pin.json, binding
# the config to this study and to the survivor NPZ (utils/step2_config.py).
STEP2_CONFIG_MODE="off"
# [B35 B8/P1] (owner 2026-12-22 3:12 PM, point 2.3) strict values, and two mode flags that disagree are a
# usage error (exit 2, before any side effect). A misspelling of the flag is refused, not taken as TRIALS
# or dropped; other unknown arguments behave as before.
_B35_MODE_SEEN=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --sample-size)
            SAMPLE_SIZE=$2
            shift 2
            ;;
        --legacy-scoring)
            USE_LEGACY_SCORING=true
            shift
            ;;
        --min-collected)
            MIN_COLLECTED=$2
            shift 2
            ;;
        --step2-config-mode)
            if [[ $# -lt 2 ]]; then   # [B35 B8/P1] a missing value is a usage error, not 'unbound variable'
                echo "ERROR: --step2-config-mode needs a value: off or pin" >&2
                exit 2
            fi
            if [[ -n "$_B35_MODE_SEEN" && "$2" != "$STEP2_CONFIG_MODE" ]]; then   # [B35 B8/P1]
                echo "ERROR: --step2-config-mode given twice with different values ('$STEP2_CONFIG_MODE', '$2')" >&2
                exit 2
            fi
            STEP2_CONFIG_MODE=$2
            _B35_MODE_SEEN=1
            shift 2
            ;;
        --step2-config-mode=*|--step2[-_]*|--step2config*|--*config[-_]mode*|--*config[-_]pin*)
            # [B35 B8/P1] looks like the mode flag misspelled; refused rather than ignored
            echo "ERROR: unknown option '$1'; the Step 2 mode flag is: --step2-config-mode off|pin" >&2
            exit 2
            ;;
        *)
            if [ -z "$TRIALS" ]; then
                TRIALS=$1
            fi
            shift
            ;;
    esac
done

TRIALS=${TRIALS:-100}
if ! [[ "$TRIALS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: TRIALS must be a positive integer, got '$TRIALS'" >&2
    exit 2
fi
MIN_COLLECTED=${MIN_COLLECTED:-$TRIALS}
if ! [[ "$MIN_COLLECTED" =~ ^[1-9][0-9]*$ ]] || [ "$MIN_COLLECTED" -gt "$TRIALS" ]; then
    echo "ERROR: --min-collected must be an integer in [1, TRIALS=$TRIALS], got '$MIN_COLLECTED'" >&2
    exit 2
fi
if [ "$STEP2_CONFIG_MODE" != "off" ] && [ "$STEP2_CONFIG_MODE" != "pin" ]; then
    echo "ERROR: --step2-config-mode must be off or pin, got '$STEP2_CONFIG_MODE'" >&2
    exit 2
fi

echo "Verifying Step 2 input binding (symlink -> current generation, sha256 = sidecar)..."
if ! INPUT_IDENTITY=$(python3 -m utils.step2_input_check --root .); then
    echo "ERROR: Step 2 input refused (see STEP2 INPUT REFUSED above). Step 2 does not convert." >&2
    exit $EXIT_INPUT_REFUSED
fi
echo "Input bound: $INPUT_IDENTITY"

# ============================================================================
# RAMDISK PRELOAD - Step 2 (Unified Infrastructure v2.0)
# ============================================================================
# [s57f W-1a] the opt-out cannot leave a set WATCHER handed down (TFM_RIG_SET_ID): refused here,
# before any ssh, scp or rm; same message and rc as scripts_coordinator.py.
_S57F_SET_ID="${TFM_RIG_SET_ID:-}"     # set -u safe: unset = no id
if [[ "${TFM_RIG_PROFILE:-}" == "config" && -n "${_S57F_SET_ID//[[:space:]]/}" ]]; then
    echo "ERROR: TFM_RIG_PROFILE=config (or --rig-profile config) with TFM_RIG_SET_ID handed down by WATCHER; the --config addresses are not WATCHER's set. Refused." >&2
    exit 2
fi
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
export RAMDISK_STEP_ID=2
source "$(dirname "$0")/ramdisk_preload.sh"

# Preload Step 2 data files
preload_ramdisk \
    bidirectional_survivors_binary.npz \
    train_history.json \
    holdout_history.json

# Set data paths for job generation
export RAMDISK_DATA_DIR="${RAMDISK_DIR}"

# The localhost trials read the ramdisk copy. Bind that copy to the same generation.
# [s43r] The preload now compares every node's copies with the sources by sha256
#   (ramdisk_preload.sh verify_ramdisk_files); a node that does not verify gets no jobs (below).
if ! python3 -m utils.step2_input_check --root . --also-copy "${RAMDISK_DIR}/${SURVIVORS}" >/dev/null; then
    echo "ERROR: localhost ramdisk copy ${RAMDISK_DIR}/${SURVIVORS} is not this generation's NPZ." >&2
    echo "       Clear it (clear_ramdisk 2) and re-run; Step 2 will not score a stale copy." >&2
    exit $EXIT_INPUT_REFUSED
fi
echo "Localhost ramdisk copy bound to the same artifact_sha256."
echo "============================================"
echo ""

# run_scorer_meta_optimizer.sh (v2.2 - AUTO CODE PUSH + Legacy Option)
# ============================
# Runs the 26-GPU Scorer Meta-Optimization (Step 2.5).
#
# NEW in v2.2: Automatically pushes latest survivor_scorer.py + reinforcement_engine.py
#             to all remote nodes → eliminates stale file errors forever.

set -e
# (venv activated at the top, before the input check, which needs numpy)

# (argument parsing moved to the top, before any side effect: C1)
STUDY_NAME="scorer_meta_opt_$(date +%s)"

echo "================================================="
echo "26-GPU SCORER META-OPTIMIZATION (Step 2.5) - PULL Mode"
echo "================================================="
echo "Trials: $TRIALS"
if [ "$USE_LEGACY_SCORING" = true ]; then
    echo "Scoring Method: LEGACY (original batch_score)"
else
    echo "Scoring Method: VECTORIZED (GPU-accelerated)"
fi
echo "Study name: $STUDY_NAME"
echo ""

# Input files
SURVIVORS="bidirectional_survivors_binary.npz"
TRAIN_HISTORY="train_history.json"
HOLDOUT_HISTORY="holdout_history.json"

# Validation
for file in "$SURVIVORS" "$TRAIN_HISTORY" "$HOLDOUT_HISTORY"; do
    if [ ! -f "$file" ]; then
        echo "ERROR: $file not found!"
        exit 1
    fi
done
echo "Local data files found."

# Create Optuna study
mkdir -p ./optuna_studies
STUDY_DB="sqlite:///./optuna_studies/${STUDY_NAME}.db"
echo "Creating local Optuna study: $STUDY_DB"

# Generate jobs with optional legacy flag
echo "Generating $TRIALS job specifications and pre-sampling parameters..."
if [ "$USE_LEGACY_SCORING" = true ]; then
    python3 generate_scorer_jobs.py \
        --trials $TRIALS \
        --survivors $SURVIVORS \
        --train-history $TRAIN_HISTORY \
        --holdout-history $HOLDOUT_HISTORY \
        --study-name $STUDY_NAME \
        --study-db "$STUDY_DB" \
        --sample-size $SAMPLE_SIZE \
        --legacy-scoring
else
    python3 generate_scorer_jobs.py \
        --trials $TRIALS \
        --survivors $SURVIVORS \
        --train-history $TRAIN_HISTORY \
        --holdout-history $HOLDOUT_HISTORY \
        --study-name $STUDY_NAME \
        --study-db "$STUDY_DB" \
        --sample-size $SAMPLE_SIZE
fi

echo "Generated scorer_jobs.json with $TRIALS pre-sampled jobs"
# [s43b B17-b] results per study on every node: each worker writes
# <its tree>/scorer_trial_results/$STUDY_NAME/trial_NNNN.json (scorer_trial_worker.py
# --per-study-results), so two Step 2 runs, or an aborted run's leftovers, never share a folder.
# The generator is left as is (other callers); the job layout is set here.
python3 - "$STUDY_NAME" scorer_jobs.json <<'PYEOF'
import json, os, sys
study, path = sys.argv[1], sys.argv[2]
jobs = json.load(open(path))
for j in jobs:
    head, name = os.path.split(j['expected_output'])
    if head != 'scorer_trial_results':
        sys.exit(f"ERROR: [s43b] unexpected expected_output {j['expected_output']!r}")
    j['args'].append('--per-study-results')
    j['expected_output'] = f'scorer_trial_results/{study}/{name}'
with open(path + '.tmp', 'w') as f:
    json.dump(jobs, f, indent=2)
os.replace(path + '.tmp', path)
PYEOF
echo ""
echo ""
# ============================================================


# CRITICAL: Push latest code so all 26 GPUs use the correct version
echo "Pushing latest survivor_scorer.py and reinforcement_engine.py to all remote nodes..."
# TODO(step2-e2e): code push to three hard-coded IPs, failures ignored (Ch3 audit F9(a)); left as is
#   pending the lead's decision (READY_C1 Q1). Plan: code reaches rigs via a provisioned tree.
# [s36a O-6] the push targets are the remote nodes of distributed_config.json (the file
# scripts_coordinator.py dispatches from), re-pointed through the Resolved Execution Set
# (step23_endpoints.py), profile pinned above. [s42a] Only TFM_RIG_PROFILE=config (opt-out)
# keeps the three addresses below, as at 75dc413.
PUSH_NODES="192.168.3.120 192.168.3.154 192.168.3.162"
if [[ "${TFM_RIG_PROFILE:-}" != "config" ]]; then
    if ! PUSH_NODES=$(python3 step23_endpoints.py remote-hosts --config distributed_config.json); then
        echo "ERROR: [s36a] remote node endpoints not resolved (TFM_RIG_PROFILE='${TFM_RIG_PROFILE}')" >&2
        exit 2
    fi
    echo "Execution set: $(python3 step23_endpoints.py describe --config distributed_config.json)"
fi
# [s57f B-1] allow-list: code push, dispatch and collection go only to the nodes whose ramdisk
# copies verified in this run's preload (ramdisk_preload.sh ramdisk_verified_only; a node neither
# verified nor down is named in a WARNING). scripts_coordinator.py and the collection below get
# the same list (TFM_STEP23_VERIFIED_NODES) and leave out any other node they resolve.
PUSH_NODES=$(ramdisk_verified_only $PUSH_NODES)
for node in $PUSH_NODES; do
    echo "  → $node"
    scp survivor_scorer.py reinforcement_engine.py scorer_trial_worker.py \
        $node:~/distributed_prng_analysis/ && echo "    Updated on $node" || echo "    FAILED on $node"
done
echo "Latest code pushed to all 26 GPUs"

# [s109f Q3] use-time re-check (owner ruling 2026-12-05 21:56, point 3): re-read the sha256 of
# every node's /dev/shm/prng/step2 copies NOW, after the preload's and the code push's ssh
# sessions have closed (run 1: logind removed the copies when those sessions closed; 75 trials
# then had survivors_sha256 None). A node whose copies are missing or differ is named in a
# WARNING and moved to the down list, so the dispatch config, TFM_STEP23_VERIFIED_NODES and the
# collection below leave it out (ramdisk_use_recheck, defined below). localhost refused or no node left: exit 3.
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
if ! ramdisk_use_recheck "Step 2" "$SURVIVORS" "$TRAIN_HISTORY" "$HOLDOUT_HISTORY"; then
    echo "ERROR: Step 2 ramdisk copies failed the use-time re-check; no jobs dispatched." >&2
    exit $EXIT_INPUT_REFUSED
fi

# Launch scripts_coordinator (Team Beta approved for script jobs)
echo "Launching jobs via scripts_coordinator.py..."
# [s43r] no jobs for a node whose ramdisk copies did not verify (ramdisk_preload.sh)
STEP2_RAMDISK_CONFIG=()
if [[ "${_RAMDISK_DOWN_NODES:-}" =~ [^[:space:]] ]]; then
    _S43R_CFG=$(ramdisk_dispatch_config distributed_config.json step2_dispatch_nodes.json)
    STEP2_RAMDISK_CONFIG=(--config "$_S43R_CFG")
fi
TFM_STEP23_VERIFIED_NODES="$_RAMDISK_VERIFIED_NODES" python3 scripts_coordinator.py \
    --jobs-file scorer_jobs.json \
    --output-dir scorer_trial_results \
    --preserve-paths --local-tree launch "${STEP2_RAMDISK_CONFIG[@]}"

# Rest of script (collection + Optuna reporting)
echo ""
echo "=========================================="
echo "COLLECTING SCORER RESULTS FROM ALL NODES"
echo "=========================================="
echo "Pulling results from remote nodes..."

# [s43b B17] localhost trials run in this tree (--local-tree launch above) and write, like every
#   node, into <tree>/scorer_trial_results/$STUDY_NAME/; collection reads and deletes only that
#   folder (localhost: this tree; rigs: their configured tree). The study binding below still applies.
# Collection gate (Ch3 audit F10 / Ch3 §17 B1): at least MIN_COLLECTED of this study's TRIALS
# trials must come back, bound to the study by trial number and params; at least
# one must have a finite value. Otherwise exit 4 and write no optimal_scorer_config.json.
# Step 2 settings wiring, Stage 1 (--step2-config-mode pin only): the config is written with
# its pin (optimal_scorer_config.pin.json; utils/step2_config.py), binding it to this study and
# to the survivor NPZ identity bound above. The flat config keeps its exact shape either way.
# Exit 5 if the pin cannot be built (for example a best value outside the declared ranges).
TFM_STEP23_VERIFIED_NODES="$_RAMDISK_VERIFIED_NODES" \
python3 - "$STUDY_NAME" "$STUDY_DB" "$TRIALS" "$MIN_COLLECTED" \
    "$INPUT_IDENTITY" "$SURVIVORS" "$TRAIN_HISTORY" "$HOLDOUT_HISTORY" "$SAMPLE_SIZE" \
    "$STEP2_CONFIG_MODE" <<'PYEOF'
import json
import math
import os
import sys
sys.path.insert(0, '.')
from coordinator import MultiGPUCoordinator
import optuna

study_name, study_db, trials = sys.argv[1], sys.argv[2], int(sys.argv[3])
min_collected = int(sys.argv[4])
input_identity = json.loads(sys.argv[5])
survivors_path, train_history_path, holdout_history_path = sys.argv[6], sys.argv[7], sys.argv[8]
sample_size = int(sys.argv[9])
step2_config_mode = sys.argv[10]
EXIT_PIN_FAILED = 5
EXIT_COLLECTION_FAILED = 4

# [s36a O-6] freeze the Resolved Execution Set first, so the coordinator's existing consumer
# seam (coordinator.py _execution_set_nodes) re-points the ml_coordinator_config.json nodes to
# the endpoints the trials went to. [s42a] Only TFM_RIG_PROFILE=config (opt-out): nothing is
# frozen and the coordinator reads the file's addresses as at 75dc413.
if os.environ.get('TFM_RIG_PROFILE', '').strip() != 'config':
    try:
        from step23_endpoints import requested_profile, resolve_for_steps23
        from execution_set import freeze_execution_set
        freeze_execution_set(resolve_for_steps23(
            requested_profile(), consumer='step2_collection',
            fleet_config_path=os.path.abspath('distributed_config.json')))
    except Exception as e:      # [s42a] helper/resolver/map missing or invalid: no fall back
        print(f"ERROR: [s42a] Step 2 collection: rig profile not resolved: {e}")
        sys.exit(EXIT_COLLECTION_FAILED)
coord = MultiGPUCoordinator('ml_coordinator_config.json')
all_results = coord.collect_scorer_results(
    trials, study_name=study_name,
    local_results_dir=os.path.join(os.getcwd(), 'scorer_trial_results'),   # [s43b B17]
    only_hosts=os.environ['TFM_STEP23_VERIFIED_NODES'].split())   # [s57f B-1] verified nodes only
print(f'Collected {len(all_results)} trial results from all nodes')

study = optuna.load_study(study_name=study_name, storage=study_db)
asked = {t.number: t for t in study.get_trials(deepcopy=False)}

accepted, foreign, duplicate = {}, [], []
# [s57f W-2] owner 2026-12-02 13:04 "yes": a trial counts only if it scored this run's survivor
# NPZ, by hash: its recorded survivors_sha256 (scorer_trial_worker.py trace) must equal the
# artifact_sha256 bound at the start (INPUT_IDENTITY). A result without one (an old worker) is
# refused the same way. Any refusal stops the run (exit 4), in every --step2-config-mode.
survivors_want = input_identity['artifact_sha256']
survivors_mismatch = []
for result in all_results:
    tid = result.get('trial_id')
    t = asked.get(tid) if isinstance(tid, int) and 0 <= tid < trials else None
    params = result.get('params') or {}
    if t is None or params.get('optuna_trial_number') != tid or any(
            params.get(k) != v for k, v in t.params.items()):
        foreign.append(tid)
        continue
    if tid in accepted:
        duplicate.append(tid)
        continue
    if result.get('survivors_sha256') != survivors_want:
        survivors_mismatch.append((tid, result.get('hostname'), result.get('survivors_sha256')))
        continue                # refused: not accepted, not reported to Optuna
    accepted[tid] = result

reported = 0
for tid, result in sorted(accepted.items()):
    try:
        if result.get('accuracy') is not None:
            study.tell(tid, result['accuracy'])
            reported += 1
    except Exception as e:
        print(f'Warning: Could not report trial {tid}: {e}')
print(f'Reported {reported} / {len(accepted)} accepted trials to Optuna '
      f'(foreign {len(foreign)}, duplicate {len(duplicate)})')

finite = [tid for tid, r in accepted.items()
          if isinstance(r.get('accuracy'), (int, float)) and math.isfinite(r['accuracy'])]
missing = sorted(set(range(trials)) - set(accepted))
problems = []
print(f'Collection: {len(accepted)} of {trials} trials accepted (minimum {min_collected}); '
      f'missing {len(missing)}; foreign {len(foreign)}; duplicate {len(duplicate)}; finite {len(finite)}')
if len(accepted) < min_collected:
    problems.append(f'{len(missing)} of {trials} trials not collected (first: {missing[:10]}); '
                    f'{len(accepted)} < minimum {min_collected}')
elif missing:
    print(f'WARNING: {len(missing)} of {trials} trials not collected (first: {missing[:10]}); '
          f'accepted because {len(accepted)} >= --min-collected {min_collected}', file=sys.stderr)
if foreign:
    problems.append(f'{len(foreign)} results not from this study (trial ids {foreign[:10]})')
if duplicate:
    problems.append(f'{len(duplicate)} duplicate results (trial ids {duplicate[:10]})')
if not finite:
    problems.append('no collected trial has a finite value')
if survivors_mismatch:
    problems.append(f'STEP2 SURVIVORS HASH MISMATCH: {len(survivors_mismatch)} trial results scored a '
                    f'survivor file other than this run\'s NPZ (artifact_sha256 {survivors_want}); '
                    f'(trial, host, recorded survivors_sha256; None = not recorded): '
                    f'{survivors_mismatch[:10]}')
if problems:
    for p in problems:
        print(f'ERROR: {p}', file=sys.stderr)
    print('ERROR: Step 2 collection incomplete; optimal_scorer_config.json NOT written.',
          file=sys.stderr)
    sys.exit(EXIT_COLLECTION_FAILED)

print(f'Collection accepted: {len(accepted)} of {trials} trials (minimum {min_collected}); '
      f'{len(finite)} with a finite value.')
print('')
print('Finding best trial...')
best = study.best_trial
print('Best trial:')
print(json.dumps({'trial_number': best.number, 'accuracy': best.value, 'params': best.params}, indent=2))

if step2_config_mode != 'pin':
    # off: exactly the C1 write, nothing else
    tmp = 'optimal_scorer_config.json.tmp.%d' % os.getpid()
    with open(tmp, 'w') as f:
        json.dump(best.params, f, indent=2)
    os.replace(tmp, 'optimal_scorer_config.json')
    print('')
    print('SUCCESS: Best parameters saved to optimal_scorer_config.json')
    sys.exit(0)

from utils.step2_config import (Step2ConfigError, file_identity, sha256_file,
                                write_config_and_pin)
import socket
# [s43b A5] the pin names this tree's worker; each localhost result records the sha256 of the
# worker file that ran (scorer_trial_worker.py trace). They must agree, else no pin.
worker_sha256 = sha256_file('scorer_trial_worker.py')
ran = {}
for r in accepted.values():
    ran.setdefault(str(r.get('hostname')), set()).add(r.get('worker_sha256') or 'unrecorded')
local_ran = ran.get(socket.gethostname(), set())
if local_ran - {worker_sha256}:
    print(f'ERROR: Step 2 pin not written: localhost trials ran worker sha256 {sorted(local_ran)}, '
          f'not this tree\'s scorer_trial_worker.py {worker_sha256}', file=sys.stderr)
    sys.exit(EXIT_PIN_FAILED)
producer = {
    'step': 2, 'study_name': study_name, 'study_db': study_db,
    'best_trial_number': best.number, 'best_value': best.value,
    'trials': trials, 'min_collected': min_collected, 'accepted': len(accepted),
    'finite': len(finite), 'sample_size': sample_size,
    'worker_sha256': worker_sha256,
    'worker_sha256_by_host': {h: sorted(v) for h, v in sorted(ran.items())},   # [s43b]
    'search_space_source_sha256': sha256_file('generate_scorer_jobs.py'),
}
try:
    inputs = {
        'survivors_npz': dict(input_identity, path=survivors_path,
                              sha256=input_identity['artifact_sha256']),
        'train_history': file_identity(train_history_path),
        'holdout_history': file_identity(holdout_history_path),
    }
    pin = write_config_and_pin(best.params, 'optimal_scorer_config.json',
                               producer=producer, inputs=inputs)
except (Step2ConfigError, KeyError, OSError) as e:
    print(f'ERROR: Step 2 pin not written: {e}', file=sys.stderr)
    sys.exit(EXIT_PIN_FAILED)
print('')
print('SUCCESS: Best parameters saved to optimal_scorer_config.json')
print(f"Pin: optimal_scorer_config.pin.json digest {pin['digest']}")
PYEOF

echo ""
echo "=========================================="
echo "SCORER META-OPTIMIZATION COMPLETE"
echo "=========================================="
echo "Best config: optimal_scorer_config.json"
echo "Study DB: $STUDY_DB"
