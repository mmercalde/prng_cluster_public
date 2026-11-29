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
source /home/michael/venvs/torch/bin/activate   # moved up from the v2.2 header (C1)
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
            STEP2_CONFIG_MODE=$2
            shift 2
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
export RAMDISK_STEP_ID=2
source "$(dirname "$0")/ramdisk_preload.sh"

# Preload Step 2 data files
preload_ramdisk \
    bidirectional_survivors_binary.npz \
    train_history.json \
    holdout_history.json

# Set data paths for job generation
export RAMDISK_DATA_DIR="${RAMDISK_DIR}"

# The localhost trials read the ramdisk copy, and preload treats an existing copy as
# loaded without checking its content (ramdisk_preload.sh verify_ramdisk_files). Bind
# that copy to the same generation. Remote ramdisk copies are NOT checked here.
# TODO(step2-e2e): bind each rig's /dev/shm/prng/step2 copy too; preload trusts an existing
#   remote copy on existence alone (ramdisk_preload.sh:132-135). Plan C3 (fleet).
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
echo ""
echo ""
# ============================================================


# CRITICAL: Push latest code so all 26 GPUs use the correct version
echo "Pushing latest survivor_scorer.py and reinforcement_engine.py to all remote nodes..."
# TODO(step2-e2e): code push to three hard-coded IPs, failures ignored (Ch3 audit F9(a)); left as is
#   pending the lead's decision (READY_C1 Q1). Plan: code reaches rigs via a provisioned tree.
for node in 192.168.3.120 192.168.3.154 192.168.3.162; do
    echo "  → $node"
    scp survivor_scorer.py reinforcement_engine.py scorer_trial_worker.py \
        $node:~/distributed_prng_analysis/ && echo "    Updated on $node" || echo "    FAILED on $node"
done
echo "Latest code pushed to all 26 GPUs"

# Launch scripts_coordinator (Team Beta approved for script jobs)
echo "Launching jobs via scripts_coordinator.py..."
python3 scripts_coordinator.py \
    --jobs-file scorer_jobs.json \
    --output-dir scorer_trial_results \
    --preserve-paths

# Rest of script (collection + Optuna reporting)
echo ""
echo "=========================================="
echo "COLLECTING SCORER RESULTS FROM ALL NODES"
echo "=========================================="
echo "Pulling results from remote nodes..."

# TODO(step2-e2e): results are read from (and deleted in) the main tree's
#   ~/distributed_prng_analysis/scorer_trial_results (coordinator.py:2603; worker :509), not a
#   run root. The study binding below rejects stale results but does not isolate the run. Plan C3.
# Collection gate (Ch3 audit F10 / Ch3 §17 B1): at least MIN_COLLECTED of this study's TRIALS
# trials must come back, bound to the study by trial number and params; at least
# one must have a finite value. Otherwise exit 4 and write no optimal_scorer_config.json.
# Step 2 settings wiring, Stage 1 (--step2-config-mode pin only): the config is written with
# its pin (optimal_scorer_config.pin.json; utils/step2_config.py), binding it to this study and
# to the survivor NPZ identity bound above. The flat config keeps its exact shape either way.
# Exit 5 if the pin cannot be built (for example a best value outside the declared ranges).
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

coord = MultiGPUCoordinator('ml_coordinator_config.json')
all_results = coord.collect_scorer_results(trials)
print(f'Collected {len(all_results)} trial results from all nodes')

study = optuna.load_study(study_name=study_name, storage=study_db)
asked = {t.number: t for t in study.get_trials(deepcopy=False)}

accepted, foreign, duplicate = {}, [], []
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
producer = {
    'step': 2, 'study_name': study_name, 'study_db': study_db,
    'best_trial_number': best.number, 'best_value': best.value,
    'trials': trials, 'min_collected': min_collected, 'accepted': len(accepted),
    'finite': len(finite), 'sample_size': sample_size,
    'worker_sha256': sha256_file('scorer_trial_worker.py'),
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
