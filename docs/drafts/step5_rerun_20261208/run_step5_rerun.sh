#!/usr/bin/env bash
# run_step5_rerun.sh - task s143a, 2026-12-08. Step 5 ONLY, rerun on run06r2c inputs with main 6b7f2c3 (R-22 landed d6b2e54).
# Owner go 2026-12-08 08:56 ("lets also -in parallel get run5 rerun going"). The LEAD launches it, never an agent:
#   nohup bash docs/drafts/step5_rerun_20261208/run_step5_rerun.sh >/dev/null 2>&1 &
# Everything (stdout+stderr of every step) goes to ONE log: $DEST/logs/step5_rerun.log
# Never: writes into $SRC, touches a rig, starts Step 6, starts watcher_agent.py, commits or pushes.
# The Step 5 command is the run06r2c WATCHER EXEC CMD (~/run06r2c_20261206/logs/gate12_20261206_174731.log:2589)
# with only the two W3 binding values renewed. Python = ~/venvs/torch (as run06r2c_launch_20261206.sh:80).
set -eo pipefail

SRC=/home/michael/run06r2c_20261206                      # READ-ONLY source run folder
REPO_SRC=/home/michael/distributed_prng_analysis         # local main checkout to clone from
COMMIT=6b7f2c3efc2b7a670fd1014254170248a39bebad          # main at task time
DEST=/mnt/scratch/step5_rerun_20261208
PRE_ARCHIVE="$SRC/models/reinforcement/compare_models/S88_20261207_015929"
PRE_SIDECAR="$PRE_ARCHIVE/catboost/best_model.meta.json"  # records the three data-file hashes Step 5 read
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---- 0. refuse to reuse or overwrite anything --------------------------------------------------
if [ -e "$DEST" ]; then echo "REFUSE: $DEST already exists (no overwrite)"; exit 2; fi
case "$(realpath -m "$DEST")/" in "$(realpath "$SRC")"/*) echo "REFUSE: DEST inside SRC"; exit 2;; esac
mkdir -p "$DEST/logs"
LOG="$DEST/logs/step5_rerun.log"
exec >>"$LOG" 2>&1
echo "=== step5 rerun start $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) user=$(id -un) pid=$$"
echo "script sha256: $(sha256sum "${BASH_SOURCE[0]}" | cut -d' ' -f1)  ${BASH_SOURCE[0]}"
[ "$(id -un)" = michael ] || { echo "REFUSE: run as michael"; exit 2; }
if pgrep -u michael -f 'watcher_agent\.py' >/dev/null; then
  echo "REFUSE: a watcher_agent.py process is running (pgrep -af below); this rerun does not run beside a pipeline"
  pgrep -u michael -af 'watcher_agent\.py' | grep -v pgrep || true; exit 2
fi

# ---- 1. fresh clone of main at COMMIT ------------------------------------------------------------
git clone --quiet --no-hardlinks "$REPO_SRC" "$DEST/repo"
git -C "$DEST/repo" checkout --quiet --detach "$COMMIT"
HEAD_NOW=$(git -C "$DEST/repo" rev-parse HEAD)
[ "$HEAD_NOW" = "$COMMIT" ] || { echo "REFUSE: clone HEAD $HEAD_NOW != $COMMIT"; exit 3; }
[ -z "$(git -C "$DEST/repo" status --porcelain)" ] || { echo "REFUSE: clone not clean"; exit 3; }
echo "clone: $DEST/repo HEAD=$HEAD_NOW clean"

# ---- 2. copy (not link) the inputs and check each sha256 ----------------------------------------
# Expected hashes of the three data files are read live from the pre-R-22 sidecar (data_context.*.file_sha256),
# so the copies are checked against what run06r2c's Step 5 recorded reading.
read -r EXP_SURV EXP_TRAIN EXP_HOLD < <(python3 -c '
import json,sys; d=json.load(open(sys.argv[1]))["data_context"]
print(d["training_input"]["file_sha256"], d["lottery_data"]["file_sha256"], d["holdout_data"]["file_sha256"])' "$PRE_SIDECAR")
[ -n "$EXP_SURV" ] && [ -n "$EXP_TRAIN" ] && [ -n "$EXP_HOLD" ] || { echo "REFUSE: expected hashes not read from $PRE_SIDECAR"; exit 4; }
declare -A EXPECT=( [survivors_with_scores.json]=$EXP_SURV [train_history.json]=$EXP_TRAIN [holdout_history.json]=$EXP_HOLD )
cd "$DEST/repo"
mkdir -p diagnostics_outputs models/reinforcement
for f in survivors_with_scores.json train_history.json holdout_history.json diagnostics_outputs/model_skip_registry.json; do
  [ -f "$SRC/$f" ] && [ ! -L "$SRC/$f" ] || { echo "REFUSE: $SRC/$f missing or a symlink"; exit 4; }
  # lead fix 2026-12-08 09:11: a tracked input already in the clone is accepted when its sha256 equals run06r2c's copy
  if [ -e "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$(sha256sum "$SRC/$f" | cut -d' ' -f1)" ]; then echo "input OK $f already in the clone, same sha256 as run06r2c"; continue; fi
  [ ! -e "$f" ] || { echo "REFUSE: $f already present in the fresh clone (tracked?)"; exit 4; }
  src_h=$(sha256sum "$SRC/$f" | cut -d' ' -f1)
  cp --no-preserve=mode,ownership "$SRC/$f" "$f"
  dst_h=$(sha256sum "$f" | cut -d' ' -f1)
  [ "$src_h" = "$dst_h" ] || { echo "REFUSE: copy hash differs for $f"; exit 4; }
  b=$(basename "$f")
  if [ -n "${EXPECT[$b]:-}" ] && [ "${EXPECT[$b]}" != "$dst_h" ]; then
    echo "REFUSE: $f sha256 $dst_h != pre-R-22 sidecar ${EXPECT[$b]}"; exit 4; fi
  echo "input OK $f sha256=$dst_h size=$(stat -c %s "$f")"
done
# watcher_policies.json (read by the compare runner's skip-registry code) is tracked: the clone's own copy must equal run06r2c's.
WP_SRC=$(sha256sum "$SRC/watcher_policies.json" | cut -d' ' -f1); WP_CLONE=$(sha256sum watcher_policies.json | cut -d' ' -f1)
[ "$WP_SRC" = "$WP_CLONE" ] || { echo "REFUSE: watcher_policies.json differs (run06r2c $WP_SRC, clone $WP_CLONE)"; exit 4; }
sha256sum survivors_with_scores.json train_history.json holdout_history.json \
  diagnostics_outputs/model_skip_registry.json watcher_policies.json > "$DEST/logs/inputs.sha256"
sha256sum meta_prediction_optimizer_anti_overfit.py train_single_trial.py training_diagnostics.py \
  training_health_check.py > "$DEST/logs/code.sha256"
echo "--- inputs.sha256"; cat "$DEST/logs/inputs.sha256"; echo "--- code.sha256"; cat "$DEST/logs/code.sha256"

# ---- 3. environment (venv activate under set +u: activate scripts read unset vars) ----------------
source /home/michael/venvs/torch/bin/activate
unset CUDA_VISIBLE_DEVICES        # run06r2c: "Subprocess CUDA_VISIBLE_DEVICES=<unset>" (gate12 log:2929)
export PYTHONPATH=.               # WATCHER was launched with PYTHONPATH=. (run06r2c_launch_20261206.sh:509)
# Cores: no thread caps are set. LightGBM (forced to CPU by the compare runner, S88_FORCE_LGBM_CPU) takes every
# core by default; Optuna n_jobs is chosen by the code (1 per detected CUDA GPU for NN, 1 for trees).
echo "python=$(command -v python3) $(python3 -V 2>&1) nproc=$(nproc)"
env | grep -E '^(TFM_|CUDA|OMP_|MKL_|PYTHONPATH|S88_|LD_LIBRARY_PATH)' | sort || true
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv 2>&1 || true

# ---- 4. Step 5 only -----------------------------------------------------------------------------
RID="s5-$(date -u +%Y%m%dT%H%M%SZ)-$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')"
RSTART="$(date -u +%Y-%m-%dT%H:%M:%S.%6N+00:00)"
CMD=(python3 meta_prediction_optimizer_anti_overfit.py --survivors survivors_with_scores.json
     --lottery-data train_history.json --compare-models --trials 20 --output-dir models/reinforcement
     --enable-diagnostics --model-type catboost --enable-vmap --k-folds 20
     --binding-run-id "$RID" --binding-run-started-at "$RSTART" --diagnostics-level full)
echo "EXEC CMD (cwd $PWD): ${CMD[*]}"
T0=$(date +%s)
set +e
"${CMD[@]}" < /dev/null
RC=$?
set -e
T1=$(date +%s)
echo "=== Step 5 exit rc=$RC wall_seconds=$((T1-T0)) end $(date -u +%Y-%m-%dT%H:%M:%SZ)"

# ---- 5. outputs: hashes and side-by-side (no Step 6, no WATCHER) ---------------------------------
POST_ARCHIVE=$(ls -1d models/reinforcement/compare_models/S88_* 2>/dev/null | tail -1 || true)
if [ -n "$POST_ARCHIVE" ]; then
  find "$POST_ARCHIVE" models/reinforcement -maxdepth 2 -type f -name 'best_model*' -exec sha256sum {} + \
    | sort -k2 > "$DEST/logs/outputs.sha256"
  echo "--- outputs.sha256"; cat "$DEST/logs/outputs.sha256"
  python3 "$HERE/compare_step5.py" --pre "$PRE_ARCHIVE" --post "$DEST/repo/$POST_ARCHIVE" \
    --pre-summary "$SRC/diagnostics_outputs/compare_models_summary_S88_20261207_015929.json" \
    --post-summary "$DEST/repo/diagnostics_outputs/compare_models_summary_$(basename "$POST_ARCHIVE").json" \
    | tee "$DEST/logs/compare_step5.txt"
else
  echo "no compare_models archive written; nothing to compare"
fi
echo "=== step5 rerun done rc=$RC"
exit "$RC"
