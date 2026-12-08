#!/usr/bin/env bash
# run_step5_replicates.sh - task s147a, 2026-12-08. Step 5 ONLY, split-seed replicates on run06r2c's inputs (to-do B10,
# "seeded split with replicates"). Owner 2026-12-08 09:40: "since we are doing reruns- lets do thi now".
# Built from run_step5_rerun.sh (task s143a). The LEAD launches it, never an agent:
#   nohup bash docs/drafts/step5_replicates_20261208/run_step5_replicates.sh >/dev/null 2>&1 &
# Two lanes start side by side; inside a lane the replicates run one after another:
#   POST = main 6b7f2c3, run06r2c's Step 5 command + --split-seed S, S = 1 2 3 4 5
#          (mpo:3844 parses --split-seed; mpo:4052 puts it in args_dict; mpo:295-297 passes it to every family child)
#   PRE  = 75b4e8c (run06r2c's code, unseeded np.random.permutation at mpo:1712), run06r2c's command as is, 4 repeats
# GPU memory per Step 5 run is UNVERIFIED (not in today's log), so the Step 5 part of each replicate holds the lock
# $BASE/gpu.lock (flock): the lanes take turns on the 3080 Ti; clone and copy still overlap.
# Never: writes into $SRC or $RERUN, touches a rig, starts Step 6, starts watcher_agent.py, commits or pushes.
set -o pipefail

SRC=/home/michael/run06r2c_20261206                      # READ-ONLY source run folder
RERUN=/mnt/scratch/step5_rerun_20261208                  # READ-ONLY: today's seed-42 rerun (reference row only)
REPO_SRC=/home/michael/distributed_prng_analysis         # local checkout to clone from (holds both commits)
POST_COMMIT=6b7f2c3efc2b7a670fd1014254170248a39bebad     # main at task time (R-22 landed d6b2e54)
PRE_COMMIT=75b4e8ceb8c996005b9f49673eb19a75d54b96c4      # run06r2c's code (logs/gate12_20261206_174731_provenance.txt)
POST_SEEDS="1 2 3 4 5"
PRE_REPEATS=4
BASE=/mnt/scratch/step5_replicates_20261208
PRE_ARCHIVE="$SRC/models/reinforcement/compare_models/S88_20261207_015929"
PRE_SIDECAR="$PRE_ARCHIVE/catboost/best_model.meta.json"  # records the three data-file hashes run06r2c's Step 5 read
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="$HERE/$(basename "${BASH_SOURCE[0]}")"

# ---- 0. refuse to reuse or overwrite anything; preflight ----------------------------------------
if [ -e "$BASE" ]; then echo "REFUSE: $BASE already exists (no overwrite)"; exit 2; fi
for ro in "$SRC" "$RERUN"; do
  case "$(realpath -m "$BASE")/" in "$(realpath "$ro")"/*) echo "REFUSE: BASE inside $ro"; exit 2;; esac
done
mkdir -p "$BASE/logs"
DLOG="$BASE/logs/driver.log"
exec >>"$DLOG" 2>&1
echo "=== step5 replicates start $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname) user=$(id -un) pid=$$"
echo "script sha256: $(sha256sum "$SELF" | cut -d' ' -f1)  $SELF"
echo "summarize sha256: $(sha256sum "$HERE/summarize_replicates.py" | cut -d' ' -f1)"
[ "$(id -un)" = michael ] || { echo "REFUSE: run as michael"; exit 2; }
if pgrep -u michael -f 'watcher_agent\.py' >/dev/null; then
  echo "REFUSE: a watcher_agent.py process is running; replicates do not run beside a pipeline"
  pgrep -u michael -af 'watcher_agent\.py' | grep -v pgrep || true; exit 2
fi
for c in "$POST_COMMIT" "$PRE_COMMIT"; do
  [ "$(git -C "$REPO_SRC" cat-file -t "$c" 2>/dev/null)" = commit ] || { echo "REFUSE: $c not in $REPO_SRC"; exit 2; }
done
read -r EXP_SURV EXP_TRAIN EXP_HOLD < <(python3 -c '
import json,sys; d=json.load(open(sys.argv[1]))["data_context"]
print(d["training_input"]["file_sha256"], d["lottery_data"]["file_sha256"], d["holdout_data"]["file_sha256"])' "$PRE_SIDECAR")
[ -n "$EXP_SURV" ] && [ -n "$EXP_TRAIN" ] && [ -n "$EXP_HOLD" ] || { echo "REFUSE: expected hashes not read from $PRE_SIDECAR"; exit 4; }
export EXP_SURV EXP_TRAIN EXP_HOLD
echo "expected (pre-R-22 sidecar $PRE_SIDECAR): survivors=$EXP_SURV train=$EXP_TRAIN holdout=$EXP_HOLD"

# ---- environment once; the lanes inherit it (venv activate is not run under set -u) -------------
source /home/michael/venvs/torch/bin/activate
unset CUDA_VISIBLE_DEVICES        # run06r2c: "Subprocess CUDA_VISIBLE_DEVICES=<unset>" (gate12 log:2929)
export PYTHONPATH=.               # WATCHER was launched with PYTHONPATH=. (run06r2c_launch_20261206.sh:509)
echo "python=$(command -v python3) $(python3 -V 2>&1) nproc=$(nproc)"
env | grep -E '^(TFM_|CUDA|OMP_|MKL_|PYTHONPATH|S88_)' | sort || true
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv 2>&1 || true

# ---- one replicate: fresh clone, inputs copied and checked, Step 5 under the GPU lock ------------
# args: lane n commit seed ("" = no --split-seed). Runs in a subshell; all output to its own log.
replicate() {
  local lane=$1 n=$2 commit=$3 seed=$4
  local R="$BASE/${lane}_${n}"
  if [ -e "$R" ]; then echo "REFUSE: $R already exists (no overwrite)"; return 2; fi
  mkdir -p "$R/logs" || return 2
  (
    set -eo pipefail
    exec >>"$R/logs/step5.log" 2>&1
    echo "=== $lane $n start $(date -u +%Y-%m-%dT%H:%M:%SZ) commit=$commit split_seed=${seed:-<none>}"
    git clone --quiet --no-hardlinks "$REPO_SRC" "$R/repo"
    git -C "$R/repo" checkout --quiet --detach "$commit"
    HEAD_NOW=$(git -C "$R/repo" rev-parse HEAD)
    [ "$HEAD_NOW" = "$commit" ] || { echo "REFUSE: clone HEAD $HEAD_NOW != $commit"; exit 3; }
    [ -z "$(git -C "$R/repo" status --porcelain)" ] || { echo "REFUSE: clone not clean"; exit 3; }
    echo "clone: $R/repo HEAD=$HEAD_NOW clean"
    declare -A EXPECT=( [survivors_with_scores.json]=$EXP_SURV [train_history.json]=$EXP_TRAIN [holdout_history.json]=$EXP_HOLD )
    cd "$R/repo"
    mkdir -p diagnostics_outputs models/reinforcement
    for f in survivors_with_scores.json train_history.json holdout_history.json diagnostics_outputs/model_skip_registry.json; do
      [ -f "$SRC/$f" ] && [ ! -L "$SRC/$f" ] || { echo "REFUSE: $SRC/$f missing or a symlink"; exit 4; }
      src_h=$(sha256sum "$SRC/$f" | cut -d' ' -f1)
      # a tracked input already in the clone is accepted when its sha256 equals run06r2c's copy (s143a lead fix)
      if [ -e "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$src_h" ]; then
        echo "input OK $f already in the clone, same sha256 as run06r2c"; continue; fi
      [ ! -e "$f" ] || { echo "REFUSE: $f present in the fresh clone with a different sha256"; exit 4; }
      cp --no-preserve=mode,ownership "$SRC/$f" "$f"
      dst_h=$(sha256sum "$f" | cut -d' ' -f1)
      [ "$src_h" = "$dst_h" ] || { echo "REFUSE: copy hash differs for $f"; exit 4; }
      b=$(basename "$f")
      if [ -n "${EXPECT[$b]:-}" ] && [ "${EXPECT[$b]}" != "$dst_h" ]; then
        echo "REFUSE: $f sha256 $dst_h != pre-R-22 sidecar ${EXPECT[$b]}"; exit 4; fi
      echo "input OK $f sha256=$dst_h size=$(stat -c %s "$f")"
    done
    WP_SRC=$(sha256sum "$SRC/watcher_policies.json" | cut -d' ' -f1); WP_CLONE=$(sha256sum watcher_policies.json | cut -d' ' -f1)
    [ "$WP_SRC" = "$WP_CLONE" ] || { echo "REFUSE: watcher_policies.json differs (run06r2c $WP_SRC, clone $WP_CLONE)"; exit 4; }
    sha256sum survivors_with_scores.json train_history.json holdout_history.json \
      diagnostics_outputs/model_skip_registry.json watcher_policies.json > "$R/logs/inputs.sha256"
    sha256sum meta_prediction_optimizer_anti_overfit.py train_single_trial.py training_diagnostics.py \
      training_health_check.py > "$R/logs/code.sha256"
    echo "--- inputs.sha256"; cat "$R/logs/inputs.sha256"; echo "--- code.sha256"; cat "$R/logs/code.sha256"

    echo "waiting for GPU lock $BASE/gpu.lock $(date -u +%H:%M:%SZ)"
    exec 9>"$BASE/gpu.lock"; flock 9
    echo "GPU lock held $(date -u +%H:%M:%SZ)"
    nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv 2>&1 || true
    # GPU memory sampler (5 s) so the next plan can read what one Step 5 run uses; killed after Step 5
    ( while :; do nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader 2>/dev/null; sleep 5; done ) \
      > "$R/logs/gpu_mem.csv" 2>/dev/null 9>&- &
    SAMPLER=$!
    RID="s5-$(date -u +%Y%m%dT%H%M%SZ)-$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')"
    RSTART="$(date -u +%Y-%m-%dT%H:%M:%S.%6N+00:00)"
    CMD=(python3 meta_prediction_optimizer_anti_overfit.py --survivors survivors_with_scores.json
         --lottery-data train_history.json --compare-models --trials 20 --output-dir models/reinforcement
         --enable-diagnostics --model-type catboost --enable-vmap --k-folds 20
         --binding-run-id "$RID" --binding-run-started-at "$RSTART" --diagnostics-level full)
    [ -z "$seed" ] || CMD+=(--split-seed "$seed")
    echo "EXEC CMD (cwd $PWD): ${CMD[*]}"
    T0=$(date +%s)
    set +e; "${CMD[@]}" < /dev/null 9>&-; RC=$?; set -e
    T1=$(date +%s)
    kill "$SAMPLER" 2>/dev/null || true
    echo "=== Step 5 exit rc=$RC wall_seconds=$((T1-T0)) end $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "GPU memory peak MiB (sampled): $(awk -F', ' '{gsub(/ MiB/,"",$2); if ($2+0>m) m=$2+0} END{print m+0}' "$R/logs/gpu_mem.csv")"
    ARCH=$(ls -1d models/reinforcement/compare_models/S88_* 2>/dev/null | tail -1 || true)
    if [ -n "$ARCH" ]; then
      find "$ARCH" models/reinforcement -maxdepth 2 -type f -name 'best_model*' -exec sha256sum {} + \
        | sort -k2 > "$R/logs/outputs.sha256"
      echo "--- outputs.sha256 ($ARCH)"; cat "$R/logs/outputs.sha256"
    else
      echo "no compare_models archive written"
    fi
    exit "$RC"
  )
}

# ---- a lane: its replicates one after another; STATUS line per replicate ------------------------
lane() {
  local name=$1 commit=$2; shift 2
  local st="$BASE/logs/STATUS_$name" n=0 seed rc any=0 t0
  echo "lane $name commit=$commit replicates: $*" > "$st"
  for seed in "$@"; do
    n=$((n+1))
    if [ "$name" = POST ]; then tag=$seed; s=$seed; else tag=$n; s=""; fi
    t0=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    echo "${name}_${tag} start=$t0" >> "$st"
    replicate "$name" "$tag" "$commit" "$s"; rc=$?
    echo "${name}_${tag} start=$t0 end=$(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$rc log=$BASE/${name}_${tag}/logs/step5.log" >> "$st"
    [ "$rc" = 0 ] || any=1
  done
  echo "lane $name done $(date -u +%Y-%m-%dT%H:%M:%SZ) any_failed=$any" >> "$st"
  return $any
}

lane POST "$POST_COMMIT" $POST_SEEDS &
P_POST=$!
lane PRE "$PRE_COMMIT" $(seq 1 "$PRE_REPEATS") &
P_PRE=$!
echo "lanes started: POST pid=$P_POST PRE pid=$P_PRE"
wait "$P_POST"; RC_POST=$?
wait "$P_PRE"; RC_PRE=$?
echo "=== lanes done POST rc=$RC_POST PRE rc=$RC_PRE $(date -u +%Y-%m-%dT%H:%M:%SZ)"

# ---- summary table (read-only; no Step 6, no WATCHER) -------------------------------------------
python3 "$HERE/summarize_replicates.py" --base "$BASE" \
  --ref "PRE:run06r2c:$PRE_ARCHIVE:$SRC/logs/gate12_20261206_174731.log" \
  --ref "POST:seed42_rerun:$(ls -1d "$RERUN"/repo/models/reinforcement/compare_models/S88_* | tail -1):$RERUN/logs/step5_rerun.log" \
  | tee "$BASE/logs/summary.txt"
echo "=== step5 replicates done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
[ "$RC_POST" = 0 ] && [ "$RC_PRE" = 0 ]
