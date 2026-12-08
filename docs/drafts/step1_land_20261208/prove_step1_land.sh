#!/usr/bin/env bash
# prove_step1_land.sh - task s148a, 2026-12-08. The lead's fresh-copy proof for the Step 1 package
# (rows B106, B107, Run 3 option (i); staged by s146a). WRITTEN, NOT RUN by s148a.
#
# Method = the Land 1 base/after proof (/home/michael/tfm_worktrees/s109u/land1_s109u/proof/run_lane.sh,
# sha256 ae653d66...; job list jobs_all.txt; summarize.py): every suite runs in its OWN fresh
# `git clone --shared` of main, one process per suite, GPU hidden, per-run TMPDIR / AGENT_HALT_PATH,
# `setsid timeout -k 60 18000`, lanes pop a flock'd queue. Differences from Land 1, each for a recorded reason:
#   - one queue per phase (A = main 6b7f2c3 as is, B = main + the package), so A and B run side by side;
#   - lanes are started by xargs -P (not `&`) and each suite is exec'd with SIGINT reset to SIG_DFL
#     (memory "Background & ignores SIGINT": test_selfplay_nn's 6 G-SIGINT gates go red otherwise);
#   - the five git-ignored daily3*.json pointer files are copied into every clone, both phases
#     (memory "Fresh worktree lacks dataset pointer"; s146a did the same);
#   - S88_FORCE_LGBM_CPU=1 in both phases (the R-22 lead check r22v_run.sh:11 did the same; the Step 5
#     GPU job holds the card and LightGBM's OpenCL path would see it);
#   - random_screen and discovery_boundary run one after another in ONE lane, each in a fresh clone with
#     a clean scratch folder; random_screen is rerun once in a new clone if it reds (STAGE_REPORT,
#     memory "Random-screen suite flakes");
#   - test_s172_staging_partb runs after all lanes finish, A then B, nothing else running (G-VAL-6
#     free-space race, memory "S172 suites must run sequentially");
#   - suites that need the card are held for --gpu-pass (see GPU_PASS below).
# Only a difference between A and B is chargeable to the package.
#
# Usage (as michael on VM 101; nohup, never tmux):
#   nohup bash prove_step1_land.sh > /mnt/scratch/step1_proof_20261208.nohup.log 2>&1 < /dev/null &
#   bash prove_step1_land.sh --table       # reprint the table from the logs
#   bash prove_step1_land.sh --gpu-pass    # later, after the Step 5 GPU job has ended
# Environment: LANES_PER_PHASE=N overrides the lane count. It refuses if the proof folder exists.
set -u

ROOT=/mnt/scratch/step1_proof_20261208
MAIN_REPO=/home/michael/distributed_prng_analysis
BASE=6b7f2c3
STAGE=/home/michael/.local/state/api-agents/worktrees/20261208-092248-s146a
HERE=$(cd "$(dirname "$0")" && pwd)
SELF="$HERE/$(basename "$0")"
PKG_SHA="$HERE/PACKAGE_SHA256.txt"
STAGE_SHA="$STAGE/docs/drafts/step1_land_20261208/sha_list.txt"
HINTS="$HERE/land1_durations.txt"
VENV=/home/michael/venvs/torch/bin/activate
TIMEOUT_S=18000
# Known, recorded difference between the stage's sha_list.txt and the intended file (STAGE_REPORT, Files table):
RS_PATH=tests/test_step1_random_screen.py
RS_LISTED=5b205e0a59f059bfd3afcc7ad83febfc359395986ed6a230b71e489dae88b5ce   # s134b, superseded
RS_INTENDED=59e41be5b7bbeebc9a55ff7757aff79984b781925e0e87fa1be942db03ebbaeb # s135a (R3 Finding 2 fix)

SERIAL_IDS="test_step1_random_screen test_discovery_boundary"   # same lane, one after another
SOLO_IDS="test_s172_staging_partb"                               # alone, after the lanes
GPU_PASS="test_s172_window_anchor_brief_i test_s172_threshold_propagation"  # need the card (G-SEP-1 / UNAVAILABLE without a device)
SKIP_GENERIC="test_ch14_diag_land_defaults"                      # runs as ch14_single / ch14_compare (Land 1 form)

LAST_RC=0
die() { echo "REFUSED: $*" >&2; exit 3; }
has() { case " $1 " in *" $2 "*) return 0;; esac; return 1; }

# ---------------------------------------------------------------- per-suite run (Land 1 run_lane.sh body)
run_one() {   # phase id cmd [gpu]
  local ph=$1 id=$2 cmd=$3 gpu=${4:-}
  local RUN="$ROOT/$ph/runs/$id" log="$ROOT/logs/${ph}__${id}.log"
  LAST_RC=99   # any early return (exists / clone / overlay) counts as red for the rerun rule
  [ -e "$RUN" ] && { echo "$ph|$id|98|0|exists" >> "$ROOT/$ph/done.txt"; return; }   # never overwrite
  mkdir -p "$RUN/tmp"
  git clone -q --shared "$MAIN_REPO" "$RUN/repo" && git -C "$RUN/repo" checkout -q --detach "$BASE" \
    || { echo "$ph|$id|96|0|clone" >> "$ROOT/$ph/done.txt"; return; }
  for f in "$MAIN_REPO"/daily3*.json; do cp -p "$f" "$RUN/repo/"; done
  if [ "$ph" = B ]; then
    while read -r _h p; do mkdir -p "$RUN/repo/$(dirname "$p")"; cp -p "$STAGE/$p" "$RUN/repo/$p"; done < "$PKG_SHA"
    (cd "$RUN/repo" && sha256sum -c --quiet "$PKG_SHA") > "$RUN/overlay_check.txt" 2>&1 \
      || { echo "$ph|$id|97|0|overlay_hash_mismatch" >> "$ROOT/$ph/done.txt"; return; }
  fi
  local c=${cmd//@RUN@/$RUN}; c=${c//@REPO@/$RUN/repo}
  local start; start=$(date +%s)
  echo "START $ph $id lane ${LANE:-solo} $(date -Is) head $(git -C "$RUN/repo" rev-parse --short HEAD) :: $c" > "$log"
  local gpuenv=(CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=)
  [ -n "$gpu" ] && gpuenv=(TFM_PROOF_GPU_PASS=1)
  ( cd "$RUN/repo" && env TMPDIR="$RUN/tmp" AGENT_HALT_PATH="$RUN/agent_halt" "${gpuenv[@]}" \
      S88_FORCE_LGBM_CPU=1 PYTHONDONTWRITEBYTECODE=1 \
      setsid timeout -k 60 "$TIMEOUT_S" python3 -c \
      'import os,signal,sys; signal.signal(signal.SIGINT, signal.SIG_DFL); os.execvp("bash", ["bash","-c",sys.argv[1]])' "$c" \
  ) >> "$log" 2>&1 < /dev/null
  local rc=$?
  echo "END rc $rc seconds $(( $(date +%s) - start ))" >> "$log"
  echo "$ph|$id|$rc|$(( $(date +%s) - start ))|lane${LANE:-solo}" >> "$ROOT/$ph/done.txt"
  LAST_RC=$rc
}

lane() {   # phase lane-number: pop "id|cmd" lines until the phase queue is empty
  local ph=$1; LANE=$2
  set +u; source "$VENV"; set -u
  while true; do
    local line; line=$(flock "$ROOT/$ph/queue.lock" bash -c "head -1 '$ROOT/$ph/queue.txt'; sed -i 1d '$ROOT/$ph/queue.txt'")
    [ -z "$line" ] && break
    local id=${line%%|*} cmd=${line#*|}
    if [ "$id" = SERIAL_STEP1 ]; then
      # clean scratch = a fresh clone each time (data/test_step1_random_screen/ never pre-exists)
      LAST_RC=0; run_one "$ph" test_step1_random_screen "$(jobcmd test_step1_random_screen)"
      [ "$LAST_RC" != 0 ] && run_one "$ph" test_step1_random_screen__rerun "$(jobcmd test_step1_random_screen)"
      run_one "$ph" test_discovery_boundary "$(jobcmd test_discovery_boundary)"
    else
      run_one "$ph" "$id" "$cmd"
    fi
  done
  echo "lane $ph$LANE finished $(date -Is)" >> "$ROOT/lanes.txt"
}

jobcmd() {   # id -> command, by the Land 1 rule (a file with test functions runs under pytest)
  local id=$1 f="tests/$1.py" m="$ROOT/A/master"
  [ -f "$m/$f" ] || m="$ROOT/B/master"
  if /bin/grep -q '^def test_\|^    def test_' "$m/$f"; then
    echo "python3 -m pytest -q -p no:cacheprovider $f --basetemp=@RUN@/pt"
  else
    echo "python3 -u $f"
  fi
}

# ---------------------------------------------------------------- table (port of Land 1 summarize.py)
table() {
  python3 - "$ROOT" <<'PY'
import re, sys
from pathlib import Path
R = Path(sys.argv[1]); L = R / "logs"
def done(ph):
    d = {}
    f = R / ph / "done.txt"
    if f.is_file():
        for ln in f.read_text().splitlines():
            p = ln.split("|")
            if len(p) >= 4: d[p[1]] = (p[2], p[3])
    return d
def summ(ph, i):
    f = L / f"{ph}__{i}.log"
    if not f.is_file(): return None
    body = [l for l in f.read_text(errors="replace").splitlines() if not l.startswith(("START ", "END "))]
    cand = [l for l in body if re.search(r"\d+ passed|\d+ failed|RESULT|gates pass|COMPLETION SENTINEL|ALL .*PASS|\b\d+/\d+\b", l)]
    s = (cand[-1] if cand else (body[-1] if body else "")).strip()
    s = re.sub(r"\x1b\[[0-9;]*m|\d+\.\d+s|\(\d+:\d\d:\d\d\)|wall [\d.]+ s|in [\d.]+ ?s", "", s)
    return s[:90]
A, B = done("A"), done("B")
ids = sorted(set(A) | set(B))
rows = []
for i in ids:
    a = (A[i][0], summ("A", i)) if i in A else None
    b = (B[i][0], summ("B", i)) if i in B else None
    if a is None: verdict = "NEW (B only)"
    elif b is None: verdict = "A only"
    elif a == b: verdict = "same"
    elif a[0] == b[0]: verdict = "DIFFERENT (summary)"
    else: verdict = "DIFFERENT"
    note = ""
    if i == "test_s172_phase4_coordinator" and verdict.startswith("DIFF"):
        lb = (L / f"B__{i}.log").read_text(errors="replace")
        fails = [l for l in lb.splitlines() if "FAIL" in l and "Gate" in l]
        if len(fails) == 1 and "Gate 22" in fails[0]:
            note = "Gate 22 only: overlay files show in git status (Land 1 after side, same); check the names"
    fmt = lambda x: "-" if x is None else f"rc={x[0]} {x[1]}"
    rows.append((i, fmt(a), fmt(b), verdict, note))
w = max(len(r[0]) for r in rows) if rows else 10
print(f"{'suite':{w}} | phase A (main 6b7f2c3) | phase B (main + package) | same/different | note")
for r in rows:
    print(f"{r[0]:{w}} | {r[1]} | {r[2]} | {r[3]} | {r[4]}")
n = sum(1 for r in rows if r[3].startswith("DIFF"))
print(f"\n{len(rows)} suites; {n} DIFFERENT (chargeable to the package unless explained); "
      f"{sum(1 for r in rows if r[3]=='same')} same; {sum(1 for r in rows if r[3].startswith('NEW'))} new in B")
PY
}

# ---------------------------------------------------------------- entry points
case "${1:-}" in
  --lane) lane "$2" "$3"; exit 0 ;;
  --table) table | tee "$ROOT/TABLE.txt"; exit 0 ;;
  --gpu-pass)
    [ -d "$ROOT" ] || die "$ROOT absent; run the CPU pass first"
    [ -e "$ROOT/GPU_PASS.started" ] && die "the GPU pass already ran ($ROOT/GPU_PASS.started)"
    others=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | /bin/grep -v sunshine)
    [ -n "$others" ] && die "the card is busy: $others"
    date -Is > "$ROOT/GPU_PASS.started"
    set +u; source "$VENV"; set -u
    for id in $GPU_PASS; do for ph in A B; do run_one "$ph" "$id" "$(jobcmd "$id")" gpu; done; done
    table | tee "$ROOT/TABLE.txt"; exit 0 ;;
  "") ;;
  *) echo "usage: $0 [--table | --gpu-pass]" >&2; exit 2 ;;
esac

# ---------------------------------------------------------------- CPU pass: preconditions (all before any write)
[ -e "$ROOT" ] && die "$ROOT exists; this script never overwrites a proof. Move it aside by hand."
[ "$(id -un)" = michael ] || die "run as michael"
git -C "$MAIN_REPO" rev-parse -q --verify "$BASE^{commit}" >/dev/null || die "base $BASE not in $MAIN_REPO"
[ "$(git -C "$STAGE" rev-parse --short=7 HEAD)" = "$BASE" ] || die "stage worktree HEAD is not $BASE"
(cd "$STAGE" && sha256sum -c --quiet "$PKG_SHA") || die "a staged file does not match $PKG_SHA"
while read -r p h; do   # sha_list.txt is "path hash"
  want=$(awk -v p="$p" '$2==p{print $1}' "$PKG_SHA")
  [ -n "$want" ] || die "$p is in sha_list.txt but not in PACKAGE_SHA256.txt"
  [ "$want" = "$h" ] && continue
  [ "$p" = "$RS_PATH" ] && [ "$h" = "$RS_LISTED" ] && [ "$want" = "$RS_INTENDED" ] && continue
  die "$p: sha_list.txt $h, PACKAGE_SHA256.txt $want"
done < "$STAGE_SHA"
extra=$(git -C "$STAGE" status --porcelain --untracked-files=all | awk '{print $2}' | /bin/grep -v "^docs/drafts/" \
        | /bin/grep -vxF -f <(awk '{print $2}' "$PKG_SHA"))
[ -n "$extra" ] && die "stage worktree holds files outside the package: $extra"
[ -f "$HINTS" ] || die "$HINTS missing"
command -v flock >/dev/null || die "flock missing"

# ---------------------------------------------------------------- set up
mkdir -p "$ROOT/logs" "$ROOT/A/runs" "$ROOT/B/runs"
{
  echo "proof started $(date -Is) by $(id -un) on $(hostname)"
  echo "main $(git -C "$MAIN_REPO" rev-parse HEAD) base $(git -C "$MAIN_REPO" rev-parse "$BASE")"
  sha256sum "$SELF" "$PKG_SHA" "$STAGE_SHA" "$HINTS" "$MAIN_REPO"/daily3*.json
  echo "nproc $(nproc); $(uptime)"; free -g | head -2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>&1
} > "$ROOT/PROOF_ENV.txt"
ls -la "$MAIN_REPO/optuna_studies" > "$ROOT/live_optuna_before.txt" 2>&1
git -C "$MAIN_REPO" status --porcelain > "$ROOT/live_status_before.txt" 2>&1

# The two phase clones (masters): the job list is read from them, and B's overlay is checked once here.
for ph in A B; do
  git clone -q --shared "$MAIN_REPO" "$ROOT/$ph/master" && git -C "$ROOT/$ph/master" checkout -q --detach "$BASE" || die "clone $ph"
done
while read -r _h p; do mkdir -p "$ROOT/B/master/$(dirname "$p")"; cp -p "$STAGE/$p" "$ROOT/B/master/$p"; done < "$PKG_SHA"
(cd "$ROOT/B/master" && sha256sum -c "$PKG_SHA") > "$ROOT/B/overlay_check.txt" 2>&1 || die "phase B overlay hash check failed"

# Job list: every tests/test_*.py in either phase + Land 1's five extra jobs, ordered longest first.
{
  for f in $( (cd "$ROOT/A/master" && ls tests/test_*.py; cd "$ROOT/B/master" && ls tests/test_*.py) | sort -u ); do
    id=$(basename "$f" .py)
    has "$SERIAL_IDS $SOLO_IDS $GPU_PASS $SKIP_GENERIC" "$id" && continue
    echo "$id|$(jobcmd "$id")"
  done
  echo "ch14_single|python3 -u tests/test_ch14_diag_land_defaults.py --part single --out @REPO@/data/ch14out_proof"
  echo "ch14_compare|python3 -u tests/test_ch14_diag_land_defaults.py --part compare --out @REPO@/data/ch14out_proof"
  echo "e2e_wf_selftest|python3 -B scripts/diagnostics/e2e_walk_forward_selftest.py"
  echo "s109b_mutants|python3 tests/s109b_watcher_fixes_mutants.py --work @REPO@/tmp_mw --out @RUN@/mut.json"
  echo "s109h_mutants|python3 tests/s109h_dispatch_nollm_notify_mutants.py --work @REPO@/tmp_mw --out @RUN@/mut.json"
  echo "SERIAL_STEP1|chain"
} > "$ROOT/jobs_unsorted.txt"
# land1_durations.txt is "id seconds"; a suite Land 1 did not run is ranked at 600 s.
awk 'NR==FNR{if($0!~/^#/)h[$1]=$2; next}
  {split($0,a,"|"); id=a[1]; s=(id in h)?h[id]:600; if(id=="SERIAL_STEP1")s=h["test_step1_random_screen"]+h["test_discovery_boundary"]; print s"\t"$0}' \
  "$HINTS" "$ROOT/jobs_unsorted.txt" | sort -t$'\t' -k1,1nr | cut -f2- > "$ROOT/jobs_all.txt"
cp "$ROOT/jobs_all.txt" "$ROOT/A/queue.txt"; cp "$ROOT/jobs_all.txt" "$ROOT/B/queue.txt"
touch "$ROOT/A/queue.lock" "$ROOT/B/queue.lock" "$ROOT/A/done.txt" "$ROOT/B/done.txt"

# Lanes: sized to the cores left free (the Step 5 GPU job and the desktop keep theirs; ~6 cores per lane pair,
# because LightGBM takes every core it sees). 2..4 lanes per phase unless LANES_PER_PHASE is set.
load=$(awk '{printf "%d", $1+0.999}' /proc/loadavg)
free_cores=$(( $(nproc) - load - 2 ))
LPP=${LANES_PER_PHASE:-$(( free_cores / 6 ))}
[ "$LPP" -lt 2 ] && LPP=2; [ "$LPP" -gt 4 ] && [ -z "${LANES_PER_PHASE:-}" ] && LPP=4
echo "jobs per phase $(wc -l < "$ROOT/jobs_all.txt"); load $load; free cores $free_cores; lanes per phase $LPP" | tee -a "$ROOT/PROOF_ENV.txt"

for n in $(seq 1 "$LPP"); do echo "A $n"; echo "B $n"; done | xargs -P $(( 2 * LPP )) -L1 bash "$SELF" --lane

# Alone, after the lanes: the free-space gate.
set +u; source "$VENV"; set -u
for id in $SOLO_IDS; do for ph in A B; do LANE=solo run_one "$ph" "$id" "$(jobcmd "$id")"; done; done

ls -la "$MAIN_REPO/optuna_studies" > "$ROOT/live_optuna_after.txt" 2>&1
git -C "$MAIN_REPO" status --porcelain > "$ROOT/live_status_after.txt" 2>&1
{ echo "live tree check (main checkout must be untouched by the proof):"
  diff "$ROOT/live_optuna_before.txt" "$ROOT/live_optuna_after.txt" > /dev/null && echo "optuna_studies: unchanged" || echo "optuna_studies: CHANGED, see live_optuna_*.txt"
  diff "$ROOT/live_status_before.txt" "$ROOT/live_status_after.txt" > /dev/null && echo "git status: unchanged" || echo "git status: CHANGED, see live_status_*.txt"
  echo "held for --gpu-pass: $GPU_PASS"
  echo "proof finished $(date -Is)"; } | tee "$ROOT/LIVE_TREE_CHECK.txt"
table | tee "$ROOT/TABLE.txt"
