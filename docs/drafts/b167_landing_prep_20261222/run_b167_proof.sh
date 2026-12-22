#!/bin/bash
# run_b167_proof.sh - row B167 landing targeted proof, NEW only (s533a, 2026-12-22). Starts only on the owner's yes.
# The list and each line's run form: PROOF_LIST_B167.md (same folder). BASE results come from the main-sha cache.
#
# Usage: run_b167_proof.sh NEW_ROOT BASE_ROOT OUT
#   NEW_ROOT   a clone of main with the B167 landing tree in it (package_s533a.diff, which holds todo_edit.diff, plus
#              READY_B167.md), never the main checkout. Staged as uncommitted files, or as one local never-pushed commit.
#   BASE_ROOT  a clean clone of main at BASE (2ae040c...), never the main checkout. Used read-only: its HEAD is the
#              --base of todo_landing_check.
#   OUT        logs, exit codes, basetemps, TMPDIRs, self-test folders and the network shim. Not under /tmp,
#              not inside any git work tree (test_switch_check refuses a fixture root there).
# Each file runs in its own process, in its checked form, at most two at once (phase 1). Files that read the clone's
# git status, start their own many children, or run LightGBM run alone after (phase 2).
# One log and one exit code per file; OUT/SUMMARY.md holds the table.
# Optional: PROOF_GROUPS="A B C" (default all three; see PROOF_LIST_B167.md), GUARD=7200 (seconds per file).
set -u
NEW_ROOT=${1:?NEW_ROOT}; BASE_ROOT=${2:?BASE_ROOT}; OUT=${3:?OUT}
GROUPS_SEL=${PROOF_GROUPS:-A B C}; GUARD=${GUARD:-7200}
BRIEF_BASE=2ae040cc9d070ab981d22f1045c8b561102753df
MAIN=$HOME/distributed_prng_analysis
VENV=$HOME/venvs/torch
ab() { echo "ABORT $*" >&2; exit 1; }

# --- guards, all before anything is created ----------------------------------------------------------------------
MAINR=$(realpath -e "$MAIN" 2>/dev/null || echo "$MAIN")
NEW_ROOT=$(realpath -e "$NEW_ROOT") || ab "NEW_ROOT does not exist"
BASE_ROOT=$(realpath -e "$BASE_ROOT") || ab "BASE_ROOT does not exist"
for r in "$NEW_ROOT" "$BASE_ROOT"; do
  case "$r/" in "$MAINR"/*) ab "the main checkout or inside it: $r";; esac
  [ "$(git -C "$r" rev-parse --show-toplevel 2>/dev/null)" = "$r" ] || ab "not the top of a git work tree: $r"
done
[ "$NEW_ROOT" != "$BASE_ROOT" ] || ab "NEW_ROOT and BASE_ROOT are the same folder"
BASE_SHA=$(git -C "$BASE_ROOT" rev-parse HEAD) || ab "BASE_ROOT HEAD"
[ "$BASE_SHA" = "$BRIEF_BASE" ] || ab "BASE_ROOT HEAD $BASE_SHA is not the brief's base $BRIEF_BASE"
[ -z "$(git -C "$BASE_ROOT" status --porcelain)" ] || ab "BASE_ROOT is not clean"
/bin/grep -q '_gate_engaged' "$BASE_ROOT/tests/test_u34b_allocation.py" && ab "BASE_ROOT holds the package"
git -C "$NEW_ROOT" cat-file -e "${BASE_SHA}^{commit}" 2>/dev/null || ab "BASE_SHA not in NEW_ROOT"
git -C "$NEW_ROOT" merge-base --is-ancestor "$BASE_SHA" HEAD || ab "BASE_SHA is not an ancestor of NEW_ROOT HEAD"
/bin/grep -q '_gate_engaged' "$NEW_ROOT/tests/test_u34b_allocation.py" || ab "package not in NEW_ROOT (F3 _gate_engaged missing)"
/bin/grep -q 'def test_s473a_a25c_' "$NEW_ROOT/tests/test_u34b_allocation.py" || ab "package not in NEW_ROOT (s473a a25c missing)"
/bin/grep -q 'Brought current 2026-12-22 at `2ae040c`' "$NEW_ROOT/docs/TODO_CONSOLIDATED.md" || ab "todo edit not in NEW_ROOT"
OUT=$(realpath -m "$OUT")
case "$OUT/" in /tmp/*|/var/tmp/*|/dev/shm/*) ab "OUT is under a tmp root: $OUT";; esac
case "$OUT/" in "$MAINR"/*|"$NEW_ROOT"/*|"$BASE_ROOT"/*) ab "OUT is inside a work tree: $OUT";; esac
ANC=$OUT; while [ ! -e "$ANC" ]; do ANC=$(dirname "$ANC"); done
git -C "$ANC" rev-parse --show-toplevel >/dev/null 2>&1 && ab "OUT is inside a git work tree: $OUT"
[ -e "$OUT/SUMMARY.md" ] && ab "OUT already holds a run; use a new OUT"
[ -x "$VENV/bin/python3" ] || ab "no venv at $VENV"

mkdir -p "$OUT/logs" "$OUT/rc" "$OUT/pt" "$OUT/tmpd" "$OUT/st" "$OUT/shim" "$OUT/fixtures" || ab "mkdir OUT"
for t in ssh scp rsync; do printf '#!/bin/sh\necho "proof shim: %s refused" >&2\nexit 126\n' "$t" > "$OUT/shim/$t"; chmod +x "$OUT/shim/$t"; done
git -C "$NEW_ROOT" rev-parse HEAD > "$OUT/NEW_HEAD.txt"
git -C "$NEW_ROOT" status --porcelain -uall > "$OUT/new_status_before.txt"
git -C "$BASE_ROOT" status --porcelain -uall > "$OUT/base_status_before.txt"
sha256sum "$0" > "$OUT/runner.sha256"

# --- the job table: group|form|solo|file|args  (form: py = pytest, sc = script) ----------------------------------
# solo=1: phase 2, one at a time. @OUTF@ = this file's own folder under OUT.
JOBS=$(cat <<'EOF'
A|py|0|tests/test_u34b_allocation.py|
A|py|0|tests/test_u34b_step1.py|
A|py|0|tests/test_u34b_fix3_s407a.py|
A|py|0|tests/attack_lead_q4/test_beta_r2_q4_reaper_start.py|
A|py|0|tests/attack_s385a/test_attack_s385a.py|
A|py|0|tests/attack_s401a/test_attack_s401a.py|
A|py|0|tests/attack_s408a/test_attack_s408a.py|
A|py|0|tests/verify_s405a/test_verify_s405a.py|
A|py|0|tests/verify_s406a/test_verify_s406a.py|
A|sc|1|tests/test_s172_phase4_coordinator.py|
B|sc|0|scripts/todo_landing_check.py|--base @BASE@ --include-untracked
B|py|0|tests/test_why_report_flags.py|
B|py|0|tests/test_switch_check.py|
B|py|0|tests/test_registry_repair.py|
B|py|0|tests/test_registry_ll_register.py|
B|py|0|tests/test_b39_s149_no_alias_write.py|
B|py|0|tests/test_b106_finalizer_alias_guard.py|
B|py|0|tests/test_b107_trial_end_flush.py|
B|py|0|tests/test_step23_auto_proof.py|
B|py|0|tests/test_watcher_dispatch_nollm_notify.py|
B|py|0|tests/test_watcher_retries_zero_r18.py|
B|py|1|tests/test_benching_switch.py|
B|py|0|tests/test_r19_score_carryover.py|
B|py|0|tests/test_walk_forward_gate_core.py|
C|py|0|tests/test_b136_step5_all_families_failed.py|
C|py|0|tests/test_proof_select.py|
C|py|0|tests/test_proof_select_measured.py|
C|sc|1|tests/test_s81b_stale_chunk_off.py|--out @NEW@/logs/proof_b167/s81b
C|sc|0|tests/test_selfplay_trend_record.py|
C|sc|1|tests/test_step3_stale_chunk_repro.py|--out logs/proof_b167/step3_stale_chunk_repro
C|py|1|tests/test_step6_open_items_h2_s5_a6.py|
C|py|0|tests/test_todo_landing_check.py|
EOF
)

run_one() {   # $1 = one job line
  local line=$1 grp form solo file args nm lg rc t0 s st
  IFS='|' read -r grp form solo file args <<< "$line"
  nm=$(echo "$file" | sed -E 's#^(tests|scripts)/##; s#\.py$##; s#/#__#g')
  [ "$form" = sc ] && nm="${nm}__sc"
  lg="$OUT/logs/$nm.log"; st="$OUT/st/$nm"
  args=${args//@BASE@/$BASE_SHA}; args=${args//@NEW@/$NEW_ROOT}; args=${args//@OUTF@/$st}
  if [ ! -f "$NEW_ROOT/$file" ]; then echo ABSENT > "$OUT/rc/$nm.rc"; echo "ABSENT $file" > "$lg"
    printf '%s|%s|%s|%s|%s|%s|%s\n' "$grp" "$form" "$file" ABSENT 0 "$nm" "file absent" >> "$OUT/results.txt"; return 0; fi
  rm -rf "$OUT/pt/$nm" "$OUT/tmpd/$nm" "$st"; mkdir -p "$OUT/tmpd/$nm" "$st"
  t0=$(date +%s)
  (
    cd "$NEW_ROOT" || exit 98
    # shellcheck disable=SC1091
    set +u; . "$VENV/bin/activate"
    export PATH="$OUT/shim:$PATH" TMPDIR="$OUT/tmpd/$nm"
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
    export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
    [ "$file" = tests/test_switch_check.py ] && export E2E_SELFTEST_DIR="$OUT/fixtures/switch_check_run"
    if [ "$form" = py ]; then
      # shellcheck disable=SC2086
      exec timeout -k 30 "$GUARD" python3 -B -m pytest -q -p no:cacheprovider --basetemp="$OUT/pt/$nm" "$file" $args
    else
      # shellcheck disable=SC2086
      exec timeout -k 30 "$GUARD" python3 -B -u "$file" $args
    fi
  ) > "$lg" 2>&1 < /dev/null
  rc=$?
  s=$(( $(date +%s) - t0 ))
  echo "$rc" > "$OUT/rc/$nm.rc"
  printf '%s|%s|%s|%s|%s|%s|%s\n' "$grp" "$form" "$file" "$rc" "$s" "$nm" \
    "$(tail -n 1 "$lg" 2>/dev/null | tr '|' '/' | cut -c1-150)" >> "$OUT/results.txt"
  echo "$(date '+%F %T') END $nm rc=$rc secs=$s" >> "$OUT/events.txt"
}
export -f run_one
export OUT NEW_ROOT BASE_ROOT BASE_SHA GUARD VENV

sel() {   # $1 = solo flag; prints the selected job lines
  local line g
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    g=${line%%|*}
    case " $GROUPS_SEL " in *" $g "*) ;; *) continue;; esac
    [ "$(echo "$line" | cut -d'|' -f3)" = "$1" ] && echo "$line"
  done <<< "$JOBS"
}

echo "$(date '+%F %T') START new=$(cut -c1-12 "$OUT/NEW_HEAD.txt") base=$BASE_SHA groups='$GROUPS_SEL' guard=$GUARD" >> "$OUT/events.txt"
# Phase 1: at most two at once.
sel 0 | tr '\n' '\0' | xargs -0 -P 2 -I{} bash -c 'run_one "$1"' _ {}
# Phase 2: one at a time.
sel 1 | while IFS= read -r line; do run_one "$line"; done

git -C "$NEW_ROOT" status --porcelain -uall > "$OUT/new_status_after.txt"
git -C "$BASE_ROOT" status --porcelain -uall > "$OUT/base_status_after.txt"
{
  echo "# B167 landing proof, NEW only"
  echo
  echo "NEW_ROOT \`$NEW_ROOT\`, HEAD \`$(cat "$OUT/NEW_HEAD.txt")\`; BASE_ROOT \`$BASE_ROOT\` at \`$BASE_SHA\`; groups $GROUPS_SEL."
  echo "NEW git status before/after: $(cmp -s "$OUT/new_status_before.txt" "$OUT/new_status_after.txt" && echo same || echo DIFFERENT)."
  echo "BASE git status before/after: $(cmp -s "$OUT/base_status_before.txt" "$OUT/base_status_after.txt" && echo same || echo DIFFERENT)."
  echo
  echo "| Group | Form | File | rc | Seconds | Last log line |"
  echo "|---|---|---|---|---|---|"
  sort -t'|' -k1,1 -k3,3 "$OUT/results.txt" | while IFS='|' read -r g f p rc s nm last; do
    echo "| $g | $f | \`$p\` | $rc | $s | $last |"
  done
  echo
  echo "Not zero: $(awk -F'|' '$4 != 0 {printf "%s(rc %s) ", $3, $4}' "$OUT/results.txt")"
  echo "Known reds on main (compare with the BASE cache): tests/test_registry_ll_register.py::test_ll_argv_behaviour;"
  echo "scripts/todo_landing_check.py C2 on rows B78, B192, C25 ('this commit' left by the U2 landing 92813f9) unless filled first."
} > "$OUT/SUMMARY.md"
echo "$(date '+%F %T') DONE" >> "$OUT/events.txt"
cat "$OUT/SUMMARY.md"
