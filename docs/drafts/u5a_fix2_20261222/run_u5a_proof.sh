#!/bin/bash
# run_u5a_proof.sh - scraper U5a (row B200) landing targeted proof, NEW only (s537a, 2026-12-22).
# Starts only on the owner's yes. The list and each line's run form: PROOF_LIST_U5a.md (same folder).
# BASE results come from the main-sha cache (proof routine item 2). Not run by s537a (`bash -n` only).
#
# Usage: run_u5a_proof.sh NEW_ROOT OUT BASE_SHA
#   NEW_ROOT  a clone of main with the landing tree in it (package_s537a.diff applied, uncommitted, or as one local
#             never-pushed commit on BASE_SHA). Never the main checkout.
#   OUT       logs, exit codes, basetemps, TMPDIRs, scratch folders and the network shim. Not under /tmp, /var/tmp or
#             /dev/shm; not inside any git work tree (test_switch_check refuses a fixture root there).
#   BASE_SHA  the main commit the landing goes on. It must be in NEW_ROOT and an ancestor of its HEAD. It is the
#             --base of todo_landing_check. It is an argument on purpose: no sha is fixed in this file.
# Every file runs alone, one test process at a time (brief s537a: one test process at a time on this machine).
# One log and one exit code per file; OUT/SUMMARY.md holds the table.
# Optional: PROOF_GROUPS="A B C" (default all three), GUARD=7200 (seconds per file).
set -u
NEW_ROOT=${1:?NEW_ROOT}; OUT=${2:?OUT}; BASE_SHA=${3:?BASE_SHA}
GROUPS_SEL=${PROOF_GROUPS:-A B C}; GUARD=${GUARD:-7200}
MAIN=$HOME/distributed_prng_analysis
VENV=$HOME/venvs/torch
VERIFIER_SHA=4ad750fc1a0390998f12d613e58630d2d184b036e56f7c421a01030b7bf91e3a
ab() { echo "ABORT $*" >&2; exit 1; }

# --- guards, all before anything is created ----------------------------------------------------------------------
echo "$BASE_SHA" | /bin/grep -qE '^[0-9a-f]{40}$' || ab "BASE_SHA is not a full 40-hex sha: $BASE_SHA"
MAINR=$(realpath -e "$MAIN" 2>/dev/null || echo "$MAIN")
NEW_ROOT=$(realpath -e "$NEW_ROOT") || ab "NEW_ROOT does not exist"
case "$NEW_ROOT/" in "$MAINR"/*) ab "NEW_ROOT is the main checkout or inside it: $NEW_ROOT";; esac
[ "$(git -C "$NEW_ROOT" rev-parse --show-toplevel 2>/dev/null)" = "$NEW_ROOT" ] || ab "not the top of a git work tree: $NEW_ROOT"
git -C "$NEW_ROOT" cat-file -e "${BASE_SHA}^{commit}" 2>/dev/null || ab "BASE_SHA not in NEW_ROOT"
git -C "$NEW_ROOT" merge-base --is-ancestor "$BASE_SHA" HEAD || ab "BASE_SHA is not an ancestor of NEW_ROOT HEAD"
[ -f "$NEW_ROOT/tests/test_u5a_attack_s520a.py" ] || ab "package not in NEW_ROOT (tests/test_u5a_attack_s520a.py missing)"
[ -f "$NEW_ROOT/tests/test_u5a_verifier_fixed_output.py" ] || ab "package not in NEW_ROOT (tests/test_u5a_verifier_fixed_output.py missing)"
/bin/grep -q 'def test_limit_relative_alias_target_is_a_text_check' "$NEW_ROOT/tests/test_u5a_attack_s520a.py" \
  || ab "the s537a tests are not in NEW_ROOT (relative-alias test missing)"
[ "$(sha256sum "$NEW_ROOT/scripts/verify_dataset_publication.py" | cut -d' ' -f1)" = "$VERIFIER_SHA" ] \
  || ab "scripts/verify_dataset_publication.py is not the reviewed verifier ($VERIFIER_SHA)"
/bin/grep -q '^| B200 / ' "$NEW_ROOT/docs/TODO_CONSOLIDATED.md" || ab "the to-do edit not in NEW_ROOT (row B200 missing)"
OUT=$(realpath -m "$OUT")
case "$OUT/" in /tmp/*|/var/tmp/*|/dev/shm/*) ab "OUT is under a tmp root: $OUT";; esac
case "$OUT/" in "$MAINR"/*|"$NEW_ROOT"/*) ab "OUT is inside a work tree: $OUT";; esac
ANC=$OUT; while [ ! -e "$ANC" ]; do ANC=$(dirname "$ANC"); done
git -C "$ANC" rev-parse --show-toplevel >/dev/null 2>&1 && ab "OUT is inside a git work tree: $OUT"
[ -e "$OUT/SUMMARY.md" ] && ab "OUT already holds a run; use a new OUT"
[ -x "$VENV/bin/python3" ] || ab "no venv at $VENV"

mkdir -p "$OUT/logs" "$OUT/rc" "$OUT/pt" "$OUT/tmpd" "$OUT/st" "$OUT/shim" "$OUT/fixtures" || ab "mkdir OUT"
for t in ssh scp rsync; do printf '#!/bin/sh\necho "proof shim: %s refused" >&2\nexit 126\n' "$t" > "$OUT/shim/$t"; chmod +x "$OUT/shim/$t"; done
git -C "$NEW_ROOT" rev-parse HEAD > "$OUT/NEW_HEAD.txt"
git -C "$NEW_ROOT" status --porcelain -uall > "$OUT/new_status_before.txt"
sha256sum "$0" > "$OUT/runner.sha256"

# --- the job table: group|form|file|args  (form: py = pytest, sc = script) ----------------------------------------
# @BASE@ = BASE_SHA; @NEW@ = NEW_ROOT.
JOBS=$(cat <<'EOF'
A|py|tests/test_u5a_attack_s520a.py|
A|py|tests/test_u5a_verifier_fixed_output.py|
A|sc|tests/test_chapter1_p0_corrections.py|
A|sc|tests/test_s172_phase4_coordinator.py|
B|sc|scripts/todo_landing_check.py|--base @BASE@ --include-untracked
B|py|tests/test_why_report_flags.py|
B|py|tests/test_switch_check.py|
B|py|tests/test_registry_repair.py|
B|py|tests/test_registry_ll_register.py|
B|py|tests/test_b39_s149_no_alias_write.py|
B|py|tests/test_b106_finalizer_alias_guard.py|
B|py|tests/test_b107_trial_end_flush.py|
B|py|tests/test_step23_auto_proof.py|
B|py|tests/test_watcher_dispatch_nollm_notify.py|
B|py|tests/test_watcher_retries_zero_r18.py|
B|py|tests/test_benching_switch.py|
B|py|tests/test_r19_score_carryover.py|
B|py|tests/test_walk_forward_gate_core.py|
C|py|tests/test_b136_step5_all_families_failed.py|
C|py|tests/test_proof_select.py|
C|py|tests/test_proof_select_measured.py|
C|sc|tests/test_s81b_stale_chunk_off.py|--out @NEW@/logs/proof_u5a/s81b
C|sc|tests/test_selfplay_trend_record.py|
C|sc|tests/test_step3_stale_chunk_repro.py|--out logs/proof_u5a/step3_stale_chunk_repro
C|py|tests/test_step6_open_items_h2_s5_a6.py|
C|py|tests/test_todo_landing_check.py|
EOF
)

run_one() {   # $1 = one job line
  local line=$1 grp form file args nm lg rc t0 s st
  IFS='|' read -r grp form file args <<< "$line"
  nm=$(echo "$file" | sed -E 's#^(tests|scripts)/##; s#\.py$##; s#/#__#g')
  [ "$form" = sc ] && nm="${nm}__sc"
  lg="$OUT/logs/$nm.log"; st="$OUT/st/$nm"
  args=${args//@BASE@/$BASE_SHA}; args=${args//@NEW@/$NEW_ROOT}
  if [ ! -f "$NEW_ROOT/$file" ]; then echo ABSENT > "$OUT/rc/$nm.rc"; echo "ABSENT $file" > "$lg"
    printf '%s|%s|%s|%s|%s|%s|%s\n' "$grp" "$form" "$file" ABSENT 0 "$nm" "file absent" >> "$OUT/results.txt"; return 0; fi
  rm -rf "$OUT/pt/$nm" "$OUT/tmpd/$nm" "$st"; mkdir -p "$OUT/tmpd/$nm" "$st/b133" "$st/k3" "$st/s520a"
  t0=$(date +%s)
  (
    cd "$NEW_ROOT" || exit 98
    # shellcheck disable=SC1091
    set +u; . "$VENV/bin/activate"
    export PATH="$OUT/shim:$PATH" TMPDIR="$OUT/tmpd/$nm"
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
    export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
    # No encoding variable is set: the A5 test sets its child's encoding itself (s537a).
    unset PYTHONIOENCODING PYTHONUTF8
    # self-test folders outside the clone (their defaults are under the clone or the system tmp)
    export B133_SELFTEST_DIR="$st/b133" K3_SELFTEST_DIR="$st/k3"
    export S520A_REPO="$NEW_ROOT" S520A_SCRATCH="$st/s520a"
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

echo "$(date '+%F %T') START new=$(cut -c1-12 "$OUT/NEW_HEAD.txt") base=$BASE_SHA groups='$GROUPS_SEL' guard=$GUARD" >> "$OUT/events.txt"
# One at a time, in table order.
while IFS= read -r line; do
  [ -n "$line" ] || continue
  g=${line%%|*}
  case " $GROUPS_SEL " in *" $g "*) ;; *) continue;; esac
  run_one "$line"
done <<< "$JOBS"
# fixed_output leaves an empty <NEW_ROOT>/u5a_scratch/ (its scratch root); remove it only if empty.
rmdir "$NEW_ROOT/u5a_scratch" 2>/dev/null

git -C "$NEW_ROOT" status --porcelain -uall > "$OUT/new_status_after.txt"
{
  echo "# U5a (row B200) landing proof, NEW only"
  echo
  echo "NEW_ROOT \`$NEW_ROOT\`, HEAD \`$(cat "$OUT/NEW_HEAD.txt")\`; base \`$BASE_SHA\`; groups $GROUPS_SEL."
  echo "NEW git status before/after: $(cmp -s "$OUT/new_status_before.txt" "$OUT/new_status_after.txt" && echo same || echo DIFFERENT)."
  echo
  echo "| Group | Form | File | rc | Seconds | Last log line |"
  echo "|---|---|---|---|---|---|"
  sort -t'|' -k1,1 -k3,3 "$OUT/results.txt" | while IFS='|' read -r g f p rc s nm last; do
    echo "| $g | $f | \`$p\` | $rc | $s | $last |"
  done
  echo
  echo "Not zero: $(awk -F'|' '$4 != 0 {printf "%s(rc %s) ", $3, $4}' "$OUT/results.txt")"
  echo "Known reds on main, from PROOF_LIST_K3_B189 (s531a), not measured by s537a: tests/test_registry_ll_register.py::test_ll_argv_behaviour;"
  echo "scripts/todo_landing_check.py C2 on rows B78, B192, C25 (measured by s537a). Expected in NEW: phase4 Gate 22 while the two U5a test files are untracked."
} > "$OUT/SUMMARY.md"
echo "$(date '+%F %T') DONE" >> "$OUT/events.txt"
cat "$OUT/SUMMARY.md"
