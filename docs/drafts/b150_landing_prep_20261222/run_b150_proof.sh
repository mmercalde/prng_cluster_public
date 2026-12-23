#!/bin/bash
# run_b150_proof.sh - rows B149 + B150 landing targeted proof, NEW only (s535a, 2026-12-22). Starts only on the owner's yes.
# The list and each line's run form: PROOF_LIST_B150.md (same folder). BASE results come from the main-sha cache.
#
# Usage: run_b150_proof.sh NEW_ROOT BASE_ROOT OUT
#   NEW_ROOT   a clone of main with the B150 landing tree in it (package_s535a.diff, which holds todo_edit.diff, plus this
#              folder), never the main checkout. Staged as uncommitted files, or as one local never-pushed commit on BASE.
#   BASE_ROOT  a clean clone of main at BASE (381be53...), never the main checkout. Read only: its HEAD is the --base of
#              todo_landing_check.
#   OUT        logs, exit codes, basetemps, TMPDIRs, self-test folders and the network shim. Not under /tmp, not inside
#              any git work tree.
# Each file runs in its own process, in its checked form, at most two at once (phase 1). Files that start many
# children of their own, run CatBoost or LightGBM with every thread, or snapshot the clone's git status run alone
# after (phase 2). One log and one exit code per file; OUT/SUMMARY.md holds the table.
# Options (environment):
#   PROOF_GROUPS="A B C"  groups to run (default all; see PROOF_LIST_B150.md).
#   PROOF_SPLIT=all|wd|nowd  all (default); wd = only the files marked W or D (Step 3 worker or daemon/long-lived
#              children), for a second machine; nowd = everything else. Run wd on one machine and nowd on the other,
#              each with its own NEW_ROOT, BASE_ROOT and OUT.
#   GUARD=7200  seconds per file.
set -u
NEW_ROOT=${1:?NEW_ROOT}; BASE_ROOT=${2:?BASE_ROOT}; OUT=${3:?OUT}
GROUPS_SEL=${PROOF_GROUPS:-A B C}; SPLIT=${PROOF_SPLIT:-all}; GUARD=${GUARD:-7200}
BRIEF_BASE=381be5316c9bdb1930c4517639637445ac6bb8c1
MAIN=$HOME/distributed_prng_analysis
VENV=$HOME/venvs/torch
ab() { echo "ABORT $*" >&2; exit 1; }
case "$SPLIT" in all|wd|nowd) ;; *) ab "PROOF_SPLIT must be all, wd or nowd";; esac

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
[ ! -e "$BASE_ROOT/utils/nn_nan_fill.py" ] || ab "BASE_ROOT holds the package"
git -C "$NEW_ROOT" cat-file -e "${BASE_SHA}^{commit}" 2>/dev/null || ab "BASE_SHA not in NEW_ROOT"
git -C "$NEW_ROOT" merge-base --is-ancestor "$BASE_SHA" HEAD || ab "BASE_SHA is not an ancestor of NEW_ROOT HEAD"
[ -f "$NEW_ROOT/utils/nn_nan_fill.py" ] || ab "package not in NEW_ROOT (utils/nn_nan_fill.py missing)"
[ -f "$NEW_ROOT/tests/test_b150_trainer_fill_fixed_numbers.py" ] || ab "the s535a test is not in NEW_ROOT"
/bin/grep -q '^| B199 / ' "$NEW_ROOT/docs/TODO_CONSOLIDATED.md" || ab "todo_edit.diff not in NEW_ROOT (row B199 missing)"
OUT=$(realpath -m "$OUT")
case "$OUT/" in /tmp/*|/var/tmp/*|/dev/shm/*) ab "OUT is under a tmp root: $OUT";; esac
case "$OUT/" in "$MAINR"/*|"$NEW_ROOT"/*|"$BASE_ROOT"/*) ab "OUT is inside a work tree: $OUT";; esac
ANC=$OUT; while [ ! -e "$ANC" ]; do ANC=$(dirname "$ANC"); done
git -C "$ANC" rev-parse --show-toplevel >/dev/null 2>&1 && ab "OUT is inside a git work tree: $OUT"
[ -e "$OUT/SUMMARY.md" ] && ab "OUT already holds a run; use a new OUT"
for d in data/proof_b150 logs/proof_b150; do [ -e "$NEW_ROOT/$d" ] && ab "NEW_ROOT already holds $d (from an earlier run); use a fresh clone"; done
[ -x "$VENV/bin/python3" ] || ab "no venv at $VENV"
command -v nvidia-smi >/dev/null 2>&1 && echo "note: a GPU may be present; every file runs with CUDA_VISIBLE_DEVICES=''" >&2

mkdir -p "$OUT/logs" "$OUT/rc" "$OUT/pt" "$OUT/tmpd" "$OUT/st" "$OUT/shim" || ab "mkdir OUT"
for t in ssh scp rsync; do printf '#!/bin/sh\necho "proof shim: %s refused" >&2\nexit 126\n' "$t" > "$OUT/shim/$t"; chmod +x "$OUT/shim/$t"; done
git -C "$NEW_ROOT" rev-parse HEAD > "$OUT/NEW_HEAD.txt"
git -C "$NEW_ROOT" status --porcelain -uall > "$OUT/new_status_before.txt"
git -C "$BASE_ROOT" status --porcelain -uall > "$OUT/base_status_before.txt"
sha256sum "$0" > "$OUT/runner.sha256"

# --- the job table: group|form|solo|wd|file|args  (form: py = pytest, sc = script; wd: 1 = W or D mark) ----------
# @OUTF@ = this file's own folder under OUT; @NEW@ = NEW_ROOT; @BASE@ = BASE_SHA.
JOBS=$(cat <<'EOF'
A|py|0|0|tests/attack2_item7/test_gate_core.py|
A|py|0|1|tests/attack2_item7/test_io_apply.py|
A|py|0|0|tests/attack_s331a/test_attack_s331a_b136.py|
A|sc|0|0|tests/test_1b_step6_nn_refusal.py|--out @OUTF@/s6nn
A|py|0|0|tests/test_b136_step5_all_families_failed.py|
A|py|0|0|tests/test_b149_attack_s472a.py|
A|py|0|0|tests/test_b149_long_int_guard.py|
A|py|0|0|tests/test_b150_attack_s518a.py|
A|py|0|0|tests/test_b150_fill_module_pin.py|
A|py|0|0|tests/test_b150_fix_s512a.py|
A|py|0|0|tests/test_b150_nn_nan_fill.py|
A|py|0|0|tests/test_b150_r2c_s481a.py|
A|py|0|0|tests/test_b150_r3_attack_s496a.py|
A|py|0|0|tests/test_b150_r3b_s499a.py|
A|py|0|0|tests/test_b150_selfplay_nan_token_s492a.py|
A|py|0|0|tests/test_b150_trainer_fill_fixed_numbers.py|
A|py|0|0|tests/test_b94_compare_failure_paths.py|
A|py|0|1|tests/test_b94_held_sidecar.py|
A|py|0|0|tests/test_b94_pair_restore.py|
A|sc|1|0|tests/test_ch14_diag_land_defaults.py|--out @NEW@/data/proof_b150/ld_single --part single
A|sc|1|0|tests/test_ch14_diag_land_defaults.py|--out @NEW@/data/proof_b150/ld_compare --part compare
A|py|1|0|tests/test_ch14_diag_wave1.py|
A|py|1|0|tests/test_ch14_diag_wave2.py|
A|sc|1|1|tests/test_e2e_vote_harness.py|--out-root @NEW@/data/proof_b150/e2e_vote
A|sc|0|0|tests/test_e2e_vote_ordering.py|--out-root @NEW@/data/proof_b150/e2e_order
A|py|0|0|tests/test_flag_model_binding.py|
A|py|0|0|tests/test_gate_fix_s306a.py|
A|py|0|0|tests/test_gate_fix_s312a.py|
A|sc|0|1|tests/test_grading_code_gates.py|--out @OUTF@/gcg_out
A|py|0|0|tests/test_grading_link.py|
A|py|1|1|tests/test_hash_policy_b1_b6.py|
A|sc|1|1|tests/test_item4b_input_binding.py|--out @NEW@/logs/proof_b150/item4b
A|sc|1|1|tests/test_item4c_history_binding.py|--out @NEW@/logs/proof_b150/item4c
A|sc|1|1|tests/test_item4_step2_reach.py|--out @NEW@/logs/proof_b150/item4_reach
A|sc|1|0|tests/test_ll6_inference_bundle.py|--out @NEW@/data/proof_b150/ll6
A|sc|1|0|tests/test_ll7_signed_attribution.py|--out @NEW@/data/proof_b150/ll7
A|sc|1|0|tests/test_ll8_attribution_cycle.py|--out @NEW@/data/proof_b150/ll8
A|sc|1|0|tests/test_ll_feature_settings.py|--out @NEW@/data/proof_b150/llfs
A|py|0|0|tests/test_loop_entry_replay.py|
A|py|0|0|tests/test_loop_wiring.py|
A|py|0|0|tests/test_r16_holdout_window.py|
A|py|1|0|tests/test_r22_catboost_final_fit_settings.py|
A|py|1|0|tests/test_r22_lightgbm_final_fit_settings.py|
A|py|0|0|tests/test_r22_nn_final_fit_settings.py|
A|sc|0|0|tests/test_registry_diaglevel.py|
A|py|0|0|tests/test_s115_step5_split_seed.py|
A|py|0|0|tests/test_s115_study_reuse.py|
A|sc|1|1|tests/test_s81b_stale_chunk_off.py|--out @NEW@/logs/proof_b150/s81b
A|py|1|1|tests/test_selfplay_nn.py|
A|sc|1|0|tests/test_step1_screen.py|
A|py|1|1|tests/test_step2_b17_results_tree.py|
A|py|0|1|tests/test_step2_provenance.py|
A|sc|0|1|tests/test_step2_worker_c2.py|
A|py|0|1|tests/test_step5_old_vmap_guard.py|
A|py|1|0|tests/test_step6_open_items_h2_s5_a6.py|
A|py|0|0|tests/test_switch_check_units.py|
A|py|0|1|tests/test_walk_forward_gate_apply.py|
A|py|0|0|tests/test_walk_forward_gate_attack_apply.py|
A|py|0|0|tests/test_walk_forward_gate_attack_bar.py|
A|py|0|1|tests/test_walk_forward_gate_blind.py|
A|py|0|0|tests/test_walk_forward_gate_e2e.py|
A|py|0|1|tests/test_walk_forward_gate_loop_hook.py|
A|py|0|0|tests/test_walk_forward_gate_owner_s104a.py|
A|py|0|0|tests/test_walk_forward_gate_s99f3.py|
A|py|0|1|tests/test_watcher_applied_record.py|
A|py|0|1|tests/test_watcher_b109_loopback.py|
A|sc|0|1|tests/test_watcher_loop_lane_a.py|
A|sc|1|1|tests/test_why_report_runner.py|--out @NEW@/data/proof_b150/why_runner
B|sc|0|0|scripts/todo_landing_check.py|--base @BASE@ --include-untracked
B|py|0|0|tests/test_why_report_flags.py|
B|py|0|0|tests/test_switch_check.py|
B|py|0|0|tests/test_registry_repair.py|
B|py|0|0|tests/test_registry_ll_register.py|
B|py|0|0|tests/test_b39_s149_no_alias_write.py|
B|py|0|0|tests/test_b106_finalizer_alias_guard.py|
B|py|0|0|tests/test_b107_trial_end_flush.py|
B|py|0|1|tests/test_step23_auto_proof.py|
B|py|0|0|tests/test_watcher_dispatch_nollm_notify.py|
B|py|0|0|tests/test_watcher_retries_zero_r18.py|
B|py|1|0|tests/test_benching_switch.py|
B|py|0|0|tests/test_r19_score_carryover.py|
B|py|0|0|tests/test_walk_forward_gate_core.py|
C|py|0|0|tests/test_proof_select.py|
C|py|0|0|tests/test_proof_select_measured.py|
C|sc|0|0|tests/test_selfplay_trend_record.py|
C|sc|1|1|tests/test_step3_stale_chunk_repro.py|--out logs/proof_b150/step3_stale_chunk_repro
C|py|0|0|tests/test_todo_landing_check.py|
EOF
)

run_one() {   # $1 = one job line
  local line=$1 grp form solo wd file args nm lg rc t0 s st
  IFS='|' read -r grp form solo wd file args <<< "$line"
  nm=$(echo "$file" | sed -E 's#^(tests|scripts)/##; s#\.py$##; s#/#__#g')
  [ "$form" = sc ] && nm="${nm}__sc"
  case "$args" in *"--part single"*) nm="${nm}_single";; *"--part compare"*) nm="${nm}_compare";; esac
  lg="$OUT/logs/$nm.log"; st="$OUT/st/$nm"
  args=${args//@BASE@/$BASE_SHA}; args=${args//@NEW@/$NEW_ROOT}; args=${args//@OUTF@/$st}
  if [ ! -f "$NEW_ROOT/$file" ]; then echo ABSENT > "$OUT/rc/$nm.rc"; echo "ABSENT $file" > "$lg"
    printf '%s|%s|%s|%s|%s|%s|%s\n' "$grp" "$form" "$file" ABSENT 0 "$nm" "file absent" >> "$OUT/results.txt"; return 0; fi
  rm -rf "$OUT/pt/$nm" "$OUT/tmpd/$nm" "$st"; mkdir -p "$OUT/tmpd/$nm" "$st/e2e" "$st/gl" "$st/wl" "$st/wfb" "$st/u3"
  t0=$(date +%s)
  (
    cd "$NEW_ROOT" || exit 98
    set +u; . "$VENV/bin/activate"
    export PATH="$OUT/shim:$PATH" TMPDIR="$OUT/tmpd/$nm"
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
    export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 S88_FORCE_LGBM_CPU=1
    # self-test and scratch folders outside the clone (their defaults are under the clone's data/, /var/tmp or ~/.cache)
    export E2E_SELFTEST_DIR="$st/e2e" GRADING_SELFTEST_DIR="$st/gl" WL_SELFTEST_DIR="$st/wl"
    export WF_GATE_BLIND_ROOT="$st/wfb" U3_TEST_TMP="$st/u3"
    case "$file" in tests/test_s115_*) export PYTHONPATH="$NEW_ROOT/tests";; esac   # import s115_step5_tree
    if [ "$form" = py ]; then
      exec timeout -k 30 "$GUARD" python3 -B -m pytest -q -p no:cacheprovider --basetemp="$OUT/pt/$nm" "$file" $args
    else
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
  local line g wd
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    g=${line%%|*}
    case " $GROUPS_SEL " in *" $g "*) ;; *) continue;; esac
    wd=$(echo "$line" | cut -d'|' -f4)
    [ "$SPLIT" = wd ] && [ "$wd" != 1 ] && continue
    [ "$SPLIT" = nowd ] && [ "$wd" = 1 ] && continue
    [ "$(echo "$line" | cut -d'|' -f3)" = "$1" ] && echo "$line"
  done <<< "$JOBS"
}

echo "$(date '+%F %T') START new=$(cut -c1-12 "$OUT/NEW_HEAD.txt") base=$BASE_SHA groups='$GROUPS_SEL' split=$SPLIT guard=$GUARD" >> "$OUT/events.txt"
# Phase 1: at most two at once.
sel 0 | tr '\n' '\0' | xargs -0 -P 2 -I{} bash -c 'run_one "$1"' _ {}
# Phase 2: one at a time.
sel 1 | while IFS= read -r line; do run_one "$line"; done

git -C "$NEW_ROOT" status --porcelain -uall > "$OUT/new_status_after.txt"
git -C "$BASE_ROOT" status --porcelain -uall > "$OUT/base_status_after.txt"
{
  echo "# B149 + B150 landing proof, NEW only"
  echo
  echo "NEW_ROOT \`$NEW_ROOT\`, HEAD \`$(cat "$OUT/NEW_HEAD.txt")\`; BASE_ROOT \`$BASE_ROOT\` at \`$BASE_SHA\`; groups $GROUPS_SEL; split $SPLIT."
  echo "NEW git status before/after: $(cmp -s "$OUT/new_status_before.txt" "$OUT/new_status_after.txt" && echo same || echo DIFFERENT) (git-ignored data/ and logs/ are not shown by --porcelain)."
  echo "BASE git status before/after: $(cmp -s "$OUT/base_status_before.txt" "$OUT/base_status_after.txt" && echo same || echo DIFFERENT)."
  echo
  echo "| Group | Form | File | rc | Seconds | Last log line |"
  echo "|---|---|---|---|---|---|"
  sort -t'|' -k1,1 -k3,3 "$OUT/results.txt" | while IFS='|' read -r g f p rc s nm last; do
    echo "| $g | $f | \`$nm\` | $rc | $s | $last |"
  done
  echo
  echo "Not zero: $(awk -F'|' '$4 != 0 {printf "%s(rc %s) ", $6, $4}' "$OUT/results.txt")"
  echo "Compare every red with the BASE cache for $BASE_SHA; a red not in the cache is rerun alone in both copies."
} > "$OUT/SUMMARY.md"
echo "$(date '+%F %T') DONE" >> "$OUT/events.txt"
cat "$OUT/SUMMARY.md"
