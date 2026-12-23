#!/bin/bash
# run_d4_proof.sh - B166 (d4, checkpoint-folder lock) landing targeted proof, NEW only (s557a, 2026-12-22).
# Starts only on the owner's yes. The list and each line's run form: PROOF_LIST_D4.md (same folder).
# BASE results come from the main-sha cache (proof routine item 2). Form follows run_k3b189_proof.sh (s531a).
#
# Usage: run_d4_proof.sh NEW_ROOT OUT BASE_SHA
#   NEW_ROOT  a clone of main with the landing tree in it (package_d4_land.diff applied and the lead's row B166
#             edit in docs/TODO_CONSOLIDATED.md, uncommitted, or as one local never-pushed commit on BASE_SHA).
#             Never the main checkout.
#   OUT       logs, exit codes, basetemps, TMPDIRs, self-test folders and the network shim. Not under /tmp,
#             /var/tmp or /dev/shm; not inside any git work tree. At most 40 characters: the forkserver cases of
#             test_step1_b123_d4_s434a_launch.py put an AF_UNIX socket under TMPDIR, and a long path fails with
#             "AF_UNIX path too long" (READY_s550a).
#   BASE_SHA  the full sha the package was built on (ffdec6d21a755b3bac158caca93aa2f76d173315). It must be an
#             ancestor of NEW_ROOT's HEAD. It is the --base of todo_landing_check.
# Each file runs in its own process, in its checked form. Phase 1: PAR files at once (default: half the cores;
# each file is limited to 2 threads). Phase 2 (mark H): files that read the clone's git status, write under the
# clone, or run LightGBM, one at a time. One log and one exit code per file; OUT/SUMMARY.md holds the table.
# Optional: PROOF_GROUPS="A B C" (default all three), GUARD=7200 (seconds per file), PAR=<n>.
set -u
NEW_ROOT=${1:?NEW_ROOT}; OUT=${2:?OUT}; BASE_SHA=${3:?BASE_SHA}
GROUPS_SEL=${PROOF_GROUPS:-A B C}; GUARD=${GUARD:-7200}
NCPU=$(nproc 2>/dev/null || echo 2); PAR=${PAR:-$(( NCPU / 2 > 0 ? NCPU / 2 : 1 ))}
BRIEF_BASE=ffdec6d21a755b3bac158caca93aa2f76d173315
MAIN=$HOME/distributed_prng_analysis
VENV=$HOME/venvs/torch
ab() { echo "ABORT $*" >&2; exit 1; }

# --- guards, all before anything is created ----------------------------------------------------------------------
[ "$BASE_SHA" = "$BRIEF_BASE" ] || ab "BASE_SHA $BASE_SHA is not the package's base $BRIEF_BASE"
MAINR=$(realpath -e "$MAIN" 2>/dev/null || echo "$MAIN")
NEW_ROOT=$(realpath -e "$NEW_ROOT") || ab "NEW_ROOT does not exist"
case "$NEW_ROOT/" in "$MAINR"/*) ab "NEW_ROOT is the main checkout or inside it: $NEW_ROOT";; esac
[ "$(git -C "$NEW_ROOT" rev-parse --show-toplevel 2>/dev/null)" = "$NEW_ROOT" ] || ab "not the top of a git work tree: $NEW_ROOT"
git -C "$NEW_ROOT" cat-file -e "${BASE_SHA}^{commit}" 2>/dev/null || ab "BASE_SHA not in NEW_ROOT"
git -C "$NEW_ROOT" merge-base --is-ancestor "$BASE_SHA" HEAD || ab "BASE_SHA is not an ancestor of NEW_ROOT HEAD"
[ -f "$NEW_ROOT/utils/checkpoint_folder_lock.py" ] || ab "package not in NEW_ROOT (utils/checkpoint_folder_lock.py missing)"
[ -f "$NEW_ROOT/tests/test_d4_attack_s552b.py" ] || ab "s557a changes not in NEW_ROOT (tests/test_d4_attack_s552b.py missing)"
/bin/grep -q 'except RecursionError as e:     # \[s557a, s552b GAP-1\]' "$NEW_ROOT/utils/checkpoint_folder_lock.py" || ab "GAP-1 fix not in NEW_ROOT"
/bin/grep -q 'alive, start time not recorded; holder unknown' "$NEW_ROOT/utils/checkpoint_folder_lock.py" || ab "NIT-1 fix not in NEW_ROOT"
/bin/grep -q '_d4_guard_p("published-trial settings file")' "$NEW_ROOT/window_optimizer_bayesian.py" || ab "GAP-3 fix not in NEW_ROOT"
/bin/grep -q '^| B166 / d4.*this commit' "$NEW_ROOT/docs/TODO_CONSOLIDATED.md" || ab "the lead's row B166 edit not in NEW_ROOT"
OUT=$(realpath -m "$OUT")
[ ${#OUT} -le 40 ] || ab "OUT is longer than 40 characters (AF_UNIX socket paths under TMPDIR): $OUT"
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

# --- the job table: group|form|solo|file|args  (form: py = pytest, sc = script) ----------------------------------
# solo=1: phase 2, one at a time. @OUTF@ = this file's own folder under OUT; @BASE@ = BASE_SHA; @NEW@ = NEW_ROOT.
JOBS=$(cat <<'EOF'
A|py|0|tests/attack2_item7/test_res_leak.py|
A|py|0|tests/attack_s332a/test_s332a_attack.py|
A|py|0|tests/attack_s385a/test_attack_s385a.py|
A|py|0|tests/attack_s393a/test_attack_s393a_merge.py|
A|py|0|tests/attack_s397a/test_resume_overlap.py|
A|py|0|tests/attack_s397a/test_s397a_attack.py|
A|py|0|tests/attack_s397a/test_s397a_legacy_bodies.py|
A|py|0|tests/attack_s408a/test_attack_s408a.py|
A|py|0|tests/attack_s411a/test_s411a_item8.py|
A|py|0|tests/attack_s411a/test_s411a_lock_unit.py|
A|py|0|tests/attack_s411a/test_s411a_runs.py|
A|py|0|tests/attack_s418a/test_s418a_lock_unit.py|
A|py|0|tests/attack_s418a/test_s418a_p1_runs.py|
A|py|0|tests/attack_s418a/test_s418a_proc_locks.py|
A|py|0|tests/attack_s428a/test_s428a_mutant_killers.py|
A|py|0|tests/attack_s433a/test_s433a_f2_attack.py|
A|py|0|tests/test_b106_finalizer_alias_guard.py|
A|py|0|tests/test_b107_trial_end_flush.py|
A|py|0|tests/test_b120_default_obj_scratch.py|
A|py|0|tests/test_b160_step1_run_identity.py|
A|py|0|tests/test_b39_s149_no_alias_write.py|
A|sc|0|tests/test_chapter1_p0_corrections.py|
A|py|0|tests/test_d4_attack_s552b.py|
A|py|0|tests/test_d4_attack_s552b_q7.py|
A|py|0|tests/test_dataset_histories.py|
A|sc|0|tests/test_discovery_boundary.py|
A|sc|0|tests/test_extract_pwc_bundle.py|
A|sc|1|tests/test_gate12_cleantree_admission.py|
A|sc|0|tests/test_gate_prod_shape_scoping.py|
A|py|0|tests/test_gate_reservation.py|
A|py|1|tests/test_hash_policy_b1_b6.py|
A|sc|1|tests/test_item4c_history_binding.py|--out @OUTF@/item4c
A|py|1|tests/test_loop_entry_replay.py|
A|py|1|tests/test_loop_wiring.py|
A|sc|0|tests/test_miner_skip_switch.py|
A|py|1|tests/test_owner_land_cwd_guard.py|
A|sc|1|tests/test_owner_land.py|
A|py|0|tests/test_proof_select.py|
A|sc|0|tests/test_pwc_backup_stage2.py|
A|sc|0|tests/test_pwc_backup_stage3.py|
A|sc|0|tests/test_pwc_backup_step1.py|
A|sc|0|tests/test_pwc_stage1.py|
A|sc|0|tests/test_pwc_stage3_r1_fixes.py|
A|py|0|tests/test_registry_ll_register.py|
A|py|0|tests/test_registry_repair.py|
A|sc|0|tests/test_s172_admission_binding.py|
A|sc|0|tests/test_s172_d6_1_flush_durability.py|
A|sc|0|tests/test_s172_d6_2_checkpoint_reconciliation.py|
A|sc|0|tests/test_s172_miner_seed_start.py|
A|sc|0|tests/test_s172_phase1_scaffolding.py|
A|sc|1|tests/test_s172_phase4_coordinator.py|
A|sc|0|tests/test_s172_phase5_d1_engine.py|
A|sc|0|tests/test_s172_phase5_d3_0_encoding_contract.py|
A|sc|0|tests/test_s172_phase5_d3_25_candidate_ingress.py|
A|sc|0|tests/test_s172_phase5_d3_5_finalizer.py|
A|sc|0|tests/test_s172_phase5_d3_columnizer.py|
A|sc|0|tests/test_s172_phase5_d6_production_adapter.py|
A|sc|0|tests/test_s172_phase5_d6_threshold_path.py|
A|sc|0|tests/test_s172_phase6_p05_dataset_authority.py|
A|sc|0|tests/test_s172_process_sharded_import_gate.py|
A|sc|0|tests/test_s172_resolved_execution_set.py|
A|sc|0|tests/test_s172_run4_routing_patch.py|
A|sc|0|tests/test_s172_small_repairs_part3.py|
A|sc|0|tests/test_s172_staging_backpressure.py|
A|sc|0|tests/test_s172_staging_partb.py|
A|sc|1|tests/test_s172_threshold_propagation.py|
A|sc|0|tests/test_s172_window_anchor_brief_i.py|
A|sc|0|tests/test_seed_domain_cursor_amendment.py|
A|sc|0|tests/test_stage4_miner_launch.py|
A|sc|1|tests/test_step0_switches_item6c.py|
A|sc|1|tests/test_step0_trse_repair.py|
A|py|0|tests/test_step1_b123_d4_s409a_lock.py|
A|py|0|tests/test_step1_b123_d4_s424a_ofd.py|
A|py|0|tests/test_step1_b123_d4_s434a_launch.py|
A|py|0|tests/test_step1_b123_d4_s434a_m10.py|
A|py|0|tests/test_step1_b123_d4_s550a_r5.py|
A|py|0|tests/test_step1_b123_published_trial_config.py|
A|py|0|tests/test_step1_b123_s359a_round.py|
A|py|0|tests/test_step1_b123_s363a_round.py|
A|py|0|tests/test_step1_b123_s367a_round.py|
A|py|0|tests/test_step1_b123_s370a_round.py|
A|py|0|tests/test_step1_b123_s375a_round.py|
A|py|0|tests/test_step1_b123_s379a_round.py|
A|sc|0|tests/test_step1_bayes_storage_path.py|
A|sc|0|tests/test_step1_credit_wal.py|
A|sc|0|tests/test_step1_random_screen.py|
A|sc|0|tests/test_step1_screen.py|
A|sc|0|tests/test_step1_search_record_stage1.py|
A|py|0|tests/test_u34b_fix3_s407a.py|
A|py|0|tests/test_u34b_step1.py|
A|py|0|tests/test_walk_forward_gate_attack_leak.py|
A|py|0|tests/test_watcher_applied_record.py|
A|sc|0|tests/test_watcher_loop_lane_a.py|
A|sc|0|tests/test_window_anchor_brief2.py|
A|py|0|tests/verify_s405a/test_verify_s405a.py|
A|py|0|tests/verify_s406a/test_verify_s406a.py|
B|sc|0|scripts/todo_landing_check.py|--base @BASE@ --include-untracked
B|py|0|tests/test_why_report_flags.py|
B|py|0|tests/test_switch_check.py|
B|py|0|tests/test_step23_auto_proof.py|
B|py|0|tests/test_watcher_dispatch_nollm_notify.py|
B|py|0|tests/test_watcher_retries_zero_r18.py|
B|py|1|tests/test_benching_switch.py|
B|py|0|tests/test_r19_score_carryover.py|
B|py|0|tests/test_walk_forward_gate_core.py|
C|py|0|tests/test_b136_step5_all_families_failed.py|
C|py|1|tests/test_proof_select_measured.py|
C|sc|1|tests/test_s81b_stale_chunk_off.py|--out @NEW@/logs/proof_d4/s81b
C|sc|0|tests/test_selfplay_trend_record.py|
C|sc|1|tests/test_step3_stale_chunk_repro.py|--out logs/proof_d4/step3_stale_chunk_repro
C|py|1|tests/test_step6_open_items_h2_s5_a6.py|
C|py|0|tests/test_todo_landing_check.py|
EOF
)

run_one() {   # $1 = one job line
  local line=$1 grp form solo file args nm lg rc t0 s st td
  IFS='|' read -r grp form solo file args <<< "$line"
  nm=$(echo "$file" | sed -E 's#^(tests|scripts)/##; s#\.py$##; s#/#__#g')
  [ "$form" = sc ] && nm="${nm}__sc"
  lg="$OUT/logs/$nm.log"; st="$OUT/st/$nm"
  td="$OUT/tmpd/$(printf '%s' "$nm" | md5sum | cut -c1-8)"     # short: AF_UNIX path limit
  args=${args//@BASE@/$BASE_SHA}; args=${args//@NEW@/$NEW_ROOT}; args=${args//@OUTF@/$st}
  if [ ! -f "$NEW_ROOT/$file" ]; then echo ABSENT > "$OUT/rc/$nm.rc"; echo "ABSENT $file" > "$lg"
    printf '%s|%s|%s|%s|%s|%s|%s\n' "$grp" "$form" "$file" ABSENT 0 "$nm" "file absent" >> "$OUT/results.txt"; return 0; fi
  rm -rf "$OUT/pt/$nm" "$td" "$st"; mkdir -p "$td" "$st/s95a"
  t0=$(date +%s)
  (
    cd "$NEW_ROOT" || exit 98
    # shellcheck disable=SC1091
    set +u; . "$VENV/bin/activate"
    export PATH="$OUT/shim:$PATH" TMPDIR="$td"
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
    export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
    [ "$file" = tests/test_switch_check.py ] && export E2E_SELFTEST_DIR="$OUT/fixtures/switch_check_run"
    [ "$file" = tests/test_discovery_boundary.py ] && export S95A_SCRATCH="$st/s95a"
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
export OUT NEW_ROOT BASE_SHA GUARD VENV

sel() {   # $1 = solo flag; prints the selected job lines
  local line g
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    g=${line%%|*}
    case " $GROUPS_SEL " in *" $g "*) ;; *) continue;; esac
    [ "$(echo "$line" | cut -d'|' -f3)" = "$1" ] && echo "$line"
  done <<< "$JOBS"
}

echo "$(date '+%F %T') START new=$(cut -c1-12 "$OUT/NEW_HEAD.txt") base=$BASE_SHA groups='$GROUPS_SEL' guard=$GUARD par=$PAR" >> "$OUT/events.txt"
# Phase 1: PAR at once.
sel 0 | tr '\n' '\0' | xargs -0 -P "$PAR" -I{} bash -c 'run_one "$1"' _ {}
# Phase 2: one at a time.
sel 1 | while IFS= read -r line; do run_one "$line"; done

git -C "$NEW_ROOT" status --porcelain -uall > "$OUT/new_status_after.txt"
{
  echo "# B166 (d4) landing proof, NEW only"
  echo
  echo "NEW_ROOT \`$NEW_ROOT\`, HEAD \`$(cat "$OUT/NEW_HEAD.txt")\`; base \`$BASE_SHA\`; groups $GROUPS_SEL; par $PAR."
  echo "NEW git status before/after: $(cmp -s "$OUT/new_status_before.txt" "$OUT/new_status_after.txt" && echo same || echo DIFFERENT)."
  echo
  echo "| Group | Form | File | rc | Seconds | Last log line |"
  echo "|---|---|---|---|---|---|"
  sort -t'|' -k1,1 -k3,3 "$OUT/results.txt" | while IFS='|' read -r g f p rc s nm last; do
    echo "| $g | $f | \`$p\` | $rc | $s | $last |"
  done
  echo
  echo "Not zero: $(awk -F'|' '$4 != 0 {printf "%s(rc %s) ", $3, $4}' "$OUT/results.txt")"
  echo "Not zero on BASE too, measured by s557a: tests/test_step1_search_record_stage1.py (SENTINEL FAIL: no"
  echo "daily3_current.json pointer manifest on the box) and tests/test_s172_threshold_propagation.py (G-MINER-UNCHANGED)."
  echo "Every red is compared with the BASE cache; a red not in the cache is rerun alone in both."
} > "$OUT/SUMMARY.md"
echo "$(date '+%F %T') DONE" >> "$OUT/events.txt"
cat "$OUT/SUMMARY.md"
