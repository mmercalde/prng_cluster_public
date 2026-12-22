#!/bin/bash
# run_b143_proof.sh - B143 + B144 landing targeted proof, NEW only (s527a, 2026-12-22). Starts only on the owner's yes.
# The list and each line's run form and mark: PROOF_LIST_B143.md (same folder). BASE comes from the main-sha cache
# (none exists for 92813f9: see PROOF_LIST_B143.md, "BASE cache").
#
# Usage: run_b143_proof.sh NEW_ROOT OUT [BASE_SHA]
#   NEW_ROOT  a clone of main with the B143 landing tree in it (package_s527a.diff, which carries the to-do edit),
#             never the main checkout. The lead copies the inputs the suites need (as for U2 and B133).
#   OUT       logs, exit codes, basetemps, TMPDIRs, the network shim and the switch_check fixture. Must not be inside
#             any git work tree and not under /tmp.
#   BASE_SHA  what todo_landing_check compares against (default 92813f9...). If the lead commits the landing locally
#             in NEW_ROOT, pass that commit's parent.
# Marks (PROOF_LIST_B143.md): W3 = launches the real Step 3 worker (CPU, synthetic); D = runs the WATCHER daemon loop
# in process; L = starts a WATCHER --loop / --approve-loop process in a temp workspace; R = reads a real file.
# PROOF_SKIP lists the marks NOT run (default "W3 D": owner 2026-12-21, RF:4265, no Step 3 worker tests on VM101).
# A whole-file mark skips the file (SKIPPED in SUMMARY); a case mark deselects only the named cases.
# PROOF_SKIP="" runs everything (only where the owner allows it). Optional: PROOF_GROUPS="A B C D" (default all),
# GUARD=7200 (seconds per file), PAR=2 (files at once in phase 1).
set -u
NEW_ROOT=${1:?NEW_ROOT}; OUT=${2:?OUT}; BASE_SHA=${3:-92813f9b289a66af9bc6af0e1b5e89a3ac9b8858}
GROUPS_SEL=${PROOF_GROUPS:-A B C D}; GUARD=${GUARD:-7200}; PAR=${PAR:-2}
SKIP_SEL=${PROOF_SKIP-W3 D}
MAIN=$HOME/distributed_prng_analysis
VENV=$HOME/venvs/torch
ab() { echo "ABORT $*" >&2; exit 1; }

# --- guards: never the main checkout; OUT outside every git tree and /tmp --------------------------
NEW_ROOT=$(realpath -e "$NEW_ROOT") || ab "NEW_ROOT does not exist"
MAINR=$(realpath -e "$MAIN" 2>/dev/null || echo "$MAIN")
case "$NEW_ROOT/" in "$MAINR"/*) ab "NEW_ROOT is the main checkout or inside it: $NEW_ROOT";; esac
[ "$(git -C "$NEW_ROOT" rev-parse --show-toplevel 2>/dev/null)" = "$NEW_ROOT" ] || ab "NEW_ROOT is not the top of a git work tree"
/bin/grep -q 'code in (2, 3, APPROVAL_HALT_EXIT_CODE)' "$NEW_ROOT/agents/watcher_agent.py" || ab "package not in NEW_ROOT (E2 line missing in agents/watcher_agent.py)"
[ -f "$NEW_ROOT/tests/test_attack_s488a_b143_b144.py" ] || ab "package not in NEW_ROOT (s488a tests missing)"
/bin/grep -q '^| B143 / .*DONE this commit' "$NEW_ROOT/docs/TODO_CONSOLIDATED.md" || ab "to-do edit not in NEW_ROOT (row B143 not DONE)"
git -C "$NEW_ROOT" cat-file -e "${BASE_SHA}^{commit}" 2>/dev/null || ab "BASE_SHA $BASE_SHA not in NEW_ROOT"
OUT=$(realpath -m "$OUT")   # checked before anything is created
case "$OUT/" in /tmp/*|/var/tmp/*|/dev/shm/*) ab "OUT is under a tmp root: $OUT";; esac
case "$OUT/" in "$MAINR"/*|"$NEW_ROOT"/*) ab "OUT is inside a work tree: $OUT";; esac
ANC=$OUT; while [ ! -e "$ANC" ]; do ANC=$(dirname "$ANC"); done
git -C "$ANC" rev-parse --show-toplevel >/dev/null 2>&1 && ab "OUT is inside a git work tree: $OUT"
[ -e "$OUT/SUMMARY.md" ] && ab "OUT already holds a run; use a new OUT"
[ -x "$VENV/bin/python3" ] || ab "no venv at $VENV"
for m in $SKIP_SEL; do case "$m" in W3|D|L|R) ;; *) ab "unknown mark in PROOF_SKIP: $m";; esac; done
mkdir -p "$OUT" || ab "mkdir OUT"

mkdir -p "$OUT/logs" "$OUT/rc" "$OUT/pt" "$OUT/tmpd" "$OUT/shim" "$OUT/fixtures" || ab "mkdir OUT parts"
for t in ssh scp rsync sshpass; do printf '#!/bin/sh\necho "proof shim: %s refused" >&2\nexit 126\n' "$t" > "$OUT/shim/$t"; chmod +x "$OUT/shim/$t"; done
git -C "$NEW_ROOT" rev-parse HEAD > "$OUT/NEW_HEAD.txt"
git -C "$NEW_ROOT" status --porcelain -uall > "$OUT/new_status_before.txt"
sha256sum "$0" > "$OUT/runner.sha256"

# --- the job table: group|form|solo|mark|file|args  (form: py = pytest, sc = script) ----------------
# solo=1: run alone in phase 2 (checks the clone's git status heavily, uses /dev/shm, or is long and CPU-heavy).
# mark: '-' none; X = whole file carries mark X; X/case = only some cases carry X (see case_excl).
JOBS=$(cat <<'EOF'
B|sc|0|-|scripts/todo_landing_check.py|--base @BASE@ --include-untracked
A|py|0|-|tests/test_attack_s451a_b143_b144.py|
A|py|0|D/case|tests/test_attack_s467a_b143_b144.py|
A|py|0|-|tests/test_attack_s478a_b143_b144.py|
A|py|0|-|tests/test_attack_s488a_b143_b144.py|
A|py|1|W3|tests/test_step3_history_guard.py|
A|py|0|D/case|tests/test_watcher_b109_loopback.py|
A|py|0|-|tests/test_watcher_b143_b144.py|
A|py|0|-|tests/test_watcher_b143_b144_proposal.py|
A|sc|0|-|tests/test_watcher_followup_repairs.py|
A|sc|0|W3|tests/test_why_report_auto.py|--out @NEW@/data/proof_b143/why_report_auto
A|py|0|-|tests/test_why_report_flags.py|
B|py|0|-|tests/test_b106_finalizer_alias_guard.py|
B|py|0|-|tests/test_b107_trial_end_flush.py|
B|py|0|-|tests/test_b39_s149_no_alias_write.py|
B|py|1|-|tests/test_benching_switch.py|
B|py|0|-|tests/test_r19_score_carryover.py|
B|py|0|-|tests/test_registry_ll_register.py|
B|py|0|-|tests/test_registry_repair.py|
B|py|0|-|tests/test_step23_auto_proof.py|
B|py|0|-|tests/test_switch_check.py|
B|py|0|-|tests/test_walk_forward_gate_core.py|
B|py|0|-|tests/test_watcher_dispatch_nollm_notify.py|
B|py|0|-|tests/test_watcher_retries_zero_r18.py|
C|py|0|-|tests/attack2_item7/test_gate_core.py|
C|py|0|-|tests/attack_s293a/test_s293a_attacks.py|
C|py|0|-|tests/attack_s299a/test_s299a_attacks.py|
C|py|0|-|tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py|
C|py|0|-|tests/attack_s404a/test_attack_s404a.py|
C|py|0|-|tests/attack_s433a/test_s433a_f2_attack.py|
C|sc|0|-|tests/test_1b_step6_nn_refusal.py|
C|py|0|-|tests/test_b136_step5_all_families_failed.py|
C|py|0|-|tests/test_b94_held_sidecar.py|
C|py|0|-|tests/test_c13_audit_result_g.py|
C|sc|0|W3|tests/test_e2e_vote_harness.py|
C|py|0|-|tests/test_f2_r1_beside_pointer.py|
C|py|0|-|tests/test_flag_model_binding.py|
C|sc|0|R|tests/test_gate12_cleantree_admission.py|
C|sc|0|-|tests/test_gate12_gpu_gate.py|
C|py|0|-|tests/test_grading_link.py|
C|sc|1|W3|tests/test_item4_step2_reach.py|
C|sc|1|W3|tests/test_item4b_input_binding.py|
C|sc|1|W3|tests/test_item4c_history_binding.py|
C|py|0|L|tests/test_loop_entry_replay.py|
C|py|0|L|tests/test_loop_wiring.py|
C|sc|0|-|tests/test_miner_skip_switch.py|
C|py|0|-|tests/test_outcome_known_k125.py|
C|sc|0|-|tests/test_owner_land.py|
C|py|0|-|tests/test_owner_land_cwd_guard.py|
C|sc|0|-|tests/test_preflight_cleanup_r1_fixes.py|
C|py|0|-|tests/test_proof_select.py|
C|sc|0|-|tests/test_pwc_backup_stage3.py|
C|sc|0|-|tests/test_s172_admission_binding.py|
C|sc|0|-|tests/test_s172_d6_2_checkpoint_reconciliation.py|
C|sc|0|R|tests/test_s172_d6_liveness_gate.py|
C|sc|0|-|tests/test_s172_phase4_coordinator.py|
C|sc|0|R|tests/test_s172_phase6_p05_dataset_authority.py|
C|sc|0|-|tests/test_s172_resolved_execution_set.py|
C|sc|0|-|tests/test_s172_run4_routing_patch.py|
C|sc|0|-|tests/test_s172_staging_backpressure.py|
C|sc|0|-|tests/test_s172_staging_partb.py|
C|py|0|W3/case|tests/test_s295a_lock_and_trap.py|
C|py|0|W3/case|tests/test_s297a_run_dir.py|
C|py|0|-|tests/test_s50c_c5_c1.py|
C|py|0|-|tests/test_s57f_step23_fixup.py|
C|sc|1|W3|tests/test_s81b_stale_chunk_off.py|--out @NEW@/logs/proof_b143/s81b
C|sc|0|-|tests/test_seed_domain_cursor_amendment.py|
C|sc|0|-|tests/test_step0_switches_item6c.py|
C|sc|0|R|tests/test_step0_trse_repair.py|
C|py|0|-|tests/test_step1_b123_published_trial_config.py|
C|sc|0|-|tests/test_step1_random_screen.py|
C|sc|0|R|tests/test_step1_search_record_stage1.py|
C|py|0|-|tests/test_step23_runtree_endpoints_build.py|
C|py|0|-|tests/test_step23_runtree_endpoints_proof.py|
C|sc|0|R|tests/test_step2_recheck_inputs_s109f.py|
C|sc|1|W3|tests/test_step3_stale_chunk_repro.py|--out logs/proof_b143/step3_stale_chunk_repro
C|py|0|-|tests/test_step5_old_vmap_guard.py|
C|py|0|-|tests/test_walk_forward_gate_apply.py|
C|py|0|-|tests/test_walk_forward_gate_blind.py|
C|py|0|-|tests/test_walk_forward_gate_loop_hook.py|
C|py|0|-|tests/test_watcher_applied_record.py|
C|py|0|R/case|tests/test_watcher_fixes_r14_r15_r17_b21.py|
C|py|0|-|tests/test_watcher_llm_integration.py|
C|sc|0|-|tests/test_watcher_loop_lane_a.py|
C|sc|0|-|tests/test_watcher_safety_repairs.py|
D|py|0|-|tests/test_proof_select_measured.py|
D|sc|0|-|tests/test_selfplay_trend_record.py|
D|py|1|-|tests/test_step6_open_items_h2_s5_a6.py|
D|py|0|-|tests/test_todo_landing_check.py|
EOF
)

skipped() { case " $SKIP_SEL " in *" $1 "*) return 0;; esac; return 1; }

case_excl() {   # $1 = file; prints nothing; sets the array EXCL
  EXCL=()
  case "$1" in
    tests/test_attack_s467a_b143_b144.py)
      skipped D && EXCL=(--deselect "tests/test_attack_s467a_b143_b144.py::test_f2_f3_daemon_continues_after_failed_auto_approval");;
    tests/test_watcher_b109_loopback.py)
      skipped D && EXCL=(-k "not switch_works_in_a_daemon");;
    tests/test_s295a_lock_and_trap.py)
      skipped W3 && EXCL=(-k "test_dry_run_keeps_the_file_when_it_stops");;
    tests/test_s297a_run_dir.py)
      skipped W3 && EXCL=(-k "not test_step3_second_start_with_the_same_name_is_refused_by_the_coordinator and not test_step3_reused_folder_message_after_the_coordinator_change");;
    tests/test_watcher_fixes_r14_r15_r17_b21.py)
      skipped R && EXCL=(-k "not test_b21_cd06_real_pointer_grades_winner_not_last_written and not test_b21_cd06_follows_winner_best_effort");;
  esac
}

run_one() {   # $1 = one job line
  local line=$1 grp form solo mark file args nm lg rc t0 s base_mark
  IFS='|' read -r grp form solo mark file args <<< "$line"
  nm=$(echo "$file" | sed -E 's#^(tests|scripts)/##; s#\.py$##; s#/#__#g')
  [ "$form" = sc ] && nm="${nm}__sc"
  lg="$OUT/logs/$nm.log"
  args=${args//@BASE@/$BASE_SHA}; args=${args//@NEW@/$NEW_ROOT}
  base_mark=${mark%/case}
  if [ "$mark" != - ] && [ "$mark" = "$base_mark" ] && skipped "$base_mark"; then
    echo SKIPPED > "$OUT/rc/$nm.rc"; echo "SKIPPED mark $mark (PROOF_SKIP='$SKIP_SEL') $file" > "$lg"
    printf '%s|%s|%s|%s|%s|%s|%s\n' "$grp" "$form" "$file" SKIPPED 0 "$nm" "mark $mark not run" >> "$OUT/results.txt"
    return 0
  fi
  if [ ! -f "$NEW_ROOT/$file" ]; then echo ABSENT > "$OUT/rc/$nm.rc"; echo "ABSENT $file" > "$lg"
    printf '%s|%s|%s|%s|%s|%s|%s\n' "$grp" "$form" "$file" ABSENT 0 "$nm" "absent" >> "$OUT/results.txt"; return 0; fi
  case_excl "$file"
  rm -rf "$OUT/pt/$nm" "$OUT/tmpd/$nm"; mkdir -p "$OUT/tmpd/$nm"
  t0=$(date +%s)
  (
    cd "$NEW_ROOT" || exit 98
    # shellcheck disable=SC1091
    set +u; . "$VENV/bin/activate"
    export PATH="$OUT/shim:$PATH" TMPDIR="$OUT/tmpd/$nm"
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
    export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
    [ "$file" = tests/test_switch_check.py ] && export E2E_SELFTEST_DIR="$OUT/fixtures/switch_check_run"
    echo "# excluded cases: ${EXCL[*]:-none}"
    if [ "$form" = py ]; then
      # shellcheck disable=SC2086
      exec timeout -k 30 "$GUARD" python3 -B -m pytest -q -p no:cacheprovider --basetemp="$OUT/pt/$nm" "$file" "${EXCL[@]}" $args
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
export -f run_one case_excl skipped
export OUT NEW_ROOT BASE_SHA GUARD VENV SKIP_SEL

sel() {   # $1 = solo flag; prints the selected job lines
  local line g
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    g=${line%%|*}
    case " $GROUPS_SEL " in *" $g "*) ;; *) continue;; esac
    [ "$(echo "$line" | cut -d'|' -f3)" = "$1" ] && echo "$line"
  done <<< "$JOBS"
}

echo "$(date '+%F %T') START new=$(cut -c1-12 "$OUT/NEW_HEAD.txt") base=$BASE_SHA groups='$GROUPS_SEL' skip='$SKIP_SEL' guard=$GUARD par=$PAR" >> "$OUT/events.txt"
# Phase 1: at most PAR at once.
sel 0 | tr '\n' '\0' | xargs -0 -P "$PAR" -I{} bash -c 'run_one "$1"' _ {}
# Phase 2: one at a time.
sel 1 | while IFS= read -r line; do run_one "$line"; done

git -C "$NEW_ROOT" status --porcelain -uall > "$OUT/new_status_after.txt"
{
  echo "# B143 + B144 landing proof, NEW only"
  echo
  echo "NEW_ROOT \`$NEW_ROOT\`, HEAD \`$(cat "$OUT/NEW_HEAD.txt")\`; base for todo_landing_check \`$BASE_SHA\`; groups $GROUPS_SEL; marks not run: '${SKIP_SEL}'."
  echo "NEW git status before/after: $(cmp -s "$OUT/new_status_before.txt" "$OUT/new_status_after.txt" && echo same || echo DIFFERENT)."
  echo
  echo "| Group | Form | File | rc | Seconds | Last log line |"
  echo "|---|---|---|---|---|---|"
  sort -t'|' -k1,1 -k3,3 "$OUT/results.txt" | while IFS='|' read -r g f p rc s nm last; do
    echo "| $g | $f | \`$p\` | $rc | $s | $last |"
  done
  echo
  echo "Not zero: $(awk -F'|' '$4 != 0 && $4 != "SKIPPED" {printf "%s(rc %s) ", $3, $4}' "$OUT/results.txt")"
  echo "Skipped by mark: $(awk -F'|' '$4 == "SKIPPED" {printf "%s ", $3}' "$OUT/results.txt")"
} > "$OUT/SUMMARY.md"
echo "$(date '+%F %T') DONE" >> "$OUT/events.txt"
cat "$OUT/SUMMARY.md"
