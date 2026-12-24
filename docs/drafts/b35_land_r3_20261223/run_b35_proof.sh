#!/bin/bash
# run_b35_proof.sh - B35 (WATCHER runs Step 2 with its pin by default) landing targeted proof, NEW only (s652a, 2026-12-23).
# Adapted from the owner-notice writer's run_nw_proof.sh (s602a). List and forms: PROOF_LIST_B35.md (same folder).
# Starts only on the lead's go. BASE results come from the main-sha cache (proof routine item 2).
#
# Usage: [PROOF_SET=kr|vm|all] run_b35_proof.sh NEW_ROOT OUT BASE_SHA
#   PROOF_SET kr (default): the Kamrui's files; vm: the files only VM101 can run; all: both. Files outside the chosen set are
#             written down as SKIPPED-HOST, and the exit code is then not zero. A kr run plus a vm run make the whole proof.
#   NEW_ROOT  a FULL clone of main (never the main checkout) with package_b35_land.diff and todo_edit.diff applied, uncommitted,
#             or as one local never-pushed commit on BASE_SHA. A fresh one for the vm set.
#   OUT       a new folder, at most 47 characters (socket paths), not under a tmp root, not inside a git work tree.
#   BASE_SHA  the full sha of main this set was made for (d1ec02ecf90452ad57f00c345e705af469f375f8).
# One file at a time, each in its own scope (MemoryMax=4G, no swap), started only with 8192 MB available. Do not put this
# runner in a memory scope of its own. Optional: PROOF_GROUPS="A B C", GUARD=7200 (seconds per file).
# Exit: 0 every file ran and ended 0; 1 at least one red; 3 at least one file did not count (SKIPPED-HOST, ABSENT,
# STOPPED-MEMORY, NO-RECORD, or a group left out); 2 refused before starting. results.txt ends with a DONE line.
# STOPPED-MEMORY = the scope counted an oom_kill. Not a pass, not a red, not retried. Tell the owner at once (file, peak); that file
# may be rerun on VM101 alone, never on the Kamrui with a higher limit. NO-RECORD = the scope left no memory record.
set -u
NEW_ROOT=${1:?NEW_ROOT}; OUT=${2:?OUT}; BASE_SHA=${3:?BASE_SHA}
SET=${PROOF_SET:-kr}; GROUPS_SEL=${PROOF_GROUPS:-A B C}; GUARD=${GUARD:-7200}
BRIEF_BASE=d1ec02ecf90452ad57f00c345e705af469f375f8
MAIN=$HOME/distributed_prng_analysis
VENV=$HOME/venvs/torch
ab() { echo "ABORT $*" >&2; exit 2; }

# --- guards, all before anything is created ----------------------------------------------------------------------
case "$SET" in kr|vm|all) ;; *) ab "PROOF_SET must be kr, vm or all, not $SET";; esac
[ "$BASE_SHA" = "$BRIEF_BASE" ] || ab "BASE_SHA $BASE_SHA is not the landing set's base $BRIEF_BASE"
MAINR=$(realpath -e "$MAIN" 2>/dev/null || echo "$MAIN")
NEW_ROOT=$(realpath -e "$NEW_ROOT") || ab "NEW_ROOT does not exist"
case "$NEW_ROOT/" in "$MAINR"/*) ab "NEW_ROOT is the main checkout or inside it: $NEW_ROOT";; esac
[ "$(git -C "$NEW_ROOT" rev-parse --show-toplevel 2>/dev/null)" = "$NEW_ROOT" ] || ab "not the top of a git work tree: $NEW_ROOT"
# the base, and the old commits that tests read: without them 13 B35 tests fail with exit 128
for c in "$BASE_SHA" ffdec6d 7f28109 2eb65de; do
  git -C "$NEW_ROOT" cat-file -e "${c}^{commit}" 2>/dev/null || ab "commit $c is not in NEW_ROOT: a full clone is needed"; done
git -C "$NEW_ROOT" merge-base --is-ancestor "$BASE_SHA" HEAD || ab "BASE_SHA is not an ancestor of NEW_ROOT HEAD"
# The nine files Beta reviewed, the two test files corrected in r3, and the to-do file, by hash.
# TODO_SHA256_SET_BY_LEAD: the lead makes the to-do edit last and puts its hash there; until then this guard refuses.
chk() { [ "$(sha256sum < "$NEW_ROOT/$1" 2>/dev/null | cut -d' ' -f1)" = "$2" ] || ab "$1 absent or not the landing file (want $2)"; }
chk agent_manifests/scorer_meta.json c7ec23a03a9448be76d537b1917a67ed3fef1bc2dec1aade679b75410d43ef5e
chk agents/watcher_agent.py fa4e92573137b0e2174efe738562457cca27b9a2e9f2bc1a245dfdd52e2edcbf
chk agents/watcher_step2_pin.py 256d39ca4f4cec1bb390359398c22a01cfc7799f5adca4b7c296e837525aa099
chk agents/watcher_applied_record.py 847e062f2114c8a3e405e65669a2d5e7cde45149f0db6574a68768c2aef7b5fe
chk agents/watcher_applied_types.py cd4939475ee380a3d1de98e499b12807214a73407babf8ea61f8f391c6e88517
chk run_scorer_meta_optimizer.sh f4dacc8204a9b705d4ab7969031bab48561ef850829cb6bae1397a4ed172e30d
chk tests/test_why_report_flags.py d279eec124914fdcb6021178f1d0846a3f196660591a3d237231da459e0ba27f
chk tests/test_b35_step2_pin_default.py 79da2f31816679dc125f8a1a9eee56a06aac4d30d9ff89d27ae6abda64a52fb4
chk tests/test_b35_attack_s566a.py ecd0a3324b5e363e268862f802410a0dfe8b8842e803c25733068fffb8a11e37
chk tests/test_attack_s467a_b143_b144.py fcbe9a153d85ccdde1b55656bcff196df0fbf12da1e95a6445c1d28ebb4fece9
chk tests/test_watcher_b109_loopback.py d2fa561b1a4408b6ee222d505051f3683c43276869813760396cbd637813bac8
chk docs/TODO_CONSOLIDATED.md c0e6074dc09a52efa2cb54c37766f79f61495f87e26f103e0647f312716923d4
OUT=$(realpath -m "$OUT")
case "$OUT/" in /tmp/*|/var/tmp/*|/dev/shm/*) ab "OUT is under a tmp root: $OUT";; esac
case "$OUT/" in "$MAINR"/*|"$NEW_ROOT"/*) ab "OUT is inside a work tree: $OUT";; esac
ANC=$OUT; while [ ! -e "$ANC" ]; do ANC=$(dirname "$ANC"); done
git -C "$ANC" rev-parse --show-toplevel >/dev/null 2>&1 && ab "OUT is inside a git work tree: $OUT"
[ "${#OUT}" -le 47 ] || ab "OUT is ${#OUT} characters, 47 at most: $OUT"
[ -e "$OUT/results.txt" ] && ab "OUT already holds a run; use a new OUT"
[ -x "$VENV/bin/python3" ] || ab "no venv at $VENV"

mkdir -p "$OUT/logs" "$OUT/rc" "$OUT/pt" "$OUT/t" "$OUT/st" "$OUT/shim" "$OUT/fixtures" "$OUT/mem" "$OUT/tree_2eb65de" || ab "mkdir OUT"
for t in ssh scp rsync sshpass; do printf '#!/bin/sh\necho "proof shim: %s refused" >&2\nexit 126\n' "$t" > "$OUT/shim/$t"; chmod +x "$OUT/shim/$t"; done
git -C "$NEW_ROOT" archive 2eb65de | tar -x -C "$OUT/tree_2eb65de" || ab "no copy of 2eb65de"     # tests/test_c13_audit_result_g.py
git -C "$NEW_ROOT" rev-parse HEAD > "$OUT/NEW_HEAD.txt"
git -C "$NEW_ROOT" status --porcelain -uall > "$OUT/new_status_before.txt"
sha256sum "$0" > "$OUT/runner.sha256"

# --- the job table: group|form|host set|file|args  (form: py = pytest, sc = script), in run order -------------------
# @OUTF@ = this file's own folder under OUT; @BASE@ = BASE_SHA; @NEW@ = NEW_ROOT.
JOBS=$(cat <<'EOF'
A|py|kr|tests/test_b35_attack_s566a.py|
A|py|kr|tests/test_b35_step2_pin_default.py|
A|py|kr|tests/test_why_report_flags.py|
A|py|vm|tests/test_loop_entry_replay.py|
A|py|vm|tests/test_loop_wiring.py|
A|py|kr|test_watcher_agent.py|
A|py|kr|tests/attack2_item7/test_gate_core.py|
A|py|kr|tests/attack_s299a/test_s299a_attacks.py|
A|py|kr|tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py|
A|py|kr|tests/attack_s404a/test_attack_s404a.py|
A|py|kr|tests/attack_s433a/test_s433a_f2_attack.py|
A|py|kr|tests/test_attack_s451a_b143_b144.py|
A|py|kr|tests/test_attack_s467a_b143_b144.py|
A|py|kr|tests/test_attack_s478a_b143_b144.py|
A|py|kr|tests/test_attack_s488a_b143_b144.py|
A|py|kr|tests/test_b136_step5_all_families_failed.py|
A|py|kr|tests/test_b150_nn_nan_fill.py|
A|py|kr|tests/test_b150_r2c_s481a.py|
A|py|kr|tests/test_b94_held_sidecar.py|
A|py|kr|tests/test_c13_audit_result_g.py|
A|py|kr|tests/test_f2_r1_beside_pointer.py|
A|py|kr|tests/test_flag_model_binding.py|
A|sc|vm|tests/test_gate12_cleantree_admission.py|
A|sc|kr|tests/test_gate12_gpu_gate.py|
A|sc|kr|tests/test_miner_skip_switch.py|
A|sc|kr|tests/test_owner_land.py|
A|py|kr|tests/test_owner_land_cwd_guard.py|
A|sc|kr|tests/test_preflight_cleanup_r1_fixes.py|
A|py|kr|tests/test_proof_select.py|
A|sc|kr|tests/test_pwc_backup_stage3.py|
A|sc|kr|tests/test_registry_diaglevel.py|
A|sc|kr|tests/test_s172_admission_binding.py|
A|sc|kr|tests/test_s172_d6_2_checkpoint_reconciliation.py|
A|sc|kr|tests/test_s172_d6_liveness_gate.py|
A|sc|kr|tests/test_s172_phase4_coordinator.py|
A|sc|kr|tests/test_s172_phase6_p05_dataset_authority.py|
A|sc|kr|tests/test_s172_resolved_execution_set.py|
A|sc|kr|tests/test_s172_run4_routing_patch.py|
A|sc|kr|tests/test_s172_staging_backpressure.py|
A|sc|kr|tests/test_s172_staging_partb.py|
A|py|kr|tests/test_s295a_lock_and_trap.py|
A|py|kr|tests/test_s297a_run_dir.py|
A|py|kr|tests/test_s57f_step23_fixup.py|
A|sc|kr|tests/test_seed_domain_cursor_amendment.py|
A|sc|kr|tests/test_step0_switches_item6c.py|
A|sc|kr|tests/test_step0_trse_repair.py|
A|py|kr|tests/test_step1_b123_d4_s409a_lock.py|
A|py|kr|tests/test_step1_b123_published_trial_config.py|
A|sc|kr|tests/test_step1_random_screen.py|
A|sc|kr|tests/test_step1_search_record_stage1.py|
A|py|kr|tests/test_step23_runtree_endpoints_build.py|
A|py|kr|tests/test_step23_runtree_endpoints_proof.py|
A|py|kr|tests/test_step2_b17_results_tree.py|
A|sc|vm|tests/test_step2_launcher_c1.py|
A|sc|kr|tests/test_step2_recheck_inputs_s109f.py|
A|py|kr|tests/test_step3_history_guard.py|
A|py|kr|tests/test_step5_old_vmap_guard.py|
A|py|kr|tests/test_walk_forward_gate_apply.py|
A|py|kr|tests/test_walk_forward_gate_blind.py|
A|py|kr|tests/test_walk_forward_gate_loop_hook.py|
A|py|kr|tests/test_watcher_applied_record.py|
A|py|kr|tests/test_watcher_b109_loopback.py|
A|py|kr|tests/test_watcher_b143_b144.py|
A|py|kr|tests/test_watcher_b143_b144_proposal.py|
A|py|kr|tests/test_watcher_fixes_r14_r15_r17_b21.py|
A|sc|kr|tests/test_watcher_followup_repairs.py|
A|py|kr|tests/test_watcher_llm_integration.py|
A|sc|kr|tests/test_watcher_loop_lane_a.py|
A|sc|kr|tests/test_watcher_safety_repairs.py|
A|sc|kr|tests/test_1b_step6_nn_refusal.py|--out @OUTF@/s6nn
A|sc|vm|tests/test_item4_step2_reach.py|--out @NEW@/logs/proof_b35/item4_reach
A|sc|kr|tests/test_why_report_auto.py|--out @NEW@/data/proof_b35/why_auto
B|py|kr|tests/test_b106_finalizer_alias_guard.py|
B|py|kr|tests/test_b107_trial_end_flush.py|
B|py|kr|tests/test_b39_s149_no_alias_write.py|
B|py|kr|tests/test_benching_switch.py|
B|py|kr|tests/test_r19_score_carryover.py|
B|py|kr|tests/test_registry_ll_register.py|
B|py|kr|tests/test_registry_repair.py|
B|py|vm|tests/test_step23_auto_proof.py|
B|py|kr|tests/test_switch_check.py|
B|py|kr|tests/test_walk_forward_gate_core.py|
B|py|kr|tests/test_watcher_dispatch_nollm_notify.py|
B|py|kr|tests/test_watcher_retries_zero_r18.py|
B|sc|kr|scripts/todo_landing_check.py|--base @BASE@ --include-untracked
C|py|kr|tests/test_proof_select_measured.py|
C|sc|kr|tests/test_selfplay_trend_record.py|
C|py|kr|tests/test_step6_open_items_h2_s5_a6.py|
C|py|kr|tests/test_todo_landing_check.py|
C|sc|kr|tests/test_s81b_stale_chunk_off.py|--out @NEW@/logs/proof_b35/s81b
C|sc|kr|tests/test_step3_stale_chunk_repro.py|--out logs/proof_b35/step3_stale_chunk_repro
EOF
)

# Runs inside the file's scope: checks the limit, runs the command, then reads the scope's counters before the scope ends.
in_scope() {   # $1 = record file; the rest = the command
  local rec=$1 cg rc ok pk; shift
  cg=/sys/fs/cgroup$(sed -n 's/^0:://p' /proc/self/cgroup)
  if [ "$(cat "$cg/memory.max" 2>/dev/null)" != 4294967296 ]; then
    echo "in_scope: no 4G limit on $cg; the file was not run"; return 97; fi
  "$@"; rc=$?
  ok=$(awk '$1 == "oom_kill" {print $2}' "$cg/memory.events")
  pk=$(cat "$cg/memory.peak" 2>/dev/null)
  echo "${ok:-unknown} ${pk:-unknown}" > "$rec"
  return "$rc"
}
export -f in_scope

wait_mem() {   # $1 = file; returns when at least 8192 MB is available
  local mb said=0
  while :; do
    mb=$(awk '$1 == "MemAvailable:" {print int($2 / 1024)}' /proc/meminfo)
    [ "${mb:-0}" -ge 8192 ] && break
    [ "$said" = 0 ] && echo "$(date '+%F %T') WAIT $1: ${mb:-?} MB available, 8192 needed" | tee -a "$OUT/events.txt" >&2
    said=1; sleep 10
  done
  echo "$(date '+%F %T') MEM $1: $mb MB available before the start" >> "$OUT/events.txt"
}
export -f wait_mem

run_one() {   # $1 = one job line
  local line=$1 grp form host file args nm lg rc t0 s st ok pk td
  local scope=(systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 bash -c 'in_scope "$@"' _)
  IFS='|' read -r grp form host file args <<< "$line"
  nm=$(echo "$file" | sed -E 's#^(tests|scripts)/##; s#\.py$##; s#/#__#g')
  [ "$form" = sc ] && nm="${nm}__sc"
  lg="$OUT/logs/$nm.log"; st="$OUT/st/$nm"
  td="$OUT/t/$(printf '%s' "$nm" | cksum | cut -d' ' -f1)"   # this file's TMPDIR: at most 10 characters, not the file name
  args=${args//@BASE@/$BASE_SHA}; args=${args//@NEW@/$NEW_ROOT}; args=${args//@OUTF@/$st}
  if [ ! -f "$NEW_ROOT/$file" ]; then echo ABSENT > "$OUT/rc/$nm.rc"; echo "ABSENT $file" > "$lg"
    printf '%s|%s|%s|%s|%s|%s|%s|%s\n' "$grp" "$form" "$file" ABSENT 0 "$nm" - "file absent" >> "$OUT/results.txt"; return 0; fi
  if [ "$SET" != all ] && [ "$host" != "$SET" ]; then echo "SKIPPED-HOST $file: belongs to the $host set" > "$lg"; echo SKIPPED-HOST > "$OUT/rc/$nm.rc"
    printf '%s|%s|%s|%s|%s|%s|%s|%s\n' "$grp" "$form" "$file" SKIPPED-HOST 0 "$nm" - "belongs to the $host set" >> "$OUT/results.txt"; return 0; fi
  rm -rf "$OUT/pt/$nm" "$td" "$st"; mkdir -p "$td" "$st"
  wait_mem "$file"
  t0=$(date +%s)
  (
    cd "$NEW_ROOT" || exit 98
    # shellcheck disable=SC1091
    set +u; . "$VENV/bin/activate"
    export PATH="$OUT/shim:$PATH" TMPDIR="$td"
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
    export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
    export S88_FORCE_LGBM_CPU=1
    unset STEP2_TEST_BASE RD_CODE_ROOT RD_MUTANT G_CODE_ROOT G_MUTANT B150_ROOT
    case "$file" in
      tests/test_switch_check.py) export E2E_SELFTEST_DIR="$OUT/fixtures/switch_check_run";;
      tests/test_c13_audit_result_g.py) export G_BASE_ROOT="$OUT/tree_2eb65de" G_SELFTEST_DIR="$st/g";;
      tests/test_walk_forward_gate_blind.py) export WF_GATE_BLIND_ROOT="$st/wfb";;
      tests/test_watcher_loop_lane_a.py) export WL_SELFTEST_DIR="$st/wl";;
    esac
    if [ "$form" = py ]; then
      # shellcheck disable=SC2086
      exec "${scope[@]}" "$OUT/mem/$nm.txt" timeout -k 30 "$GUARD" python3 -B -m pytest -q -p no:cacheprovider --basetemp="$OUT/pt/$nm" "$file" $args
    else
      # shellcheck disable=SC2086
      exec "${scope[@]}" "$OUT/mem/$nm.txt" timeout -k 30 "$GUARD" python3 -B -u "$file" $args
    fi
  ) > "$lg" 2>&1 < /dev/null
  rc=$?
  s=$(( $(date +%s) - t0 ))
  ok=unknown; pk=unknown
  [ -f "$OUT/mem/$nm.txt" ] && read -r ok pk < "$OUT/mem/$nm.txt"
  if [ "$ok" = unknown ]; then
    echo "NO-RECORD $file: no memory record from the scope (rc $rc)" >&2; rc="NO-RECORD(rc $rc)"
  elif [ "$ok" != 0 ]; then
    echo "STOPPED-MEMORY $file: peak $pk bytes, oom_kill $ok (rc $rc). Tell the owner; not retried." >&2; rc=STOPPED-MEMORY
  fi
  echo "$rc" > "$OUT/rc/$nm.rc"
  printf '%s|%s|%s|%s|%s|%s|%s|%s\n' "$grp" "$form" "$file" "$rc" "$s" "$nm" "$pk" \
    "$(tail -n 1 "$lg" 2>/dev/null | tr '|' '/' | cut -c1-150)" >> "$OUT/results.txt"
  echo "$(date '+%F %T') END $nm rc=$rc secs=$s oom_kill=$ok peak=$pk" >> "$OUT/events.txt"
}
export -f run_one
export OUT NEW_ROOT BASE_SHA GUARD VENV SET

echo "$(date '+%F %T') START new=$(cut -c1-12 "$OUT/NEW_HEAD.txt") base=$BASE_SHA set=$SET groups='$GROUPS_SEL' guard=$GUARD host=$(hostname)" >> "$OUT/events.txt"
: > "$OUT/results.txt"
while IFS= read -r line <&9; do
  case " $GROUPS_SEL " in *" ${line%%|*} "*) run_one "$line";; *)
    printf '%s|SKIPPED-GROUP|0|-|-|group left out\n' "$(echo "$line" | cut -d'|' -f1,2,4)" >> "$OUT/results.txt";; esac
done 9<<< "$JOBS"

git -C "$NEW_ROOT" status --porcelain -uall > "$OUT/new_status_after.txt"
WANT=$(grep -c . <<< "$JOBS"); GOT=$(grep -c . "$OUT/results.txt")
NOTRUN=$(awk -F'|' '$4 !~ /^[0-9]+$/' "$OUT/results.txt" | grep -c .)
RED=$(awk -F'|' '$4 ~ /^[0-9]+$/ && $4 != 0' "$OUT/results.txt" | grep -c .)
{
  echo "# B35 landing proof, NEW only (run_b35_proof.sh), set $SET, host $(hostname)"
  echo
  echo "NEW_ROOT \`$NEW_ROOT\`, HEAD \`$(cat "$OUT/NEW_HEAD.txt")\`; base \`$BASE_SHA\`; groups $GROUPS_SEL."
  echo "NEW git status before/after: $(cmp -s "$OUT/new_status_before.txt" "$OUT/new_status_after.txt" && echo same || echo DIFFERENT)."
  echo "$GOT of $WANT lines; $RED red; $NOTRUN not run or not counted."
  echo
  echo "| Group | Form | File | rc | Seconds | Peak bytes | Last log line |"
  echo "|---|---|---|---|---|---|---|"
  sort -t'|' -k1,1 -k3,3 "$OUT/results.txt" | while IFS='|' read -r g f p rc s nm pk last; do
    echo "| $g | $f | \`$p\` | $rc | $s | $pk | $last |"
  done
  echo
  echo "Not zero: $(awk -F'|' '$4 != "0" {printf "%s(%s) ", $3, $4}' "$OUT/results.txt")"
  echo "Compare each red by name with the BASE cache; a red not in the cache is rerun alone in both trees."
} > "$OUT/SUMMARY.md"
echo "DONE $(date '+%F %T') lines=$GOT of $WANT red=$RED not_counted=$NOTRUN" >> "$OUT/results.txt"
cat "$OUT/SUMMARY.md"
if [ "$NOTRUN" -gt 0 ] || [ "$GOT" -ne "$WANT" ]; then exit 3; fi
[ "$RED" -eq 0 ] || exit 1
exit 0
