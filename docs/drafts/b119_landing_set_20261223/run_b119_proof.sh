#!/bin/bash
# run_b119_proof.sh - B119 (Step 5 compare mode uses the folds it is given) landing targeted proof, NEW only (s693a, 2026-12-23).
# Adapted from B179's run_b179_proof.sh. List, forms and notes: PROOF_LIST_B119.md of the landing set b119_landing_set_20261223.
# Starts only on the lead's go. BASE results come from the main-sha cache (proof routine item 2).
#
# Usage: [PROOF_SET=kr|vm] [PROOF_GROUPS="L1"] run_b119_proof.sh NEW_ROOT OUT BASE_SHA
#   The groups are lanes, each for its own fresh clone and its own OUT: L1 L2 L3 L4 (about 27 minutes each, may run side by
#   side), S (about 29 minutes; its files use every core or start several fits: run it ALONE, after the other lanes) and V (VM101).
#   A run holds only the lines of its chosen groups. THE WHOLE PROOF IS L1 + L2 + L3 + L4 + S + V: six results.txt, 127 lines.
#   PROOF_SET kr (default; groups L1 L2 L3 L4 S): the Kamrui, limit 4G. vm (default group V): the files only VM101 can run, limit 8G,
#             refused on any other machine. A chosen file of the other host is written down as SKIPPED-HOST and the exit is not zero.
#   NEW_ROOT  a FULL clone of main (never the main checkout) at or on top of BASE_SHA, holding B35's landing files (set r3, or its commit)
#             and then package_b119_land.diff, manifest_edit.diff, tests_only_s467a.diff and todo_edit.diff.
#   OUT       a new folder, at most 47 characters (socket paths), not under a tmp root, not inside a git work tree.
#   BASE_SHA  the full sha of main this set was made for (a682fa7813b356e59945366c622e8768c6f8889a).
# One job at a time in a run, each in its own scope without swap: MemoryMax=4G for the kr set, 8G for the vm set. A job starts only
# with 8192 MB available. Do not put this runner in a memory scope of its own. At most four test jobs at a time on the Kamrui, agents'
# jobs counted.
# Optional: GUARD=7200 (seconds per job).
#   LIST_ONLY=1       print the commands of the chosen groups and stop; nothing is run, checked or created.
#   DRY_FILE=<file>   dry check of the runner itself: that one file, in a tree that need not be a git clone. Never a proof: exit 3 or 1.
# Exit: 0 every file of the chosen groups ran and ended 0; 1 at least one red; 3 at least one file did not count (SKIPPED-HOST, ABSENT,
# STOPPED-MEMORY, NO-RECORD) or a dry check; 2 refused before starting. results.txt ends with a DONE line.
# STOPPED-MEMORY = the scope counted an oom_kill. Not a pass, not a red, not retried. Tell the owner at once (file, peak); that file
# may be rerun on VM101 alone, never on the Kamrui with a higher limit. NO-RECORD = the scope left no memory record; not a pass or a red.
set -u
NEW_ROOT=${1:?NEW_ROOT}; OUT=${2:?OUT}; BASE_SHA=${3:?BASE_SHA}
SET=${PROOF_SET:-kr}; GUARD=${GUARD:-7200}
case "$SET" in vm) GROUPS_SEL=${PROOF_GROUPS:-V};; *) GROUPS_SEL=${PROOF_GROUPS:-L1 L2 L3 L4 S};; esac
DRY_FILE=${DRY_FILE:-}; LIST_ONLY=${LIST_ONLY:-0}
SET_BASE=a682fa7813b356e59945366c622e8768c6f8889a
MAIN=$HOME/distributed_prng_analysis
VENV=$HOME/venvs/torch
ab() { echo "ABORT $*" >&2; exit 2; }
case "$SET" in
  kr) CAP=4G; CAP_BYTES=4294967296;;
  vm) CAP=8G; CAP_BYTES=8589934592;;
  *) ab "PROOF_SET must be kr or vm, not $SET";;
esac

# --- the job table: group|form|host set|file|args|settings  (form: py = pytest, sc = script), in the list's order ---------
# @ST@ = this job's own folder under OUT; @TD@ = its TMPDIR; @OUT@ = OUT; @NEW@ = NEW_ROOT; @BASE@ = BASE_SHA.
JOBS=$(cat <<'EOF'
L1|sc|kr|tests/test_item4c_history_binding.py|--out @NEW@/logs/proof_b119/item4c|
L1|py|kr|test_subphase1.py||
L1|py|kr|tests/attack_s299a/test_s299a_attacks.py||
L1|py|kr|tests/test_attack_s451a_b143_b144.py||
L1|py|kr|tests/test_b106_finalizer_alias_guard.py||
L1|py|kr|tests/test_b150_attack_s518a.py||
L1|py|kr|tests/test_b150_r3b_s499a.py||
L1|py|kr|tests/test_b35_step2_pin_default.py||
L1|py|kr|tests/test_benching_switch.py||
L1|py|kr|tests/test_c13_audit_result_g.py||G_BASE_ROOT=@OUT@/tree_2eb65de G_SELFTEST_DIR=@ST@/g
L1|py|kr|tests/test_f2_r1_beside_pointer.py||
L1|py|kr|tests/test_flag_model_binding.py||
L1|sc|kr|tests/test_miner_skip_switch.py||
L1|py|kr|tests/test_proof_select.py||
L1|py|kr|tests/test_r19_score_carryover.py||
L1|sc|kr|tests/test_s172_admission_binding.py||
L1|sc|kr|tests/test_s172_d6_2_checkpoint_reconciliation.py||
L1|sc|kr|tests/test_s172_run4_routing_patch.py||
L1|py|kr|tests/test_s295a_lock_and_trap.py||
L1|sc|kr|tests/test_s81b_stale_chunk_off.py|--out @NEW@/logs/proof_b119/s81b|
L1|sc|kr|tests/test_step0_trse_repair.py||
L1|py|kr|tests/test_step1_b123_d4_s409a_lock.py||
L1|sc|kr|tests/test_step1_search_record_stage1.py||
L1|py|kr|tests/test_walk_forward_gate_core.py||
L1|py|kr|tests/test_watcher_b143_b144.py||
L1|sc|kr|tests/test_watcher_followup_repairs.py||
L1|py|kr|tests/test_why_report_flags.py||
L1|sc|kr|tests/test_why_report_runner.py|--out @NEW@/data/proof_b119/why_runner|
L2|sc|kr|tests/test_item4b_input_binding.py|--out @NEW@/logs/proof_b119/item4b|
L2|py|kr|tests/test_b119_attack_s548a.py||
L2|py|kr|tests/test_b119_compare_k_folds.py||
L2|py|kr|tests/test_s468a_b119_attack.py||
L2|py|kr|tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py||
L2|py|kr|tests/attack_s404a/test_attack_s404a.py||
L2|py|kr|tests/test_attack_s467a_b143_b144.py||
L2|py|kr|tests/test_b136_step5_all_families_failed.py||
L2|py|kr|tests/test_b149_long_int_guard.py||
L2|py|kr|tests/test_b150_nn_nan_fill.py||
L2|py|kr|tests/test_b39_s149_no_alias_write.py||
L2|sc|kr|tests/test_gate12_gpu_gate.py||
L2|py|kr|tests/test_owner_land_cwd_guard.py||
L2|py|kr|tests/test_proof_select_measured.py||
L2|py|kr|tests/test_r16_holdout_window.py||
L2|sc|kr|tests/test_registry_diaglevel.py||
L2|py|kr|tests/test_s115_step5_split_seed.py||PYTHONPATH=@NEW@/tests
L2|sc|kr|tests/test_s172_d6_liveness_gate.py||
L2|sc|kr|tests/test_s172_phase4_coordinator.py||
L2|sc|kr|tests/test_s172_staging_partb.py||
L2|sc|kr|tests/test_step2_recheck_inputs_s109f.py||
L2|py|kr|tests/test_step3_history_guard.py||
L2|sc|kr|tests/test_step3_stale_chunk_repro.py|--out logs/proof_b119/step3_stale_chunk_repro|
L2|py|kr|tests/test_walk_forward_gate_blind.py||WF_GATE_BLIND_ROOT=@ST@/wfb
L2|py|kr|tests/test_watcher_b109_loopback.py||
L2|py|kr|tests/test_watcher_b143_b144_proposal.py||
L2|py|kr|tests/test_watcher_llm_integration.py||
L2|sc|kr|tests/test_watcher_loop_lane_a.py||WL_SELFTEST_DIR=@ST@/wl
L3|py|kr|tests/test_s453a_b119_attack.py||
L3|py|kr|tests/test_s484a_b119_attack.py||
L3|sc|kr|scripts/todo_landing_check.py|--base @BASE@ --include-untracked|
L3|py|kr|test_watcher_agent.py||
L3|py|kr|tests/attack_s331a/test_attack_s331a_b136.py||
L3|py|kr|tests/test_attack_s478a_b143_b144.py||
L3|py|kr|tests/test_b107_trial_end_flush.py||
L3|py|kr|tests/test_b150_fill_module_pin.py||
L3|py|kr|tests/test_b94_compare_failure_paths.py||
L3|sc|kr|tests/test_grading_code_gates.py|--out @ST@/gcg|
L3|py|kr|tests/test_grading_link.py||GRADING_SELFTEST_DIR=@ST@/gl
L3|sc|kr|tests/test_owner_land.py||
L3|sc|kr|tests/test_preflight_cleanup_r1_fixes.py||
L3|py|kr|tests/test_registry_ll_register.py||E2E_SELFTEST_DIR=@ST@/e2e
L3|sc|kr|tests/test_s172_phase6_p05_dataset_authority.py||
L3|sc|kr|tests/test_selfplay_trend_record.py||
L3|sc|kr|tests/test_step0_switches_item6c.py||
L3|py|kr|tests/test_step1_b123_published_trial_config.py||
L3|py|kr|tests/test_step23_runtree_endpoints_build.py||
L3|py|kr|tests/test_step5_old_vmap_guard.py||
L3|py|kr|tests/test_switch_check.py||E2E_SELFTEST_DIR=@OUT@/fixtures/switch_check_run
L3|py|kr|tests/test_todo_landing_check.py||
L3|py|kr|tests/test_walk_forward_gate_apply.py||U3_TEST_TMP=@TD@
L3|py|kr|tests/test_watcher_applied_record.py||
L3|py|kr|tests/test_watcher_dispatch_nollm_notify.py||
L3|py|kr|tests/test_watcher_retries_zero_r18.py||
L3|sc|kr|tests/test_why_report_auto.py|--out @NEW@/data/proof_b119/why_auto|
L4|py|kr|tests/test_s463a_b119_attack.py||
L4|py|kr|tests/test_s477a_b119_attack.py||
L4|py|kr|tests/attack2_item7/test_gate_core.py||
L4|py|kr|tests/attack_s433a/test_s433a_f2_attack.py||
L4|sc|kr|tests/test_1b_step6_nn_refusal.py|--out @ST@/s6nn|
L4|py|kr|tests/test_attack_s488a_b143_b144.py||
L4|py|kr|tests/test_b149_attack_s472a.py||
L4|py|kr|tests/test_b150_fix_s512a.py||
L4|py|kr|tests/test_b150_r2c_s481a.py||
L4|py|kr|tests/test_b150_r3_attack_s496a.py||
L4|py|kr|tests/test_b150_trainer_fill_fixed_numbers.py||
L4|py|kr|tests/test_b35_attack_s566a.py||
L4|py|kr|tests/test_b94_held_sidecar.py||
L4|py|kr|tests/test_b94_pair_restore.py||
L4|sc|kr|tests/test_e2e_vote_harness.py|--out-root @NEW@/data/proof_b119/e2e_vote|
L4|sc|kr|tests/test_pwc_backup_stage3.py||
L4|py|kr|tests/test_r22_nn_final_fit_settings.py||
L4|py|kr|tests/test_registry_repair.py||
L4|py|kr|tests/test_s115_study_reuse.py||PYTHONPATH=@NEW@/tests
L4|sc|kr|tests/test_s172_resolved_execution_set.py||
L4|sc|kr|tests/test_s172_staging_backpressure.py||
L4|sc|kr|tests/test_seed_domain_cursor_amendment.py||
L4|py|kr|tests/test_selfplay_nn.py||
L4|sc|kr|tests/test_step1_random_screen.py||
L4|py|kr|tests/test_switch_check_units.py||
L4|py|kr|tests/test_walk_forward_gate_loop_hook.py||U3_TEST_TMP=@TD@
L4|py|kr|tests/test_watcher_fixes_r14_r15_r17_b21.py||
L4|sc|kr|tests/test_watcher_safety_repairs.py||
L4|py|kr|tests/test_hash_policy_b1_b6.py||
S|sc|kr|tests/test_ch14_diag_land_defaults.py|--out @NEW@/data/proof_b119/ld_single --part single|
S|sc|kr|tests/test_ch14_diag_land_defaults.py|--out @NEW@/data/proof_b119/ld_compare --part compare|
S|py|kr|tests/test_ch14_diag_wave1.py||
S|py|kr|tests/test_ch14_diag_wave2.py||
S|sc|kr|tests/test_ll6_inference_bundle.py|--out @NEW@/data/proof_b119/ll6|
S|sc|kr|tests/test_ll8_attribution_cycle.py|--out @NEW@/data/proof_b119/ll8|
S|sc|kr|tests/test_ll_feature_settings.py|--out @NEW@/data/proof_b119/llfs|
S|py|kr|tests/test_r22_catboost_final_fit_settings.py||
S|py|kr|tests/test_r22_lightgbm_final_fit_settings.py||
S|py|kr|tests/test_step6_open_items_h2_s5_a6.py||
V|py|vm|tests/test_loop_entry_replay.py||LOOP_TEST_DIR=@ST@/lt
V|py|vm|tests/test_loop_wiring.py||LOOP_TEST_DIR=@ST@/lt GRADING_SELFTEST_DIR=@ST@/gl
V|sc|vm|tests/test_gate12_cleantree_admission.py||
V|sc|vm|tests/test_item4_step2_reach.py|--out @NEW@/logs/proof_b119/item4_reach|
V|py|vm|tests/test_step23_auto_proof.py||
EOF
)
ALL_JOBS=$(grep -c . <<< "$JOBS")
for g in $GROUPS_SEL; do case " L1 L2 L3 L4 S V " in *" $g "*) ;; *) ab "no such group: $g";; esac; done
[ -n "$DRY_FILE" ] || JOBS=$(awk -F'|' -v g=" $GROUPS_SEL " 'index(g, " " $1 " ")' <<< "$JOBS")
[ -n "$JOBS" ] || ab "no job in the groups '$GROUPS_SEL'"

build() {   # $1 = one job line; sets GRP FORM HOSTSET FILE NM LG ST TD, SETTINGS (name=value words) and CMD
  local args envs
  IFS='|' read -r GRP FORM HOSTSET FILE args envs <<< "$1"
  NM=$(echo "$FILE" | sed -E 's#^(tests|scripts)/##; s#\.py$##; s#/#__#g')
  [ "$FORM" = sc ] && NM="${NM}__sc"
  case "$args" in *"--part single"*) NM="${NM}_single";; *"--part compare"*) NM="${NM}_compare";; esac
  LG="$OUT/logs/$NM.log"; ST="$OUT/st/$NM"
  TD="$OUT/t/$(printf '%s' "$NM" | cksum | cut -d' ' -f1)"   # this job's TMPDIR: at most 10 characters, not the file name
  args="$args|$envs"
  args=${args//@BASE@/$BASE_SHA}; args=${args//@NEW@/$NEW_ROOT}; args=${args//@OUT@/$OUT}
  args=${args//@ST@/$ST}; args=${args//@TD@/$TD}
  envs=${args#*|}; args=${args%%|*}
  read -r -a SETTINGS <<< "$envs"
  read -r -a args_a <<< "$args"
  if [ "$FORM" = py ]; then CMD=(python3 -B -m pytest -q -p no:cacheprovider --basetemp="$OUT/pt/$NM" "$FILE" ${args_a[@]+"${args_a[@]}"})
  else CMD=(python3 -B -u "$FILE" ${args_a[@]+"${args_a[@]}"}); fi
}

if [ "$LIST_ONLY" = 1 ]; then
  n=0
  while IFS= read -r line <&9; do
    build "$line"; n=$((n + 1))
    echo "$n [$GRP $HOSTSET] ${SETTINGS[*]:+${SETTINGS[*]} }${CMD[*]}"
  done 9<<< "$JOBS"
  exit 0
fi

# --- guards, all before anything is created ----------------------------------------------------------------------
[ "$BASE_SHA" = "$SET_BASE" ] || ab "BASE_SHA $BASE_SHA is not the landing set's base $SET_BASE"
if [ "$SET" = vm ]; then case "$(hostname)" in zeus-ubuntu*) ;; *) ab "the vm set and its 8 GB limit are for VM101 only, this is $(hostname)";; esac; fi
MAINR=$(realpath -e "$MAIN" 2>/dev/null || echo "$MAIN")
NEW_ROOT=$(realpath -e "$NEW_ROOT") || ab "NEW_ROOT does not exist"
case "$NEW_ROOT/" in "$MAINR"/*) ab "NEW_ROOT is the main checkout or inside it: $NEW_ROOT";; esac
if [ -z "$DRY_FILE" ]; then
  [ "$(git -C "$NEW_ROOT" rev-parse --show-toplevel 2>/dev/null)" = "$NEW_ROOT" ] || ab "not the top of a git work tree: $NEW_ROOT"
  # the base, and every old commit that a listed test (or a helper it loads) reads with git, or needs as a tree
  for c in "$BASE_SHA" 53e19fc 1af34ab 087bc36 12751d0 14815a7 1637ebe 2b03fe8 2eb65de 3216bc4 3254a306 33f21ea 41ad509 435a46b \
           4b1aad6 50cd683 579dbb7 5c0e8d2 5f6c192 741822b 74878fb 75dc413 7b9184a 7c4f11b 7f28109 7f4505a a85adb1 \
           b11b6fd b2efdef b6cb789 c832b4f d1dfa3f d6b4235 da96766 e0b341c f66b534 f7546c4 fcd2aeb ffdec6d; do
    git -C "$NEW_ROOT" cat-file -e "${c}^{commit}" 2>/dev/null || ab "commit $c is not in NEW_ROOT: a full clone is needed"; done
  git -C "$NEW_ROOT" merge-base --is-ancestor "$BASE_SHA" HEAD || ab "BASE_SHA is not an ancestor of NEW_ROOT HEAD"
  # two listed tests read this old commit from the main checkout itself (git show, read only)
  git -C "$MAIN" cat-file -e "41ad509^{commit}" 2>/dev/null || ab "commit 41ad509 is not in $MAIN"
fi
# The set's files, B35's files under them (set r3) and the to-do file with todo_edit.diff applied, by hash.
chk() { [ "$(sha256sum < "$NEW_ROOT/$1" 2>/dev/null | cut -d' ' -f1)" = "$2" ] || ab "$1 absent or not the landing file (want $2)"; }
chk agent_manifests/reinforcement.json 0b2df6fc7b3c59487f50bbd1f00c25e4dcfca889c7f430693c07ca5e3e5ba21a
chk agents/registry/parameter_registry.py 18005fd1d37ac5148154229c543365b67fceef4d4c622bd318a5061043430bb1
chk agents/watcher_agent.py 27bb23b735a632c9d742d3fa861cc713255cf15c2fed2d27d20cfee86b3089a9
chk agents/watcher_applied_record.py 132f376d82622e9a780000c2f1632b2bcfa1d5d0858d56c4200707696858e82c
chk agents/watcher_applied_types.py 9913874fea87c5e03590d03fe8a072b0d81114d20934310ea6d289320f91424c
chk meta_prediction_optimizer_anti_overfit.py 781be2e57aa598c77865a4df79bae0337adfe56e215bb44d318eac19b64c2bfd
chk tests/test_attack_s467a_b143_b144.py 7030eda816695de4c9db5549469e8c890a3799ff858f693f9d1ad37509d09a7a
chk tests/test_b119_attack_s548a.py 95c7f0fe754bd1917c5da9d5a22bd4ca7de5fb2342de299ab90d0df58f4557ff
chk tests/test_b119_compare_k_folds.py fba4116194371ac10b337cef77ae15aa42fd481441aff3c86a6af9b325bfaa00
chk tests/test_ch14_diag_land_defaults.py 283092b2d282c361f8db0ff190ea684ed1bbd6e38b9306e296c1f819e9c1bec0
chk tests/test_flag_model_binding.py 1b2af46fdcb0a82f5992642ad2fd59cad4a8d8397758ab90fcd31375c380e4bf
chk tests/test_r19_score_carryover.py 2e880e9e44cadcd019ca36006b2f5a1db01b79f5635d3d4220a11dd770b0db0c
chk tests/test_s453a_b119_attack.py 3a26df5ff31dd17fa94746e50a10b1084d7aa569b96e2c0cea6750bc74cc8559
chk tests/test_s463a_b119_attack.py 55aa719eb1c408308802902ef73ea86a60c3670025a6d25242819955adad9635
chk tests/test_s468a_b119_attack.py 84e6c74c3dd680e8d507f1baf1c8bec583b868ce9f07b99e8d587a0f43dde59e
chk tests/test_s477a_b119_attack.py eb0f5de37d1b7fe85db5ac617a08b8faca292a70cf43c59eb4c1b4239bdf58ae
chk tests/test_s484a_b119_attack.py 1dcda015d216cf3d25b0bb58d8342770f89b10899866b7200e3fe0a1686d853f
chk tests/test_step5_old_vmap_guard.py e10e7ade3440b0fb462a84783097b7194c6c2b17e76bc3c441ce730b12f0d74b
chk tests/test_watcher_applied_record.py caa23fa9b65abd7cf67e61f9a8c1d7822e6d81607f0fd9ea349f78870120315c
chk tests/test_why_report_flags.py 91532d61aa80d212bd60b32f882139973e9189f4fe99df854ebedb452053e803
# B35 r3, not changed by this set
chk agent_manifests/scorer_meta.json c7ec23a03a9448be76d537b1917a67ed3fef1bc2dec1aade679b75410d43ef5e
chk agents/watcher_step2_pin.py 256d39ca4f4cec1bb390359398c22a01cfc7799f5adca4b7c296e837525aa099
chk run_scorer_meta_optimizer.sh f4dacc8204a9b705d4ab7969031bab48561ef850829cb6bae1397a4ed172e30d
chk tests/test_b35_attack_s566a.py ecd0a3324b5e363e268862f802410a0dfe8b8842e803c25733068fffb8a11e37
chk tests/test_watcher_b109_loopback.py d2fa561b1a4408b6ee222d505051f3683c43276869813760396cbd637813bac8
# this one as in B35 r3, or with proposal_b35_manifest_test.diff (READY, FOR THE OWNER 1)
case "$(sha256sum < "$NEW_ROOT/tests/test_b35_step2_pin_default.py" 2>/dev/null | cut -d' ' -f1)" in
  79da2f31816679dc125f8a1a9eee56a06aac4d30d9ff89d27ae6abda64a52fb4) B35_TEST="as in B35 r3 (one red expected)";;
  7fb583abcca223769e7416d1b909edadef5ad33d8476daf8fe6a78caa796c039) B35_TEST="with the proposed correction";;
  *) ab "tests/test_b35_step2_pin_default.py absent or not one of the two known files";;
esac
chk docs/TODO_CONSOLIDATED.md 0ecaa54ac7fcc5203c931adac5b3ef72bc99ddf1431754c88301ffa26166a626
OUT=$(realpath -m "$OUT")
case "$NEW_ROOT$OUT" in *[[:space:]\|]*) ab "a space or a bar in NEW_ROOT or OUT";; esac
case "$OUT/" in /tmp/*|/var/tmp/*|/dev/shm/*) ab "OUT is under a tmp root: $OUT";; esac
case "$OUT/" in "$MAINR"/*|"$NEW_ROOT"/*) ab "OUT is inside a work tree: $OUT";; esac
ANC=$OUT; while [ ! -e "$ANC" ]; do ANC=$(dirname "$ANC"); done
git -C "$ANC" rev-parse --show-toplevel >/dev/null 2>&1 && ab "OUT is inside a git work tree: $OUT"
[ "${#OUT}" -le 47 ] || ab "OUT is ${#OUT} characters, 47 at most: $OUT"
[ -e "$OUT/results.txt" ] && ab "OUT already holds a run; use a new OUT"
[ -x "$VENV/bin/python3" ] || ab "no venv at $VENV"
if [ -n "$DRY_FILE" ]; then
  GROUPS_SEL="(dry)"; JOBS=$(awk -F'|' -v f="$DRY_FILE" '$4 == f' <<< "$JOBS"); [ -n "$JOBS" ] || ab "DRY_FILE is not on the list: $DRY_FILE"
fi

mkdir -p "$OUT/logs" "$OUT/rc" "$OUT/pt" "$OUT/t" "$OUT/st" "$OUT/shim" "$OUT/fixtures" "$OUT/mem" "$OUT/mpl" "$OUT/cache" || ab "mkdir OUT"
for t in ssh scp rsync sshpass; do printf '#!/bin/sh\necho "proof shim: %s refused" >&2\nexit 126\n' "$t" > "$OUT/shim/$t"; chmod +x "$OUT/shim/$t"; done
if [ -z "$DRY_FILE" ]; then
  # old tree for tests/test_c13_audit_result_g.py
  for c in 2eb65de; do
    mkdir -p "$OUT/tree_$c"
    (set -o pipefail; git -C "$NEW_ROOT" archive "$c" | tar -x -C "$OUT/tree_$c") || ab "no copy of $c"; done
  git -C "$NEW_ROOT" rev-parse HEAD > "$OUT/NEW_HEAD.txt"
  git -C "$NEW_ROOT" status --porcelain -uall > "$OUT/new_status_before.txt"
else
  echo "dry-check-no-git" > "$OUT/NEW_HEAD.txt"
fi
sha256sum "$0" > "$OUT/runner.sha256"

# Runs inside the job's scope: checks the limit, runs the command, then reads the scope's counters before the scope ends.
in_scope() {   # $1 = record file; the rest = the command
  local rec=$1 cg rc ok pk; shift
  cg=/sys/fs/cgroup$(sed -n 's/^0:://p' /proc/self/cgroup)
  if [ "$(cat "$cg/memory.max" 2>/dev/null)" != "$CAP_BYTES" ]; then
    echo "in_scope: no $CAP limit on $cg; the file was not run"; return 97; fi
  "$@"; rc=$?
  ok=$(awk '$1 == "oom_kill" {print $2}' "$cg/memory.events")
  pk=$(cat "$cg/memory.peak" 2>/dev/null)
  echo "${ok:-unknown} ${pk:-unknown}" > "$rec"
  return "$rc"
}
export -f in_scope
export CAP CAP_BYTES

SCOPE=(systemd-run --user --scope -q -p MemoryMax="$CAP" -p MemorySwapMax=0)
# from systemd 253 on, a scope is stopped whole at a memory kill unless told otherwise, and the record would be lost
[ "$(systemctl --version | awk 'NR == 1 {print int($2)}')" -ge 253 ] && SCOPE+=(-p OOMPolicy=continue)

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

put() {   # rc, seconds, peak, last line
  echo "$1" > "$OUT/rc/$NM.rc"
  printf '%s|%s|%s|%s|%s|%s|%s|%s\n' "$GRP" "$FORM" "$FILE" "$1" "$2" "$NM" "$3" "$4" >> "$OUT/results.txt"
}

run_one() {   # $1 = one job line
  local rc t0 s ok pk v
  build "$1"
  if [ ! -f "$NEW_ROOT/$FILE" ]; then echo "ABSENT $FILE" > "$LG"; put ABSENT 0 - "file absent"; return 0; fi
  if [ "$HOSTSET" != "$SET" ]; then echo "SKIPPED-HOST $FILE: belongs to the $HOSTSET set" > "$LG"
    put SKIPPED-HOST 0 - "belongs to the $HOSTSET set"; return 0; fi
  mkdir -p "$TD" "$ST"
  wait_mem "$FILE"
  t0=$(date +%s)
  (
    cd "$NEW_ROOT" || exit 98
    # shellcheck disable=SC1091
    set +u; . "$VENV/bin/activate"
    # settings of the caller's shell that would steer a test or git elsewhere
    for v in $(compgen -e | grep -E '^(B119|B136|B149|B150|B35|B94|BENCH|CH14|E2E|G|GATE12|GIT|GRADING|GUARD|HASH|LL6|LL8|LOOP|LOOPTEST|P05|PRNG|PYTEST|R16|R19|R22|RD|REAL|S115|S117A|S472A|S88|S90D|STEP1|STEP2|STEP23|STEP5|STUB|T4B|TFM|TR|U3|W1|W2|W3|WF|WHY|WL)_'); do
      unset "$v"; done
    unset CODE ROLE KEEP_TMP PYTHONPATH PYTHONBREAKPOINT
    export PATH="$OUT/shim:$PATH" TMPDIR="$TD"
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
    export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
    export S88_FORCE_LGBM_CPU=1
    export MPLCONFIGDIR="$OUT/mpl" XDG_CACHE_HOME="$OUT/cache"   # library caches stay in OUT, not in the home folder
    for v in ${SETTINGS[@]+"${SETTINGS[@]}"}; do export "${v?}"; done
    # shellcheck disable=SC2016
    exec "${SCOPE[@]}" bash -c 'in_scope "$@"' _ "$OUT/mem/$NM.txt" timeout -k 30 "$GUARD" "${CMD[@]}"
  ) > "$LG" 2>&1 < /dev/null
  rc=$?
  s=$(( $(date +%s) - t0 ))
  ok=unknown; pk=unknown
  [ -f "$OUT/mem/$NM.txt" ] && read -r ok pk < "$OUT/mem/$NM.txt"
  if [ "$ok" = unknown ]; then
    echo "NO-RECORD $FILE: no memory record from the scope (rc $rc)" >&2; rc="NO-RECORD(rc $rc)"
  elif [ "$ok" != 0 ]; then
    echo "STOPPED-MEMORY $FILE: peak $pk bytes, oom_kill $ok (rc $rc). Tell the owner; not retried." >&2; rc=STOPPED-MEMORY
  fi
  put "$rc" "$s" "$pk" "$(tail -n 1 "$LG" 2>/dev/null | tr '|' '/' | cut -c1-150)"
  echo "$(date '+%F %T') END $NM rc=$rc secs=$s oom_kill=$ok peak=$pk" >> "$OUT/events.txt"
}

TITLE="B119 landing proof, NEW only, group(s) $GROUPS_SEL"; [ -n "$DRY_FILE" ] && TITLE="DRY CHECK of the runner with $DRY_FILE, NOT A PROOF"
echo "$(date '+%F %T') START $TITLE new=$(cut -c1-12 "$OUT/NEW_HEAD.txt") base=$BASE_SHA set=$SET cap=$CAP groups='$GROUPS_SEL' guard=$GUARD host=$(hostname)" >> "$OUT/events.txt"
: > "$OUT/results.txt"
while IFS= read -r line <&9; do
  run_one "$line"
done 9<<< "$JOBS"

SAME="not checked (dry check, no git)"
if [ -z "$DRY_FILE" ]; then
  git -C "$NEW_ROOT" status --porcelain -uall > "$OUT/new_status_after.txt"
  SAME=$(cmp -s "$OUT/new_status_before.txt" "$OUT/new_status_after.txt" && echo same || echo DIFFERENT)
fi
WANT=$(grep -c . <<< "$JOBS"); GOT=$(grep -c . "$OUT/results.txt")
NOTRUN=$(awk -F'|' '$4 !~ /^[0-9]+$/' "$OUT/results.txt" | grep -c .)
RED=$(awk -F'|' '$4 ~ /^[0-9]+$/ && $4 != 0' "$OUT/results.txt" | grep -c .)
{
  echo "# $TITLE (run_b119_proof.sh), set $SET, limit $CAP, host $(hostname)"
  echo
  echo "NEW_ROOT \`$NEW_ROOT\`, HEAD \`$(cat "$OUT/NEW_HEAD.txt")\`; base \`$BASE_SHA\`; groups $GROUPS_SEL."
  echo "NEW git status before/after: $SAME."
  echo "tests/test_b35_step2_pin_default.py: $B35_TEST."
  echo "$GOT of $WANT lines; $RED red; $NOTRUN not run or not counted. The whole proof is groups L1 L2 L3 L4 S V, $ALL_JOBS lines."
  echo
  echo "| Group | Form | File | rc | Seconds | Peak bytes | Last log line |"
  echo "|---|---|---|---|---|---|---|"
  while IFS='|' read -r g f p rc s nm pk last; do
    echo "| $g | $f | \`$p\` | $rc | $s | $pk | $last |"
  done < "$OUT/results.txt"
  echo
  echo "Not zero: $(awk -F'|' '$4 != "0" {printf "%s(%s) ", $3, $4}' "$OUT/results.txt")"
  echo "Compare each red by name with the BASE cache; a red not in the cache is rerun alone in both trees."
} > "$OUT/SUMMARY.md"
echo "DONE $(date '+%F %T') lines=$GOT of $WANT red=$RED not_counted=$NOTRUN" >> "$OUT/results.txt"
cat "$OUT/SUMMARY.md"
if [ "$NOTRUN" -gt 0 ] || [ "$GOT" -ne "$WANT" ]; then exit 3; fi
[ "$RED" -eq 0 ] || exit 1
[ -z "$DRY_FILE" ] || exit 3
exit 0
