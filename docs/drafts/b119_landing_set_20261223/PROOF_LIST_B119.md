# B119 landing: targeted proof list on `b6f5e60` plus B35 r3 (s693a)

Base: b6f5e60f32ebf1e0a4fb5e0bbe83dd460153a2a5, then B35's package r3 (`5761d734...`).

**127 jobs, 126 files: 121 files for the Kamrui (122 jobs), 5 for VM101.** `test_ch14_diag_land_defaults.py` is two jobs. NEW only, one form per file.
For the lead, before anything runs; nothing here was run as a proof. Runner: `run_b119_proof.sh`; set-up: `kr_b119_proof.sh`.

## How the list was made

Rule: CLAUDE.md, proof routine item 1. Built anew by a text search over every `.py` and `.sh` file of the tree with the whole set, outside `docs/`, `logs/` and
`data/`. Names searched: `MPO` meta_prediction_optimizer_anti_overfit, `WA` watcher_agent, `REC` watcher_applied_record, `TYP` watcher_applied_types, `REG`
parameter_registry, `MAN` reinforcement.json, `TODO` TODO_CONSOLIDATED, and the file name of each test file the set adds or changes (`~name`). `core` = `docs/PROOF_CORE_LIST.md`.
The search reads text: a test that reads every manifest by a folder pattern, without a name, is not caught.

Form: `pytest --collect-only` was run on every file here. Something collected: `py`. Nothing (exit 5): `sc`.

Files that B35's own list has and this one does not, because they name only the Step 2 launcher or Step 2 manifest, which this set does not change:
`test_s297a_run_dir`, `test_s57f_step23_fixup`, `test_step23_runtree_endpoints_proof`, `test_step2_b17_results_tree`, `test_step2_launcher_c1` (the brief's VM101 file; not on this list).

## Lanes

| Lane | Jobs | About | Where |
|---|---|---|---|
| L1 | 28 | 27 min | Kamrui, own clone and OUT, side by side |
| L2 | 28 | 27 min | Kamrui, own clone and OUT, side by side |
| L3 | 27 | 27 min | Kamrui, own clone and OUT, side by side |
| L4 | 29 | 27 min | Kamrui, own clone and OUT, side by side |
| S | 10 | 29 min | Kamrui, **ALONE**, after the others |
| V | 5 | not known | VM101, 8 GB limit, nothing else running |

Seconds are the longest read in the B35, B179, B150 and B161 proofs on the Kamrui (12-22 and 12-23) or in my own runs. They were taken under different load, so a lane's length is an estimate.
VM101 times were not read. Lane S holds the files that use every core or start several fits: they **must run alone**. Highest peak read: 2,425 MB (`test_step1_random_screen`).

## What the clones need

- Full clones: the runner refuses a clone that lacks one of the 38 old commits these tests read. B35 first, then this set (the set-up script does it).
- The dataset files, copied in by the lead, for the two files marked INCOMPLETE. The set-up script does not copy them and I never opened them.

A red is compared by name with the BASE cache; a red not in the cache is rerun alone in both. "Red on main" notes come from the records named; they are not a result on this base unless they say "run here".

## The list

| # | Lane | File | Form | Where | Names | Arguments | Variables | Seconds | Known red or note |
|---|---|---|---|---|---|---|---|---|---|
| 1 | L1 | `tests/test_item4c_history_binding.py` | sc | Kamrui | MPO | `--out @NEW@/logs/proof_b119/item4c` | - | 854 | red on main: `G0.step5_off_identical`, `G2.compare_children_get_step3_binding` (B150 record). **Compare by gate name: both gates read compare children, which B119 changes.** First in its lane |
| 2 | L1 | `test_subphase1.py` | py | Kamrui | REG | - | - | <3 | - |
| 3 | L1 | `tests/attack_s299a/test_s299a_attacks.py` | py | Kamrui | WA | - | - | <3 | red on main: 7 (lead, BASE `b11ce2f`) |
| 4 | L1 | `tests/test_attack_s451a_b143_b144.py` | py | Kamrui | WA | - | - | <3 | - |
| 5 | L1 | `tests/test_b106_finalizer_alias_guard.py` | py | Kamrui | core; - | - | - | <3 | - |
| 6 | L1 | `tests/test_b150_attack_s518a.py` | py | Kamrui | MPO **ADDED** | - | - | 56 | - |
| 7 | L1 | `tests/test_b150_r3b_s499a.py` | py | Kamrui | MPO,~ch14_diag_land_defaults **ADDED** | - | - | 5 | - |
| 8 | L1 | `tests/test_b35_step2_pin_default.py` | py | Kamrui | WA,REC,TYP,REG,MAN **ADDED** | - | - | <3 | **NEW RED with this set: 1 of 87** (`test_keep_other_manifests_have_no_bool_flag_args_and_apply_off`); READY, FOR THE OWNER 1 |
| 9 | L1 | `tests/test_benching_switch.py` | py | Kamrui | core; MPO | - | - | 17 | - |
| 10 | L1 | `tests/test_c13_audit_result_g.py` | py | Kamrui | WA | - | `G_BASE_ROOT=@OUT@/tree_2eb65de G_SELFTEST_DIR=@ST@/g` | 7 | - |
| 11 | L1 | `tests/test_f2_r1_beside_pointer.py` | py | Kamrui | WA | - | - | <3 | - |
| 12 | L1 | `tests/test_flag_model_binding.py` | py | Kamrui | MPO,WA,MAN,~flag_model_binding | - | - | 44 | - |
| 13 | L1 | `tests/test_miner_skip_switch.py` | sc | Kamrui | WA | - | - | 36 | - |
| 14 | L1 | `tests/test_proof_select.py` | py | Kamrui | WA,TODO | - | - | 17 | - |
| 15 | L1 | `tests/test_r19_score_carryover.py` | py | Kamrui | core; MPO | - | - | <3 | - |
| 16 | L1 | `tests/test_s172_admission_binding.py` | sc | Kamrui | WA | - | - | <3 | red on main: 9 (B143 record) |
| 17 | L1 | `tests/test_s172_d6_2_checkpoint_reconciliation.py` | sc | Kamrui | WA | - | - | 6 | red on main (B161 BASE) |
| 18 | L1 | `tests/test_s172_run4_routing_patch.py` | sc | Kamrui | WA | - | - | <3 | red on main: 25/26 (B161 BASE) |
| 19 | L1 | `tests/test_s295a_lock_and_trap.py` | py | Kamrui | WA | - | - | 9 | - |
| 20 | L1 | `tests/test_s81b_stale_chunk_off.py` | sc | Kamrui | TODO | `--out @NEW@/logs/proof_b119/s81b` | - | 126 | - |
| 21 | L1 | `tests/test_step0_trse_repair.py` | sc | Kamrui | WA | - | - | 223 | - |
| 22 | L1 | `tests/test_step1_b123_d4_s409a_lock.py` | py | Kamrui | WA **ADDED** | - | - | 67 | - |
| 23 | L1 | `tests/test_step1_search_record_stage1.py` | sc | Kamrui | WA | - | - | <3 | red in the B35 proof: reads the clone's `daily3.json`; INCOMPLETE unless the lead copies it in |
| 24 | L1 | `tests/test_walk_forward_gate_core.py` | py | Kamrui | core; WA | - | - | 31 | - |
| 25 | L1 | `tests/test_watcher_b143_b144.py` | py | Kamrui | WA | - | - | <3 | - |
| 26 | L1 | `tests/test_watcher_followup_repairs.py` | sc | Kamrui | WA | - | - | <3 | - |
| 27 | L1 | `tests/test_why_report_flags.py` | py | Kamrui | core; WA,REC,TYP,~why_report_flags | - | - | <3 | - |
| 28 | L1 | `tests/test_why_report_runner.py` | sc | Kamrui | MPO | `--out @NEW@/data/proof_b119/why_runner` | - | 146 | - |
| 29 | L2 | `tests/test_item4b_input_binding.py` | sc | Kamrui | MPO | `--out @NEW@/logs/proof_b119/item4b` | - | 238 | 34/34 only in a clone with no `.py` under `data/`: first in its lane |
| 30 | L2 | `tests/test_b119_attack_s548a.py` | py | Kamrui | REC,~watcher_applied_record,~s477a_b119_attack | - | - | 9 | - |
| 31 | L2 | `tests/test_b119_compare_k_folds.py` | py | Kamrui | MPO,REG | - | - | <3 | - |
| 32 | L2 | `tests/test_s468a_b119_attack.py` | py | Kamrui | MPO,REC,TYP,REG,MAN,~watcher_applied_record | - | - | 6 | - |
| 33 | L2 | `tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py` | py | Kamrui | WA | - | - | <3 | - |
| 34 | L2 | `tests/attack_s404a/test_attack_s404a.py` | py | Kamrui | WA | - | - | 22 | - |
| 35 | L2 | `tests/test_attack_s467a_b143_b144.py` | py | Kamrui | WA,~why_report_flags | - | - | <3 | green with `tests_only_s467a.diff`; 1 red without it |
| 36 | L2 | `tests/test_b136_step5_all_families_failed.py` | py | Kamrui | MPO,WA,MAN,TODO | - | - | 190 | - |
| 37 | L2 | `tests/test_b149_long_int_guard.py` | py | Kamrui | MPO **ADDED** | - | - | 44 | - |
| 38 | L2 | `tests/test_b150_nn_nan_fill.py` | py | Kamrui | MPO,TYP,REG **ADDED** | - | - | 85 | - |
| 39 | L2 | `tests/test_b39_s149_no_alias_write.py` | py | Kamrui | core; - | - | - | <3 | - |
| 40 | L2 | `tests/test_gate12_gpu_gate.py` | sc | Kamrui | WA | - | - | 16 | red on the Kamrui: stops at the host name, tests nothing there |
| 41 | L2 | `tests/test_owner_land_cwd_guard.py` | py | Kamrui | WA | - | - | <3 | - |
| 42 | L2 | `tests/test_proof_select_measured.py` | py | Kamrui | TODO | - | - | 4 | - |
| 43 | L2 | `tests/test_r16_holdout_window.py` | py | Kamrui | MPO | - | - | 3 | - |
| 44 | L2 | `tests/test_registry_diaglevel.py` | sc | Kamrui | MPO,REC,TYP,REG,MAN,~watcher_applied_record | - | - | <3 | - |
| 45 | L2 | `tests/test_s115_step5_split_seed.py` | py | Kamrui | MPO | - | `PYTHONPATH=@NEW@/tests` | 24 | - |
| 46 | L2 | `tests/test_s172_d6_liveness_gate.py` | sc | Kamrui | WA | - | - | <3 | red in the B35 proof (needs `~/d6_dryrun2_riglogs_20260814`, not on the Kamrui) |
| 47 | L2 | `tests/test_s172_phase4_coordinator.py` | sc | Kamrui | WA,MAN | - | - | 41 | red in the B35 proof (with B35); no BASE read by me |
| 48 | L2 | `tests/test_s172_staging_partb.py` | sc | Kamrui | WA | - | - | <3 | - |
| 49 | L2 | `tests/test_step2_recheck_inputs_s109f.py` | sc | Kamrui | WA,MAN | - | - | <3 | red in the B35 proof (needs `~/run06r1b_20261205`) |
| 50 | L2 | `tests/test_step3_history_guard.py` | py | Kamrui | WA | - | - | 478 | - |
| 51 | L2 | `tests/test_step3_stale_chunk_repro.py` | sc | Kamrui | TODO | `--out logs/proof_b119/step3_stale_chunk_repro` | - | 8 | - |
| 52 | L2 | `tests/test_walk_forward_gate_blind.py` | py | Kamrui | WA,REC | - | `WF_GATE_BLIND_ROOT=@ST@/wfb` | 89 | - |
| 53 | L2 | `tests/test_watcher_b109_loopback.py` | py | Kamrui | MPO,WA | - | - | 332 | - |
| 54 | L2 | `tests/test_watcher_b143_b144_proposal.py` | py | Kamrui | WA | - | - | <3 | - |
| 55 | L2 | `tests/test_watcher_llm_integration.py` | py | Kamrui | WA | - | - | <3 | - |
| 56 | L2 | `tests/test_watcher_loop_lane_a.py` | sc | Kamrui | MPO,WA,MAN | - | `WL_SELFTEST_DIR=@ST@/wl` | 57 | - |
| 57 | L3 | `tests/test_s453a_b119_attack.py` | py | Kamrui | MPO,WA,REC,TYP,MAN,~watcher_applied_record,~b119_compare_k_folds | - | - | <3 | - |
| 58 | L3 | `tests/test_s484a_b119_attack.py` | py | Kamrui | MPO,REC,~watcher_applied_record,~s468a_b119_attack,~s477a_b119_attack | - | - | 12 | - |
| 59 | L3 | `scripts/todo_landing_check.py` | sc | Kamrui | core; TODO | `--base @BASE@ --include-untracked` | - | <3 | **red on main: row B205 still says "this commit"** (run here; READY, FOR THE OWNER 3) |
| 60 | L3 | `test_watcher_agent.py` | py | Kamrui | WA | - | - | <3 | red on main: 2 (lead, BASE `b11ce2f`) |
| 61 | L3 | `tests/attack_s331a/test_attack_s331a_b136.py` | py | Kamrui | MPO | - | - | <3 | - |
| 62 | L3 | `tests/test_attack_s478a_b143_b144.py` | py | Kamrui | WA | - | - | <3 | - |
| 63 | L3 | `tests/test_b107_trial_end_flush.py` | py | Kamrui | core; - | - | - | 23 | - |
| 64 | L3 | `tests/test_b150_fill_module_pin.py` | py | Kamrui | MPO **ADDED** | - | - | <3 | - |
| 65 | L3 | `tests/test_b94_compare_failure_paths.py` | py | Kamrui | MPO | - | - | <3 | - |
| 66 | L3 | `tests/test_grading_code_gates.py` | sc | Kamrui | MPO | `--out @ST@/gcg` | - | 21 | - |
| 67 | L3 | `tests/test_grading_link.py` | py | Kamrui | MPO | - | `GRADING_SELFTEST_DIR=@ST@/gl` | 168 | red on main: G61 (B150 record, B161 BASE) |
| 68 | L3 | `tests/test_owner_land.py` | sc | Kamrui | WA | - | - | 6 | - |
| 69 | L3 | `tests/test_preflight_cleanup_r1_fixes.py` | sc | Kamrui | WA | - | - | <3 | red in the B35 proof (with B35); no BASE read by me |
| 70 | L3 | `tests/test_registry_ll_register.py` | py | Kamrui | core; MPO,WA,REG,MAN | - | `E2E_SELFTEST_DIR=@ST@/e2e` | <3 | red without B119 too: `test_ll_argv_behaviour`, same assertion text (run here) |
| 71 | L3 | `tests/test_s172_phase6_p05_dataset_authority.py` | sc | Kamrui | WA | - | - | <3 | red on main (B161 BASE); reads the clone's dataset files: INCOMPLETE unless the lead copies them in |
| 72 | L3 | `tests/test_selfplay_trend_record.py` | sc | Kamrui | TODO | - | - | 6 | - |
| 73 | L3 | `tests/test_step0_switches_item6c.py` | sc | Kamrui | WA | - | - | 80 | - |
| 74 | L3 | `tests/test_step1_b123_published_trial_config.py` | py | Kamrui | WA | - | - | 1066 | - |
| 75 | L3 | `tests/test_step23_runtree_endpoints_build.py` | py | Kamrui | WA | - | - | 8 | - |
| 76 | L3 | `tests/test_step5_old_vmap_guard.py` | py | Kamrui | MPO,WA,~step5_old_vmap_guard | - | - | 104 | - |
| 77 | L3 | `tests/test_switch_check.py` | py | Kamrui | core; WA,REG | - | `E2E_SELFTEST_DIR=@OUT@/fixtures/switch_check_run` | <3 | - |
| 78 | L3 | `tests/test_todo_landing_check.py` | py | Kamrui | TODO | - | - | 11 | - |
| 79 | L3 | `tests/test_walk_forward_gate_apply.py` | py | Kamrui | MPO,WA,REC,TYP | - | `U3_TEST_TMP=@TD@` | 41 | - |
| 80 | L3 | `tests/test_watcher_applied_record.py` | py | Kamrui | MPO,WA,REC,TYP,MAN,~watcher_applied_record | - | - | 48 | - |
| 81 | L3 | `tests/test_watcher_dispatch_nollm_notify.py` | py | Kamrui | core; WA | - | - | <3 | - |
| 82 | L3 | `tests/test_watcher_retries_zero_r18.py` | py | Kamrui | core; WA | - | - | <3 | - |
| 83 | L3 | `tests/test_why_report_auto.py` | sc | Kamrui | WA,MAN,~why_report_flags | `--out @NEW@/data/proof_b119/why_auto` | - | 49 | - |
| 84 | L4 | `tests/test_s463a_b119_attack.py` | py | Kamrui | MPO,REG,MAN,~b119_compare_k_folds,~s453a_b119_attack | - | - | <3 | - |
| 85 | L4 | `tests/test_s477a_b119_attack.py` | py | Kamrui | MPO,WA,REC,TYP,MAN,~watcher_applied_record,~s468a_b119_attack | - | - | 10 | - |
| 86 | L4 | `tests/attack2_item7/test_gate_core.py` | py | Kamrui | WA | - | - | <3 | - |
| 87 | L4 | `tests/attack_s433a/test_s433a_f2_attack.py` | py | Kamrui | WA | - | - | <3 | - |
| 88 | L4 | `tests/test_1b_step6_nn_refusal.py` | sc | Kamrui | WA | `--out @ST@/s6nn` | - | 20 | red in the B150 proof in both trees (`S6NN.cli_exit_codes`), green in the B35 proof |
| 89 | L4 | `tests/test_attack_s488a_b143_b144.py` | py | Kamrui | WA | - | - | <3 | - |
| 90 | L4 | `tests/test_b149_attack_s472a.py` | py | Kamrui | MPO **ADDED** | - | - | 5 | - |
| 91 | L4 | `tests/test_b150_fix_s512a.py` | py | Kamrui | MPO,~ch14_diag_land_defaults **ADDED** | - | - | 73 | - |
| 92 | L4 | `tests/test_b150_r2c_s481a.py` | py | Kamrui | MPO,TYP,REG **ADDED** | - | - | 43 | - |
| 93 | L4 | `tests/test_b150_r3_attack_s496a.py` | py | Kamrui | MPO,~ch14_diag_land_defaults **ADDED** | - | - | 11 | - |
| 94 | L4 | `tests/test_b150_trainer_fill_fixed_numbers.py` | py | Kamrui | MPO **ADDED** | - | - | 3 | - |
| 95 | L4 | `tests/test_b35_attack_s566a.py` | py | Kamrui | WA,REC **ADDED** | - | - | <3 | - |
| 96 | L4 | `tests/test_b94_held_sidecar.py` | py | Kamrui | WA,MAN | - | - | 8 | - |
| 97 | L4 | `tests/test_b94_pair_restore.py` | py | Kamrui | MPO | - | - | <3 | - |
| 98 | L4 | `tests/test_e2e_vote_harness.py` | sc | Kamrui | MPO | `--out-root @NEW@/data/proof_b119/e2e_vote` | - | 138 | - |
| 99 | L4 | `tests/test_pwc_backup_stage3.py` | sc | Kamrui | WA | - | - | <3 | red on main (B161 BASE) |
| 100 | L4 | `tests/test_r22_nn_final_fit_settings.py` | py | Kamrui | MPO | - | - | 28 | - |
| 101 | L4 | `tests/test_registry_repair.py` | py | Kamrui | core; REG | - | - | <3 | - |
| 102 | L4 | `tests/test_s115_study_reuse.py` | py | Kamrui | MPO | - | `PYTHONPATH=@NEW@/tests` | 127 | - |
| 103 | L4 | `tests/test_s172_resolved_execution_set.py` | sc | Kamrui | WA | - | - | <3 | red in the B35 proof: host name (s548a: 21 in BASE and NEW) |
| 104 | L4 | `tests/test_s172_staging_backpressure.py` | sc | Kamrui | WA | - | - | 56 | - |
| 105 | L4 | `tests/test_seed_domain_cursor_amendment.py` | sc | Kamrui | WA | - | - | 7 | red on main (B161 BASE) |
| 106 | L4 | `tests/test_selfplay_nn.py` | py | Kamrui | MPO | - | - | 546 | - |
| 107 | L4 | `tests/test_step1_random_screen.py` | sc | Kamrui | WA | - | - | 341 | - |
| 108 | L4 | `tests/test_switch_check_units.py` | py | Kamrui | REG | - | - | <3 | - |
| 109 | L4 | `tests/test_walk_forward_gate_loop_hook.py` | py | Kamrui | WA,REC | - | `U3_TEST_TMP=@TD@` | 38 | - |
| 110 | L4 | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | py | Kamrui | WA,MAN,~why_report_flags | - | - | <3 | - |
| 111 | L4 | `tests/test_watcher_safety_repairs.py` | sc | Kamrui | WA | - | - | <3 | - |
| 112 | L4 | `tests/test_hash_policy_b1_b6.py` | py | Kamrui | MPO | - | - | 191 | red on main: ENC (B150 record, B161 BASE). Last in its lane: it leaves FIFO files under `logs/` |
| 113 | S | `tests/test_ch14_diag_land_defaults.py` | sc | Kamrui | MPO,~ch14_diag_land_defaults,~b119_compare_k_folds | `--out @NEW@/data/proof_b119/ld_single --part single` | - | 547 | runs, both parts: Step 5 changes |
| 114 | S | `tests/test_ch14_diag_land_defaults.py` | sc | Kamrui | MPO,~ch14_diag_land_defaults,~b119_compare_k_folds | `--out @NEW@/data/proof_b119/ld_compare --part compare` | - | 354 | runs, both parts: Step 5 changes |
| 115 | S | `tests/test_ch14_diag_wave1.py` | py | Kamrui | MPO | - | - | 28 | - |
| 116 | S | `tests/test_ch14_diag_wave2.py` | py | Kamrui | MPO | - | - | 6 | - |
| 117 | S | `tests/test_ll6_inference_bundle.py` | sc | Kamrui | MPO | `--out @NEW@/data/proof_b119/ll6` | - | 145 | - |
| 118 | S | `tests/test_ll8_attribution_cycle.py` | sc | Kamrui | MPO | `--out @NEW@/data/proof_b119/ll8` | - | 90 | - |
| 119 | S | `tests/test_ll_feature_settings.py` | sc | Kamrui | MPO | `--out @NEW@/data/proof_b119/llfs` | - | 41 | 50/51 on the Kamrui (run H dataset absent), 51/51 on VM101 (B150 record) |
| 120 | S | `tests/test_r22_catboost_final_fit_settings.py` | py | Kamrui | MPO | - | - | 81 | - |
| 121 | S | `tests/test_r22_lightgbm_final_fit_settings.py` | py | Kamrui | MPO | - | - | 411 | - |
| 122 | S | `tests/test_step6_open_items_h2_s5_a6.py` | py | Kamrui | TODO | - | - | 89 | - |
| 123 | V | `tests/test_loop_entry_replay.py` | py | VM101 | WA | - | `LOOP_TEST_DIR=@ST@/lt` | <3 | red on main: E09, E28 on VM101. Fresh clone, first |
| 124 | V | `tests/test_loop_wiring.py` | py | VM101 | WA | - | `LOOP_TEST_DIR=@ST@/lt GRADING_SELFTEST_DIR=@ST@/gl` | <3 | 10 passed on VM101. Fresh clone, second |
| 125 | V | `tests/test_gate12_cleantree_admission.py` | sc | VM101 | WA | - | - | <3 | reads `~/gate12_attempt3_20260810_200824/`, not on the Kamrui |
| 126 | V | `tests/test_item4_step2_reach.py` | sc | VM101 | MPO | `--out @NEW@/logs/proof_b119/item4_reach` | - | <3 | red on main: 78/80 (`G1.step5_off_log_identical` and one more); needs `~/skipsw_run_thr3030` |
| 127 | V | `tests/test_step23_auto_proof.py` | py | VM101 | core; WA | - | - | <3 | 21 passed on VM101; 13 red on the Kamrui (host name) |

## Not run

- `test_s95_gpu_detection.py`: GPU detection. `test_subprocess_isolation_gpu.py`: starts CUDA children, collects nothing.
- Run 4 live, capture and pre-launch scripts (table below): they need the rigs or a live run's files.

## Against the old list (133 lines, base `ffdec6d`)

**Added (13):** `tests/test_b149_attack_s472a.py`, `tests/test_b149_long_int_guard.py`, `tests/test_b150_attack_s518a.py`, `tests/test_b150_fill_module_pin.py`, `tests/test_b150_fix_s512a.py`, `tests/test_b150_nn_nan_fill.py`, `tests/test_b150_r2c_s481a.py`, `tests/test_b150_r3_attack_s496a.py`, `tests/test_b150_r3b_s499a.py`, `tests/test_b150_trainer_fill_fixed_numbers.py`, `tests/test_b35_attack_s566a.py`, `tests/test_b35_step2_pin_default.py`, `tests/test_step1_b123_d4_s409a_lock.py`. They came with B149, B150, B166 and B35.

**Left (17):**

| File | Why |
|---|---|
| `tests/bench_switch_mutants.py` | mutant runner, not a test file; the B35 and B150 lists leave it out too |
| `tests/capture_run4_clean_control.py` | Run 4 live script, capture or fixture; not run |
| `tests/capture_run4_search_control.py` | Run 4 live script, capture or fixture; not run |
| `tests/ch14_wave1_mutants.py` | mutant runner, not a test file; the B35 and B150 lists leave it out too |
| `tests/ch14_wave2_mutants.py` | mutant runner, not a test file; the B35 and B150 lists leave it out too |
| `tests/fixtures/l5_fresh_process_probe.py` | Run 4 live script, capture or fixture; not run |
| `tests/fixtures/loop_replay/loop_harness.py` | helper or fixture, loaded by listed files |
| `tests/fixtures/loop_replay/observer/sitecustomize.py` | helper or fixture, loaded by listed files |
| `tests/fixtures/run4_launch.sh` | Run 4 live script, capture or fixture; not run |
| `tests/fixtures/run4_pin_harness.py` | Run 4 live script, capture or fixture; not run |
| `tests/fixtures/run4_search_fixture.py` | Run 4 live script, capture or fixture; not run |
| `tests/mutate_e2e_grader.py` | mutant runner, not a test file; the B35 and B150 lists leave it out too |
| `tests/run4_prelaunch_provenance_check.py` | Run 4 live script, capture or fixture; not run |
| `tests/s109b_watcher_fixes_mutants.py` | mutant runner, not a test file; the B35 and B150 lists leave it out too |
| `tests/s109h_dispatch_nollm_notify_mutants.py` | mutant runner, not a test file; the B35 and B150 lists leave it out too |
| `tests/s115_step5_tree.py` | helper or fixture, loaded by listed files |
| `tests/why_flags_mutants.py` | mutant runner, not a test file; the B35 and B150 lists leave it out too |

The two GPU scripts were `owner` lines in the old list and are not run here either. `test_gate12_gpu_gate.py` and `test_gate12_cleantree_admission.py` were `owner` lines; they run here, as in the B35 list.
