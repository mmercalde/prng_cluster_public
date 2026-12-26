# M1 item 26 landing: targeted proof list (written by the TFM lead by script, 2026-12-25; brought up to l177a by s851a)

Base: main `ee19d38` (item 59 is on it), or the head at the landing; NEW = that plus `package_i26_land.diff`, `todo_edit.diff` and the documents. No relay test file was opened.

- **A**: every test file that imports or names a changed path, and the mutant runners among them. **B**: `docs/PROOF_CORE_LIST.md`. **C**: files that read the to-do list. **D**: files that reach a changed program through another one, and the practice loop.
- Form by reading: `def test_` is pytest. git = calls of git in the file (needs a clone with history). One form for each file.
- `tests/test_ll6_inference_bundle.py` and `tests/test_ll8_attribution_cycle.py`: alone and last. `tests/test_ch14_diag_land_defaults.py`: alone, 8 GB, both parts.
- Not run plainly: `tests/test_preflight_cleanup_r1_fixes.py`, the two test files of the relays, `tests/test_ll_feature_settings.py`, `scripts/diagnostics/e2e_walk_forward_selftest.py`.
- No line needs a GPU but the one case of `tests/test_retrain_swap.py`.
- **After l186a (2026-12-25, 3:48 PM):** only `agents/retrain_check.py` and `tests/test_retrain_histories.py` differ from the set that SER8's proof of 3:05 PM ran. Among the tests only line 1 names that program; WATCHER reaches it through `agents/watcher_dispatch.py` and `agents/watcher_trigger_approval.py`. Results marked l186a are on exactly the two new files; run lines 1 to 4 and 106 again on the landing base.
- **After l223a (2026-12-25), on `c6ed5ce`:** again only `agents/retrain_check.py` (one function) and `tests/test_retrain_histories.py` differ. Results marked l223a are on exactly the two new files; run lines 1 to 4 and 106 again on the landing base. Line 1 now takes about 80 s.
- **Results marked l177a** are from the 12 package files with the same sums as in this set (`landing_paths.txt`), on `0d4f19c` with the card fix and item 59. They do not stand in for the proof on the landing base.
- **Line 6 is still valid:** l177a does not touch `meta_prediction_optimizer_anti_overfit.py` (sum `4d34c320...` before and after) or any other file of Step 5. It changes `agents/retrain_swap.py`, which Step 5 loads for the recipe, but only `ReplayFrame`, `freeze_frame` and `compare_pools`; `PROGRAMS`, `recipe_of` and `recipe_of_run`, all that Step 5 uses of it, are the same text.
- Looked up again by name on this tree: one file was missing, line 108. Helpers that name a changed path and run only through their parents: `tests/s115_step5_tree.py`, `tests/fixtures/loop_replay/loop_harness.py`, `tests/fixtures/loop_replay/observer/sitecustomize.py`.

| # | Group | File | Form | Machine | git | Last result | Notes |
|---|---|---|---|---|---|---|---|
| 1 | A | `tests/test_retrain_histories.py` | pytest | SER8 or VM101 | 0 | 240 passed (l223a) | needed first |
| 2 | A | `tests/test_retrain_swap.py` | pytest | SER8 or VM101 | 0 | 64 passed with cupy kept out (l223a) | needed first; with cupy and no NVIDIA driver `test_step6_loads_cpu_fixture[None]` is red, with and without l177a |
| 3 | A | `tests/test_watcher_trigger_approval.py` | pytest | SER8 or VM101 | 0 | 248 passed (l186a) | needed first |
| 4 | A | `tests/test_why_report_flags.py` | pytest | SER8 or VM101 | 7 | 32 passed (l223a) | needed first |
| 5 | A | `tests/test_watcher_safety_repairs.py` | script | SER8 or VM101 | 1 | 21 of 21 (l177a) | needed first |
| 6 | A | `tests/test_ch14_diag_land_defaults.py` | script | VM101 only | 8 | both parts green, 117 of 117 and 36 of 36 (lead, 2026-12-25, 1:30 to 1:56 PM) | run before l177a, still valid, see above |
| 7 | A | `test_phase_8_soak.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 8 | A | `test_s95_gpu_detection.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 9 | A | `test_subprocess_isolation_gpu.py` | script | SER8 or VM101 | 0 | not run with item 26 |  |
| 10 | A | `tests/attack_s331a/test_attack_s331a_b136.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 11 | A | `tests/bench_switch_mutants.py` | script | SER8 or VM101 | 0 | not run with item 26 |  |
| 12 | A | `tests/ch14_wave1_mutants.py` | script | SER8 or VM101 | 0 | not run with item 26 |  |
| 13 | A | `tests/ch14_wave2_mutants.py` | script | SER8 or VM101 | 0 | not run with item 26 | red on main too (item 59, SER8) |
| 14 | A | `tests/s109b_watcher_fixes_mutants.py` | script | SER8 or VM101 | 0 | not run with item 26 |  |
| 15 | A | `tests/s109h_dispatch_nollm_notify_mutants.py` | script | SER8 or VM101 | 0 | not run with item 26 |  |
| 16 | A | `tests/test_attack_s451a_b143_b144.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 17 | A | `tests/test_attack_s467a_b143_b144.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 18 | A | `tests/test_attack_s478a_b143_b144.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 19 | A | `tests/test_b119_compare_k_folds.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 20 | A | `tests/test_b136_step5_all_families_failed.py` | pytest | SER8 or VM101 | 2 | not run with item 26 |  |
| 21 | A | `tests/test_b149_attack_s472a.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 22 | A | `tests/test_b149_long_int_guard.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 23 | A | `tests/test_b150_attack_s518a.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 24 | A | `tests/test_b150_fill_module_pin.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 25 | A | `tests/test_b150_fix_s512a.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 26 | A | `tests/test_b150_nn_nan_fill.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 27 | A | `tests/test_b150_r2c_s481a.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 28 | A | `tests/test_b150_r3_attack_s496a.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 29 | A | `tests/test_b150_r3b_s499a.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 30 | A | `tests/test_b150_trainer_fill_fixed_numbers.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 31 | A | `tests/test_b196_compare_test_holdout.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 32 | A | `tests/test_b94_compare_failure_paths.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 33 | A | `tests/test_b94_pair_restore.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 34 | A | `tests/test_benching_switch.py` | pytest | SER8 or VM101 | 6 | not run with item 26 |  |
| 35 | A | `tests/test_c13_audit_result_g.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 36 | A | `tests/test_c13_lineage_ll13.py` | pytest | SER8 or VM101 | 3 | not run with item 26 |  |
| 37 | A | `tests/test_ch14_diag_wave1.py` | pytest | SER8 or VM101 | 3 | not run with item 26 |  |
| 38 | A | `tests/test_ch14_diag_wave2.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 39 | A | `tests/test_e2e_vote_harness.py` | script | SER8 or VM101 | 1 | not run with item 26 |  |
| 40 | A | `tests/test_flag_model_binding.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 41 | A | `tests/test_g2_grade_scope_fix.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 42 | A | `tests/test_grading_code_gates.py` | script | SER8 or VM101 | 2 | not run with item 26 |  |
| 43 | A | `tests/test_grading_link.py` | pytest | VM101 only | 2 | not run with item 26 | red on main too (item 59, SER8) |
| 44 | A | `tests/test_hash_fields_b7_b9_b10_b11.py` | script | SER8 or VM101 | 2 | not run with item 26 | red on main too (item 59, SER8) |
| 45 | A | `tests/test_hash_policy_b1_b6.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 46 | A | `tests/test_item41_watcher_step2_argv.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 47 | A | `tests/test_item4_step2_reach.py` | script | SER8 or VM101 | 3 | not run with item 26 |  |
| 48 | A | `tests/test_item4b_input_binding.py` | script | SER8 or VM101 | 3 | not run with item 26 |  |
| 49 | A | `tests/test_item4c_history_binding.py` | script | SER8 or VM101 | 4 | not run with item 26 |  |
| 50 | A | `tests/test_ll6_inference_bundle.py` | script | VM101 only | 5 | not run with item 26 |  |
| 51 | A | `tests/test_ll8_attribution_cycle.py` | script | VM101 only | 4 | not run with item 26 |  |
| 52 | A | `tests/test_outcome_known_k125.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 53 | A | `tests/test_practice_streams.py` | pytest | SER8 or VM101 | 3 | not run with item 26 |  |
| 54 | A | `tests/test_proof_select.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 55 | A | `tests/test_r16_holdout_window.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 56 | A | `tests/test_r19_score_carryover.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 57 | A | `tests/test_r22_catboost_final_fit_settings.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 58 | A | `tests/test_r22_lightgbm_final_fit_settings.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 59 | A | `tests/test_r22_nn_final_fit_settings.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 60 | A | `tests/test_registry_diaglevel.py` | script | SER8 or VM101 | 0 | not run with item 26 |  |
| 61 | A | `tests/test_registry_ll_register.py` | pytest | SER8 or VM101 | 2 | not run with item 26 | red on main too (item 59, SER8) |
| 62 | A | `tests/test_s115_step5_split_seed.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 63 | A | `tests/test_s115_study_reuse.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 64 | A | `tests/test_s172_run4_routing_patch.py` | script | SER8 or VM101 | 1 | not run with item 26 | red on main too (item 59, SER8); names the home tree |
| 65 | A | `tests/test_s453a_b119_attack.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 66 | A | `tests/test_s463a_b119_attack.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 67 | A | `tests/test_s468a_b119_attack.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 68 | A | `tests/test_s477a_b119_attack.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 69 | A | `tests/test_s484a_b119_attack.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 70 | A | `tests/test_selfplay_nn.py` | pytest | SER8 or VM101 | 5 | not run with item 26 |  |
| 71 | A | `tests/test_step0_switches_item6c.py` | script | SER8 or VM101 | 2 | not run with item 26 |  |
| 72 | A | `tests/test_step5_old_vmap_guard.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 73 | A | `tests/test_switch_check.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 74 | A | `tests/test_walk_forward_gate_apply.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 75 | A | `tests/test_walk_forward_gate_blind.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 76 | A | `tests/test_watcher_applied_record.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 77 | A | `tests/test_watcher_b109_loopback.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 78 | A | `tests/test_watcher_b109_round_a.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 79 | A | `tests/test_watcher_b143_b144.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 80 | A | `tests/test_watcher_b143_b144_proposal.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 81 | A | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 82 | A | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 83 | A | `tests/test_watcher_followup_repairs.py` | script | SER8 or VM101 | 1 | not run with item 26 |  |
| 84 | A | `tests/test_watcher_halt_persistence.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 85 | A | `tests/test_watcher_loop_lane_a.py` | script | SER8 or VM101 | 1 | not run with item 26 |  |
| 86 | A | `tests/test_watcher_retries_zero_r18.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 87 | A | `tests/test_why_report_auto.py` | script | SER8 or VM101 | 5 | not run with item 26 |  |
| 88 | A | `tests/test_why_report_runner.py` | script | SER8 or VM101 | 1 | not run with item 26 |  |
| 89 | B | `scripts/todo_landing_check.py` | script | SER8 or VM101 | 1 | not run with item 26 |  |
| 90 | B | `tests/test_registry_repair.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 91 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 92 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 93 | B | `tests/test_b107_trial_end_flush.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 94 | B | `tests/test_step23_auto_proof.py` | pytest | VM101 only | 1 | not run with item 26 |  |
| 95 | B | `tests/test_walk_forward_gate_core.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 96 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 97 | C | `tests/test_proof_select_measured.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 98 | C | `tests/test_s81b_stale_chunk_off.py` | script | SER8 or VM101 | 2 | not run with item 26 |  |
| 99 | C | `tests/test_selfplay_trend_record.py` | script | SER8 or VM101 | 1 | not run with item 26 |  |
| 100 | C | `tests/test_step3_stale_chunk_repro.py` | script | SER8 or VM101 | 2 | not run with item 26 | names the home tree |
| 101 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 102 | C | `tests/test_todo_landing_check.py` | pytest | SER8 or VM101 | 2 | not run with item 26 |  |
| 103 | D | `tests/test_walk_forward_gate_attack_apply.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 104 | D | `tests/test_walk_forward_gate_e2e.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 105 | D | `tests/test_walk_forward_gate_owner_s104a.py` | pytest | SER8 or VM101 | 0 | not run with item 26 |  |
| 106 | D | `tests/test_practice_loop_item54.py` | pytest | SER8 or VM101 | 1 | 46 passed, in two parts (l223a); with `package_join_land` and `package_i27_land` on it the 18 retrain tests too | needs `tests` on `PYTHONPATH`; its helper's work folder is set with `WL_SELFTEST_DIR` |
| 107 | D | `tests/test_item54_inputs.py` | pytest | SER8 or VM101 | 1 | not run with item 26 |  |
| 108 | A | `tests/why_flags_mutants.py` | script | SER8 or VM101 | 2 | not run with item 26 | added by s851a: a mutant runner that starts `tests/test_why_report_flags.py` again and again; write its `--out` into scratch |
