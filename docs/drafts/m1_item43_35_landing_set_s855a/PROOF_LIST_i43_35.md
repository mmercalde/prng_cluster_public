# M1 items 43 and 35: targeted proof list (s855a)

Tree: main with items 26, the join, 27, 19 and 4, plus `package_i43_35_land.diff`, the to-do edit and the documents. **140 lines.** l221a ran lines 1 to 6 on the last package; l210a ran 89, 110 and 112 on the one before; the proof is the finisher's. One form for each file, NEW only; reds are compared with the BASE cache of the landing base.

**If others land first, make the list again on that base.** Behind the six others these files come in too: `tests/test_chapter13_storage_errors.py`, `tests/test_retrain_swap.py`.

## How the list was made

- **A** (130): every `tests/**/test_*.py`, and the five mutant runners, that name a changed path. For `window_optimizer.py` the names `window_optimizer_bayesian`, `_integration`, `_context` and `_results` do not count.
- **B** (14): `docs/PROOF_CORE_LIST.md`. **C**: files that name the to-do list or its check. **P**: test files of the package.
- **Form and machine** are those of item 59's list on main, where it has the file. For the 34 others they come from reading the file as text; check them with the first run.
- `land_defaults` is not run: neither Step 5 nor the landing path changes.

## Machines

- **`tests/test_discovery_boundary.py` runs only on VM101.** It needs more than 4 GB.
- **Not run now**, by the owner's direction of 12-25: `tests/test_watcher_halt_persistence.py` and `tests/test_watcher_rig_power_m47.py`. The second is not on this main.
- "any": VM101, the Kamrui (`MemoryMax=4G`, no swap, at most five jobs, 8 GB available at the start) or SER8 (`~/tfm_proofs/`, `capjob.sh`, 6 GB, two jobs). No GPU: `CUDA_VISIBLE_DEVICES=`.
- Files that need git history run in a clone, not in an archive tree.
- **Needed first:** the 14 lines marked "first". They hold the package's own tests and the place of the refit; a red there stops the rest.
- Known reds on main: `docs/drafts/m1_item59_landing_set_s820a/PROOF_RECORD.md`.

| # | Order | Group | File | Form | Machine | Note |
|---|---|---|---|---|---|---|
| 1 | **first** | A+P | `tests/test_b175_step1_child_manifest.py` | pytest | any | changed by l221a; 138 passed (l221a); now also imports `tests/test_watcher_b109_round_b.py`; not on item 59's list: form by reading; in the package |
| 2 | **first** | A+B+P | `tests/test_why_report_flags.py` | pytest | any | record brought to l221a's change; 32 passed (l221a); needs git history; in the package |
| 3 | **first** | A+P | `tests/test_watcher_b109_round_b.py` | pytest | any | 232 passed (l221a); not on item 59's list: form by reading; in the package |
| 4 | **first** | A+P | `tests/test_watcher_b109_loopback.py` | pytest | any | 219 passed in one part, 210 MB (l221a); in the package |
| 5 | **first** | A+P | `tests/test_watcher_b109_round_a.py` | pytest | any | 139 passed (l221a); in the package |
| 6 | **first** | A+P | `tests/test_attack_s467a_b143_b144.py` | pytest | any | 26 passed (l221a); needs git history; in the package |
| 7 | **first** | A | `tests/test_retrain_histories.py` | pytest | any | item 59's poll route, the place of the refit |
| 8 | **first** | A | `tests/test_watcher_trigger_approval.py` | pytest | any | the same place |
| 9 | **first** | A | `tests/test_watcher_safety_repairs.py` | script | any | in a clone only: with the switch on it makes `prng_analysis.db` in the folder it runs in |
| 10 | **first** | A | `tests/test_item54_inputs.py` | pytest | any | not on item 59's list: form by reading |
| 11 | **first** | A | `tests/test_practice_loop_item54.py` | pytest | any | not on item 59's list: form by reading |
| 12 | **first** | A+P | `tests/test_discovery_boundary.py` | script | **VM101 only** | needs more than 4 GB; never run to its end with the package; in the package |
| 13 |  | B | `scripts/todo_landing_check.py` | script, `--base <base> --include-untracked` | any |  |
| 14 |  | A | `tests/attack2_item7/test_gate_core.py` | pytest | any |  |
| 15 |  | A | `tests/attack2_item7/test_res_leak.py` | pytest | any | not on item 59's list: form by reading; names the main tree, 1 lines: read them first |
| 16 |  | A | `tests/attack_s299a/test_s299a_attacks.py` | pytest | any |  |
| 17 |  | A | `tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py` | pytest | any |  |
| 18 |  | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest | any |  |
| 19 |  | A | `tests/attack_s404a/test_attack_s404a.py` | pytest | any |  |
| 20 |  | A | `tests/attack_s418a/test_s418a_p1_runs.py` | pytest | any | not on item 59's list: form by reading |
| 21 |  | A | `tests/attack_s433a/test_s433a_f2_attack.py` | pytest | any |  |
| 22 |  | A | `tests/attack_s438a/test_attack_s438a.py` | pytest | any |  |
| 23 |  | A | `tests/ch14_wave2_mutants.py` | script | any |  |
| 24 |  | A | `tests/mutate_e2e_grader.py` | script | any |  |
| 25 |  | A | `tests/s109b_watcher_fixes_mutants.py` | script | any |  |
| 26 |  | A | `tests/s109h_dispatch_nollm_notify_mutants.py` | script | any |  |
| 27 |  | A | `tests/test_1b_step6_nn_refusal.py` | script | any |  |
| 28 |  | A | `tests/test_attack_s451a_b143_b144.py` | pytest | any |  |
| 29 |  | A | `tests/test_attack_s478a_b143_b144.py` | pytest | any |  |
| 30 |  | A | `tests/test_attack_s488a_b143_b144.py` | pytest | any |  |
| 31 |  | A+B | `tests/test_b106_finalizer_alias_guard.py` | pytest | any |  |
| 32 |  | A+B | `tests/test_b107_trial_end_flush.py` | pytest | any |  |
| 33 |  | A | `tests/test_b120_default_obj_scratch.py` | pytest | VM101 | names CuPy or Optuna; not on item 59's list: form by reading |
| 34 |  | A+C | `tests/test_b136_step5_all_families_failed.py` | pytest | any |  |
| 35 |  | A | `tests/test_b137_dead_rig.py` | pytest | any | names the main tree, 4 lines: read them first |
| 36 |  | A | `tests/test_b137_fix_r2.py` | pytest | any |  |
| 37 |  | A | `tests/test_b160_step1_run_identity.py` | pytest | any |  |
| 38 |  | A | `tests/test_b35_attack_s566a.py` | pytest | any |  |
| 39 |  | A | `tests/test_b35_step2_pin_default.py` | pytest | any |  |
| 40 |  | B | `tests/test_b39_s149_no_alias_write.py` | pytest | any |  |
| 41 |  | A | `tests/test_b94_held_sidecar.py` | pytest | any |  |
| 42 |  | A+B | `tests/test_benching_switch.py` | pytest | any |  |
| 43 |  | A | `tests/test_c13_audit_result_g.py` | pytest | any |  |
| 44 |  | A | `tests/test_c13_lineage_ll13.py` | pytest | any |  |
| 45 |  | A | `tests/test_ch14_diag_land_defaults.py` | script | any |  |
| 46 |  | A | `tests/test_ch14_diag_wave1.py` | pytest | any |  |
| 47 |  | A | `tests/test_ch14_diag_wave2.py` | pytest | any |  |
| 48 |  | A | `tests/test_chapter1_p0_corrections.py` | script | any | not on item 59's list: form by reading |
| 49 |  | A | `tests/test_dataset_histories.py` | pytest | any | not on item 59's list: form by reading |
| 50 |  | A | `tests/test_extract_miner_bundle.py` | script | any | not on item 59's list: form by reading |
| 51 |  | A | `tests/test_extract_pwc_bundle.py` | script | any | not on item 59's list: form by reading |
| 52 |  | A | `tests/test_f2_r1_beside_pointer.py` | pytest | any |  |
| 53 |  | A | `tests/test_flag_model_binding.py` | pytest | any |  |
| 54 |  | A | `tests/test_g2_grade_scope_fix.py` | pytest | any |  |
| 55 |  | A | `tests/test_gate12_cleantree_admission.py` | script | VM101 only |  |
| 56 |  | A | `tests/test_gate12_gpu_gate.py` | script | VM101 only |  |
| 57 |  | A | `tests/test_gate_prod_shape_scoping.py` | script | any | not on item 59's list: form by reading |
| 58 |  | A | `tests/test_gate_reservation.py` | pytest | VM101 | names CuPy or Optuna; not on item 59's list: form by reading |
| 59 |  | A | `tests/test_hash_fields_b7_b9_b10_b11.py` | script | VM101 only |  |
| 60 |  | A | `tests/test_hash_policy_b1_b6.py` | pytest | VM101 | names CuPy or Optuna; not on item 59's list: form by reading |
| 61 |  | A | `tests/test_item41_watcher_step2_argv.py` | pytest | any |  |
| 62 |  | A | `tests/test_item4c_history_binding.py` | script | VM101 | names CuPy or Optuna; not on item 59's list: form by reading |
| 63 |  | A | `tests/test_item50a_step6_same_bytes.py` | pytest | any | not on item 59's list: form by reading |
| 64 |  | A | `tests/test_ll8_attribution_cycle.py` | script | VM101 only |  |
| 65 |  | A | `tests/test_loop_entry_replay.py` | pytest | VM101 only |  |
| 66 |  | A | `tests/test_loop_wiring.py` | pytest | VM101 only |  |
| 67 |  | A | `tests/test_miner_skip_switch.py` | script | any |  |
| 68 |  | A | `tests/test_owner_land.py` | script | any |  |
| 69 |  | A | `tests/test_owner_land_cwd_guard.py` | pytest | any |  |
| 70 |  | A | `tests/test_practice_streams.py` | pytest | any | not on item 59's list: form by reading |
| 71 |  | A | `tests/test_preflight_cleanup_r1_fixes.py` | script | any | not on item 59's list: form by reading |
| 72 |  | A+C | `tests/test_proof_select.py` | pytest | any |  |
| 73 |  | C | `tests/test_proof_select_measured.py` | pytest | any |  |
| 74 |  | A | `tests/test_pwc_backup_stage3.py` | script | VM101 only |  |
| 75 |  | A | `tests/test_pwc_backup_step1.py` | script | any | not on item 59's list: form by reading |
| 76 |  | B | `tests/test_r19_score_carryover.py` | pytest | any |  |
| 77 |  | A+B | `tests/test_registry_ll_register.py` | pytest | any |  |
| 78 |  | A+B | `tests/test_registry_repair.py` | pytest | any |  |
| 79 |  | A | `tests/test_s172_admission_binding.py` | script | any |  |
| 80 |  | A | `tests/test_s172_d6_2_checkpoint_reconciliation.py` | script | any |  |
| 81 |  | A | `tests/test_s172_d6_liveness_gate.py` | script | VM101 only |  |
| 82 |  | A | `tests/test_s172_miner_seed_start.py` | script | any | not on item 59's list: form by reading |
| 83 |  | A | `tests/test_s172_phase1_scaffolding.py` | script | any | not on item 59's list: form by reading |
| 84 |  | A | `tests/test_s172_phase4_coordinator.py` | script | any |  |
| 85 |  | A | `tests/test_s172_phase5_d3_25_candidate_ingress.py` | script | any | not on item 59's list: form by reading |
| 86 |  | A | `tests/test_s172_phase5_d6_production_adapter.py` | script | any | not on item 59's list: form by reading |
| 87 |  | A | `tests/test_s172_phase6_p05_dataset_authority.py` | script | VM101 only |  |
| 88 |  | A | `tests/test_s172_resolved_execution_set.py` | script | VM101 only |  |
| 89 | **first** | A+P | `tests/test_s172_run4_routing_patch.py` | script | any | **changed by l210a**; 25 of 26, the same one open as on main (`G-UNPINNED-IDENTICAL`); its main-tree path is only compared as text; in the package |
| 90 |  | A | `tests/test_s172_small_repairs_part3.py` | script | any | not on item 59's list: form by reading |
| 91 |  | A | `tests/test_s172_staging_backpressure.py` | script | any |  |
| 92 |  | A | `tests/test_s172_staging_partb.py` | script | any |  |
| 93 |  | A | `tests/test_s172_threshold_propagation.py` | script | VM101 | names CuPy or Optuna; not on item 59's list: form by reading |
| 94 |  | A | `tests/test_s295a_lock_and_trap.py` | pytest | any |  |
| 95 |  | A | `tests/test_s453a_b119_attack.py` | pytest | any |  |
| 96 |  | A | `tests/test_s477a_b119_attack.py` | pytest | any |  |
| 97 |  | C | `tests/test_s81b_stale_chunk_off.py` | script | any |  |
| 98 |  | A | `tests/test_seed_domain_cursor_amendment.py` | script | VM101 only |  |
| 99 |  | C | `tests/test_selfplay_trend_record.py` | script | any |  |
| 100 |  | A | `tests/test_stage4_miner_launch.py` | script | any | not on item 59's list: form by reading |
| 101 |  | A | `tests/test_stage_release_k3.py` | pytest | any | not on item 59's list: form by reading |
| 102 |  | A | `tests/test_step0_switches_item6c.py` | script | any |  |
| 103 |  | A | `tests/test_step0_trse_repair.py` | script | VM101 only | names the main tree, 1 lines: read them first |
| 104 |  | A | `tests/test_step1_b123_d4_s409a_lock.py` | pytest | any |  |
| 105 |  | A | `tests/test_step1_b123_published_trial_config.py` | pytest | VM101 only |  |
| 106 |  | A | `tests/test_step1_b123_s363a_round.py` | pytest | any | not on item 59's list: form by reading |
| 107 |  | A | `tests/test_step1_b123_s367a_round.py` | pytest | any | not on item 59's list: form by reading |
| 108 |  | A | `tests/test_step1_bayes_storage_path.py` | script | VM101 | names CuPy or Optuna; not on item 59's list: form by reading; names the main tree, 4 lines: read them first |
| 109 |  | A | `tests/test_step1_credit_wal.py` | script | any | not on item 59's list: form by reading |
| 110 | **first** | A+P | `tests/test_step1_random_screen.py` | script | any | **changed by l210a**; green, 24 gates and 76 planted faults, about 7 minutes with two threads; its main-tree path is swapped for its own folder; in the package |
| 111 |  | A | `tests/test_step1_screen.py` | script | VM101 | names CuPy or Optuna; not on item 59's list: form by reading |
| 112 |  | A | `tests/test_step1_search_record_stage1.py` | script | VM101 only | not changed; red without a published dataset in the tree (5 of 46), the same with and without the package; with a made-up one 46 of 46 and 45 of 45 (l210a) |
| 113 |  | A+B | `tests/test_step23_auto_proof.py` | pytest | VM101 only |  |
| 114 |  | A | `tests/test_step23_runtree_endpoints_build.py` | pytest | any | names the main tree, 1 lines: read them first |
| 115 |  | A | `tests/test_step2_recheck_inputs_s109f.py` | script | any |  |
| 116 |  | A | `tests/test_step3_history_guard.py` | pytest | any |  |
| 117 |  | C | `tests/test_step3_stale_chunk_repro.py` | script | any | names the main tree, 3 lines: read them first |
| 118 |  | A | `tests/test_step5_old_vmap_guard.py` | pytest | any |  |
| 119 |  | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | any |  |
| 120 |  | A+B | `tests/test_switch_check.py` | pytest | any |  |
| 121 |  | C | `tests/test_todo_landing_check.py` | pytest | any |  |
| 122 |  | A | `tests/test_u34b_step1.py` | pytest | any | not on item 59's list: form by reading |
| 123 |  | A | `tests/test_walk_forward_gate_apply.py` | pytest | any |  |
| 124 |  | A | `tests/test_walk_forward_gate_blind.py` | pytest | any |  |
| 125 |  | A+B | `tests/test_walk_forward_gate_core.py` | pytest | any |  |
| 126 |  | A | `tests/test_walk_forward_gate_loop_hook.py` | pytest | any |  |
| 127 |  | A | `tests/test_watcher_applied_record.py` | pytest | any |  |
| 128 |  | A | `tests/test_watcher_b143_b144.py` | pytest | any |  |
| 129 |  | A | `tests/test_watcher_b143_b144_proposal.py` | pytest | any |  |
| 130 |  | A+B | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | any |  |
| 131 |  | A | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | pytest | any |  |
| 132 |  | A | `tests/test_watcher_followup_repairs.py` | script | any |  |
| 133 |  | A | `tests/test_watcher_halt_persistence.py` | pytest | **not run now** | owner's direction of 12-25 |
| 134 |  | A | `tests/test_watcher_llm_integration.py` | pytest | any |  |
| 135 |  | A | `tests/test_watcher_loop_lane_a.py` | script | any |  |
| 136 |  | A+B | `tests/test_watcher_retries_zero_r18.py` | pytest | any |  |
| 137 |  | A | `tests/test_why_report_auto.py` | script | any |  |
| 138 |  | A | `tests/test_why_report_runner.py` | script | any |  |
| 139 |  | A | `tests/test_window_anchor_brief2.py` | script | VM101 | names CuPy or Optuna; not on item 59's list: form by reading |
| 140 |  | A | `tests/why_flags_mutants.py` | script | any |  |
