# M1 item 16 with item 18, landing: targeted proof list (s871a, lines 1, 2, 3, 5 and 12 run again by l215a; 4, 61, 69 and 70 run by l228a; 1, 2, 3, 7, 9, 12, 39, 45, 68 and part of 66 run by s895a on the renewed package)

Base: `1238a39` (main; the whole row beneath has landed). NEW = main at the landing plus `package_i16_land.diff`, the edited to-do and this folder. BASE is the cache of main's commit at the landing.
Rule: `CLAUDE.md`, proof routine item 1: NEW only, one form per file. `land_defaults` is not run.

**How it was made** (on the tree of the whole row with the package, `docs/drafts/` left out): **A**, every test file that names one of the 16 changed paths by its module or file name (`grep -rlE`; `watcher_policies` and `pool_contract` make it long). **C**, every test file that names `TODO_CONSOLIDATED`. **K**, `docs/PROOF_CORE_LIST.md`. Form: pytest where the file has a `def test_`.
"Any" means VM101, SER8 or the Kamrui under their memory rules. Run with `CUDA_VISIBLE_DEVICES=`, the torch venv, `PYTHONPATH=.:tests`. No line needs a GPU. "Not run here" is a gap in what is known, not a red.
**Needed first:** lines 1 to 15, 39, 45, 66 and 68. Highest memory of one process 772 MB. s895a changed `chapter_13_diagnostics.py` and `chapter_13_orchestrator.py`: every line not marked s895a that uses them is owed at the landing, among them 8, 10, 11, 13 and 14.

| # | Group | File | Form | Machine | Last result |
|---|---|---|---|---|---|
| 1 | A, new | `tests/test_loop_real_cycle.py` | pytest | any | s895a: 168 passed in 12 parts, 25 to 123 s each, 558 MB |
| 2 | A, new | `tests/test_loop_real_mode.py` | pytest | any | s895a: 83 passed, 8 s, 509 MB |
| 3 | A, new | `tests/test_loop_entry_real.py` | pytest | any | s895a: 2 passed, 8 s, 557 MB; needs git and the new files in the index |
| 4 | A, new | `tests/test_first_seal_u8.py` | pytest | any | l228a: 344 passed, 16 s, 74 MB |
| 5 | A, changed | `tests/test_b140_loop_staged_name.py` | pytest | any | l215a: 38 passed, 3 s, 101 MB |
| 6 | A | `tests/test_b183_ledger_header.py` | pytest, `B183_SELFTEST_DIR=<scratch>` | any | main's file, unchanged (`records/delta_finisher_b183.diff`); finisher: 18 passed, 9 s |
| 7 | A, changed | `tests/test_u5_grading_output.py` | pytest | any | s895a: 42 passed, 1 s, 72 MB |
| 8 | A | `tests/test_seal_damaged_b133.py` | script, `B133_SELFTEST_DIR=<scratch>` | any | s871a: 56 of 56, 7 s, 53 MB |
| 9 | A | `tests/test_chapter13_previous_result.py` | pytest | any | s895a: 89 passed, 45 s, 83 MB |
| 10 | A | `tests/test_chapter13_storage_errors.py` | pytest | any | s871a: 180 passed in four parts, 24 to 51 s, 95 MB |
| 11 | A | `tests/test_loop_attribution.py` | pytest | any | s871a: 1 passed, 41 s, 634 MB |
| 12 | A | `tests/test_practice_loop_item54.py` | pytest | any | s895a: 74 passed in parts, 583 MB; `test_three_retrains_in_the_loop` alone 158 s; needs git, a HEAD commit and the new files in the index |
| 13 | A | `tests/test_watcher_loop_lane_a.py` | script, `WL_SELFTEST_DIR=<scratch>` | any | s871a: 40 of 40 in parts by `--only`, 126 s together, 554 MB; git history. **Owed again:** its stand-in for Chapter 13 makes the plain call, which s895a changed |
| 14 | A | `tests/test_stage_release_u3.py` | pytest | any | s871a: 335 passed, 12 s, 79 MB |
| 15 | A | `tests/test_scraper_u4.py` | pytest | any | s871a: 162 passed, 13 s, 75 MB |
| 16 | A | `test_phase_8_soak.py` | pytest | any | not run here |
| 17 | A | `test_subphase2.py` | pytest | any | not run here |
| 18 | A | `test_task_8_4.py` | script | any | not run here |
| 19 | A | `test_watcher_agent.py` | pytest | any | not run here |
| 20 | A | `tests/attack2_item7/test_io_apply.py` | pytest | any | not run here |
| 21 | A | `tests/attack_s386a/test_attack_s386a_b160.py` | pytest | any | not run here |
| 22 | A | `tests/attack_s388a/test_attack_s388a_b160.py` | pytest | any | not run here |
| 23 | A | `tests/attack_s439a/test_attack_s439a.py` | pytest | any | not run here |
| 24 | A | `tests/attack_s445a/test_attack_s445a.py` | pytest | any | not run here |
| 25 | A | `tests/attack_s450a/test_attack_s450a.py` | pytest | any | not run here |
| 26 | A | `tests/ch14_wave2_mutants.py` | script | any | not run here |
| 27 | A | `tests/s109b_watcher_fixes_mutants.py` | script | any | not run here |
| 28 | A | `tests/s109h_dispatch_nollm_notify_mutants.py` | script | any | not run here |
| 29 | A | `tests/scraper_u4_mutants.py` | script | any | not run here |
| 30 | A | `tests/test_attack_s451a_b143_b144.py` | pytest | any | not run here |
| 31 | A | `tests/test_attack_s467a_b143_b144.py` | pytest | any | not run here |
| 32 | A | `tests/test_attack_s474a.py` | pytest | any | not run here |
| 33 | A | `tests/test_attack_s478a_b143_b144.py` | pytest | any | not run here |
| 34 | A | `tests/test_attack_s519a.py` | pytest | any | not run here |
| 35 | K | `tests/test_b106_finalizer_alias_guard.py` | pytest | any | not run here |
| 36 | K | `tests/test_b107_trial_end_flush.py` | pytest | any | not run here |
| 37 | A, C | `tests/test_b136_step5_all_families_failed.py` | pytest | any | not run here |
| 38 | A | `tests/test_b160_step1_run_identity.py` | pytest | any | not run here |
| 39 | A | `tests/test_b161_sealed_write_back.py` | pytest | any | s895a: 52 passed, 20 s, 772 MB; needs git history (`7e99095`) |
| 40 | A | `tests/test_b179_no_final_before_target.py` | pytest | any | not run here |
| 41 | A | `tests/test_b183_reader_survey.py` | pytest | any | not run here; l199a: 16 passed, without 19, 4, 43 + 35, 24 |
| 42 | A | `tests/test_b189_attack_s529a.py` | pytest | any | not run here |
| 43 | K | `tests/test_b39_s149_no_alias_write.py` | pytest | any | not run here |
| 44 | A, K | `tests/test_benching_switch.py` | pytest | any | not run here |
| 45 | A | `tests/test_c13_audit_result_g.py` | pytest, `G_BASE_ROOT=<a tree of 2eb65de>` | any | s895a: 10 passed, 10 s, 95 MB |
| 46 | A | `tests/test_c13_lineage_ll13.py` | pytest | any | not run here |
| 47 | A | `tests/test_ch14_diag_land_defaults.py` | script | **VM101 only** | not run here; land_defaults: left out, neither Step 5 nor the landing path changes |
| 48 | A | `tests/test_ch14_diag_wave1.py` | pytest | any | not run here |
| 49 | A | `tests/test_ch14_diag_wave2.py` | pytest | any | not run here |
| 50 | A | `tests/test_dataset_histories.py` | pytest | any | not run here |
| 51 | A | `tests/test_dataset_release.py` | pytest | any | not run here |
| 52 | A | `tests/test_e2e_vote_ll5.py` | script | any | not run here |
| 53 | A | `tests/test_flag_model_binding.py` | pytest | any | not run here |
| 54 | A | `tests/test_g2_grade_scope_fix.py` | pytest | any | not run here |
| 55 | A | `tests/test_gate12_cleantree_admission.py` | script | **VM101 only** | not run here; reads the kept Gate 12 evidence under `/home/michael` |
| 56 | A | `tests/test_grading_code_gates.py` | script | any | not run here |
| 57 | A | `tests/test_grading_link.py` | pytest | **VM101 only** | not run here; trains; G61 red without this package too (READY_l199a) |
| 58 | A | `tests/test_hash_fields_b7_b9_b10_b11.py` | script | any | not run here |
| 59 | A | `tests/test_item50a_step6_same_bytes.py` | pytest | any | not run here |
| 60 | A | `tests/test_item54_inputs.py` | pytest | any | not run here |
| 61 | A | `tests/test_k4_outcome_known_backfill.py` | pytest | any | l228a: 117 passed, 4 s, 66 MB; red before its fix |
| 62 | A | `tests/test_ll6_inference_bundle.py` | script | any | not run here |
| 63 | A | `tests/test_ll7_signed_attribution.py` | script | any | not run here |
| 64 | A | `tests/test_ll8_attribution_cycle.py` | script | any | not run here |
| 65 | A | `tests/test_loop_entry_replay.py` | pytest | **VM101 only** | not run here; E09 and E28 red on main (item 27's list); alone |
| 66 | A | `tests/test_loop_wiring.py` | pytest | **VM101 only** | s895a: only C01 to C04, on the Kamrui: 4 passed (C02 and C04 were red with the package before); the whole file is owed; checks the host name |
| 67 | A | `tests/test_lost_receipt_b193.py` | pytest | any | not run here |
| 68 | A | `tests/test_outcome_known_k125.py` | pytest | any | s895a: 11 passed, 3 s, 87 MB; needs git history (`d1dfa3f`) |
| 69 | A | `tests/test_outcome_known_setup.py` | pytest | any | l228a: 90 passed, 1 s, 92 MB |
| 70 | A | `tests/test_outcome_known_setup_command.py` | pytest | any | l228a: 91 passed, 2 s, 92 MB |
| 71 | A | `tests/test_owner_notice_attack_s572a.py` | pytest | any | not run here |
| 72 | A | `tests/test_play_once.py` | pytest | any | not run here |
| 73 | A | `tests/test_practice_streams.py` | pytest | any | not run here |
| 74 | A, C | `tests/test_proof_select.py` | pytest | any | not run here |
| 75 | C | `tests/test_proof_select_measured.py` | pytest | any | not run here |
| 76 | K | `tests/test_r19_score_carryover.py` | pytest | any | not run here |
| 77 | K | `tests/test_registry_ll_register.py` | pytest | any | not run here; `test_ll_argv_behaviour` red on main (item 27's list) |
| 78 | K | `tests/test_registry_repair.py` | pytest | any | not run here |
| 79 | A | `tests/test_retrain_histories.py` | pytest | any | not run here |
| 80 | A | `tests/test_retrain_swap.py` | pytest | **VM101 only** | not run here; `test_step6_loads_cpu_fixture[None]` needs an NVIDIA driver, red elsewhere (READY_l199a) |
| 81 | C | `tests/test_s81b_stale_chunk_off.py` | script, `--out` under the clone's `logs/` | any | not run here |
| 82 | C | `tests/test_selfplay_trend_record.py` | script | any | not run here |
| 83 | A | `tests/test_stage4_miner_launch.py` | script | any | not run here |
| 84 | A | `tests/test_stage_release_k3.py` | script, `K3_BASELINE_REV=b7c5e93`, `K3_SELFTEST_DIR=<scratch>` | any | not run here |
| 85 | A | `tests/test_state_backup_defer.py` | pytest | any | not run here |
| 86 | K | `tests/test_step23_auto_proof.py` | pytest | **VM101 only** | not run here; checks the host name |
| 87 | A | `tests/test_step3_history_guard.py` | pytest | any | not run here |
| 88 | C | `tests/test_step3_stale_chunk_repro.py` | script, `--out` under the clone's `logs/` | any | not run here; names `/home/michael`: read those lines first |
| 89 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | any | not run here |
| 90 | A, K | `tests/test_switch_check.py` | pytest | any | not run here |
| 91 | C | `tests/test_todo_landing_check.py` | pytest | any | not run here |
| 92 | A | `tests/test_u1_attack_s476a.py` | pytest | any | not run here |
| 93 | A | `tests/test_u1_attack_s483a.py` | pytest | any | not run here |
| 94 | A | `tests/test_u1_attack_s489a.py` | pytest | any | not run here |
| 95 | A | `tests/test_u2_walk.py` | pytest | any | not run here |
| 96 | A | `tests/test_walk_forward_gate_apply.py` | pytest | any | not run here |
| 97 | A | `tests/test_walk_forward_gate_blind.py` | pytest | any | not run here |
| 98 | A, K | `tests/test_walk_forward_gate_core.py` | pytest | any | not run here |
| 99 | A | `tests/test_walk_forward_gate_loop_hook.py` | pytest, `U3_TEST_TMP` under `/var/tmp` | any | not run here |
| 100 | A | `tests/test_watcher_b109_loopback.py` | pytest | **VM101 only** | not run here; Optuna (item 27's list) |
| 101 | A | `tests/test_watcher_b109_round_a.py` | pytest | any | not run here |
| 102 | A | `tests/test_watcher_b109_round_b.py` | pytest | any | not run here |
| 103 | A, K | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | any | not run here |
| 104 | A | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | pytest | any | not run here |
| 105 | A | WATCHER's halt memory (line 50 of item 27's list; this job may not name it in a command) | pytest | any | not run here |
| 106 | A, K | `tests/test_watcher_retries_zero_r18.py` | pytest | any | not run here |
| 107 | A | `tests/test_watcher_safety_repairs.py` | script | any | not run here |
| 108 | A | `tests/test_watcher_trigger_approval.py` | pytest | any | not run here |
| 109 | A | `tests/test_why_report_auto.py` | script | any | not run here |
| 110 | A, K | `tests/test_why_report_flags.py` | pytest | any | not run here |
| 111 | A | `tests/test_why_report_runner.py` | script | any | not run here |
| 112 | C, K | `scripts/todo_landing_check.py` | script | any; git history; always NEW | s871a: passes behind the whole row, with `c6ed5ce` in the place of the hashes that do not exist yet |

**112 lines. Only VM101 may run:** lines 47, 55, 57, 65, 66, 80, 86, 100 (`ch14_diag_land_defaults` is left out anyway).

**Beside the list:** `test_loop_real_cycle` with item 24's settings loaded (`-p i24_on`, `records/probes_s871a/`): l215a 167 passed, **1 red** (READY, open point 2); of the 162 cases that s871a had, 161 are green. s871a had 159 of 162. `test_loop_real_mode` 83 and `test_loop_entry_real` 2 passed the same way with s871a; not run again that way. The red is no red of the landing, because the committed tests' made-up streams have no `configs/release_wait.json` unless the test asks for it.
