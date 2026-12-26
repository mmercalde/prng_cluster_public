# The training history: targeted proof list (s889a, 2026-12-26)

Base: main at the landing, with the row in front of it (`landing_paths.txt` of each set). NEW = that plus `package_history_land.diff`, the edited to-do list and this folder. BASE is the cache of main's commit at the landing.
Rule: `CLAUDE.md`, proof routine item 1: NEW only, one form per file. **`test_ch14_diag_land_defaults` runs this time, because the package changes Step 5** (line 13, VM101).

**How it was made,** on the tree with this package. **A:** every test file that names a changed path (`grep -rlE` for the 22 names, `*.py`, `*.sh`, `*.js`, without `docs/drafts/`). **G:** files that read this repository's own `.gitignore`. **I:** loads a changed file through another one. **C:** names `TODO_CONSOLIDATED`. **K:** the rest of `docs/PROOF_CORE_LIST.md`.
Forms, machines and known reds of files that I did not run are from the lists of items 26, 27, 24, 16, the join, the console and the attribution, or from reading.

**The command:** `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY python3 -m pytest -q -p no:cacheprovider --basetemp=<scratch> <file>`; for a script the same `env` in front of `python3 <file>`. `CUDA_VISIBLE_DEVICES=`, the torch venv, `PYTHONPATH=.:tests`. No line needs a card.

**SER8** has been running twelve of these files as `ihistc` since the night of 2026-12-26. Their names were not in my inputs. **It was started before this correction was made, so its results for `test_retrain_histories.py` do not cover this package's last correction;** that file runs once more on NEW. The last column is open on purpose; no result was guessed.

**Needed first:** lines 1 to 14. A red there stops the landing, except a red that main has too.

| # | Group | File | Form | Machine | Known so far | Result on the landing base |
|---|---|---|---|---|---|---|
| 1 | A, new | `tests/test_training_curves.py` | pytest | SER8 | s889a, this tree: `-k "not fit"` 23 passed, 9 s, 583 MB. **The seven fit cases: owed on SER8, no run is known here** | |
| 2 | A, changed | `tests/test_retrain_histories.py` | pytest | SER8 | s889a, this tree: `-k "not real_vote"` 253 passed, 51 s, 582 MB. **The four `real_vote` cases: owed on SER8** | |
| 3 | A, changed | `tests/test_console_o2_practice.py` | pytest | SER8 | s889a, this tree: 16 passed, 4 skipped (no `node`), 5 s, 461 MB. **The page cases need `node`** | |
| 4 | A, changed | `tests/test_console_o2_ingest.py` | pytest | SER8 | s885a: 75 passed | |
| 5 | A | `tests/test_console_map_practice.py` | pytest | SER8 | s885a: 12 passed, 1 skipped | |
| 6 | A, changed | `tests/test_practice_loop_item54.py` | pytest | SER8 | s889a, this tree: only the two history cases, 2 passed, 17 s, 574 MB. **The rest, `test_three_retrains_in_the_loop` too: owed.** Needs git and the new files in the index. The file behind the whole row: `bdff7eccaaf2...`, 2,182 lines (s890a) | |
| 7 | A, changed | `tests/test_b35_step2_pin_default.py` | pytest | SER8 | s876a, earlier package: 87 passed; git | |
| 8 | A, changed | `tests/test_watcher_loop_lane_a.py` | script | SER8 | s876a, earlier package: 40 of 40; `WL_SELFTEST_DIR=<scratch>`; git history | |
| 9 | A | `tests/test_retrain_swap.py` | pytest | **VM101 only** | s885a: `-k recipe` 4 passed; one case needs an NVIDIA driver (item 16's list); `-k recipe` runs anywhere | |
| 10 | A | `tests/test_ch14_diag_wave1.py` | pytest | SER8 | **owed on SER8** (s884a); git | |
| 11 | A | `tests/test_ch14_diag_wave2.py` | pytest | SER8 | **owed on SER8** (s884a); git | |
| 12 | A | `tests/test_flag_model_binding.py` | pytest | SER8 | **owed on SER8** (s884a); git | |
| 13 | A | `tests/test_ch14_diag_land_defaults.py` | script | **VM101 only** | **owed; it runs, because this package changes Step 5**; Optuna; git | |
| 14 | A | `tests/test_console_o2_serve.py` | pytest | SER8 | s885a: 88 passed; listens on 127.0.0.1 | |
| 15 | A | `test_subphase1.py` | script | SER8 | not run with this package | |
| 16 | A | `tests/attack2_item7/test_io_apply.py` | pytest | SER8 | not run with this package | |
| 17 | A | `tests/attack_s331a/test_attack_s331a_b136.py` | pytest | SER8 | not run with this package | |
| 18 | G | `tests/attack_s387a/test_s387a_attacks.py` | pytest | SER8 | not run with this package; git | |
| 19 | A | `tests/bench_switch_mutants.py` | script | SER8 | not run with this package | |
| 20 | A | `tests/ch14_wave1_mutants.py` | script | SER8 | not run with this package | |
| 21 | A | `tests/ch14_wave2_mutants.py` | script | SER8 | not run with this package | |
| 22 | A | `tests/s109h_dispatch_nollm_notify_mutants.py` | script | SER8 | not run with this package | |
| 23 | G | `tests/scraper_u4_mutants.py` | script | SER8 | a tree of its own without `.git`; it changes files and puts them back | |
| 24 | A | `tests/test_1b_step6_nn_refusal.py` | script | SER8 | not run with this package | |
| 25 | A | `tests/test_attack_s519a.py` | pytest | SER8 | not run with this package | |
| 26 | A | `tests/test_b119_compare_k_folds.py` | pytest | SER8 | not run with this package | |
| 27 | A, C | `tests/test_b136_step5_all_families_failed.py` | pytest | SER8 | not run with this package; git | |
| 28 | A | `tests/test_b137_fix_r2.py` | pytest | SER8 | not run with this package | |
| 29 | A | `tests/test_b140_loop_staged_name.py` | pytest | SER8 | s876a, earlier package: 38 passed | |
| 30 | A | `tests/test_b149_attack_s472a.py` | pytest | SER8 | not run with this package; git | |
| 31 | A | `tests/test_b149_long_int_guard.py` | pytest | SER8 | not run with this package; git | |
| 32 | A | `tests/test_b150_attack_s518a.py` | pytest | SER8 | not run with this package | |
| 33 | A | `tests/test_b150_fill_module_pin.py` | pytest | SER8 | not run with this package | |
| 34 | A | `tests/test_b150_fix_s512a.py` | pytest | SER8 | not run with this package | |
| 35 | A | `tests/test_b150_nn_nan_fill.py` | pytest | SER8 | not run with this package; git | |
| 36 | A | `tests/test_b150_r2c_s481a.py` | pytest | SER8 | not run with this package | |
| 37 | A | `tests/test_b150_r3_attack_s496a.py` | pytest | SER8 | not run with this package; git | |
| 38 | A | `tests/test_b150_r3b_s499a.py` | pytest | SER8 | not run with this package | |
| 39 | A | `tests/test_b150_selfplay_nan_token_s492a.py` | pytest | SER8 | not run with this package; git | |
| 40 | A | `tests/test_b150_trainer_fill_fixed_numbers.py` | pytest | SER8 | not run with this package | |
| 41 | A | `tests/test_b179_no_final_before_target.py` | script | SER8 | not run with this package | |
| 42 | A | `tests/test_b183_ledger_header.py` | pytest | SER8 | 2 red on main (27's list); git | |
| 43 | A | `tests/test_b196_compare_test_holdout.py` | pytest | SER8 | not run with this package | |
| 44 | A | `tests/test_b94_compare_failure_paths.py` | pytest | SER8 | not run with this package | |
| 45 | A | `tests/test_b94_held_sidecar.py` | pytest | SER8 | not run with this package | |
| 46 | A | `tests/test_b94_pair_restore.py` | pytest | SER8 | not run with this package | |
| 47 | A, K | `tests/test_benching_switch.py` | pytest | SER8 | not run with this package; git | |
| 48 | G | `tests/test_chapter13_previous_result.py` | pytest | SER8 | not run with this package | |
| 49 | A | `tests/test_chapter13_storage_errors.py` | pytest | SER8 | not run with this package | |
| 50 | A | `tests/test_console_attribution_view.py` | pytest | SER8 | not run with this package | |
| 51 | A | `tests/test_console_o2_cache_swap.py` | pytest | SER8 | not run with this package | |
| 52 | A | `tests/test_console_o2_split_seed.py` | pytest | SER8 | not run with this package | |
| 53 | A | `tests/test_console_o2_trust.py` | pytest | SER8 | not run with this package | |
| 54 | A | `tests/test_dataset_histories.py` | pytest | SER8 | not run with this package | |
| 55 | A | `tests/test_e2e_vote_harness.py` | script | SER8 | not run with this package; git | |
| 56 | A | `tests/test_g2_grade_scope_fix.py` | pytest | SER8 | not run with this package; git | |
| 57 | A | `tests/test_grading_code_gates.py` | script | SER8 | not run with this package; git | |
| 58 | A | `tests/test_grading_link.py` | pytest | **VM101 only** | not run with this package; trains; red on main too (item 26's list); git | |
| 59 | A | `tests/test_hash_policy_b1_b6.py` | pytest | SER8 | not run with this package; git | |
| 60 | A | `tests/test_item41_watcher_step2_argv.py` | pytest | SER8 | not run with this package | |
| 61 | A | `tests/test_item4_step2_reach.py` | script | SER8 | not run with this package; git | |
| 62 | A | `tests/test_item4b_input_binding.py` | script | SER8 | not run with this package; git | |
| 63 | A | `tests/test_item4c_history_binding.py` | script | SER8 | not run with this package; git | |
| 64 | A | `tests/test_item50a_step6_same_bytes.py` | pytest | SER8 | not run with this package | |
| 65 | A | `tests/test_item54_inputs.py` | pytest | SER8 | not run with this package; git | |
| 66 | A | `tests/test_ll6_inference_bundle.py` | script | **VM101 only** | not run with this package; item 26's list; git | |
| 67 | A | `tests/test_ll8_attribution_cycle.py` | script | SER8 | whole, `--out <scratch>`; trains models; git | |
| 68 | A | `tests/test_ll_feature_settings.py` | script | SER8 | not run with this package; git | |
| 69 | A | `tests/test_loop_attribution.py` | pytest | SER8 | not run with this package | |
| 70 | A | `tests/test_loop_entry_replay.py` | pytest | **VM101 only** | not run with this package; alone; E09 and E28 red on main (27's list); git | |
| 71 | G | `tests/test_observation_console_o1.py` | pytest | SER8 | not run with this package | |
| 72 | A | `tests/test_outcome_known_setup.py` | pytest | SER8 | not run with this package | |
| 73 | A | `tests/test_outcome_known_setup_command.py` | pytest | SER8 | not run with this package | |
| 74 | A | `tests/test_play_once.py` | pytest | SER8 | not run with this package | |
| 75 | A | `tests/test_practice_streams.py` | script | SER8 | not run with this package; git | |
| 76 | A, C | `tests/test_proof_select.py` | pytest | SER8 | not run with this package; git | |
| 77 | A | `tests/test_r16_holdout_window.py` | pytest | SER8 | not run with this package | |
| 78 | A, K | `tests/test_r19_score_carryover.py` | pytest | SER8 | not run with this package; git | |
| 79 | A | `tests/test_r22_catboost_final_fit_settings.py` | pytest | SER8 | not run with this package | |
| 80 | A | `tests/test_r22_lightgbm_final_fit_settings.py` | pytest | SER8 | not run with this package | |
| 81 | A | `tests/test_r22_nn_final_fit_settings.py` | pytest | SER8 | not run with this package; git | |
| 82 | A | `tests/test_registry_diaglevel.py` | script | SER8 | not run with this package | |
| 83 | A, K | `tests/test_registry_ll_register.py` | pytest | SER8 | `test_ll_argv_behaviour` red on main (27's list); git | |
| 84 | A, K | `tests/test_registry_repair.py` | pytest | SER8 | not run with this package; git | |
| 85 | A | `tests/test_s115_step5_split_seed.py` | pytest | SER8 | not run with this package | |
| 86 | A | `tests/test_s115_study_reuse.py` | pytest | SER8 | not run with this package | |
| 87 | G | `tests/test_s172_d6_1_flush_durability.py` | script | SER8 | not run with this package | |
| 88 | A | `tests/test_s172_phase4_coordinator.py` | pytest | SER8 | not run with this package; git | |
| 89 | A | `tests/test_s263a_console_o2_attack.py` | pytest | SER8 | not run with this package | |
| 90 | A | `tests/test_s453a_b119_attack.py` | pytest | SER8 | not run with this package | |
| 91 | A | `tests/test_s463a_b119_attack.py` | pytest | SER8 | not run with this package | |
| 92 | A | `tests/test_s468a_b119_attack.py` | pytest | SER8 | not run with this package | |
| 93 | A | `tests/test_s477a_b119_attack.py` | pytest | SER8 | not run with this package | |
| 94 | A | `tests/test_s484a_b119_attack.py` | pytest | SER8 | not run with this package | |
| 95 | G | `tests/test_scraper_u4.py` | pytest | SER8 | not run with this package; git | |
| 96 | A | `tests/test_selfplay_nn.py` | pytest | SER8 | not run with this package; git | |
| 97 | A | `tests/test_stage_release_k3.py` | script | SER8 | `K3_BASELINE_REV=b7c5e93`, `K3_SELFTEST_DIR=<scratch>`; git | |
| 98 | A | `tests/test_step0_switches_item6c.py` | script | SER8 | not run with this package; git | |
| 99 | A | `tests/test_step2_recheck_inputs_s109f.py` | script | SER8 | names `/home/michael/run06r1b_20261205` (`:89`): read that line first; git | |
| 100 | A | `tests/test_step3_history_guard.py` | pytest | SER8 | not run with this package; git | |
| 101 | A | `tests/test_step5_old_vmap_guard.py` | pytest | SER8 | not run with this package; git | |
| 102 | A, K | `tests/test_switch_check.py` | pytest | SER8 | not run with this package; git | |
| 103 | A | `tests/test_switch_check_units.py` | pytest | SER8 | not run with this package; git | |
| 104 | A | `tests/test_walk_forward_gate_apply.py` | pytest | SER8 | not run with this package; git | |
| 105 | A | `tests/test_walk_forward_gate_blind.py` | pytest | SER8 | not run with this package; git | |
| 106 | A | `tests/test_walk_forward_gate_loop_hook.py` | pytest | SER8 | `U3_TEST_TMP` under `/var/tmp` | |
| 107 | A | `tests/test_watcher_applied_record.py` | pytest | SER8 | not run with this package; git | |
| 108 | A | `tests/test_watcher_b109_loopback.py` | pytest | **VM101 only** | not run with this package; Optuna | |
| 109 | A | `tests/test_watcher_b109_round_b.py` | pytest | SER8 | not run with this package | |
| 110 | A, K | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | SER8 | not run with this package | |
| 111 | A | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | pytest | SER8 | not run with this package | |
| 112 | A | `tests/test_watcher_followup_repairs.py` | script | SER8 | not run with this package; git | |
| 113 | A | line 50 of item 27's list (WATCHER's halt memory) | pytest | SER8 | not run with this package | |
| 114 | A, K | `tests/test_watcher_retries_zero_r18.py` | pytest | SER8 | not run with this package | |
| 115 | A | `tests/test_watcher_safety_repairs.py` | script | SER8 | not run with this package; git | |
| 116 | A | `tests/test_watcher_trigger_approval.py` | pytest | SER8 | not run with this package | |
| 117 | A | `tests/test_why_report_auto.py` | script | SER8 | not run with this package; git | |
| 118 | A, K | `tests/test_why_report_flags.py` | pytest | SER8 | not run with this package; git | |
| 119 | A | `tests/test_why_report_runner.py` | script | SER8 | not run with this package; git | |
| 120 | G | `tests/why_flags_mutants.py` | script | SER8 | not run with this package; git | |
| 121 | I | `tests/test_loop_wiring.py` | pytest | **VM101 only** | not run with this package; host name | |
| 122 | C, K | `scripts/todo_landing_check.py` | script | any; always NEW | s889a: passes behind the whole row, with older hashes of main in the place of the landings that do not exist yet | |
| 123 | C | `tests/test_proof_select_measured.py` | pytest | SER8 | not run with this package; git | |
| 124 | C | `tests/test_s81b_stale_chunk_off.py` | script | SER8 | `--out` under the clone's `logs/` | |
| 125 | C | `tests/test_selfplay_trend_record.py` | script | SER8 | not run with this package | |
| 126 | C | `tests/test_step3_stale_chunk_repro.py` | script | SER8 | `--out` under the clone's `logs/`; names `/home/michael`: read those lines first | |
| 127 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | SER8 | not run with this package | |
| 128 | C | `tests/test_todo_landing_check.py` | pytest | SER8 | s889a, this tree: 23 passed, 7 s, 39 MB; git | |
| 129 | K | `tests/test_b39_s149_no_alias_write.py` | pytest | SER8 | not run with this package | |
| 130 | K | `tests/test_b106_finalizer_alias_guard.py` | pytest | SER8 | not run with this package | |
| 131 | K | `tests/test_b107_trial_end_flush.py` | pytest | SER8 | not run with this package | |
| 132 | K | `tests/test_step23_auto_proof.py` | pytest | **VM101 only** | not run with this package; host name | |
| 133 | K | `tests/test_walk_forward_gate_core.py` | pytest | SER8 | not run with this package | |

**133 lines. Only VM101 may run:** lines 9, 13, 58, 66, 70, 108, 121, 132.
**Left out:** `tests/test_b156_proof_lane.py`, `tests/test_b156_proof_lane_attack_s480a.py`, `tests/test_gate12_cleantree_admission.py`, `tests/test_s172_staging_backpressure.py`, `tests/test_s172_staging_partb.py`, `tests/test_window_anchor_brief2.py` (they name `.gitignore` but do not read this repository's); `test_subprocess_isolation_gpu.py`, `test_s95_gpu_detection.py` (old card scripts that name the trainer in text only); the relays' two test files, which this job may not name: the lead decides.
