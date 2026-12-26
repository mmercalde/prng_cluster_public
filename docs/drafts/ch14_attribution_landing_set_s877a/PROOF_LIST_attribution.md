# Attribution landing: targeted proof list (s870a, line 10 anew by s875a)

Base: `c6ed5ce` with 26, the join and 27 beneath (s870a's results are from `7ebac33` with the same three). NEW = main at the landing plus `package_attribution_land.diff`, the edited to-do and this folder. BASE is the cache of main's commit at the landing.
Rule: `CLAUDE.md`, proof routine item 1: NEW only, one form per file. `land_defaults` is not run: neither Step 5 nor the landing path changes.

**How it was made** (last tree of the row): **A**, every test file that names a changed path: `grep -rlE 'watcher_loop|loop_attribution|watcher_policies|test_b140_loop_staged_name' --include=*.py --include=*.sh .`, without `docs/drafts/`. **I**, files that load a changed file through another one. **C**, every test file that names `TODO_CONSOLIDATED`. **K**, the rest of `docs/PROOF_CORE_LIST.md`.
"s870a" results are from this job, on the tree behind 27, on the Kamrui, one process at a time. "Not run here" is a gap in what is known, not a red. "27's list" is `m1_item27_landing_set_s858a/PROOF_LIST_i27.md`, whose notes on form, place and known reds hold here too.
"Any" means VM101, SER8 or the Kamrui under their memory rules. Run with `CUDA_VISIBLE_DEVICES=`, the torch venv and `tests` on `PYTHONPATH`. No line needs a GPU.

**After s870a, on SER8** (the lead's brief; the files were not named to s875a): 60 files, 55 green, 4 red on main too, 1 red of the package's own, line 10. `test_ll8_attribution_cycle` is now a changed path; the only other test file that names it is line 46.

**Needed first:** lines 1 to 7 and 10. A red there stops the landing, except a red that main has too.

| # | Group | File | Form | Machine | Last result |
|---|---|---|---|---|---|
| 1 | A, new | `tests/test_loop_attribution.py` | pytest | any | s870a: 1 passed, 46 s, 634 MB; behind the whole row too, 44 s |
| 2 | A, changed | `tests/test_b140_loop_staged_name.py` | pytest | any | s870a: 38 passed, 2 s, 98 MB; behind the whole row too |
| 3 | A | `tests/test_practice_loop_item54.py` | pytest | any; git, the new files in the index | s870a: 65 passed in nine parts, 499 s together, 589 MB; one part of 4 cases took 161 s beside another test, the parts before it 18 to 81 s |
| 4 | A | `tests/test_watcher_loop_lane_a.py` | script, `WL_SELFTEST_DIR=<scratch>` | any; git history | s870a: 40 of 40, 122 s, 557 MB |
| 5 | A | `tests/test_loop_entry_replay.py` | pytest, alone | **VM101 only** | not run here; E09 and E28 red on main (27's list) |
| 6 | A | `tests/test_retrain_swap.py` | pytest | any | s870a: `-k recipe` 4 passed, 1 s, 161 MB; the whole file not run here |
| 7 | A | `tests/test_practice_streams.py` | script | any; git | not run here |
| 8 | A | `tests/test_retrain_histories.py` | pytest | any | not run here |
| 9 | A | `tests/test_item50a_step6_same_bytes.py` | pytest | any | not run here |
| 10 | A, changed | `tests/test_ll8_attribution_cycle.py` | script, whole, `--out <scratch>`; it trains models | **owed on SER8**; git history, the new files in the index | red there before the correction (the lead's brief, proof ended 9:48 PM). s875a: only its gate `LL8.nothing_imports_attribution_cycle`, alone: green, 472 MB; red with 3 of 3 planted imports. The whole file not run |
| 11 | A | `tests/test_watcher_trigger_approval.py` | pytest | any | not run here |
| 12 | A | `tests/test_stage_release_k3.py` | script, see 27's list | any; git history | not run here |
| 13 | A | `tests/attack2_item7/test_io_apply.py` | pytest | any | not run here |
| 14 | A | `tests/test_attack_s451a_b143_b144.py` | pytest | any | not run here |
| 15 | A | `tests/test_attack_s467a_b143_b144.py` | pytest | any | not run here |
| 16 | A | `tests/test_attack_s478a_b143_b144.py` | pytest | any | not run here |
| 17 | A | `tests/test_attack_s519a.py` | pytest | any | not run here |
| 18 | A, C | `tests/test_b136_step5_all_families_failed.py` | pytest | any | not run here |
| 19 | A | `tests/test_b179_no_final_before_target.py` | script | any | not run here |
| 20 | A | `tests/test_b183_ledger_header.py` | pytest | any | not run here; 2 red on main (27's list) |
| 21 | A, K | `tests/test_benching_switch.py` | pytest, alone | any; git history | not run here |
| 22 | A | `tests/test_c13_lineage_ll13.py` | pytest | any | not run here |
| 23 | A | `tests/test_ch14_diag_land_defaults.py` | script | **VM101 only** (Optuna) | land_defaults: left out, see the rule above |
| 24 | A | `tests/test_ch14_diag_wave1.py` | pytest | any | not run here |
| 25 | A | `tests/test_ch14_diag_wave2.py` | pytest | any | not run here |
| 26 | A | `tests/test_chapter13_storage_errors.py` | pytest | any | not run here |
| 27 | A | `tests/test_dataset_histories.py` | pytest | any | not run here |
| 28 | A | `tests/test_flag_model_binding.py` | pytest | any | not run here |
| 29 | A | `tests/test_g2_grade_scope_fix.py` | pytest | any | not run here |
| 30 | A | `tests/test_hash_fields_b7_b9_b10_b11.py` | script | any | not run here |
| 31 | A, C | `tests/test_proof_select.py` | pytest | any; git | not run here |
| 32 | A | `tests/test_step3_history_guard.py` | pytest | any | not run here |
| 33 | A, K | `tests/test_switch_check.py` | pytest | any | not run here |
| 34 | A | `tests/test_walk_forward_gate_apply.py` | pytest | any | not run here |
| 35 | A | `tests/test_walk_forward_gate_blind.py` | pytest | any | not run here |
| 36 | A | `tests/test_walk_forward_gate_loop_hook.py` | pytest, `U3_TEST_TMP` under `/var/tmp` | any | not run here |
| 37 | A | `tests/test_watcher_b109_loopback.py` | pytest | **VM101** (Optuna; 27's list) | not run here |
| 38 | A | `tests/test_watcher_b109_round_a.py` | pytest | any | not run here |
| 39 | A | `tests/test_watcher_b109_round_b.py`, names it only behind 43 + 35 | pytest | any | not run here |
| 40 | A, K | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | any | not run here |
| 41 | A | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | pytest | any | not run here |
| 42 | A | line 50 of 27's list (WATCHER's halt memory; this job may not name it in a command) | pytest | any | not run here, by order |
| 43 | A, K | `tests/test_watcher_retries_zero_r18.py` | pytest | any | not run here |
| 44 | A | `tests/test_why_report_auto.py` | script | any | not run here |
| 45 | A, K | `tests/test_why_report_flags.py` | pytest | any; git history | not run here |
| 46 | A | `tests/test_why_report_runner.py` | script | any | not run here |
| 47 | A | `tests/test_outcome_known_setup.py`, only behind 19 | pytest | any | not run here |
| 48 | A | `tests/test_outcome_known_setup_command.py`, only behind 19 | pytest | any | not run here |
| 49 | A | `test_phase_8_soak.py` | pytest | any | not run here |
| 50 | A | `tests/ch14_wave2_mutants.py` | script | any | not run here |
| 51 | A | `tests/s109b_watcher_fixes_mutants.py` | script | any | not run here |
| 52 | A | `tests/s109h_dispatch_nollm_notify_mutants.py` | script | any | not run here |
| 53 | I | `tests/test_item54_inputs.py` | pytest | any | not run here |
| 54 | I | `tests/test_loop_wiring.py` | pytest | **VM101 only** (host name) | not run here |
| 55 | I | `tests/test_watcher_followup_repairs.py` | script | any; git history | not run here |
| 56 | I | `tests/test_watcher_safety_repairs.py` | script | any; git history | not run here |
| 57 | C, K | `scripts/todo_landing_check.py` | script | any; git history; always NEW | s870a: passes behind 27 and behind the whole row, with `7ebac33` in the place of the hashes that do not exist yet |
| 58 | C | `tests/test_todo_landing_check.py` | pytest | any | not run here |
| 59 | C | `tests/test_proof_select_measured.py` | pytest | any | not run here |
| 60 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest, alone (LightGBM) | any | not run here |
| 61 | C | `tests/test_s81b_stale_chunk_off.py` | script, `--out` under the clone's `logs/` | any | not run here |
| 62 | C | `tests/test_selfplay_trend_record.py` | script | any | not run here |
| 63 | C | `tests/test_step3_stale_chunk_repro.py` | script, `--out` under the clone's `logs/` | any | not run here; names `/home/michael`: read those lines first |
| 64 | K | `tests/test_registry_repair.py` | pytest | any | not run here |
| 65 | K | `tests/test_registry_ll_register.py` | pytest | any | not run here; `test_ll_argv_behaviour` red on main (27's list) |
| 66 | K | `tests/test_b39_s149_no_alias_write.py` | pytest | any | not run here |
| 67 | K | `tests/test_b106_finalizer_alias_guard.py` | pytest | any | not run here |
| 68 | K | `tests/test_b107_trial_end_flush.py` | pytest | any | not run here |
| 69 | K | `tests/test_step23_auto_proof.py` | pytest | **VM101 only** (host name) | not run here |
| 70 | K | `tests/test_r19_score_carryover.py` | pytest | any | not run here |
| 71 | K | `tests/test_walk_forward_gate_core.py` | pytest | any | not run here |

**71 lines, one of them left out (23).** **Only VM101 may run:** lines 5, 37, 54, 69 (and 23).
Left out, not test files: the two helpers of line 5 under `tests/fixtures/loop_replay/`. The relays' two test files were not looked at.
