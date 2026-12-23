# B166 (d4, checkpoint-folder lock) landing: targeted proof list (s557a)

Base: ffdec6d21a755b3bac158caca93aa2f76d173315

For the owner, before anything runs. Runner: `run_d4_proof.sh NEW_ROOT OUT BASE_SHA` (same folder). Not run by
s557a (`bash -n` clean). Rule: CLAUDE.md proof routine item 1 (owner 2026-12-15): every test file that imports or names
a changed path, every test file the package adds or changes, and `docs/PROOF_CORE_LIST.md`, run in NEW only. BASE
comes from the main-sha cache. The form follows `docs/drafts/k3_b189_landing_prep_20261222/PROOF_LIST_K3_B189.md`
(s531a); `docs/drafts/b183_landing_prep_20261222/` is not on main.

What lands: `package_d4_land.diff` (32 paths, `landing_paths.txt`), the lead's hand edit of row B166 in
`docs/TODO_CONSOLIDATED.md` (`todo_row_b166.txt`), and this folder. The runner refuses a NEW_ROOT without the row edit.

## How each run form was checked

In the s557a worktree (BASE + package), per file: `python3 -B -m pytest --collect-only -q -p no:cacheprovider <file>`
with the thread limits, `CUDA_VISIBLE_DEVICES=''`, `PYTHONDONTWRITEBYTECODE=1`. At least one test collected: **py**.
None collected (rc 5): **sc** (script form). Logs: `~/s557a_scratch/collect/`. Group B and C forms are the K3/B189
list's (checked by collection there). Arguments and environment: `grep -n` for `add_argument`, `sys.argv`,
`os.environ`, `getenv` in each script-form file, then the hit lines read. Every script-form file runs with no
arguments except the four named in the table; their other `sys.argv` and environment reads are child modes that the
file sets itself. `tests/test_step1_credit_wal.py` has an optional `--frozen <ledger dir>`. It is not given, so no
real ledger is opened.

## The greps per changed path

In the worktree, for the 32 paths: `grep -rlE '\b<basename without .py>\b|...' tests/ scripts/ --include=*.py
--include=*.sh` (one alternation) → 131 files: 96 `test_*.py` files (group A) and 35 others (named below, not run).
The module greps alone: `checkpoint_folder_lock` 23, `window_optimizer` 77, `window_optimizer_bayesian` 28,
`window_optimizer_integration_final` 64 files. The two added test files are in group A. Group C:
`grep -rlE "TODO_CONSOLIDATED|todo_landing_check" tests/ scripts/ --include=*.py` → the K3/B189 list's eight test
files and two scripts. Six core-list files also name a changed path; each runs once, in group A.

## The list (112 lines)

Group A: names a changed path, or added by the package. Group B: `docs/PROOF_CORE_LIST.md`. Group C: names
`docs/TODO_CONSOLIDATED.md` (the landing changes row B166; the owner may drop C with `PROOF_GROUPS="A B"`).
Marks: **W** starts a Step 2/3 script or a worker (stubs; by grep of the worker and Step 3 script names);
**D** starts child processes (`subprocess`, `Popen`, `multiprocessing`); **H** holds the clone: it reads the clone's
git status, writes under the clone's `logs/`, or runs LightGBM, so it runs alone in phase 2. W and D are the K3/B189
list's marks. No list on main defines H, so it is defined here. **G** (GPU): none, the runner sets
`CUDA_VISIBLE_DEVICES=''`. **R** (real file): none found. "Reads git/docs": by grep; the BASE cache cannot stand in
for it. The marks come from grep, not from reading every file: a file marked D or W may only name the word.

| # | Grp | File | Form | Collected | Arguments / environment | Marks | Reads git/docs | Phase |
|---|---|---|---|---|---|---|---|---|
| 1 | A | `tests/attack2_item7/test_res_leak.py` | py | 21 | none | — | no | 1 |
| 2 | A | `tests/attack_s332a/test_s332a_attack.py` | py | 26 | none | W | no | 1 |
| 3 | A | `tests/attack_s385a/test_attack_s385a.py` | py | 6 | none | — | no | 1 |
| 4 | A | `tests/attack_s393a/test_attack_s393a_merge.py` (changed) | py | 7 | none | D | no | 1 |
| 5 | A | `tests/attack_s397a/test_resume_overlap.py` (changed) | py | 2 | none | D | no | 1 |
| 6 | A | `tests/attack_s397a/test_s397a_attack.py` (changed) | py | 11 | none | D | no | 1 |
| 7 | A | `tests/attack_s397a/test_s397a_legacy_bodies.py` | py | 13 | none | — | no | 1 |
| 8 | A | `tests/attack_s408a/test_attack_s408a.py` | py | 6 | none | — | no | 1 |
| 9 | A | `tests/attack_s411a/test_s411a_item8.py` (changed) | py | 1 | none | — | no | 1 |
| 10 | A | `tests/attack_s411a/test_s411a_lock_unit.py` (changed) | py | 13 | none | D | no | 1 |
| 11 | A | `tests/attack_s411a/test_s411a_runs.py` (changed) | py | 7 | none | D | no | 1 |
| 12 | A | `tests/attack_s418a/test_s418a_lock_unit.py` (changed) | py | 33 | none | D | no | 1 |
| 13 | A | `tests/attack_s418a/test_s418a_p1_runs.py` (changed) | py | 18 | none | D | no | 1 |
| 14 | A | `tests/attack_s418a/test_s418a_proc_locks.py` (changed) | py | 2 | none | D | no | 1 |
| 15 | A | `tests/attack_s428a/test_s428a_mutant_killers.py` (changed) | py | 2 | none | D | no | 1 |
| 16 | A | `tests/attack_s433a/test_s433a_f2_attack.py` | py | 25 | none | D | no | 1 |
| 17 | A | `tests/test_b106_finalizer_alias_guard.py` | py | 20 | none | — | no | 1 |
| 18 | A | `tests/test_b107_trial_end_flush.py` | py | 26 | none | W | no | 1 |
| 19 | A | `tests/test_b120_default_obj_scratch.py` | py | 5 | none | D | no | 1 |
| 20 | A | `tests/test_b160_step1_run_identity.py` | py | 20 | none | — | no | 1 |
| 21 | A | `tests/test_b39_s149_no_alias_write.py` | py | 4 | none | D | git | 1 |
| 22 | A | `tests/test_chapter1_p0_corrections.py` | sc | 0 | none | D | no | 1 |
| 23 | A | `tests/test_d4_attack_s552b.py` (added) | py | 16 | none | D | no | 1 |
| 24 | A | `tests/test_d4_attack_s552b_q7.py` (added) | py | 11 | none | — | no | 1 |
| 25 | A | `tests/test_dataset_histories.py` | py | 60 | none | D | no | 1 |
| 26 | A | `tests/test_discovery_boundary.py` (changed) | sc | 0 | `S95A_SCRATCH` = own folder under OUT (runner) | W D | git | 1 |
| 27 | A | `tests/test_extract_pwc_bundle.py` | sc | 0 | none | W D | no | 1 |
| 28 | A | `tests/test_gate12_cleantree_admission.py` | sc | 0 | none | D H | git | 2 |
| 29 | A | `tests/test_gate_prod_shape_scoping.py` | sc | 0 | none | W D | git | 1 |
| 30 | A | `tests/test_gate_reservation.py` | py | 27 | none | D | no | 1 |
| 31 | A | `tests/test_hash_policy_b1_b6.py` | py | 12 | none | D H | git | 2 |
| 32 | A | `tests/test_item4c_history_binding.py` | sc | 0 | `--out @OUTF@/item4c`; `--out` under OUT (its default is the clone's logs/) | W D H | git | 2 |
| 33 | A | `tests/test_loop_entry_replay.py` | py | 12 | none | D H | git | 2 |
| 34 | A | `tests/test_loop_wiring.py` | py | 10 | none | D H | git | 2 |
| 35 | A | `tests/test_miner_skip_switch.py` | sc | 0 | none | W D | git | 1 |
| 36 | A | `tests/test_owner_land_cwd_guard.py` | py | 20 | none | D H | git | 2 |
| 37 | A | `tests/test_owner_land.py` | sc | 0 | none | W D H | git + docs | 2 |
| 38 | A | `tests/test_proof_select.py` | py | 287 | none | W D | git + docs | 1 |
| 39 | A | `tests/test_pwc_backup_stage2.py` | sc | 0 | none | W D | no | 1 |
| 40 | A | `tests/test_pwc_backup_stage3.py` | sc | 0 | none | W D | git | 1 |
| 41 | A | `tests/test_pwc_backup_step1.py` | sc | 0 | none | W D | git | 1 |
| 42 | A | `tests/test_pwc_stage1.py` | sc | 0 | none | W D | git | 1 |
| 43 | A | `tests/test_pwc_stage3_r1_fixes.py` | sc | 0 | none | W D | git | 1 |
| 44 | A | `tests/test_registry_ll_register.py` | py | 9 | none | D | git | 1 |
| 45 | A | `tests/test_registry_repair.py` | py | 5 | none | D | git | 1 |
| 46 | A | `tests/test_s172_admission_binding.py` | sc | 0 | none | D | git | 1 |
| 47 | A | `tests/test_s172_d6_1_flush_durability.py` | sc | 0 | none | — | git | 1 |
| 48 | A | `tests/test_s172_d6_2_checkpoint_reconciliation.py` | sc | 0 | none | D | git | 1 |
| 49 | A | `tests/test_s172_miner_seed_start.py` | sc | 0 | none | W D | git | 1 |
| 50 | A | `tests/test_s172_phase1_scaffolding.py` | sc | 0 | none | W D | no | 1 |
| 51 | A | `tests/test_s172_phase4_coordinator.py` | sc | 0 | none | W D H | git | 2 |
| 52 | A | `tests/test_s172_phase5_d1_engine.py` | sc | 0 | none | W D | no | 1 |
| 53 | A | `tests/test_s172_phase5_d3_0_encoding_contract.py` | sc | 0 | none | — | no | 1 |
| 54 | A | `tests/test_s172_phase5_d3_25_candidate_ingress.py` | sc | 0 | none | W | no | 1 |
| 55 | A | `tests/test_s172_phase5_d3_5_finalizer.py` | sc | 0 | none | D | no | 1 |
| 56 | A | `tests/test_s172_phase5_d3_columnizer.py` | sc | 0 | none | — | no | 1 |
| 57 | A | `tests/test_s172_phase5_d6_production_adapter.py` | sc | 0 | none | W D | git | 1 |
| 58 | A | `tests/test_s172_phase5_d6_threshold_path.py` | sc | 0 | none | W | no | 1 |
| 59 | A | `tests/test_s172_phase6_p05_dataset_authority.py` | sc | 0 | none | W D | git | 1 |
| 60 | A | `tests/test_s172_process_sharded_import_gate.py` | sc | 0 | none | W D | no | 1 |
| 61 | A | `tests/test_s172_resolved_execution_set.py` | sc | 0 | none | W D | no | 1 |
| 62 | A | `tests/test_s172_run4_routing_patch.py` | sc | 0 | none | W D | git | 1 |
| 63 | A | `tests/test_s172_small_repairs_part3.py` | sc | 0 | none | D | git | 1 |
| 64 | A | `tests/test_s172_staging_backpressure.py` | sc | 0 | none | W D | git | 1 |
| 65 | A | `tests/test_s172_staging_partb.py` | sc | 0 | none | W | no | 1 |
| 66 | A | `tests/test_s172_threshold_propagation.py` (changed) | sc | 0 | none | W D H | git | 2 |
| 67 | A | `tests/test_s172_window_anchor_brief_i.py` | sc | 0 | none | W D | git | 1 |
| 68 | A | `tests/test_seed_domain_cursor_amendment.py` | sc | 0 | none | D | git | 1 |
| 69 | A | `tests/test_stage4_miner_launch.py` | sc | 0 | none | W D | git | 1 |
| 70 | A | `tests/test_step0_switches_item6c.py` | sc | 0 | none | D H | git | 2 |
| 71 | A | `tests/test_step0_trse_repair.py` | sc | 0 | none | D H | git | 2 |
| 72 | A | `tests/test_step1_b123_d4_s409a_lock.py` (changed) | py | 59 | none | D | no | 1 |
| 73 | A | `tests/test_step1_b123_d4_s424a_ofd.py` (changed) | py | 33 | none | W D | no | 1 |
| 74 | A | `tests/test_step1_b123_d4_s434a_launch.py` (changed) | py | 105 | none | D | git | 1 |
| 75 | A | `tests/test_step1_b123_d4_s434a_m10.py` (changed) | py | 3 | none | D | no | 1 |
| 76 | A | `tests/test_step1_b123_d4_s550a_r5.py` (changed) | py | 18 | none | D | no | 1 |
| 77 | A | `tests/test_step1_b123_published_trial_config.py` (changed) | py | 530 | none | W | no | 1 |
| 78 | A | `tests/test_step1_b123_s359a_round.py` | py | 67 | none | — | no | 1 |
| 79 | A | `tests/test_step1_b123_s363a_round.py` | py | 14 | none | D | no | 1 |
| 80 | A | `tests/test_step1_b123_s367a_round.py` | py | 9 | none | D | no | 1 |
| 81 | A | `tests/test_step1_b123_s370a_round.py` (changed) | py | 6 | none | D | no | 1 |
| 82 | A | `tests/test_step1_b123_s375a_round.py` | py | 6 | none | — | no | 1 |
| 83 | A | `tests/test_step1_b123_s379a_round.py` | py | 7 | none | — | no | 1 |
| 84 | A | `tests/test_step1_bayes_storage_path.py` | sc | 0 | none | D | git | 1 |
| 85 | A | `tests/test_step1_credit_wal.py` | sc | 0 | none | D | git | 1 |
| 86 | A | `tests/test_step1_random_screen.py` | sc | 0 | none | D | git | 1 |
| 87 | A | `tests/test_step1_screen.py` | sc | 0 | none | W D | git | 1 |
| 88 | A | `tests/test_step1_search_record_stage1.py` (changed) | sc | 0 | none | W D | no | 1 |
| 89 | A | `tests/test_u34b_fix3_s407a.py` | py | 14 | none | D | no | 1 |
| 90 | A | `tests/test_u34b_step1.py` | py | 29 | none | W D | git | 1 |
| 91 | A | `tests/test_walk_forward_gate_attack_leak.py` | py | 11 | none | D | no | 1 |
| 92 | A | `tests/test_watcher_applied_record.py` | py | 44 | none | D | git | 1 |
| 93 | A | `tests/test_watcher_loop_lane_a.py` | sc | 0 | none | D | git | 1 |
| 94 | A | `tests/test_window_anchor_brief2.py` | sc | 0 | none | W D | git | 1 |
| 95 | A | `tests/verify_s405a/test_verify_s405a.py` | py | 11 | none | — | no | 1 |
| 96 | A | `tests/verify_s406a/test_verify_s406a.py` | py | 8 | none | W D | no | 1 |
| 97 | B | `scripts/todo_landing_check.py` | sc | — | `--base @BASE@ --include-untracked`; none | D | git + docs | 1 |
| 98 | B | `tests/test_why_report_flags.py` | py | — | none | D | git + docs | 1 |
| 99 | B | `tests/test_switch_check.py` | py | — | `E2E_SELFTEST_DIR` under OUT (runner) | D | git | 1 |
| 100 | B | `tests/test_step23_auto_proof.py` | py | — | none | W D | git + docs | 1 |
| 101 | B | `tests/test_watcher_dispatch_nollm_notify.py` | py | — | none | D | no | 1 |
| 102 | B | `tests/test_watcher_retries_zero_r18.py` | py | — | none | D | no | 1 |
| 103 | B | `tests/test_benching_switch.py` | py | — | none | D H | git | 2 |
| 104 | B | `tests/test_r19_score_carryover.py` | py | — | none | D | git | 1 |
| 105 | B | `tests/test_walk_forward_gate_core.py` | py | — | none | — | no | 1 |
| 106 | C | `tests/test_b136_step5_all_families_failed.py` | py | — | none | D | git + docs | 1 |
| 107 | C | `tests/test_proof_select_measured.py` | py | — | none | D H | git + docs | 2 |
| 108 | C | `tests/test_s81b_stale_chunk_off.py` | sc | — | `--out @NEW@/logs/proof_d4/s81b`; none | W D H | git + docs | 2 |
| 109 | C | `tests/test_selfplay_trend_record.py` | sc | — | none | D | git + docs | 1 |
| 110 | C | `tests/test_step3_stale_chunk_repro.py` | sc | — | `--out logs/proof_d4/step3_stale_chunk_repro`; none | W D H | git + docs | 2 |
| 111 | C | `tests/test_step6_open_items_h2_s5_a6.py` | py | — | none | D H | git + docs | 2 |
| 112 | C | `tests/test_todo_landing_check.py` | py | — | none | D | git + docs | 1 |

**Named but not in the list** (not test files; no pass/fail of their own on this change; each is run, if at all,
by a listed test): `scripts/beta_relay.py`, `scripts/check_discovery_admission.py`, `scripts/compare_engine_outputs.py`,
`scripts/diagnostics/e2e_build_run_copy.py`, `scripts/diagnostics/e2e_grader.py`, `scripts/extract_miner_bundle.py`,
`scripts/extract_pwc_bundle.py`, `scripts/extract_search_bounds_snapshot.py`, `scripts/gate12_cleantree_gate.py`,
`scripts/gate12_concurrency_sampler.py`, `scripts/make_loop_workspace.py`, `scripts/owner_land.py`,
`scripts/proof_select.py`, `scripts/pwc_sieve_filter_import_proof.py`, `scripts/step0_landing_refresh.py`,
`tests/attack_s332a/b123_s363a_cli_probe.py`, `tests/attack_s332a/b123_s367a_config_file_probe.py`,
`tests/attack_s408a/mutants_s408a.py`, `tests/attack_s418a/s418a_proc_locks_churn.py`,
`tests/attack_s418a/s418a_writes.py`, `tests/attack_s95x/probe_s95x.py`, `tests/b123_d4_lock_probe.py`,
`tests/b123_d4_s424a_fork_helper.py`, `tests/b123_d4_s434a_launch_helper.py`,
`tests/capture_miner_seed_start_zero_control.py`, `tests/capture_run4_clean_control.py`,
`tests/fixtures/l5_fresh_process_probe.py`, `tests/fixtures/loop_replay/loop_harness.py`, `tests/fixtures/run4_launch.sh`,
`tests/fixtures/run4_search_fixture.py`, `tests/gate_s172_prod_shape.py`, `tests/phase6/sampler_control_arm.py`,
`tests/phase6/wall_ab_gate.py`, `tests/s552b_driver.py` (added; driven by `tests/test_d4_attack_s552b.py`),
`tests/smoke_s172_phase5_d6_zeus_single_gpu.py`. `tests/attack_s387a/test_s387a_attacks.py` names
`scripts/todo_landing_check.py` in a docstring only. It is left out, as the U2, B193 and K3/B189 lists left it out.

**Not zero on BASE too, measured by s557a in both trees** (same lines after the paths are normalised):
`tests/test_step1_search_record_stage1.py` (5 PASS / 41 FAIL lines, SENTINEL FAIL: no `daily3_current.json` pointer
manifest on this box) and `tests/test_s172_threshold_propagation.py` (GATES 3/5, 1 FAIL `G-MINER-UNCHANGED`,
1 UNAVAILABLE; MUTANTS 3/3). `tests/test_s172_phase4_coordinator.py`: Gate 22 is red from untracked files by design
(READY_s550a). s557a did not run it.
