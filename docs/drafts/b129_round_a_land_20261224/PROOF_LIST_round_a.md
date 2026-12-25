# Loop-back round A landing: targeted proof list on `6f70b93` (s760a)

Base: 6f70b93c201bb898f055499b6dd2f2122d0befb3, then `package_A-G_s749a.diff` and `package_A-W_s749a.diff` (this folder), then `todo_edit.diff` and this folder.

**105 files: 99 for the Kamrui, 6 for VM101.** NEW only, one form per file. For the lead and the finisher; **nothing here was run as a proof** (s760a ran no test).

## How the list was made

Rule: `CLAUDE.md`, proof routine item 1: every test file that imports or names a changed path, every test file the package adds or changes, and `docs/PROOF_CORE_LIST.md`; the brief adds every existing end-to-end test that reaches a changed module through a program it starts. Made by text search (`/bin/grep`, which reads `.gitignore`d files too) over every `.py` and `.sh` file of the `git archive` tree with the package applied, outside `docs/`, `logs/`, `data/` and `backups/`, in `tests/` or named `test_*`, plus the three attack files the package changes under `docs/drafts/`.

| Why | Meaning | Files |
|---|---|---|
| PKG | a test file the package adds or changes | 8 |
| NAME | names `watcher_agent`, `gate12_launch`, `gate12_coordinator_witness`, or the file name of a test file the package changes | 71: the other 86 of the 94 name hits, less 15 helpers left out below |
| IMP | does not name a changed path, but imports the `agents` package: `agents/__init__.py:32` imports `agents.watcher_agent`, so the changed file is loaded | 20 test files (22 hits; 2 are fixtures, left out below) |
| core | `docs/PROOF_CORE_LIST.md` | 13: 6 only here, 6 also NAME, 1 also PKG |

**IMP is wider than B119's list,** which counted a name only. By the rule's word "imports", loading `agents.watcher_agent` through the package counts; the lead may drop the IMP rows by ruling, and the report says so.

**End-to-end tests that start a program which reaches a changed module:** the programs that start `agents/watcher_agent.py` or `gate12_launch.sh` (found by grep: `gate12_launch.sh`, `benchmark_sample_sizes.sh`, `dataset_split.py`, `preseed_s164_study.py`, `run_5m.sh`, `s145r1_smoke_tests.sh`, `s170_run_stability_curve.sh`, `scripts/probe_phase_C_stability.sh`, `sweep_preprod.sh`, `sweep_run1.sh`, `sweep_test.sh`) are named by no test file outside the NAME set. Two tests name `scripts/launch_fleet_manual.sh` (`test_miner_no_torch.py`, `test_s172_d6_integration_repair.py`), which names `gate12_launch.sh` only in a comment (`:178`); they are not added. Tests that start `agents/watcher_agent.py` itself name it and are in NAME.

**Form:** for files in B119's list, its form (`pytest --collect-only` there). For the others, by reading: test functions present, `py`; only a `__main__` block, `sc`. `test_watcher_b109_loopback.py` is long: s756a ran it in four parts.

**Arguments and variables** are copied from B119's list (`docs/drafts/b119_landing_set_20261223/PROOF_LIST_B119.md`), with `proof_b119` changed to `proof_round_a`; `@NEW@`, `@OUT@`, `@ST@` and `@TD@` mean what they mean in B119's runner (`run_b119_proof.sh`). The finisher writes the runner.

**Where:** the Kamrui under its rule (`MemoryMax=4G` per job, at most four test jobs, 6 GB available at each start); VM101 for the six that need its folders or host name. A job killed at the limit is told to the owner at once and may be rerun on VM101 alone. The highest peak s756a measured on these package files was 201,404 kB.

**Compare:** a red is compared by name with the BASE cache of main `6f70b93`; a red not in the cache is rerun alone in both. The 83 reds of `attack5_s211a.py` (55) and `attack6_s220a.py` (28) are known: names and the place of their failure text in `KNOWN_REDS_83.txt`. "B119:" notes come from B119's list and its proof record, on other bases; they are not results on this base.

**Two files run on the landed commit, not before:** `tests/test_stage4_miner_launch.py` (its check L-APPLY wants `gate12_launch.sh` equal to HEAD) and `tests/test_s172_phase4_coordinator.py` (Gate 22 reds on any untracked `.py`; `attack_s756a/probes/` in this folder holds `.py` files).

## The list

| # | File | Form | Where | Why | Arguments | Variables | Known red or note |
|---|---|---|---|---|---|---|---|
| 1 | `docs/drafts/watcher_b109_20261210/attack5_s211a.py` | py | Kamrui | PKG | - | - | **55 known reds** (`KNOWN_REDS_83.txt`); s749a, s756a: 55 red, 37 passed |
| 2 | `docs/drafts/watcher_b109_20261210/attack6_aux_s220a.py` | py | Kamrui | PKG | - | - | s749a, s756a: 23 passed |
| 3 | `docs/drafts/watcher_b109_20261210/attack6_s220a.py` | py | Kamrui | PKG | - | - | **28 known reds** (`KNOWN_REDS_83.txt`); 44 passed. Reads every tracked file under 5 MB outside `docs/` and `tests/` (s756a) |
| 4 | `tests/test_attack_s467a_b143_b144.py` | py | Kamrui | PKG | - | - | s749a, s756a: 26 passed; needs git (s756a); B119: green with `tests_only_s467a.diff`; 1 red without it |
| 5 | `tests/test_gate12_b109_round_a.py` | py | Kamrui | PKG | - | - | s749a, s756a: 41 passed. Beta: 8 UNAVAILABLE where sockets are refused (EPERM) |
| 6 | `tests/test_watcher_b109_loopback.py` | py | Kamrui | PKG | - | - | s749a: 219 passed; s756a ran it in four parts, one after the other |
| 7 | `tests/test_watcher_b109_round_a.py` | py | Kamrui | PKG | - | - | s749a, s756a: 139 passed |
| 8 | `tests/test_why_report_flags.py` | py | Kamrui | PKG,core | - | - | s749a, s756a: 32 passed |
| 9 | `tests/attack2_item7/test_gate_core.py` | py | Kamrui | NAME | - | - | - |
| 10 | `tests/attack_s299a/test_s299a_attacks.py` | py | Kamrui | NAME | - | - | B119: red on main: 7 (lead, BASE `b11ce2f`) |
| 11 | `tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py` | py | Kamrui | NAME | - | - | - |
| 12 | `tests/attack_s404a/test_attack_s404a.py` | py | Kamrui | NAME | - | - | - |
| 13 | `tests/attack_s433a/test_s433a_f2_attack.py` | py | Kamrui | NAME | - | - | - |
| 14 | `tests/test_1b_step6_nn_refusal.py` | sc | Kamrui | NAME | `--out @ST@/s6nn` | - | B119: red in the B150 proof in both trees (`S6NN.cli_exit_codes`), green in the B35 proof |
| 15 | `tests/test_attack_s451a_b143_b144.py` | py | Kamrui | NAME | - | - | - |
| 16 | `tests/test_attack_s478a_b143_b144.py` | py | Kamrui | NAME | - | - | s749a, s756a: 27 passed, 1 expected failure |
| 17 | `tests/test_attack_s488a_b143_b144.py` | py | Kamrui | NAME | - | - | - |
| 18 | `tests/test_b136_step5_all_families_failed.py` | py | Kamrui | NAME | - | - | - |
| 19 | `tests/test_b35_attack_s566a.py` | py | Kamrui | NAME | - | - | - |
| 20 | `tests/test_b35_step2_pin_default.py` | py | Kamrui | NAME | - | - | the package changes no manifest (see the report); B119: **NEW RED with this set: 1 of 87** (`test_keep_other_manifests_have_no_bool_flag_args_and_apply_off`); READY, FOR THE OWNER 1 |
| 21 | `tests/test_b94_held_sidecar.py` | py | Kamrui | NAME | - | - | - |
| 22 | `tests/test_c13_audit_result_g.py` | py | Kamrui | NAME | - | `G_BASE_ROOT=@OUT@/tree_2eb65de G_SELFTEST_DIR=@ST@/g` | - |
| 23 | `tests/test_cache_policy_v7.py` | sc | Kamrui | NAME | - | - | - |
| 24 | `tests/test_f2_r1_beside_pointer.py` | py | Kamrui | NAME | - | - | - |
| 25 | `tests/test_flag_model_binding.py` | py | Kamrui | NAME | - | - | - |
| 26 | `tests/test_gate12_cleantree_admission.py` | sc | VM101 | NAME | - | - | reads `~/gate12_attempt3_20260810_200824/` (B119); READY r3: needs VM101 |
| 27 | `tests/test_gate12_concurrency_sampler.py` | sc | Kamrui | NAME | - | - | - |
| 28 | `tests/test_gate12_gpu_gate.py` | sc | VM101 | NAME | - | - | READY r3: needs VM101; on the Kamrui it stops at the host name (B119) |
| 29 | `tests/test_loop_entry_replay.py` | py | VM101 | NAME | - | `LOOP_TEST_DIR=@ST@/lt` | OWED (brief). B119: red on main E09, E28 on VM101; fresh clone, first |
| 30 | `tests/test_loop_wiring.py` | py | VM101 | NAME | - | `LOOP_TEST_DIR=@ST@/lt GRADING_SELFTEST_DIR=@ST@/gl` | OWED (brief). B119: 10 passed on VM101; fresh clone, second |
| 31 | `tests/test_miner_skip_switch.py` | sc | Kamrui | NAME | - | - | - |
| 32 | `tests/test_owner_land_cwd_guard.py` | py | Kamrui | NAME | - | - | - |
| 33 | `tests/test_owner_land.py` | sc | Kamrui | NAME | - | - | - |
| 34 | `tests/test_preflight_cleanup_r1_fixes.py` | sc | Kamrui | NAME | - | - | B119: red in the B35 proof (with B35); no BASE read by me |
| 35 | `tests/test_proof_select.py` | py | Kamrui | NAME | - | - | - |
| 36 | `tests/test_pwc_backup_stage3.py` | sc | Kamrui | NAME | - | - | B119: red on main (B161 BASE) |
| 37 | `tests/test_registry_ll_register.py` | py | Kamrui | NAME,core | - | `E2E_SELFTEST_DIR=@ST@/e2e` | B119: red without B119 too: `test_ll_argv_behaviour`, same assertion text (run here) |
| 38 | `tests/test_s172_admission_binding.py` | sc | Kamrui | NAME | - | - | B119: red on main: 9 (B143 record) |
| 39 | `tests/test_s172_d6_2_checkpoint_reconciliation.py` | sc | Kamrui | NAME | - | - | B119: red on main (B161 BASE) |
| 40 | `tests/test_s172_d6_liveness_gate.py` | sc | VM101 | NAME | - | - | READY r3: needs VM101 (`~/d6_dryrun2_riglogs_20260814`, B35 proof) |
| 41 | `tests/test_s172_phase4_coordinator.py` | sc | Kamrui | NAME | - | - | Gate 22 is red while any `.py` is untracked; this landing adds `.py` files under the record folder: **run on the landed commit**; B119: red in the B35 proof (with B35); no BASE read by me |
| 42 | `tests/test_s172_phase6_p05_dataset_authority.py` | sc | Kamrui | NAME | - | - | B119: red on main (B161 BASE); reads the clone's dataset files: INCOMPLETE unless the lead copies them in |
| 43 | `tests/test_s172_resolved_execution_set.py` | sc | Kamrui | NAME | - | - | B119: red in the B35 proof: host name (s548a: 21 in BASE and NEW) |
| 44 | `tests/test_s172_run4_routing_patch.py` | sc | Kamrui | NAME | - | - | B119: red on main: 25/26 (B161 BASE) |
| 45 | `tests/test_s172_staging_backpressure.py` | sc | Kamrui | NAME | - | - | - |
| 46 | `tests/test_s172_staging_partb.py` | sc | Kamrui | NAME | - | - | - |
| 47 | `tests/test_s295a_lock_and_trap.py` | py | Kamrui | NAME | - | - | - |
| 48 | `tests/test_s453a_b119_attack.py` | py | Kamrui | NAME | - | - | - |
| 49 | `tests/test_s477a_b119_attack.py` | py | Kamrui | NAME | - | - | - |
| 50 | `tests/test_seed_domain_cursor_amendment.py` | sc | Kamrui | NAME | - | - | B119: red on main (B161 BASE) |
| 51 | `tests/test_stage4_miner_launch.py` | sc | Kamrui | NAME | - | - | READY r3: red until the launcher is committed (L-APPLY wants `gate12_launch.sh` equal to HEAD): **run on the landed commit** |
| 52 | `tests/test_step0_switches_item6c.py` | sc | Kamrui | NAME | - | - | - |
| 53 | `tests/test_step0_trse_repair.py` | sc | Kamrui | NAME | - | - | - |
| 54 | `tests/test_step1_b123_d4_s409a_lock.py` | py | Kamrui | NAME | - | - | - |
| 55 | `tests/test_step1_b123_published_trial_config.py` | py | Kamrui | NAME | - | - | - |
| 56 | `tests/test_step1_random_screen.py` | sc | Kamrui | NAME | - | - | - |
| 57 | `tests/test_step1_search_record_stage1.py` | sc | Kamrui | NAME | - | - | B119: red in the B35 proof: reads the clone's `daily3.json`; INCOMPLETE unless the lead copies it in |
| 58 | `tests/test_step23_auto_proof.py` | py | VM101 | NAME,core | - | - | B119: 21 passed on VM101; 13 red on the Kamrui (host name) |
| 59 | `tests/test_step23_runtree_endpoints_build.py` | py | Kamrui | NAME | - | - | - |
| 60 | `tests/test_step2_recheck_inputs_s109f.py` | sc | Kamrui | NAME | - | - | B119: red in the B35 proof (needs `~/run06r1b_20261205`) |
| 61 | `tests/test_step3_history_guard.py` | py | Kamrui | NAME | - | - | - |
| 62 | `tests/test_step5_old_vmap_guard.py` | py | Kamrui | NAME | - | - | - |
| 63 | `tests/test_switch_check.py` | py | Kamrui | NAME,core | - | `E2E_SELFTEST_DIR=@OUT@/fixtures/switch_check_run` | - |
| 64 | `tests/test_walk_forward_gate_apply.py` | py | Kamrui | NAME | - | `U3_TEST_TMP=@TD@` | - |
| 65 | `tests/test_walk_forward_gate_blind.py` | py | Kamrui | NAME | - | `WF_GATE_BLIND_ROOT=@ST@/wfb` | - |
| 66 | `tests/test_walk_forward_gate_core.py` | py | Kamrui | NAME,core | - | - | - |
| 67 | `tests/test_walk_forward_gate_loop_hook.py` | py | Kamrui | NAME | - | `U3_TEST_TMP=@TD@` | - |
| 68 | `tests/test_watcher_applied_record.py` | py | Kamrui | NAME | - | - | - |
| 69 | `tests/test_watcher_b143_b144_proposal.py` | py | Kamrui | NAME | - | - | - |
| 70 | `tests/test_watcher_b143_b144.py` | py | Kamrui | NAME | - | - | - |
| 71 | `tests/test_watcher_dispatch_nollm_notify.py` | py | Kamrui | NAME,core | - | - | - |
| 72 | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | py | Kamrui | NAME | - | - | - |
| 73 | `tests/test_watcher_followup_repairs.py` | sc | Kamrui | NAME | - | - | - |
| 74 | `tests/test_watcher_llm_integration.py` | py | Kamrui | NAME | - | - | - |
| 75 | `tests/test_watcher_loop_lane_a.py` | sc | Kamrui | NAME | - | `WL_SELFTEST_DIR=@ST@/wl` | - |
| 76 | `tests/test_watcher_retries_zero_r18.py` | py | Kamrui | NAME,core | - | - | - |
| 77 | `tests/test_watcher_safety_repairs.py` | sc | Kamrui | NAME | - | - | - |
| 78 | `tests/test_why_report_auto.py` | sc | Kamrui | NAME | `--out @NEW@/data/proof_round_a/why_auto` | - | - |
| 79 | `test_watcher_agent.py` | py | Kamrui | NAME | - | - | B119: red on main: 2 (lead, BASE `b11ce2f`) |
| 80 | `tests/attack2_item7/test_io_apply.py` | py | Kamrui | IMP | - | - | - |
| 81 | `tests/attack2_item7/test_res_leak.py` | py | Kamrui | IMP | - | - | - |
| 82 | `tests/test_b119_compare_k_folds.py` | py | Kamrui | IMP | - | - | - |
| 83 | `tests/test_b150_r2c_s481a.py` | py | Kamrui | IMP | - | - | - |
| 84 | `tests/test_b179_no_final_before_target.py` | py | Kamrui | IMP | - | - | - |
| 85 | `tests/test_ch14_diag_wave2.py` | py | Kamrui | IMP | - | - | - |
| 86 | `tests/test_dataset_histories.py` | py | Kamrui | IMP | - | - | - |
| 87 | `tests/test_s463a_b119_attack.py` | py | Kamrui | IMP | - | - | - |
| 88 | `tests/test_s468a_b119_attack.py` | py | Kamrui | IMP | - | - | - |
| 89 | `tests/test_walk_forward_gate_attack_apply.py` | py | Kamrui | IMP | - | - | - |
| 90 | `tests/test_walk_forward_gate_attack_failopen.py` | py | Kamrui | IMP | - | - | - |
| 91 | `tests/test_walk_forward_gate_attack_res.py` | py | Kamrui | IMP | - | - | - |
| 92 | `tests/test_walk_forward_gate_attack_stats.py` | py | Kamrui | IMP | - | - | - |
| 93 | `tests/test_walk_forward_gate_e2e.py` | py | Kamrui | IMP | - | - | - |
| 94 | `tests/test_walk_forward_gate_s99f3.py` | py | Kamrui | IMP | - | - | - |
| 95 | `tests/test_wf_arm_pools_s284a.py` | py | Kamrui | IMP | - | - | - |
| 96 | `test_subphase1.py` | py | Kamrui | IMP | - | - | - |
| 97 | `test_subphase2.py` | py | Kamrui | IMP | - | - | - |
| 98 | `test_subphase3.py` | py | Kamrui | IMP | - | - | - |
| 99 | `test_subphase4.py` | py | Kamrui | IMP | - | - | - |
| 100 | `tests/test_b106_finalizer_alias_guard.py` | py | Kamrui | core | - | - | - |
| 101 | `tests/test_b107_trial_end_flush.py` | py | Kamrui | core | - | - | - |
| 102 | `tests/test_b39_s149_no_alias_write.py` | py | Kamrui | core | - | - | - |
| 103 | `tests/test_benching_switch.py` | py | Kamrui | core | - | - | - |
| 104 | `tests/test_r19_score_carryover.py` | py | Kamrui | core | - | - | - |
| 105 | `tests/test_registry_repair.py` | py | Kamrui | core | - | - | - |

**Left out (not test files):**

| File | Why |
|---|---|
| `tests/attack_s418a/s418a_writes.py` | helper, loaded by its attack test |
| `tests/b123_d4_lock_probe.py` | probe helper, loaded by `test_step1_b123_d4_s409a_lock.py` |
| `tests/capture_run4_clean_control.py` | Run 4 live script, capture or fixture; not run (as B119) |
| `tests/capture_run4_search_control.py` | Run 4 live script, capture or fixture; not run (as B119) |
| `tests/fixtures/l5_fresh_process_probe.py` | Run 4 live script, capture or fixture; not run (as B119) |
| `tests/fixtures/loop_replay/loop_harness.py` | helper or fixture, loaded by listed files (as B119) |
| `tests/fixtures/loop_replay/observer/sitecustomize.py` | helper or fixture, loaded by listed files (as B119) |
| `tests/fixtures/run4_launch.sh` | Run 4 live script, capture or fixture; not run (as B119) |
| `tests/fixtures/run4_pin_harness.py` | Run 4 live script, capture or fixture; not run (as B119) |
| `tests/fixtures/run4_search_fixture.py` | Run 4 live script, capture or fixture; not run (as B119) |
| `tests/mutate_e2e_grader.py` | mutant runner, not a test file (as B119) |
| `tests/run4_prelaunch_provenance_check.py` | Run 4 live script, capture or fixture; not run (as B119) |
| `tests/s109b_watcher_fixes_mutants.py` | mutant runner, not a test file (as B119) |
| `tests/s109h_dispatch_nollm_notify_mutants.py` | mutant runner, not a test file (as B119) |
| `tests/why_flags_mutants.py` | mutant runner, not a test file (as B119) |
| `tests/fixtures/wf_gate/u2/doubles/walk_forward_gate_apply.py` | fixture double, loaded by listed files |
| `tests/fixtures/wf_gate/u4/u4_fixtures.py` | fixture, loaded by listed files |
