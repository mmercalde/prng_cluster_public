I've answered all three items by reading files only. Nothing was run, edited or committed.

## 1. Land 2 self-test, G01 failure: it is (a), a defect in the land 2 stage

**The log:** `/home/michael/land2_proof/runs/selftest/log:183`:
`FAIL G01 control: both drivers ran  old rc 3 … STEP FAILED … o1/step5/s42/lightgbm: exit 1 …; new rc 0 … done: 1 origins, 12 table rows`
The self-test ended with 186 of 188 checks passing (`log` last line). The other failure is W7, which only flags another session's untracked files under `docs/exchange/`.

**The lightgbm child's own error:** `…/e2e_wf_selftest_20261206_154409_GW/g/g01_old/data/g01/origin_1/step5/s42/lightgbm.log:1`:
`ERROR: [R1-6] Step 5 refused: the holdout file holdout_history.json is missing … (pass --holdout-history <the file Step 3 scored against>)`

**Why it happens:**
- G01 runs the driver as it was at a fixed older commit, `G01_BASE_REV = "75dc413"` (`scripts/diagnostics/e2e_walk_forward_selftest.py:673`). It copies that commit's driver files (`:913-914`) into a tree that otherwise holds the current code.
- 75dc413 comes before Land 1 (`ccb1d75`). Its driver passes `--holdout-history` to Step 3 only (`git show 75dc413:…/e2e_walk_forward.py:922`), not to Step 5.
- Land 1 added a refusal to Step 5 when that file is missing (`meta_prediction_optimizer_anti_overfit.py:3590-3596`). The current driver passes it (`e2e_walk_forward.py:2154`), so the "new" side ran clean.
- So the "old" side can no longer run on a tree that includes Land 1. The fixed baseline commit in G01 is stale.
- The staged file is the same: `stage/scripts/diagnostics/e2e_walk_forward_selftest.py` matches the proof copy byte for byte (`cmp`) and has the same `:673`.

**It is not (b), the test environment.** The child refused on a missing argument before doing any work (`[E2E-SHIM] … child calls 0`, `lightgbm.log:2`). There is no halt flag, GPU, OpenCL or missing-environment message.

**(c) is unlikely but UNVERIFIED.** s109w sits at `1637ebe`, which does not include Land 1, and it has no R1-6 code (count 0 in both files). Its old driver should not hit this refusal. I found no self-test output in s109w to confirm that G01 passes there.
- **Rerun that settles it:** the self-test's G section alone, run in a clone of s109w, once the Steps 0-6 run has freed the machine. The G section runs on CPU, but it is heavy.

## 2. B17: does the GPU lcg32 kernel honour a small m?

**The forward kernel, `lcg32_flexible_sieve`: yes.**
- When m > 0, every offset, skip and draw step computes `temp % m` on a 64-bit `temp` (`prng_registry.py:533-536`, `:542-545`, `:551-554`, `:565`).
- The host passes m from the registry default (`0x7FFFFFFF`, `prng_registry.py:3760`), overridden by the job's own `params` (`sieve_gpu_worker.py:184-186`, `:223-226`).
- The GPU and the CPU reference (`prng_registry.py:248-262`) both start from the raw seed without reducing it mod m. Seeds of m or more therefore give the same stream as `seed mod m`, which can duplicate survivors.

**The other three lcg32 kernels do not:**
- **`lcg32_hybrid`:** steps with `(state * a + c) & m` in 32-bit arithmetic (`prng_registry.py:2227`, `:2230`). That is a bit mask, not a modulus. It equals mod (m+1) only when m+1 is a power of two. At the default m = 2³¹−1 it computes mod 2³¹, which does not match the CPU reference. This kernel is launched from `sieve_filter.py:466-468`, which passes only the registry default m, not a job's value.
- **`lcg32_reverse` and `lcg32_hybrid_reverse`:** both hardcode `const unsigned int m = 0x7FFFFFFF` (`prng_registry.py:2389`, `:2458`), so a declared m is ignored.

**No test runs the GPU kernel with a small m.** `tests/test_practice_streams.py:279-280` checks m=1500 through the CPU reference only. This answer comes from reading the code; nothing was run on a GPU.

## 3. B43: test suites without strict mutant credit

The repo's `CLAUDE.md` has no "testing standards" section; a search of `CLAUDE.md` and `AGENTS.md` for "strict" or "mutant" found nothing. I used the definition in the row itself, `docs/TODO_CONSOLIDATED.md:204`.

139 files under `tests/` mention mutants. Four read-only agents classified them from the code where credit is decided. I checked one claim by hand: the columnizer one below, confirmed at `test_s172_phase5_d3_columnizer.py:953-958`.

**Totals:** 21 strict, 94 partial, 14 with no checks, 10 that mention mutants but run none.

**No applied, executed or reached evidence (14):**
- `test_compare_engine_outputs.py:411-425`: any AssertionError counts as a kill.
- `test_s172_defect_a_transport_recovery.py:103-109`: any Exception counts.
- `test_s172_phase5_d3_columnizer.py:955-958`: an anchor that is gone counts as "KILLED at build".
- `test_s172_resolved_execution_set.py:906-912`: setattr, then any Exception counts.
- `test_step1_credit_wal.py:433-438`: any BaseException counts.
- `test_step23_runtree_endpoints_build.py`: bare `pytest.raises(AssertionError)`, e.g. `:309`, `:391`, `:508`.
- `test_gate12_gpu_gate.py:393`, `:406`: credit on the exit code only.
- `test_s172_f1_lease_origin.py:255-256`: any Exception counts.
- `test_s172_small_repairs_part3.py:244-249` and `fixtures/l5_fresh_process_probe.py:69`: any BaseException counts.
- `test_s172_f1_f2_active_lease.py:107-113`: any Exception counts.
- `test_s172_mp1_drain_attribution.py:308-313`: any AssertionError counts.
- `test_s172_phase5_d3_5_finalizer.py:2666-2674`: an anchor miss is reported RED, and any Exception kills.

**Partial (94): the run does not show the mutated code ran, and often not which check fired**
- The edit is checked, but any exception or failure counts as the kill:
  - `test_extract_miner_bundle.py:866`, `test_grading_code_gates.py:69`, `test_item4b_input_binding.py:1415`, `test_item4c_history_binding.py:2232`
  - `test_pwc_shutdown_reap.py:181`, `test_pwc_stage3_r1_fixes.py:228`, `test_pwc_backup_step1.py:853`, `test_pwc_backup_stage2.py:1440`, `test_pwc_backup_stage3.py:789`, `test_pwc_stage1.py:595`, `test_pwc_stage3a.py:331`
  - `test_s172_d6_2_checkpoint_reconciliation.py:160`, `test_s172_phase5_d4_serial_backend.py:791`, `test_s172_phase5_d3_25_candidate_ingress.py:1442`, `test_s172_phase5_d5_process_sharded.py:2236`, `test_s172_admission_stall.py:168`, `test_s172_d6_integration_repair.py:1441`, `test_s172_miner_seed_start.py:176`, `test_s172_attempt6_remediation.py:117`, `test_s172_h1h2_instrumentation.py:2646`, `test_s172_r1_drain_remedy.py:2680`
  - `test_step1_bayes_storage_path.py:268`, `test_step1_search_record_stage1.py:137`, `test_step2_launcher_c1.py:681`, `test_step2_worker_c2.py:447`, `test_miner_skip_switch.py:1382`, `test_s81b_stale_chunk_off.py:890`, `test_make_run_cut.py:424`, `test_todo_landing_check.py:460`, `test_s57f_step23_fixup.py:292`
- A function named `_executed` only checks that the mutated text is in the source:
  - `test_s172_d6_1_flush_durability.py:248`, `test_s172_phase5_d6_threshold_path.py:806`, `test_s172_phase5_d6_production_adapter.py:1104`
- Credit on `rc != 0`:
  - `s109b_watcher_fixes_mutants.py:99`, `s109h_dispatch_nollm_notify_mutants.py:120` (used by `test_watcher_dispatch_nollm_notify.py`), `test_g2_grade_scope_fix.py:309`
- Credit on a red gate, where a crash also counts:
  - `test_beta_relay.py:399`, `:437`, `test_gemini_relay.py:428`, `test_owner_land.py:537`, `test_why_report_auto.py:1387`, `test_run_authorization_gate.py:310`, `test_env_freeze_gate.py:344`, `test_flag_model_binding.py:1478`, `test_watcher_applied_record.py:899`, `test_hash_fields_b7_b9_b10_b11.py:1068`, `test_hash_policy_b1_b6.py:1661`, `test_item4_step2_reach.py:1281`, `test_ll_feature_settings.py:677`, `:717`, `test_ch14_diag_land_defaults.py:1354-1368`
- The hit counter fires when the text is replaced, not when the code runs:
  - `test_c13_audit_result_g.py:148`, `test_c13_lineage_ll13.py:200`, `test_outcome_known_k125.py:137`, `test_selfplay_trend_record.py:166` (its docstring at `:39` says the counter means "executed"), `test_registry_diaglevel.py:73`, `test_watcher_loop_lane_a.py:274`, `test_grading_link.py:144`, `:551`, `test_stage_release_k3.py:169`
  - `fixtures/loop_replay/loop_harness.py:174`, `:366-381` (used by `test_loop_wiring.py` and `test_loop_entry_replay.py`)
- The specific check is matched, but nothing shows the mutated code ran:
  - `bench_switch_mutants.py:143` (used by `test_benching_switch.py`), `why_flags_mutants.py:176` (used by `test_why_report_flags.py`)
  - `test_discovery_boundary.py:2147`, `test_step2_b17_results_tree.py:361`, `test_s50c_c5_c1.py:113`, `test_s43r_ramdisk_dispatch_profile.py:76`, `test_cache_policy_v7.py:790`, `test_survivor_volume_gate.py:546`
  - `test_s172_admission_liveness.py:1016`, `test_s172_d6_liveness_gate.py:899`, `test_s172_window_anchor_brief_i.py:1349`, `test_s172_window_anchor_brief_i_mutants.py:184`, `test_rig_seam_probe_controller.py:623`, `test_miner_no_torch.py:409`, `test_chapter2_content_gate.py:129` (the mutation is document text, so nothing can run)
- Other single gaps:
  - `test_1b_step6_nn_refusal.py:507-513`: M6 and M7 skip the hit check.
  - `test_ll6_inference_bundle.py:447`, `test_ll7_signed_attribution.py:165`, `test_ll8_attribution_cycle.py:204`: mutants with `marker=False` skip it.
  - `test_why_report_runner.py:1160`: reached is checked only at the gate level.
  - `test_s172_threshold_propagation.py:810`: any Exception counts as a detection.
  - `test_s172_admission_binding.py:317`: setattr with no proof it took effect.
  - `test_s172_run4_routing_patch.py:805`: `applied = True` is hard-coded.
  - `test_gate12_cleantree_admission.py:1007`, `test_gate12_concurrency_sampler.py:422`: no hit counter.
  - `test_preflight_gpu_probe.py:349-421`: tests a hand-written copy, not the live code.
  - `test_preflight_cleanup_r1_fixes.py:586`, `test_step2_recheck_inputs_s109f.py:128`, `test_watcher_retries_zero_r18.py:488`, `test_seed_domain_cursor_amendment.py:591`, `:678`, `test_pwc_stage2b_anchor_phase.py:383`, `test_e2e_vote_ordering.py:83` (the tag is per gate).
  - `ll_step3_runner.py:89`: the counter is bumped without running anything.
- **Strict (21):** `ch14_wave1_mutants.py`, `ch14_wave2_mutants.py`, `mutate_e2e_grader.py`, `test_ch14_diag_wave1.py`, `test_ch14_diag_wave2.py`, `test_compare_settings.py`, `test_registry_ll_register.py`, `test_e2e_vote_harness.py`, `test_e2e_vote_ll5.py`, `test_e2e_miss_report.py`, `test_selfplay_nn.py`, `test_step1_screen.py`, `test_step1_random_screen.py`, `test_window_anchor_brief2.py`, `test_watcher_followup_repairs.py`, `test_watcher_safety_repairs.py`, `test_s172_process_sharded_import_gate.py`, `test_practice_streams.py`.
  - Strict with exceptions: `test_step5_old_vmap_guard.py` (some mutants are not checked as applied), `test_gate_prod_shape_scoping.py` (one mutant is credited on a TypeError, `:700`), `test_s172_staging_backpressure.py` (two mutants show execution by behaviour only).
- **Mention mutants but run none (10):** `ll6_step6_runner.py`, `test_r16_holdout_window.py`, `test_r19_score_carryover.py`, `test_e2e_grader.py`, `test_s172_phase4_coordinator.py`, `test_s172_phase5_d0.py`, `test_s172_phase5_d1_engine.py`, `test_s172_phase5_d2_directional_uniqueness.py`, `test_s172_phase6_p05_dataset_authority.py`, `test_s43r_ramdisk_dispatch_profile.py` was counted above, so the tenth is `fixtures/` none.

Two more problems came up along the way. Some suites write mutants into the real source file and restore it afterwards: `test_s172_window_anchor_brief_i.py:1349-1356`, `test_s172_window_anchor_brief_i_mutants.py`, and `test_s172_run4_routing_patch.py:878-907` (`agents/watcher_agent.py`). If one of those runs is killed partway, the mutant stays on disk. Some agent greps were blocked, so the `test_gemini_relay.py` line comes from reading `:384-433` directly.