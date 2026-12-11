# PROOF s234a: fresh-copy proof of the B109 package (WATCHER loop-back limits), 2026-12-10/11

**Result: the proof does not pass as packaged.** One test that is green on main goes red with the package: `tests/test_why_report_flags.py::test_argv_builders_unchanged`. That test pins the text of `agents/watcher_agent.py` and does not know the B109 lines. Its mutant runner goes red with it. I found no change in WATCHER's behaviour with the switch off.

Nothing here measures hit rate. I changed no code and fixed nothing.

## Prior record

**Searches:** `PACKAGE_B109_FINAL.md`, `READY_s216a.md`, `READY_s204a.md`, `READY_s193a.md`, `ATTACK6_s220a.md` (sections named in the brief) and Beta's R1 review of X-B109-LIMITS; `/bin/grep -rnE "test_why_report_flags|why_flags|argv_builders"` over the package folder, the Beta request, the Beta review and `docs/TODO_CONSOLIDATED.md`; the same test name over all `.py` and `.md` files of main.

| Item | Label |
|---|---|
| D1, the pin in `test_why_report_flags.py` goes red with B109 | NEW for B109: no hit in the package or Beta's review. The pattern is ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:295` (row B85) records that an earlier WATCHER patch landed with edits to this same test file |
| D2, Gate 22 is red on uncommitted files | ALREADY RECORDED as a known property of that gate |
| The five red tests of attack 6 | ALREADY RECORDED, `ATTACK6_s220a.md` section 2 |
| `test_pwc_backup_stage3`, `test_seed_domain_cursor_amendment`, `test_s172_miner_seed_start` red on main | ALREADY RECORDED, `READY_s216a.md` |
| The other suites red on main | Not looked up one by one. Listed below as status |

**Not searched:** proposals, TB rulings, chapters, audits, backlog, leads, the host, ser8, the private repository.

## What was compared

| | BASE | NEW |
|---|---|---|
| Commit | `513224a`, main at the start | `a1f7597` |
| On top | nothing | the package, **uncommitted** (diff sha256 `bf5231e674108b6afc0f84cb29c43a6ebe384348fea704aa4aec3bfeb6345ed5`, plus its untracked files) |

- The two commits differ only in `docs/exchange/`. While this ran, main moved to `345da3d`, again only `docs/exchange/`.
- The four code files in NEW have the hashes in `PACKAGE_B109_FINAL.md`, checked before and after the run:

| File | sha256 as proved |
|---|---|
| `agents/watcher_agent.py` | `ae56091b46639a60d59ed7ae10d93280202f30cdb1bf04d09ebce08124d01eb6` |
| `utils/step1_search_ledger.py` | `ccf50bd56aeacc4652ffc52407b1913b946158a892d397f5b089b37115f2d4b7` |
| `watcher_policies.json` | `55925c6d3f38cd0ea9b3f9ba65da22bfd176f74983685ce3d37ddadeb803cc72` |
| `tests/test_watcher_b109_loopback.py` | `d9cf81af1ac2a6c60c7862ca97f4e8b646b66992cdf9a28460f46c45cf33360e` |

**How each suite ran.** Each had its own copy of the clone, in a sandbox with no network and no GPU, and with the rest of the disk read-only.

**Dataset pointer.** BASE and NEW got the same synthetic files: 18,068 random draws (seed 234), dates ending 2026-02-26 midday, and a matching `daily3_current.json`. Dataset sha256 `9194f63b14d423305ec77ce12885c9b0bd5de4b78fb8f1602c3d4ee786068ebc`. No real draw went into a clone.

## Every difference between BASE and NEW

135 suites ran on both sides. 130 give the same result, with the same red tests. 5 differ:

| # | Suite | BASE | NEW | What it is |
|---|---|---|---|---|
| D1 | `test_why_report_flags` | 32 pass | 31 pass, 1 red | **Newly red, and stays red after landing** |
| D1 | `why_flags_mutants` | 25 of 25 | 24 of 25 | Same cause: it first runs the suite above on an unmutated copy. Its 24 mutants are still killed |
| D2 | `test_s172_phase4_coordinator` | 63 of 63 | 62 of 63, Gate 22 red | Only because the package is uncommitted |
| D2 | `test_s172_phase5_d1_engine` | red | red, plus Gate 22 | Same: it runs the Phase 4 suite inside |
| D3 | `test_ch14_diag_land_defaults` | 1 red | the same 1 red | Same gates and results. The printed details differ because it trains small neural nets with random starts |

Four suites exist only in NEW: the package's own test file and the attack files. Their results are under "Package suites".

### D1: the pinned test

- The test rebuilds the older text of three WATCHER methods by undoing each recorded patch. B109 adds lines at the end of `_handle_escalate`, so the undo of the s109b patch no longer finds its text. The test stops with `StopIteration` (`tests/test_why_report_flags.py:541`).
- The three methods it guards, compared directly:
  - `_build_retry_params` and `_get_max_training_retries`: identical.
  - `run_step`: one added line, `self._step1_search_id = _s1_rec.search_id`. The code that builds the child command is unchanged.
- So this is a pin that was not updated, not a change in what WATCHER launches.
- By reading, repairing the undo alone is not enough. The test also refuses the new `run_step` line and counts every added line in the file, so the B109 lines must be registered there, as earlier patches were.
- The builder's suite lists, the attack reports and Beta's review do not name this suite.

### D2: Gate 22

Gate 22 refuses `.py` files that git sees as changed. I reran both suites on NEW with the package's files hidden from `git status` (nothing was committed). Phase 4 is then all green, and the Phase 5 suite has the same results as BASE. This should clear on landing.

## Package suites (NEW only)

| Suite | Result |
|---|---|
| `test_watcher_b109_loopback` | 219 of 219 |
| `attack5_s211a` | 92 of 92 |
| `attack6_s220a` | 67 pass, 5 red: the five recorded switch-on breaks, as expected |
| `attack6_aux_s220a` | 23 of 23 |

The five red tests: `test_window_finished_before_its_step1_published`, `test_take_over_only_takes_the_named_process`, `test_full_disk_in_a_living_process_does_not_block`, `test_refusal_text_is_true_when_steps_already_ran`, `test_the_text_holds_for_a_window_with_a_shorter_range[5]`.

## Direct checks (NEW)

| Check | Result |
|---|---|
| `py_compile` on the three Python files | ok |
| `watcher_policies.json` (not Python) | valid JSON |
| `step1_loopback.mode` as shipped | `"off"`; WATCHER's policy reader returns None, so the feature is inactive |
| Import of `agents.watcher_agent` | ok |
| `agents/watcher_agent.py --help` | exit 0. The only difference from BASE is the new `--take-over-window` option |
| `agents/watcher_agent.py --status` | exit 0 on both |

`--help` needs `PYTHONPATH=.`. Without it, both BASE and NEW fail with `No module named 'agents'`.

## Suites red on BASE: 29, with the same red tests on NEW

The one addition on NEW is Gate 22 (D2). These are not caused by the package, but they prove less about it: whatever a red test guards was not shown here.

Some are red because of this setup. `test_s172_window_anchor_brief_i` needs a GPU, `test_s172_phase6_p05_dataset_authority` needs the real published dataset file, and `test_c13_audit_result_g` needs an old code tree that I did not supply. `test_s172_admission_binding` counts 25 workers where it expects 26, probably also the hidden GPU; I did not confirm that. I did not trace every other cause.

- `test_step_runner` (6; same on NEW): ❌ Command Building; ❌ Command building failed: 1 validation error for StepManifest; ❌ Manifest Loading; ❌ Manifest loading failed: 1 validation error for StepManifest; ❌ Multi-Action Manifest; ❌ Multi-action manifest test failed: 1 validation error for StepManife
- `test_io_apply` (1; same on NEW): test_X3_2_reconcile_open_try_trusts_unverified_gate_result_pass
- `test_attack4` (1; same on NEW): test_A4_2d_peek_on_an_outcome_equal_geometry_is_not_seed_fixing
- `test_benching_switch` (1; same on NEW): test_snapshot_detects_a_write
- `test_c13_audit_result_g` (1; same on NEW): test_GA2_default_parity
- `test_ch14_diag_land_defaults` (1; same on NEW): BOUNDARY.negative_control_has_a_sibling_file no existing file under data/ outside --out
- `test_discovery_boundary` (1; same on NEW): G-NONSCREEN [NS-text] window_optimizer.py differs from 549b73a outside the
- `test_grading_link` (1; same on NEW): test_G61_default_sidecar_equals_main
- `test_hash_policy_b1_b6` (1; same on NEW): ENC
- `test_item4c_history_binding` (1; same on NEW): G0.step5_off_identical rc 0/0; data_context+feature_schema equal True; stdout/stderr equal
- `test_item4_step2_reach` (1; same on NEW): G1.step5_off_log_identical stderr differs at line 5
- `test_loop_entry_replay` (2; same on NEW): E09 NOT_BUILT; E28 NOT_BUILT
- `test_pwc_backup_stage3` (21; same on NEW): G-MANIFEST; G-MINER-DEFS; G-MINER-SUBTREE; G-WATCHER-FLEET; G-WO-FUNCS; M-MINER-1 miner subtree; M-MINER-2a preamble; M-MINER-2b miner subtree; M-MINER-3 _miner_residues_for_config changed; M-MINER-4 miner wiring in run_bayesian_optimization changed; M-MINER-5 main; M-SW-1 the allowed miner keyword altered; M-SW-10 Beta R3 Q3; M-SW-2 the allowed preflight helper altered; M-SW-3 an extra statement beside the allowed preflight; M-SW-4 window_optimizer; M-SW-5 manifest; M-SW-8 Beta R1 Q3; M-SW-9 the same relocation, through the definitions gate; M-WATCHER-1 require_fleet keyword dropped; M-WATCHER-2 another WATCHER line changed
- `test_registry_ll_register` (1; same on NEW): test_ll_argv_behaviour
- `test_s172_admission_binding` (9; same on NEW): B1 (clamp case 1): full 26-GPU set, request 8 -> admission 8; B2 (clamp case 2): local set, request 8, two GPUs -> admission 2; B5: both counts recorded; the clamp is in set_id provenance; B6: expected_workers comes from the SET, not from context; C1: --execution-set-nodes localhost resolves two eligible identities; C2: the default pool request is bounded to effective admission 2; C3: two local workers cause stage assignment, without waiting for 8; C4: an unlisted third worker remains quarantined; C5: missing local capacity reaches the EXISTING bounded admission failure
- `test_s172_miner_seed_start` (2; same on NEW): G-E2E WATCHER -> coordinator -> credit -> history; G-R5-ROUTES ZMQ refuses non-zero before dispatch; PWC carries
- `test_s172_phase5_d1_engine` (18; NEW adds Gate 22 (D2)): G10: threshold_used validated per direction, absent from records; G11: identity matrix — every corruption raises PhaseIdentityError; G12: spool identity + semantics + containers; G13: cross-manifest consistency + phase-set completeness; G14: directional duplicate — structured attributes; G15: empty-pass legitimacy (post-D1.0); G16a: caller-owned manifest mutation cannot reach the sink; G16b: concurrent direct commit/abort — abort-last wins; G1: hand-computed assembly, both modes + mis-grouping tripwire; G2: get_assembly is None before commit; G3: real commit installs exactly one complete assembly; G4: duplicate commit — A coordinator no-op, B direct sink replay; G5: failed assembly is retryable (real coordinator sequence); G6: canonically identical manifest replay is a no-op; G7: replay / slot / post-commit conflicts (direct probes); G8: abort + tombstone (coordinator abort, commit, direct probe); G9: frozen 24-field canonical record, order + ascending seeds; NR: Phase 4 63/63, Phase 3 17/17, D0, D1.0 W1-W6
- `test_s172_phase5_d3_5_finalizer` (1; same on NEW): F31: finalizer failure propagates through optimize_window
- `test_s172_phase5_d6_production_adapter` (9; same on NEW): G-BACKEND-DEFAULT: serial_reference default; process_sharded explicit; G-FAILCLOSED: absent publication result raises, never a zero result; G-FINALIZE: certified 22-array generation; Ruling E holds; G-FLUSH-CADENCE: one flush per trial, same label, same threshold; G-INGRESS/builder: the same through _build_test_result_from_miner; G-INGRESS: assembly records -> accumulator, identical + real counts; G-NO-PWZ-INGRESS: D3.25 four-map ingress never reached (AST+runtime); G-TESTRESULT: Step-1 contract kept; PWC/ZMQ builders byte-identical; MUTANTS: every injected defect is caught
- `test_s172_phase5_d6_threshold_path` (16; same on NEW): G10: parent ABORTS on an absent effective threshold; G11: parent ABORTS on assigned != effective; G12: parent ABORTS on disagreeing sub-stripes; G12b: parent ABORTS when stripe_complete disagrees with consensus; G1: forward assignments (phases 1,3) carry exactly <F>; G2: reverse assignments (phases 2,4) carry exactly <F>; G3: the worker receives each exact value over the real framing; G4: the real executor launches the kernel with each exact value; G5: forward/reverse not collapsed; G6: forward/reverse not swapped; G7: a LEGACY payload still resolves to <F> (back-compat); G8: every new D6 payload carries an explicit threshold; G9: provenance — requested == payload == effective; MUTANTS: every injected defect is caught; R1-R3: identical ordered residues both sides (both / midday / evening); R4: parent residue_sha256 verifies on the worker in every case
- `test_s172_phase6_p05_dataset_authority` (1; same on NEW): Gate 31: [scope] published artifacts byte-unmodified
- `test_s172_run4_routing_patch` (7; same on NEW): G-ALLOWLIST-EXACT; G-CHAIN; G-EXACT; G-INVOCATION-ISOLATION; G-ORIGIN; G-PROVENANCE; G-UNPINNED-SUCCESSOR
- `test_s172_threshold_propagation` (1; same on NEW): G-MINER-UNCHANGED
- `test_s172_window_anchor_brief_i` (1; same on NEW): G-SEP-1 anchor moves, kernel scalars do not
- `test_seed_domain_cursor_amendment` (1; same on NEW): R1-C
- `test_step0_trse_repair` (1; same on NEW): G3 trse.json
- `test_walk_forward_gate_e2e` (1; same on NEW): test_L3_plan_only_frame_over_active_slice_refused
- `test_watcher_agent` (1; same on NEW): ❌ TEST FAILED:
- `mutate_e2e_grader` (4; same on NEW): LW1; LW2; LW3; test_ll_argv_behaviour

## Limits

- **The process limit was broken.** The budget was 16. The runner's samples peaked at 61 for a short time, and an earlier stopped attempt reached 22. One or more suites start their own workers; I did not identify which caused the 61. At least 10.5 GB of memory stayed available.
- **Three attempts were stopped** before the counted run, to correct the sandbox and the process limit. Their results are not used.
- **23 suites were rerun on both sides**: for 21, my first sandbox blocked folders they write to or put their state under `/tmp`, which the code refuses; for the two s109 mutant runners, my work folder made them copy themselves endlessly. They are marked (r), and the table shows the rerun.
- `test_selfplay_nn` ran its 46 gates without its mutants, to save time.
- Left out: `scripts/diagnostics/switch_check.py` itself, because it reads only committed code and would not see the package (its test suite ran); and the old root-level `test_*.py` scripts that start GPU or fleet work.
- There is no `tests/test_item6*.py` on main.
- Not run: a real pipeline, a GPU, a rig, the live search ledger, real texts.

## Suite table

Groups: a = the package's own test; b = names the WATCHER, ledger or policy files; c = Step 1; d = WATCHER, loop, item 4 and Chapter 13; e = attack files in the "a, e" rows, otherwise wider suites that import those files indirectly. "RED (n lines)" counts printed lines, and some suites print a red gate twice; the list above counts each once. Times are BASE / NEW.

**Wall time of the counted run: 2 h 28 min**, reruns included.

| Group | Suite | BASE | NEW | Compared | Time |
|---|---|---|---|---|---|
| e | `test_step_runner` | RED (6 lines) | RED (6 lines) | same | 0s / 0s |
| b | `test_gate_core` (r) | pass, 39 passed, 1 skipped | pass, 39 passed, 1 skipped | same | 3s / 3s |
| e | `test_io_apply` (r) | RED, 1 failed, 16 passed | RED, 1 failed, 16 passed | same | 3s / 3s |
| e | `test_res_leak` (r) | pass, 21 passed | pass, 21 passed | same | 4s / 5s |
| e | `test_attack3` (r) | pass, 4 passed, 4 skipped | pass, 4 passed, 4 skipped | same | 4s / 4s |
| e | `test_attack4` (r) | RED, 1 failed, 69 passed, 6 skipped | RED, 1 failed, 69 passed, 6 skipped | same | 18s / 18s |
| e | `test_attack5` (r) | pass, 10 passed, 2 skipped | pass, 10 passed, 2 skipped | same | 6s / 6s |
| e | `test_attack6` | pass, 6 passed | pass, 6 passed | same | 7s / 8s |
| b | `test_1b_step6_nn_refusal` | pass | pass | same | 54s / 53s |
| e | `test_b106_finalizer_alias_guard` | pass, 20 passed | pass, 20 passed | same | 3s / 3s |
| e | `test_b107_trial_end_flush` | pass, 26 passed | pass, 26 passed | same | 15s / 15s |
| e | `test_b39_s149_no_alias_write` | pass, 4 passed | pass, 4 passed | same | 3s / 3s |
| b | `test_benching_switch` | RED, 1 failed, 29 passed | RED, 1 failed, 29 passed | same | 19s / 20s |
| d | `test_c13_audit_result_g` | RED (1 lines) | RED (1 lines) | same | 11s / 10s |
| d | `test_c13_lineage_ll13` | pass | pass | same | 51s / 48s |
| b | `test_ch14_diag_land_defaults` | RED (1 lines) | RED (1 lines) | same gates, D3 | 2641s / 2679s |
| b | `test_ch14_diag_wave1` | pass, 37 passed | pass, 37 passed | same | 220s / 218s |
| b | `test_ch14_diag_wave2` | pass, 37 passed | pass, 37 passed | same | 71s / 71s |
| e | `test_chapter1_p0_corrections` | pass | pass | same | 23s / 24s |
| e | `test_discovery_boundary` | RED (1 lines) | RED (1 lines) | same | 125s / 119s |
| d | `test_e2e_vote_ll5` | pass | pass | same | 40s / 38s |
| b | `test_extract_miner_bundle` | pass | pass | same | 51s / 46s |
| b | `test_extract_pwc_bundle` | pass | pass | same | 7s / 6s |
| b | `test_flag_model_binding` | pass, 60 passed | pass, 60 passed | same | 64s / 66s |
| b | `test_g2_grade_scope_fix` | pass, 23 passed | pass, 23 passed | same | 4s / 5s |
| b | `test_gate12_cleantree_admission` | pass | pass | same | 27s / 26s |
| b | `test_gate12_gpu_gate` | pass | pass | same | 16s / 16s |
| e | `test_gate_prod_shape_scoping` | pass | pass | same | 4s / 4s |
| e | `test_gate_reservation` (r) | pass, 27 passed | pass, 27 passed | same | 5s / 6s |
| d | `test_grading_code_gates` | pass | pass | same | 41s / 41s |
| d | `test_grading_link` | RED (1 lines) | RED (1 lines) | same | 359s / 355s |
| b | `test_hash_fields_b7_b9_b10_b11` | pass | pass | same | 143s / 119s |
| e | `test_hash_policy_b1_b6` | RED (1 lines) | RED (1 lines) | same | 244s / 228s |
| d | `test_item4b_input_binding` | pass | pass | same | 486s / 486s |
| d | `test_item4c_history_binding` | RED (1 lines) | RED (1 lines) | same | 1490s / 1488s |
| d | `test_item4_step2_reach` | RED (1 lines) | RED (1 lines) | same | 338s / 332s |
| d | `test_ll6_inference_bundle` | pass | pass | same | 221s / 200s |
| d | `test_ll7_signed_attribution` | pass | pass | same | 202s / 201s |
| d | `test_ll8_attribution_cycle` | pass | pass | same | 654s / 533s |
| d | `test_loop_entry_replay` (r) | RED (2 lines) | RED (2 lines) | same | 225s / 225s |
| d | `test_loop_wiring` (r) | pass | pass | same | 40s / 39s |
| b | `test_miner_skip_switch` | pass | pass | same | 92s / 88s |
| d | `test_outcome_known_k125` | pass | pass | same | 6s / 6s |
| b | `test_owner_land` | pass | pass | same | 15s / 15s |
| b | `test_practice_streams` | pass | pass | same | 2s / 2s |
| b | `test_preflight_cleanup_r1_fixes` | pass | pass | same | 3s / 3s |
| e | `test_preflight_gpu_probe` | pass | pass | same | 2s / 3s |
| e | `test_pwc_backup_stage2` | pass | pass | same | 155s / 156s |
| b | `test_pwc_backup_stage3` | RED (21 lines) | RED (21 lines) | same | 4s / 5s |
| e | `test_pwc_backup_step1` | pass | pass | same | 22s / 23s |
| e | `test_pwc_stage1` | pass | pass | same | 26s / 25s |
| e | `test_pwc_stage3_r1_fixes` | pass | pass | same | 4s / 4s |
| e | `test_registry_diaglevel` | pass | pass | same | 1s / 0s |
| b | `test_registry_ll_register` | RED, 9 passed | RED, 9 passed | same | 2s / 3s |
| e | `test_registry_repair` | pass, 5 passed | pass, 5 passed | same | 1s / 1s |
| b | `test_s172_admission_binding` | RED (18 lines) | RED (18 lines) | same | 35s / 34s |
| e | `test_s172_d6_1_flush_durability` | pass | pass | same | 4s / 4s |
| b | `test_s172_d6_2_checkpoint_reconciliation` | pass | pass | same | 12s / 12s |
| b | `test_s172_d6_liveness_gate` | pass | pass | same | 4s / 3s |
| b | `test_s172_miner_seed_start` | RED (2 lines) | RED (2 lines) | same | 377s / 374s |
| e | `test_s172_phase1_scaffolding` | pass | pass | same | 3s / 4s |
| b | `test_s172_phase4_coordinator` | pass | RED (2 lines) | **differs**, D2 | 67s / 67s |
| e | `test_s172_phase5_d1_engine` | RED (36 lines) | RED (37 lines) | **differs**, D2 | 116s / 73s |
| e | `test_s172_phase5_d3_0_encoding_contract` | pass | pass | same | 0s / 0s |
| e | `test_s172_phase5_d3_25_candidate_ingress` | pass | pass | same | 3s / 2s |
| e | `test_s172_phase5_d3_5_finalizer` | RED (2 lines) | RED (2 lines) | same | 10s / 9s |
| e | `test_s172_phase5_d3_columnizer` | pass | pass | same | 1s / 1s |
| e | `test_s172_phase5_d6_production_adapter` | RED (18 lines) | RED (18 lines) | same | 2s / 3s |
| e | `test_s172_phase5_d6_threshold_path` | RED (32 lines) | RED (32 lines) | same | 2s / 2s |
| b | `test_s172_phase6_p05_dataset_authority` | RED (1 lines) | RED (1 lines) | same | 5s / 5s |
| e | `test_s172_process_sharded_import_gate` | pass | pass | same | 10s / 10s |
| b | `test_s172_resolved_execution_set` | pass | pass | same | 1s / 2s |
| b | `test_s172_run4_routing_patch` | RED (7 lines) | RED (7 lines) | same | 4s / 4s |
| e | `test_s172_small_repairs_part3` | pass | pass | same | 11s / 11s |
| b | `test_s172_staging_backpressure` | pass | pass | same | 55s / 55s |
| b | `test_s172_staging_partb` (r) | pass | pass | same | 1s / 1s |
| e | `test_s172_threshold_propagation` | RED (1 lines) | RED (1 lines) | same | 7s / 7s |
| e | `test_s172_window_anchor_brief_i` | RED (2 lines) | RED (2 lines) | same | 37s / 38s |
| b | `test_seed_domain_cursor_amendment` | RED (1 lines) | RED (1 lines) | same | 12s / 12s |
| b | `test_selfplay_nn` | pass | pass | same | 781s / 796s |
| e | `test_stage4_miner_launch` | pass | pass | same | 1s / 1s |
| b | `test_stage_release_k3` | pass | pass | same | 4s / 4s |
| b | `test_step0_switches_item6c` | pass | pass | same | 131s / 130s |
| b | `test_step0_trse_repair` | RED (1 lines) | RED (1 lines) | same | 426s / 453s |
| c | `test_step1_bayes_storage_path` | pass | pass | same | 2s / 1s |
| c | `test_step1_credit_wal` | pass | pass | same | 3s / 4s |
| c | `test_step1_random_screen` | pass | pass | same | 302s / 304s |
| c | `test_step1_screen` | pass | pass | same | 78s / 80s |
| c | `test_step1_search_record_stage1` | pass | pass | same | 49s / 48s |
| b | `test_step23_auto_proof` | pass, 21 passed | pass, 21 passed | same | 8s / 9s |
| b | `test_step23_runtree_endpoints_build` | pass, 73 passed | pass, 73 passed | same | 12s / 13s |
| b | `test_step2_recheck_inputs_s109f` | pass | pass | same | 6s / 4s |
| b | `test_step5_old_vmap_guard` | pass, 33 passed | pass, 33 passed | same | 183s / 183s |
| b | `test_switch_check` (r) | pass, 15 passed | pass, 15 passed | same | 1s / 1s |
| e | `test_walk_forward_gate_a42d_s109r` | pass, 10 passed | pass, 10 passed | same | 6s / 5s |
| e | `test_walk_forward_gate_a6fix_s109t` | pass, 21 passed | pass, 21 passed | same | 8s / 7s |
| b | `test_walk_forward_gate_apply` (r) | pass, 77 passed, 1 skipped | pass, 77 passed, 1 skipped | same | 55s / 53s |
| e | `test_walk_forward_gate_attack_apply` (r) | pass, 47 passed, 1 xfailed | pass, 47 passed, 1 xfailed | same | 7s / 7s |
| e | `test_walk_forward_gate_attack_bar` | pass, 13 passed | pass, 13 passed | same | 50s / 48s |
| e | `test_walk_forward_gate_attack_failopen` | pass, 16 passed | pass, 16 passed | same | 2s / 1s |
| e | `test_walk_forward_gate_attack_leak` (r) | pass, 11 passed | pass, 11 passed | same | 17s / 17s |
| e | `test_walk_forward_gate_attack_res` (r) | pass, 24 passed | pass, 24 passed | same | 4s / 4s |
| e | `test_walk_forward_gate_attack_stats` | pass, 58 passed | pass, 58 passed | same | 72s / 70s |
| e | `test_walk_forward_gate_backup_race_s109w` | pass, 5 passed | pass, 5 passed | same | 8s / 8s |
| b | `test_walk_forward_gate_blind` | pass, 226 passed | pass, 226 passed | same | 134s / 136s |
| b | `test_walk_forward_gate_core` | pass, 28 passed | pass, 28 passed | same | 61s / 60s |
| e | `test_walk_forward_gate_crosscheck_s106a` | pass, 43 passed | pass, 43 passed | same | 80s / 81s |
| e | `test_walk_forward_gate_e2e` | RED, 1 failed, 9 passed | RED, 1 failed, 9 passed | same | 257s / 257s |
| e | `test_walk_forward_gate_final3_s105a` | pass, 4 passed | pass, 4 passed | same | 108s / 106s |
| e | `test_walk_forward_gate_fixpass2_s109n` (r) | pass, 42 passed | pass, 42 passed | same | 18s / 18s |
| e | `test_walk_forward_gate_fixpass3_s109p` (r) | pass, 51 passed | pass, 51 passed | same | 23s / 24s |
| e | `test_walk_forward_gate_fixpass_s109e` (r) | pass, 27 passed | pass, 27 passed | same | 10s / 10s |
| b | `test_walk_forward_gate_loop_hook` (r) | pass, 17 passed | pass, 17 passed | same | 50s / 50s |
| e | `test_walk_forward_gate_owner_s104a` | pass, 15 passed | pass, 15 passed | same | 11s / 10s |
| e | `test_walk_forward_gate_s99f3` (r) | pass, 5 passed | pass, 5 passed | same | 3s / 3s |
| e | `test_walk_forward_gate_stats` | pass, 19 passed | pass, 19 passed | same | 307s / 259s |
| d | `test_watcher_applied_record` | pass, 44 passed | pass, 44 passed | same | 59s / 62s |
| d | `test_watcher_dispatch_nollm_notify` | pass, 35 passed | pass, 35 passed | same | 2s / 2s |
| d | `test_watcher_fixes_r14_r15_r17_b21` | pass, 33 passed | pass, 33 passed | same | 1s / 2s |
| d | `test_watcher_followup_repairs` | pass | pass | same | 6s / 6s |
| d | `test_watcher_llm_integration` | pass, 13 passed | pass, 13 passed | same | 181s / 179s |
| d | `test_watcher_loop_lane_a` | pass | pass | same | 56s / 55s |
| d | `test_watcher_retries_zero_r18` | pass, 32 passed | pass, 32 passed | same | 2s / 2s |
| d | `test_watcher_safety_repairs` | pass | pass | same | 1s / 1s |
| b | `test_why_report_auto` | pass, 30 passed | pass, 30 passed | same | 84s / 84s |
| b | `test_why_report_flags` | pass, 32 passed | RED, 1 failed, 31 passed | **differs**, D1 | 2s / 2s |
| b | `test_why_report_runner` | pass | pass | same | 177s / 177s |
| b | `test_window_anchor_brief2` | pass | pass | same | 84s / 84s |
| d | `test_watcher_agent` | RED (1 lines) | RED (1 lines) | same | 1s / 1s |
| b | `test_phase_8_soak` | pass | pass | same | 0s / 0s |
| b | `run4_prelaunch_provenance_check` | pass | pass | same | 3s / 3s |
| b | `s109b_watcher_fixes_mutants` (r) | pass, 1 failed, 27 passed | pass, 1 failed, 27 passed | same | 32s / 32s |
| b | `s109h_dispatch_nollm_notify_mutants` (r) | pass, 1 failed, 33 passed | pass, 1 failed, 33 passed | same | 23s / 23s |
| b | `why_flags_mutants` | pass | RED (1 lines) | **differs**, D1 | 28s / 29s |
| b | `mutate_e2e_grader` (r) | RED (4 lines) | RED (4 lines) | same | 104s / 102s |
| a, e | `test_watcher_b109_loopback` | not on main | pass, 219 passed | new | - / 123s |
| a, e | `attack5_s211a` | not on main | pass, 92 passed | new | - / 43s |
| a, e | `attack6_s220a` | not on main | RED, 5 failed, 67 passed | new | - / 19s |
| a, e | `attack6_aux_s220a` | not on main | pass, 23 passed | new | - / 13s |

## Suite list and commands

Written into this file before the counted run started. Changed during the run: `--out` was added for eight suites that require it. The reruns used the same commands, except that the two s109 mutant runners got `--work tmp/s234a_mut`.

```
e test_step_runner python3 -u agents/step_runner/test_step_runner.py
b test_gate_core python3 -m pytest -v -rfE -p no:cacheprovider tests/attack2_item7/test_gate_core.py
e test_io_apply python3 -m pytest -v -rfE -p no:cacheprovider tests/attack2_item7/test_io_apply.py
e test_res_leak python3 -m pytest -v -rfE -p no:cacheprovider tests/attack2_item7/test_res_leak.py
e test_attack3 python3 -m pytest -v -rfE -p no:cacheprovider tests/attack3_item7/test_attack3.py
e test_attack4 python3 -m pytest -v -rfE -p no:cacheprovider tests/attack4_item7/test_attack4.py
e test_attack5 python3 -m pytest -v -rfE -p no:cacheprovider tests/attack5_item7/test_attack5.py
e test_attack6 python3 -m pytest -v -rfE -p no:cacheprovider tests/attack6_item7/test_attack6.py
b test_1b_step6_nn_refusal python3 -u tests/test_1b_step6_nn_refusal.py
e test_b106_finalizer_alias_guard python3 -m pytest -v -rfE -p no:cacheprovider tests/test_b106_finalizer_alias_guard.py
e test_b107_trial_end_flush python3 -m pytest -v -rfE -p no:cacheprovider tests/test_b107_trial_end_flush.py
e test_b39_s149_no_alias_write python3 -m pytest -v -rfE -p no:cacheprovider tests/test_b39_s149_no_alias_write.py
b test_benching_switch python3 -m pytest -v -rfE -p no:cacheprovider tests/test_benching_switch.py
d test_c13_audit_result_g python3 -u tests/test_c13_audit_result_g.py
d test_c13_lineage_ll13 python3 -u tests/test_c13_lineage_ll13.py
b test_ch14_diag_land_defaults python3 -u tests/test_ch14_diag_land_defaults.py --out data/s234a_ch14_diag_land_defaults
b test_ch14_diag_wave1 python3 -m pytest -v -rfE -p no:cacheprovider tests/test_ch14_diag_wave1.py
b test_ch14_diag_wave2 python3 -m pytest -v -rfE -p no:cacheprovider tests/test_ch14_diag_wave2.py
e test_chapter1_p0_corrections python3 -u tests/test_chapter1_p0_corrections.py
e test_discovery_boundary python3 -u tests/test_discovery_boundary.py
d test_e2e_vote_ll5 python3 -u tests/test_e2e_vote_ll5.py
b test_extract_miner_bundle python3 -u tests/test_extract_miner_bundle.py
b test_extract_pwc_bundle python3 -u tests/test_extract_pwc_bundle.py
b test_flag_model_binding python3 -m pytest -v -rfE -p no:cacheprovider tests/test_flag_model_binding.py
b test_g2_grade_scope_fix python3 -m pytest -v -rfE -p no:cacheprovider tests/test_g2_grade_scope_fix.py
b test_gate12_cleantree_admission python3 -u tests/test_gate12_cleantree_admission.py
b test_gate12_gpu_gate python3 -u tests/test_gate12_gpu_gate.py
e test_gate_prod_shape_scoping python3 -u tests/test_gate_prod_shape_scoping.py
e test_gate_reservation python3 -u tests/test_gate_reservation.py
d test_grading_code_gates python3 -u tests/test_grading_code_gates.py --out data/s234a_grading_code_gates
d test_grading_link python3 -u tests/test_grading_link.py
b test_hash_fields_b7_b9_b10_b11 python3 -u tests/test_hash_fields_b7_b9_b10_b11.py --out data/s234a_hash_fields_b7_b9_b10_b11
e test_hash_policy_b1_b6 python3 -u tests/test_hash_policy_b1_b6.py
d test_item4b_input_binding python3 -u tests/test_item4b_input_binding.py
d test_item4c_history_binding python3 -u tests/test_item4c_history_binding.py
d test_item4_step2_reach python3 -u tests/test_item4_step2_reach.py
d test_ll6_inference_bundle python3 -u tests/test_ll6_inference_bundle.py --out data/s234a_ll6_inference_bundle
d test_ll7_signed_attribution python3 -u tests/test_ll7_signed_attribution.py --out data/s234a_ll7_signed_attribution
d test_ll8_attribution_cycle python3 -u tests/test_ll8_attribution_cycle.py --out data/s234a_ll8_attribution_cycle
d test_loop_entry_replay python3 -u tests/test_loop_entry_replay.py
d test_loop_wiring python3 -u tests/test_loop_wiring.py
b test_miner_skip_switch python3 -u tests/test_miner_skip_switch.py
d test_outcome_known_k125 python3 -u tests/test_outcome_known_k125.py
b test_owner_land python3 -u tests/test_owner_land.py
b test_practice_streams python3 -u tests/test_practice_streams.py
b test_preflight_cleanup_r1_fixes python3 -u tests/test_preflight_cleanup_r1_fixes.py
e test_preflight_gpu_probe python3 -u tests/test_preflight_gpu_probe.py
e test_pwc_backup_stage2 python3 -u tests/test_pwc_backup_stage2.py
b test_pwc_backup_stage3 python3 -u tests/test_pwc_backup_stage3.py
e test_pwc_backup_step1 python3 -u tests/test_pwc_backup_step1.py
e test_pwc_stage1 python3 -u tests/test_pwc_stage1.py
e test_pwc_stage3_r1_fixes python3 -u tests/test_pwc_stage3_r1_fixes.py
e test_registry_diaglevel python3 -u tests/test_registry_diaglevel.py
b test_registry_ll_register python3 -u tests/test_registry_ll_register.py
e test_registry_repair python3 -u tests/test_registry_repair.py
b test_s172_admission_binding python3 -u tests/test_s172_admission_binding.py
e test_s172_d6_1_flush_durability python3 -u tests/test_s172_d6_1_flush_durability.py
b test_s172_d6_2_checkpoint_reconciliation python3 -u tests/test_s172_d6_2_checkpoint_reconciliation.py
b test_s172_d6_liveness_gate python3 -u tests/test_s172_d6_liveness_gate.py
b test_s172_miner_seed_start python3 -u tests/test_s172_miner_seed_start.py
e test_s172_phase1_scaffolding python3 -u tests/test_s172_phase1_scaffolding.py
b test_s172_phase4_coordinator python3 -u tests/test_s172_phase4_coordinator.py
e test_s172_phase5_d1_engine python3 -u tests/test_s172_phase5_d1_engine.py
e test_s172_phase5_d3_0_encoding_contract python3 -u tests/test_s172_phase5_d3_0_encoding_contract.py
e test_s172_phase5_d3_25_candidate_ingress python3 -u tests/test_s172_phase5_d3_25_candidate_ingress.py
e test_s172_phase5_d3_5_finalizer python3 -u tests/test_s172_phase5_d3_5_finalizer.py
e test_s172_phase5_d3_columnizer python3 -u tests/test_s172_phase5_d3_columnizer.py
e test_s172_phase5_d6_production_adapter python3 -u tests/test_s172_phase5_d6_production_adapter.py
e test_s172_phase5_d6_threshold_path python3 -u tests/test_s172_phase5_d6_threshold_path.py
b test_s172_phase6_p05_dataset_authority python3 -u tests/test_s172_phase6_p05_dataset_authority.py
e test_s172_process_sharded_import_gate python3 -u tests/test_s172_process_sharded_import_gate.py
b test_s172_resolved_execution_set python3 -u tests/test_s172_resolved_execution_set.py
b test_s172_run4_routing_patch python3 -u tests/test_s172_run4_routing_patch.py
e test_s172_small_repairs_part3 python3 -u tests/test_s172_small_repairs_part3.py
b test_s172_staging_backpressure python3 -u tests/test_s172_staging_backpressure.py
b test_s172_staging_partb python3 -u tests/test_s172_staging_partb.py
e test_s172_threshold_propagation python3 -u tests/test_s172_threshold_propagation.py
e test_s172_window_anchor_brief_i python3 -u tests/test_s172_window_anchor_brief_i.py
b test_seed_domain_cursor_amendment python3 -u tests/test_seed_domain_cursor_amendment.py
b test_selfplay_nn python3 -u tests/test_selfplay_nn.py all --parallel 1 --no-mutants
e test_stage4_miner_launch python3 -u tests/test_stage4_miner_launch.py
b test_stage_release_k3 python3 -u tests/test_stage_release_k3.py
b test_step0_switches_item6c python3 -u tests/test_step0_switches_item6c.py
b test_step0_trse_repair python3 -u tests/test_step0_trse_repair.py
c test_step1_bayes_storage_path python3 -u tests/test_step1_bayes_storage_path.py
c test_step1_credit_wal python3 -u tests/test_step1_credit_wal.py
c test_step1_random_screen python3 -u tests/test_step1_random_screen.py
c test_step1_screen python3 -u tests/test_step1_screen.py
c test_step1_search_record_stage1 python3 -u tests/test_step1_search_record_stage1.py
b test_step23_auto_proof python3 -m pytest -v -rfE -p no:cacheprovider tests/test_step23_auto_proof.py
b test_step23_runtree_endpoints_build python3 -m pytest -v -rfE -p no:cacheprovider tests/test_step23_runtree_endpoints_build.py
b test_step2_recheck_inputs_s109f python3 -u tests/test_step2_recheck_inputs_s109f.py
b test_step5_old_vmap_guard python3 -m pytest -v -rfE -p no:cacheprovider tests/test_step5_old_vmap_guard.py
b test_switch_check python3 -u tests/test_switch_check.py
e test_walk_forward_gate_a42d_s109r python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_a42d_s109r.py
e test_walk_forward_gate_a6fix_s109t python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_a6fix_s109t.py
b test_walk_forward_gate_apply python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_apply.py
e test_walk_forward_gate_attack_apply python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_attack_apply.py
e test_walk_forward_gate_attack_bar python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_attack_bar.py
e test_walk_forward_gate_attack_failopen python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_attack_failopen.py
e test_walk_forward_gate_attack_leak python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_attack_leak.py
e test_walk_forward_gate_attack_res python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_attack_res.py
e test_walk_forward_gate_attack_stats python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_attack_stats.py
e test_walk_forward_gate_backup_race_s109w python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_backup_race_s109w.py
b test_walk_forward_gate_blind python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_blind.py
b test_walk_forward_gate_core python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_core.py
e test_walk_forward_gate_crosscheck_s106a python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_crosscheck_s106a.py
e test_walk_forward_gate_e2e python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_e2e.py
e test_walk_forward_gate_final3_s105a python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_final3_s105a.py
e test_walk_forward_gate_fixpass2_s109n python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_fixpass2_s109n.py
e test_walk_forward_gate_fixpass3_s109p python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_fixpass3_s109p.py
e test_walk_forward_gate_fixpass_s109e python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_fixpass_s109e.py
b test_walk_forward_gate_loop_hook python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_loop_hook.py
e test_walk_forward_gate_owner_s104a python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_owner_s104a.py
e test_walk_forward_gate_s99f3 python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_s99f3.py
e test_walk_forward_gate_stats python3 -m pytest -v -rfE -p no:cacheprovider tests/test_walk_forward_gate_stats.py
d test_watcher_applied_record python3 -m pytest -v -rfE -p no:cacheprovider tests/test_watcher_applied_record.py
d test_watcher_dispatch_nollm_notify python3 -m pytest -v -rfE -p no:cacheprovider tests/test_watcher_dispatch_nollm_notify.py
d test_watcher_fixes_r14_r15_r17_b21 python3 -m pytest -v -rfE -p no:cacheprovider tests/test_watcher_fixes_r14_r15_r17_b21.py
d test_watcher_followup_repairs python3 -u tests/test_watcher_followup_repairs.py
d test_watcher_llm_integration python3 -u tests/test_watcher_llm_integration.py
d test_watcher_loop_lane_a python3 -u tests/test_watcher_loop_lane_a.py
d test_watcher_retries_zero_r18 python3 -m pytest -v -rfE -p no:cacheprovider tests/test_watcher_retries_zero_r18.py
d test_watcher_safety_repairs python3 -u tests/test_watcher_safety_repairs.py
b test_why_report_auto python3 -u tests/test_why_report_auto.py --out data/s234a_why_report_auto
b test_why_report_flags python3 -m pytest -v -rfE -p no:cacheprovider tests/test_why_report_flags.py
b test_why_report_runner python3 -u tests/test_why_report_runner.py --out data/s234a_why_report_runner
b test_window_anchor_brief2 python3 -u tests/test_window_anchor_brief2.py
d test_watcher_agent python3 -u test_watcher_agent.py
b test_phase_8_soak python3 -u test_phase_8_soak.py --mode synthetic
b run4_prelaunch_provenance_check python3 -u tests/run4_prelaunch_provenance_check.py
b s109b_watcher_fixes_mutants python3 -u tests/s109b_watcher_fixes_mutants.py --work logs/s234a_mut
b s109h_dispatch_nollm_notify_mutants python3 -u tests/s109h_dispatch_nollm_notify_mutants.py --work logs/s234a_mut
b why_flags_mutants python3 -B -u tests/why_flags_mutants.py --out data/why_flags/mutants
b mutate_e2e_grader python3 -u tests/mutate_e2e_grader.py --workers 4
N test_watcher_b109_loopback python3 -m pytest -v -rfE -p no:cacheprovider tests/test_watcher_b109_loopback.py
N attack5_s211a python3 -m pytest -v -rfE -p no:cacheprovider docs/drafts/watcher_b109_20261210/attack5_s211a.py
N attack6_s220a python3 -m pytest -v -rfE -p no:cacheprovider docs/drafts/watcher_b109_20261210/attack6_s220a.py
N attack6_aux_s220a python3 -m pytest -v -rfE -p no:cacheprovider docs/drafts/watcher_b109_20261210/attack6_aux_s220a.py
```

Logs, scripts and raw results: `logs/s234a/` in this work folder (git-ignored). `results.txt` sha256 `d5b98fc8eaf4c1a31638eacdb9c2ec6cbf04a928b32dc4944d7347b2b1a01bf0`.

## Conclusion

The proof does not pass: with the switch off I found no change in WATCHER's behaviour, but landing the package as it stands turns `tests/test_why_report_flags.py` (and its mutant runner) from green to red on main, because that test's record of allowed WATCHER lines was not updated for B109.
