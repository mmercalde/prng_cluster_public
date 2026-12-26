# M1 items 43 and 35, a failed or used-up search opens the next one: proof record (finisher, 2026-12-26)

NEW = main at the landing plus this package.

**SER8, `irow`, 2026-12-26, 5:29 AM (launcher): the whole landing row in one proof, 121 files on `c6ed5ce` with all fifteen packages, this one among them: 112 green, 9 not green, each explained, none by this package.** Red on main with the same failure: `test_watcher_agent.py`, `attack2_item7/test_io_apply`, `test_registry_ll_register`, `ch14_wave2_mutants`, `test_s172_run4_routing_patch`, `test_step1_search_record_stage1`. `test_retrain_swap` 63 of 64, no NVIDIA card there. `test_hash_fields_b7_b9_b10_b11` stopped at the memory limit once, green on the second try. `test_watcher_safety_repairs`: the join's older package, green with the one that landed.

**It lands switched ON** (`step1_loopback.mode`): a failed or used-up search opens the next one, at most three in a chain, then WATCHER halts and sends a text.

**SER8, `i4335b`, 2026-12-26, 12:14 AM (package of l210a): 124 files, 104 green, 20 red.** 19 are red on main with the row beneath too, 13 of them with the same text; `test_step5_old_vmap_guard` was red once and green on the second try. Of the six with another text four differ only in times, an order of names or a printed line; `test_step1_search_record_stage1` has no published dataset on SER8; `test_hash_policy_b1_b6`, gate ENC, is red on main at `meta_prediction_optimizer_anti_overfit.py` and with the package already at `window_optimizer.py` (8 json reads, 6 wanted): the two new ones read the parent's record and bytes that are already checked (`:2054`, `:2083`).

**SER8, `i4335c`, 12:49 AM, on l221a's last lines, the package that lands: 19 files, 17 green;** `test_s172_run4_routing_patch` and `test_step1_search_record_stage1` are red on main too.

**VM101, 2026-12-26, one file at a time, no card, on main with everything before it in the row:** green the to-do pair (23), `test_step23_auto_proof` 21, `test_loop_wiring` 10, `test_discovery_boundary` PASS, `test_gate12_gpu_gate` 9 of 9, `test_gate12_cleantree_admission` 31 of 31, `test_s172_d6_liveness_gate` PASS, `why_flags_mutants` 25 of 25, `attack2_item7/test_res_leak` 20 (its one test that reads the real dataset left out). Red with the same failing lines as on main: `test_loop_entry_replay` at E28 only, `mutate_e2e_grader`, and `test_s172_threshold_propagation` (run with and without this package, 8:25 AM).

Every test file that names a changed program was laid against these lists (finisher, 8:00 AM).

## Not run

`test_watcher_halt_persistence`, `test_preflight_cleanup_r1_fixes` (owner, 2026-12-25), `test_ch14_diag_land_defaults`, `test_gate_prod_shape_scoping` (looks into the live miner staging folder), and helpers and probes that are no tests by themselves. `test_s172_phase4_coordinator` runs on a clean clone after the landing (Gate 22).
