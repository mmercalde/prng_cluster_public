# The training history (row B128 c): proof record (finisher, 2026-12-26)

NEW = main at the landing plus this package.

**SER8, `irow`, 2026-12-26, 5:29 AM (launcher): the whole landing row in one proof, 121 files on `c6ed5ce` with all fifteen packages, this one among them: 112 green, 9 not green, each explained, none by this package.** Red on main with the same failure: `test_watcher_agent.py`, `attack2_item7/test_io_apply`, `test_registry_ll_register`, `ch14_wave2_mutants`, `test_s172_run4_routing_patch`, `test_step1_search_record_stage1`. `test_retrain_swap` 63 of 64, no NVIDIA card there. `test_hash_fields_b7_b9_b10_b11` stopped at the memory limit once, green on the second try. `test_watcher_safety_repairs`: the join's older package, green with the one that landed.

**It lands on in practice and off for real draws.** By hand script, because `agent_manifests/reinforcement.json` is in it.

**SER8, `ihistc`, 2026-12-26, 3:27 AM: 12 of 12 green,** the three-way comparison on the real trainer among them (the condition of the owner's approval of 2026-12-19).

**SER8, `ihistd`, 2026-12-26, 8:20 to 9:35 AM (launcher), the 44 files of the proof list that had not run with this package, on `c380e5f` with the row up to it: 39 green, 5 red.** All five are red with the same failing lines when the history and item 16 are left out: `ch14_wave1_mutants`, `test_hash_policy_b1_b6` (gate ENC), `test_item4b_input_binding` (34 of 35) and `test_item4c_history_binding` (65 of 68), `test_step2_recheck_inputs_s109f` (it needs a folder that is only on VM101).

**VM101, 2026-12-26, one file at a time, no card, on main with everything before it in the row:** green the to-do pair (23), `test_step23_auto_proof` 21, `test_loop_wiring` 10, `test_ll6_inference_bundle` 16 of 16 gates and 17 of 17 mutants, `test_ch14_diag_land_defaults` (this package changes Step 5) 117 of 117 and 18 of 18, with `--part compare` 36 of 36 and 2 of 2. Red with the same failing lines as before this package: `test_loop_entry_replay` at E28 only, `test_grading_link` at G61 only, `mutate_e2e_grader`, `test_item4_step2_reach` 79 of 80.

Every test file that names a changed program was laid against these lists (finisher, 8:00 AM).

## Not run

Nothing that names a changed program.
