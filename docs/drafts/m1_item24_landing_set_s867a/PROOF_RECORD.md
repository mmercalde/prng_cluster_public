# M1 item 24, a draw that waits for its grade: proof record (finisher, 2026-12-26)

NEW = main at the landing plus this package.

**SER8, `irow`, 2026-12-26, 5:29 AM (launcher): the whole landing row in one proof, 121 files on `c6ed5ce` with all fifteen packages, this one among them: 112 green, 9 not green, each explained, none by this package.** Red on main with the same failure: `test_watcher_agent.py`, `attack2_item7/test_io_apply`, `test_registry_ll_register`, `ch14_wave2_mutants`, `test_s172_run4_routing_patch`, `test_step1_search_record_stage1`. `test_retrain_swap` 63 of 64, no NVIDIA card there. `test_hash_fields_b7_b9_b10_b11` stopped at the memory limit once, green on the second try. `test_watcher_safety_repairs`: the join's older package, green with the one that landed.

**It lands switched ON** (`configs/release_wait.json`): a draw that waits for its grade is told after 24 hours and leaves as "not counted" after 48.

**Beside item 19:** with this switch on, five of item 19's tests are red without `beside_item19_tests.diff`; it lands in the same commit. `test_dataset_release` with item 24 is green on SER8 (`i16`, 2:24 AM).

**VM101, 2026-12-26, one file at a time, no card, on main with everything before it in the row:** green the to-do pair (23), `test_step23_auto_proof` 21, `test_loop_wiring` 10, its own `test_item24_release_wait`, `test_release_status` 13, `test_attack_s514a` 14 (1 skipped), `test_b189_stream_id_newline` 13, `test_k3_lineage_ascii_digits` 124, `_s485a` 24, `test_staged_label_attack_s526a` 17 (3 xfailed). Red with the same failing lines as on main: `test_loop_entry_replay` at E28 only, `test_grading_link` at G61 only (61 green).

Every test file that names a changed program was laid against these lists (finisher, 8:00 AM).

## Not run

Nothing that names a changed program.
