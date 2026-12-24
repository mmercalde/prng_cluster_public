# B119: proof record (finisher, 2026-12-24)

**Package:** the set of s693a, code and test files byte for byte as reviewed; the to-do edit is remade on main's list. Two edits outside the package are in the same commit and were ruled yes by the advisor on 2026-12-23: `proposal_b35_manifest_test.diff` (B35's test allows B119's two manifest entries) and `tests_only_s467a.diff` (its twin in `tests/test_attack_s467a_b143_b144.py`).

**VM101, seven files,** on main `53e23ae` + B35 + B119 (tree `b53a072b33f73cebc5a92fadf04ce90732ed9ee8`), 7:41 to 8:06 AM, one at a time, 8 GB cap. B35 landed as `b7c5e93` with the same bytes.
- Green: `test_loop_wiring` 10 passed, `test_gate12_cleantree_admission` 31 of 31, `test_step23_auto_proof` 21 passed, `test_ll6_inference_bundle` 16 of 16.
- `test_loop_entry_replay` (E09, E28) and `test_item4_step2_reach` (79 of 80, `G1.step5_off_log_identical`): the same failing names as on main `a682fa7`.
- `test_grading_link`: 61 passed, G61 fails with the same message, word for word, as on main `665e8b4`; Step 5's file and this test did not change on main in between.

**Kamrui (launcher), one file at a time, 4 GB cap,** on `a682fa7` + B35 + B119; BASE is `a682fa7` + B35. Lanes L1 to L4 and S, 120 files, ended 8:58 AM on 2026-12-24: 21 red, none of them from the package.
- 19 have the same failure text in BASE (compared line by line; what differs is a time, the order of a set, or where a line is cut): `test_subphase1`, `attack_s299a/test_s299a_attacks`, `test_s172_admission_binding`, `test_s172_d6_2_checkpoint_reconciliation`, `test_s172_run4_routing_patch`, `test_step1_search_record_stage1`, `test_watcher_agent`, `test_registry_ll_register`, `test_s172_phase6_p05_dataset_authority`, `test_pwc_backup_stage3`, `test_s172_resolved_execution_set`, `test_seed_domain_cursor_amendment`, `test_hash_policy_b1_b6`, `test_gate12_gpu_gate`, `test_s172_d6_liveness_gate`, `test_s172_phase4_coordinator` (Gate 22 alone: both trees hold uncommitted files), `test_step2_recheck_inputs_s109f` (needs a folder of VM101; green there on this tree, 8:12 AM), `test_preflight_cleanup_r1_fixes` (names VM101 as the host), `test_ll_feature_settings` (one gate of 51, `LL2.leak.runH_window_inside_train`: its data file is not on the Kamrui, so that gate was not tested there in either tree).
- `attack_s433a/test_s433a_f2_attack`: one count of writes under load. Alone 25 of 25 in both trees.
- `test_item4c_history_binding`: `G0.step5_off_identical` and `G2.compare_children_get_step3_binding` fail with the same text as on main (SER8, 2026-12-23, `OUT_BASE/logs/job-0020.log`).

**Limit of this proof:** two gates that compare Step 5's printed text with the switch off (`G1.step5_off_log_identical`, `G0.step5_off_identical`) were already red on main, so they cannot show whether B119 changes that text. What the set's own tests hold is that with the switch off no child gets `--k-folds` (`test_switch_off_env_record_reaches_every_child`). The fold record is written in both cases, by design.

`test_s172_phase4_coordinator` Gate 22 is red only while the files are uncommitted; it is run on the landed commit.
