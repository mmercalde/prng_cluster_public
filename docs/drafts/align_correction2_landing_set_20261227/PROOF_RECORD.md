# Correction 2 of the training alignment: proof record (finisher, 2026-12-27)

Landed: the 33 files of the reviewed candidate byte for byte, tree of the code `6ff5918108a9` on `72128a7`; beside them this folder and the to-do list. Made-up draws only; nothing here measures a hit rate.

## On which bytes the tests ran

| Tree | What | Where |
|---|---|---|
| `7bd8f6f5025e` (`5b25971d9c4d` + `bc16d58fb3e6`), 2026-12-26 | the whole proof: Kamrui 52 files, SER8 53, VM101 16, one real fit, the comparison "off equals main" | `records/beta_request/`, "Tests" |
| `4e1e1c4a079d`, 2026-12-27, 8:38 to 9:04 AM | every file that names or starts `full_scoring_worker.py`, the six repaired test files, the package's own: SER8 14, Kamrui 27, VM101 7 | the same |
| `6ff5918108a9`, the final bytes, 2026-12-27, 8:58 to 9:02 AM | the three files that load the renamed test file, all green (124, 18, LL-8 34 and 27); the comparison: six kinds 0 of 74 files different, three damaged kinds 48 of 74 | the same |

`4e1e1c4a079d` and the final tree differ in one test file, `tests/test_sequence_alignment_s909a.py`, three places, one name. The step before it changes one program (`full_scoring_worker.py`, 6 lines), one new test helper and six test files; Steps 5 and 6, the voting program, the attribution, the retrain check and the console are the bytes of 2026-12-26, so their results stay.

## VM101, one file at a time, no card

- Green: `test_loop_wiring` 10, `test_step23_auto_proof` 21, `test_step23_runtree_endpoints_proof` 19, `test_step2_launcher_c1`, `test_discovery_boundary`, `test_todo_landing_check` 23, `test_ll6_inference_bundle` 16 and 17, `e2e_wf_retrain_selftest`, `test_ch14_diag_land_defaults` (117 and 18; 36 and 2), `test_s57f_step23_fixup` 25.
- On the staged bytes, 2026-12-27, 9:44 to 9:46 AM: `scripts/diagnostics/e2e_step3_selftest.py` 18 of 18 (it stood in no list until the launcher named it), `test_todo_landing_check` 23.
- Red with main's own failing lines, compared by text: `test_item4_step2_reach` 79 of 80 (G1.step5_off_log_identical), `test_grading_link` G61, `test_loop_entry_replay` E28, `mutate_e2e_grader`.
- Red only because tests get no real draws, the same line without the package: `test_ll_feature_settings` 50 of 51 (LL2.leak.runH_window_inside_train), `e2e_walk_forward_selftest` part G 86 of 86, part W 102 of 103 (W11).

## SER8 and the Kamrui (launcher; compared with the base by text)

Every red that is left is red on the base too: `test_hash_policy_b1_b6`, `test_retrain_swap` (no card), `test_item4c_history_binding` (G0, G2), `ch14_wave1_mutants` 21 of 25, `ch14_wave2_mutants` 34 of 36, `test_s293a_attacks`, `test_s299a_attacks`, `test_registry_ll_register`, `test_step2_recheck_inputs_s109f`, `test_io_apply`, `test_s57f_step23_fixup` on the Kamrui (it wants VM101's name). The six files that the package had made red on 2026-12-26 (`stub.json`, 51 cases) are green.

## Checked by the finisher

All 3,214 sums of Beta's folder; the review clone against the test tree, file by file; the 33 files of the staging against the review clone.

## Not run

`test_watcher_halt_persistence` (the owner's word of 2026-12-25), `attack2_item7/test_res_leak` (rule of its own), the card programs, the rigs, a real search, the third practice run.
