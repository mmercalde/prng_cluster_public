# M1 item 9, one read for the dataset record: proof record (finisher, 2026-12-24)

**Package:** `package_i09_land.diff`, four files with the sums of `landing_paths.txt`; the to-do edit is rebuilt on the main of this landing.

**Tests on SER8** (the launcher): 58 files on `8b4c015` with items 17, 19, 41 and round A underneath, 4:11 to 4:47 PM (`~/tfm_proofs/i09-20261224`), NEW against the same tree without item 9: 51 green, 7 red, each red on BASE with the same failure text (`test_chapter1_p0_corrections`, `test_hash_policy_b1_b6`, `test_pwc_backup_stage3`, `test_registry_ll_register`, `test_s172_resolved_execution_set`, `test_seed_domain_cursor_amendment`, `test_step1_search_record_stage1`).

**Tests on VM101:** one file at a time, 8 GB cap, no GPU, 4:06 to 4:52 PM. On `c72540e` with round A and item 9: `test_step23_auto_proof` 21 passed, `test_todo_landing_check` 23, `test_discovery_boundary` PASS; `test_grading_link` 61 passed, 1 failed (G61), the same lines as main. On `cbe9799` with item 9: `test_b181_dataset_single_read` 14 passed; 20 files of SER8's list run here as well, all green; `test_s172_threshold_propagation` 3 of 5 gates pass, one fails and one wants a graphics card, the same lines on `cbe9799` without item 9. On `a2341e6` with item 9: `test_loop_wiring` 10 passed; `test_loop_entry_replay` 10 passed, 2 failed (E09, E28), the same lines as main.

**`tests/test_s172_phase6_p05_dataset_authority.py`** (the READY calls it the owner's live harness): he does not run it and it does not hold the landing (advisor, 2026-12-24 3:38 PM). It ran in two scratch clones, with and without item 9, with no real file in either: only Gate 26 (a node that cannot be reached) fails, the same in both.

Gate 22 runs on a clean clone of the landed commit. The rigs need the new `miner/dataset_authority.py` before the next run that uses them (`HAND_LANDING_i09.md`). Nothing here measures hit rate.
