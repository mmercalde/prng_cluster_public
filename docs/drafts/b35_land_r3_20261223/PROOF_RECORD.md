# B35 set r3: proof record (finisher, 2026-12-23)

**Package:** the eleven code and test files of set r3, byte for byte as in `landing_sha256.txt`; the to-do edit is refitted on main's to-do file (rows B34, B35, B202 to B204, B210).
Beta X-B35-PIN-DEFAULT R1: no live objection. Attack on r3 (s685a): BREAK 0. Two older test files were corrected in r3 (test-only); that is stated here for Beta's reading and was not sent as a second round (advisor, 2026-12-23 3:15 PM).

**Kamrui half,** on `d1ec02e` + the package, 91 files, one at a time, 4 GB cap. Sixteen reds had no base result; all sixteen files were run on a clean clone of `d1ec02e` at 9:34 PM:
- 14: the same gates fail in both trees.
- `tests/test_s172_staging_partb.py`: red in NEW because the Kamrui had 16.38 GB free where the gate needs 17.6; rerun with space free: 24 of 24 green.
- `tests/test_s172_phase4_coordinator.py`: seven gates red in NEW, six of them green in the rerun (disk space and time). Gate 22 stays red: it lists uncommitted `.py` files, and all it names are this package's. It is transitional and is rerun on the landed commit.

**VM101, six files,** on `a682fa7` + the package (tree `83f190626cec724fb237b9f5f3e19cf581a401aa`), 9:58 to 10:08 PM, 8 GB cap: `test_loop_wiring` 10 passed, `test_step23_auto_proof` 21 passed, `test_gate12_cleantree_admission` 31 of 31, `test_step2_launcher_c1` complete, all exit 0.
Two were red with the package and were run on a clean clone of `a682fa7` on 2026-12-24, 7:31 to 7:39 AM: the same names fail in both trees.
- `tests/test_loop_entry_replay.py`: 2 failed, 10 passed in each (E09, E28).
- `tests/test_item4_step2_reach.py`: 79 of 80 in each (G1.step5_off_log_identical, red on main since 2026-12-10, `docs/drafts/watcher_b109_20261210/PROOF_s234a.md:110`).

**Files rerun on `a682fa7`** because B156, B161 or B179 changed code they name, or because they read the live documents or git history, with this package's own two test files: 34 files.
Run 2026-12-23, 10:17 to 11:12 PM: 26 green, 8 red. Each red was run alone on a clean clone of `a682fa7` on 2026-12-24, 7:39 to 7:40 AM, and the failing names compared:
- Seven fail with the same names in both trees: `test_pwc_backup_stage3`, `test_s172_d6_2_checkpoint_reconciliation`, `test_s172_phase6_p05_dataset_authority`, `test_s172_run4_routing_patch` (25 of 26), `test_seed_domain_cursor_amendment`, `test_step1_search_record_stage1`, `test_registry_ll_register` (1 failed, 8 passed).
- `test_s172_phase4_coordinator`: red only with the package, by Gate 22 alone. It lists uncommitted `.py` files; the eight it names are this package's. Green on main. It is transitional and is rerun on the landed commit.
Item 10 (`53e23ae`) landed after these runs began and changed no program or test file.
The other 51 files of the Kamrui half name none of the 17 code and test paths changed since `d1ec02e`; their results stand.

**Limits stated by the attack:** the pin write is shown by a run of the real launcher file with the limit written in the attack report (s685a, NIT 1); a read error on the old pin before Step 2 is dispatched does not refuse Step 2 (row B210 or its follow-up, "before the loop-back switch goes on").
