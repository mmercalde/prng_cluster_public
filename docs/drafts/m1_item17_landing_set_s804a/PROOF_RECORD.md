# M1 item 17, the release question and no unreleased name in the loop's messages: proof record (finisher, 2026-12-24)

**Package:** `package_i17_land.diff` (s801a's, byte for byte), five files with the sums of `landing_paths.txt`, on main `8b4c015` (items 25, 7 and 45 landed). The to-do edit is rebuilt on that main by `ROW_B232.md`, as the set asks.

**Tests on SER8** (the launcher): three runs, NEW against the same tree without the package. 40 files on the first package (`~/tfm_proofs/i17f-20261224`): 38 green, two red as BASE with the same text (`tests/attack2_item7/test_io_apply.py`, `tests/test_registry_ll_register.py`). 14 files that load the loop, on the second (`i17g-20261224`): 12 green, `test_io_apply.py` as BASE, and `tests/test_b140_loop_staged_name.py` red on its own, one missing line for item 45's `_halted`; that line is in this package. Four files on this package (`i17h-20261224`, 3:06 to 3:15 PM): `test_b140_loop_staged_name`, `test_step3_history_guard`, `test_release_status`, `test_dataset_release`, all green. Lines 19 to 45 of the proof list that are not named here ran on the first package only.

**Tests on VM101,** one file at a time, 8 GB cap, no GPU: on this package, 3:06 to 3:29 PM. `test_step3_history_guard` 139 passed, `test_step23_auto_proof` 21, `test_todo_landing_check` 23, `test_loop_wiring` 10, `test_b136_step5_all_families_failed` 210, `test_watcher_trigger_approval` 88, `test_watcher_halt_persistence` 59. `test_loop_entry_replay` 10 passed, 2 failed (E09, E28), the same failing lines as main. `scripts/todo_landing_check.py` passes on the staged tree.

Gate 22 (`tests/test_s172_phase4_coordinator.py`) runs on a clean clone of the landed commit. Nothing here measures hit rate.
