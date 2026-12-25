# Loop-back round A: proof record (finisher, 2026-12-24)

**Package:** `package_A-G_s798a.diff`, `package_A-W_s798a.diff`, `package_A-S_s798a.diff`, in this order, behind M1 items 25, 7, 45 and 17; thirteen files with the sums of `landing_sha256.txt`. The switch `step1_loopback` stays off.

**To-do edit:** `todo_edit.diff` was made on `ebb6f68`; on the main of this landing the same note, rows (B227, B228) and top line are put in by `ra_todo.py` in the finisher's folder, and the to-do line of `landing_sha256.txt` is renewed.

**Landed** with the finisher's helper (copy, hash check, stage, tree check, then his commit), in the place of the steps in `HAND_LANDING.md`.

**Tests on SER8** (the launcher): 104 files, 2:39 to 4:11 PM (`~/tfm_proofs/rounda-20261224`), NEW against the same tree without round A: 84 green, 20 red. 18 of the 20 are red on BASE too, with the same failure text; the two attack files under `docs/drafts/watcher_b109_20261210/` fail in more places on BASE than here (56 against 55, and one test more). Two were red here and green on BASE, `tests/attack_s438a/test_attack_s438a.py` (one of 19 tests, a file not found while a process group is killed) and `tests/test_s172_staging_partb.py` (less free disk than it asks for); each ran once more alone on this tree and is green. Not run by anybody: `tests/test_preflight_cleanup_r1_fixes.py`, `tests/attack2_item7/test_res_leak.py`.

**Tests on VM101:** on `c72540e` plus round A, 3:57 to 4:01 PM: `test_loop_wiring` 10 passed, `test_step23_auto_proof` 21; `test_loop_entry_replay` 10 passed, 2 failed (E09, E28), the same failing lines as main. `test_gate12_cleantree_admission`, `test_gate12_gpu_gate`, `test_s172_d6_liveness_gate` and `test_s172_phase4_coordinator` (Gate 22) want a clean tree and run on the landed commit; their result stands on the board and in the next record.
