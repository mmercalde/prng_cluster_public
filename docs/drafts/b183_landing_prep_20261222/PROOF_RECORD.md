# B183 (sealed-ledger and receipts header line): targeted proof record

Lead, 2026-12-22. Nothing here measures hit rate.

- **Machine: VM101** (`zeus-ubuntu-vm`), for the proof and for every alone-rerun, NEW and BASE. Nothing is compared across machines. The host-dependent files (`test_step23_auto_proof` among them) are green here.
- **Proof:** 3:25 PM to about 3:58 PM, fresh clone `~/tfm_worktrees/ppproof-b183-20261222/NEW_0`, tree `15f4f2814660` = main `ffdec6d` + the landing package (s547a's landing package, with H16's docstring and its part 4 comment corrected as ruled 1:40 PM part C; the syntax tree apart from docstrings is unchanged) + the to-do edit. Runner `d134d2c9`, list `d69f0f16`. What else ran on VM101: the read-only Claude agent s556a (no tests).
- **Result:** 55 of 55 lines ended, 5 not zero. Each was rerun alone on VM101 in NEW and in a clean clone of BASE `ffdec6d` (`~/tfm_worktrees/ppproof-b183-20261222/reds`), 3:59 to 4:07 PM; beside them: the documents agent s561a and Gemini run g913a (its own small transport suites).

| File | In the proof (NEW) | Alone, NEW | Alone, BASE `ffdec6d` | Red names |
|---|---|---|---|---|
| `tests/attack2_item7/test_io_apply.py` | 1 failed, 16 passed | 1 failed, 16 passed | 1 failed, 16 passed | same: `test_X3_2_reconcile_open_try_trusts_unverified_gate_result_pass` |
| `tests/test_registry_ll_register.py` | 1 failed, 8 passed | 1 failed, 8 passed | 1 failed, 8 passed | same: `test_ll_argv_behaviour` |
| `tests/test_grading_link.py` | 1 failed, 61 passed | 1 failed, 61 passed | 1 failed, 61 passed | same: `test_G61_default_sidecar_equals_main` |
| `tests/test_attack_s514a.py` | 1 failed, 14 passed | 1 failed, 14 passed | 1 failed, 14 passed | same: `test_AT13_release_made_by_base_code` (see below) |
| `tests/test_loop_entry_replay.py` | 2 failed, 10 passed | 2 failed, 10 passed, three runs | 2 failed, 10 passed, three runs | same in all six runs: `test_E09_regime_step1_selection`, `test_E28_step0_dispatch_and_handoff` |

  All five are red on main with the same names; none is caused by the package.
- **`test_AT13_release_made_by_base_code` (advisor's 3:50 PM standing-rule block).** The test runs "BASE code" from the tree named in `S514A_BASE_TREE` and expects the behaviour from before B193 (`tests/test_attack_s514a.py:512-533`). The proof's runner gives it a clone of the proof base, `ffdec6d`, which contains B193 (landed `b3e949e`). Run (a), as the proof set it: the same red in NEW and BASE ("limit 1 changed"). Run (b), the same file with `S514A_BASE_TREE` at a tree of `913e4e9` (the commit before B193): 15 passed in NEW and 15 passed in BASE. So this is the runner's input, not a fault in B193 or B183. Fix forward after this landing: runners pin that tree at `913e4e9`, and a Codex test fix makes the test refuse by name when its tree already holds B193.
- **`test_loop_entry_replay` (advisor's 4:10 PM standing-rule block, point 3).** A first alone-rerun with NEW and BASE side by side gave 8 failed in NEW and 4 failed in BASE; that run is the lead's mistake (two trees of a process-starting, timing-sensitive file at once) and is not used. Rerun one tree at a time, three runs each, 4:10 to 04:30:48, nothing else running tests on VM101 except Gemini's small suites: all six runs gave 2 failed, 10 passed with the same two names (test_E09_regime_step1_selection, test_E28_step0_dispatch_and_handoff); the names did not vary in NEW or in BASE. The file is recorded as timing-sensitive under parallel load; it goes on the Codex list as a flaky-test item.
- **How the to-do edit was applied:** by hand, row by row, on main `ffdec6d` (no merge tool, no 3-way): rows B176 and B183 replaced after checking main's rows were the text the edit was cut on; the "Brought current" line added at the top; B167's two "this commit" marks filled with `ffdec6d`. To-do check in the staging: pass.
- **Base and main:** the proof base is `ffdec6d`; main at the landing command is `ffdec6d`.
- **marker scan of the staged paths: 0.**
- **Limits:** the full suite list was not run. Beta's R1 review found no objection (Q1 to Q6).
