# The card setting of the stage tool: targeted proof list (s844a)

## Prior record

- Searches (s844a): `READY_s841a.md`, "For the landing proof" and "Point 5"; `docs/PROOF_CORE_LIST.md`; `grep -rlE 'stage_release|run_practice_loop|outcome_known_backfill' tests --include=*.py` and `grep -rlE 'TODO_CONSOLIDATED|todo_landing_check'` over all `.py` files on `e08f9ba`; last results by `grep` over `docs/drafts/**/*.md` and item 20 part b's list.
- Labels: last results ALREADY RECORDED; the list NEW. Changes a ruling: none.
- Not searched: the BASE cache of main, the hosts, the private repository. s844a ran none of these files.

Base: main with item 6 on it. NEW = that plus `package_s841a.diff`, the to-do edit and this folder. **54 lines.**

**Needed first:** lines 1 to 4, each alone. A red there, other than KX0, stops the landing.

- **N** needed first (4); **P** the package's own test file (1); **R** the tests READY names or ran (31); **B** the core list (14); **C** files that name the to-do list, which this landing changes (9; not in READY, added as item 20 part b's list has them).
- One form per file. "Any" means VM101, the Kamrui or SER8 under the limits of `CLAUDE.md` section 3a. "A clone" means with git history, not an archive tree. No line needs a GPU. `land_defaults` is not run: neither Step 5 nor the landing path changes.
- Results before `e08f9ba` are from older commits. They say what to expect, not what is green now.

| # | Group | File | Form | Machine | Last result | Notes and known red on main |
|---|---|---|---|---|---|---|
| 1 | N,P | `tests/test_stage_release_k3.py` | script | any, a clone | 15 of 15 gates (READY_s841a) | **NEEDED FIRST.** CHANGED by the package. Known red: control KX0 (`READY_B179.md:92`). `K3_SELFTEST_DIR` under NEW |
| 2 | N,R | `tests/test_practice_loop_item54.py` | pytest | VM101, a clone | 46 passed (READY_s841a) | **NEEDED FIRST.** `tests/` on the path |
| 3 | N,R | `tests/test_item54_inputs.py` | pytest | any, a clone | 67 passed (READY_s841a) | **NEEDED FIRST** |
| 4 | N,R | `tests/test_stage_release_u3.py` | pytest | any | 305 passed (READY_s841a) | **NEEDED FIRST.** Item 6 changes it |
| 5 | R | `tests/test_scraper_u4.py` | pytest | any, a clone | 161 passed (READY_s841a) | item 6 changes it |
| 6 | R | `tests/test_k4_outcome_known_backfill.py` | pytest | any | 98 passed (READY_s841a) |  |
| 7 | R | `tests/test_outcome_known_k125.py` | script | any, a clone | 11 passed (READY_s841a) | `OK_SELFTEST_DIR` under NEW |
| 8 | R | `tests/test_watcher_loop_lane_a.py` | script | any, a clone | 30 passed (READY_s841a) | `WL_SELFTEST_DIR` under NEW; G03 unsteady on main too (item 20b's list) |
| 9 | R | `tests/test_b140_loop_staged_name.py` | pytest | any | 35 passed (READY_s841a) |  |
| 10 | R | `tests/test_lost_receipt_b193.py` | pytest | any | 14 passed (`READY_b161_fix1.md`) | `B133_SELFTEST_DIR`, `K3_SELFTEST_DIR` under NEW |
| 11 | R | `tests/test_seal_damaged_b133.py` | pytest | any, a clone | green in item 20's SER8 run (2026-12-24) | the same two folders |
| 12 | R | `tests/test_b179_no_final_before_target.py` | pytest | any | 13 passed (item 20b's list) | `K3_SELFTEST_DIR` under NEW |
| 13 | R | `tests/test_b183_reader_survey.py` | pytest | any | 11 passed, 3 expected failures (`READY_B179.md`, 2026-12-23) |  |
| 14 | R | `tests/test_b189_attack_s529a.py` | pytest | any | 57 passed, 2 expected failures (`READY_B179.md`, 2026-12-23) |  |
| 15 | R | `tests/test_b189_stream_id_newline.py` | pytest | any | 13 passed (`READY_K3_B189.md`, 2026-12-22) |  |
| 16 | R | `tests/test_k3_lineage_ascii_digits.py` | pytest | any | 124 passed (`READY_K3_B189.md`, 2026-12-22) |  |
| 17 | R | `tests/test_k3_lineage_ascii_digits_s485a.py` | pytest | any | 24 passed (`READY_K3_B189.md`, 2026-12-22) |  |
| 18 | R | `tests/test_release_status.py` | pytest | any | 13 passed (item 17's list) | imports `test_dataset_release` as a library |
| 19 | R | `tests/test_staged_label_attack_s526a.py` | pytest | any | 17 passed, 3 expected failures (item 9's list) |  |
| 20 | R | `tests/test_u1_attack_s476a.py` | pytest | any | 113 passed, 2 expected failures (item 9's list) |  |
| 21 | R | `tests/test_attack_s474a.py` | pytest | any | 11 passed, 2 expected failures (`READY_K3_B189.md`, 2026-12-22) | `B133_SELFTEST_DIR` under NEW |
| 22 | R | `tests/test_attack_s490a.py` | pytest | any | 4 passed, 2 expected failures (`READY_K3_B189.md`, 2026-12-22) | the same folder |
| 23 | R | `tests/test_attack_s495a.py` | pytest | any | 6 passed (`READY_K3_B189.md`, 2026-12-22) | the same folder |
| 24 | R | `tests/test_attack_s503a.py` | pytest | any | 7 passed, 1 expected failure (`READY_K3_B189.md`, 2026-12-22) | the same folder |
| 25 | R | `tests/test_attack_s514a.py` | pytest | any | 14 passed, 1 failed (row B183's proof record) | red on main: `test_AT13_release_made_by_base_code`, unless `S514A_BASE_TREE` is a tree of `913e4e9` |
| 26 | R | `tests/test_attack_s519a.py` | pytest | any | green in item 20's SER8 run (2026-12-24) |  |
| 27 | R | `tests/attack_s439a/test_attack_s439a.py` | pytest | any | 172 passed, 6 skipped (`READY_B179.md`, 2026-12-23) |  |
| 28 | R | `tests/attack_s445a/test_attack_s445a.py` | pytest | any | 238 passed, 2 expected failures (`READY_B179.md`, 2026-12-23) |  |
| 29 | R | `tests/attack_s450a/test_attack_s450a.py` | pytest | any | 46 passed, 4 expected failures (`READY_B179.md`, 2026-12-23) | wants a clean tree: a stray `.py` naming `_is_known_empty` turns it red (item 19's list) |
| 30 | R | `tests/test_dataset_release.py` | pytest | any | 46 passed (item 17's list) | see "Not run plainly" |
| 31 | R | `tests/test_practice_streams.py` | script | VM101 | 33 passed (l115a, item 20b's list) | see "Not run plainly"; one test needs CuPy |
| 32 | B | `scripts/todo_landing_check.py` | script, `--base <base> --include-untracked` | any, a clone | passes on item 41's staged tree | `@DATE@` and `@HASH@` filled in first |
| 33 | B | `tests/test_why_report_flags.py` | pytest | any, a clone | 32 passed (item 54, VM101) |  |
| 34 | B | `tests/test_switch_check.py` | pytest | any | green (SER8, item 20b's list) | `E2E_SELFTEST_DIR` under NEW |
| 35 | B | `tests/test_registry_repair.py` | pytest | any | green (SER8, item 20b's list) |  |
| 36 | B | `tests/test_registry_ll_register.py` | pytest | any | red (items 20 and 54, SER8) | red on main: `test_ll_argv_behaviour` |
| 37 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | any | green (SER8, item 20b's list) |  |
| 38 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | any | green (SER8, item 20b's list) |  |
| 39 | B | `tests/test_b107_trial_end_flush.py` | pytest | any | green (SER8, item 20b's list) |  |
| 40 | B | `tests/test_step23_auto_proof.py` | pytest | VM101 only | 21 passed (item 54, VM101) | checks the host name |
| 41 | B | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | any | 35 passed (item 20b's list) |  |
| 42 | B | `tests/test_watcher_retries_zero_r18.py` | pytest | any | 32 passed (item 20b's list) |  |
| 43 | B | `tests/test_benching_switch.py` | pytest | any, a clone | green (SER8, item 20b's list) | alone |
| 44 | B | `tests/test_r19_score_carryover.py` | pytest | any | green (SER8, item 20b's list) |  |
| 45 | B,R | `tests/test_walk_forward_gate_core.py` | pytest | any | green (SER8, item 20b's list) |  |
| 46 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest | any | green (SER8, item 20b's list) |  |
| 47 | C | `tests/test_b136_step5_all_families_failed.py` | pytest | any | 210 passed (item 17, VM101) |  |
| 48 | C | `tests/test_proof_select.py` | pytest | any | green (SER8, item 20b's list) |  |
| 49 | C | `tests/test_proof_select_measured.py` | pytest | any | green (SER8, item 20b's list) |  |
| 50 | C | `tests/test_s81b_stale_chunk_off.py` | script | any | green (SER8, item 20b's list) | `--out <NEW>/logs/...`; alone |
| 51 | C | `tests/test_selfplay_trend_record.py` | script | any | green (SER8, item 20b's list) |  |
| 52 | C | `tests/test_step3_stale_chunk_repro.py` | script | any | green (SER8, item 20b's list) | `--out logs/...` (relative); alone |
| 53 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | any | green (SER8, item 20b's list) | alone (LightGBM) |
| 54 | C | `tests/test_todo_landing_check.py` | pytest | any | 23 passed (item 54, VM101) | always NEW |

## Not run plainly

- `tests/test_dataset_release.py`: only in a scratch clone with made-up files (item 17's list). s841a was not allowed to run or open it.
- `tests/test_practice_streams.py`: only with `PRACTICE_SELFTEST_DIR` under NEW. s841a was not allowed to run or open it.
- `tests/test_preflight_cleanup_r1_fixes.py`: not on the list; its stand-in for ssh deletes cache folders on the machine that runs it (item 20 part b's list). It names no changed path.

Nothing here measures hit rate.
