# The join of loop and approver: targeted proof list (s859a, 2026-12-25; brought up to date by s886a and s890a, 2026-12-26)

Base: main `c6ed5ce` or later with item 26 on it (item 20 part b is on main). NEW = that plus `package_join_land.diff`, the to-do edit and this folder. 56 lines. s859a and s886a ran none of them but the to-do pair, on a scratch tree (s886a).

**Who runs what:** the launcher runs the whole list on SER8 as `ijoinb`. The finisher runs on VM101: `test_grading_link`, `test_loop_entry_replay`, `test_step23_auto_proof` and the to-do pair (lines 48, 12, 33, 26, 45); for these the VM101 result counts. **`ijoinb` is back: 50 files, 46 green, 4 red** (lines 13, 29, 50 and 56, in the last column). It ran on the package without s890a's test line. This list has 51 lines for SER8, so at least one was not among the 50; the word that came back names only the red ones. The other 47 lines therefore say "`ijoinb`: not red", which means green or not run. **For the finisher:** find what did not run in the log of `ijoinb`. The five VM101 lines are open. No result in this list was guessed.

- **A** (36): every test file that names a changed path, by `grep -rlE 'watcher_loop|watcher_trigger_approval|run_practice_loop|test_b140_loop_staged_name|test_practice_loop_item54'` (lines 1 to 25) and, for the three paths that s881a added, `grep -rlE 'chapter_13_triggers|watcher_dispatch|WATCHER_POLICIES_REFERENCE'` (lines 46 to 56), over all `.py` files of the tree with the packages in. **B** (13): the rest of `docs/PROOF_CORE_LIST.md`. **C** (7): files that read the to-do list and are not in A or B.
- Left out of the search by name: files with "relay" in their name. Left off: `tests/fixtures/loop_replay/loop_harness.py` and `observer/sitecustomize.py` (helpers, run by their parents) and `docs/drafts/b161_landing_prep_20261223/records/tests_s589a.py` (a record).
- One form for each file, by reading and from the lists of items 26, 54 and the card setting; what is known of lines 46 to 56 is from item 26's list. "git" = calls of git in the file; above 0 it needs a clone with history. No line needs a GPU but the CuPy test of `test_practice_streams`. The machine limits are in `CLAUDE.md`, section 3a. "Red on main" is from those lists, not looked at again.
- `tests/test_ch14_diag_land_defaults.py` is not run: neither Step 5 nor the landing path changes.

**First: lines 1 to 6.** They drive the join itself. s881a ran them green with item 20 part b in the tree (table below); that does not stand in for the proof on the landing base. Both packages keep Chapter 13's cooldown file (`agents/watcher_loop.py:2240`, `:2681`).

**The command, for every line (s881a):** `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY python3 -m pytest -q <file>`; for a script, the same `env -u ... -u ...` in front of `python3 <file>`. Without it line 3 is red in a shell that has the halt setting, and one path calls the notification program.

**Added (s881a named them, s886a made the rows):** lines 46 to 56, because the package now also changes `chapter_13_triggers.py`, `agents/watcher_dispatch.py` and `docs/WATCHER_POLICIES_REFERENCE.md`. No record shows a run of them with the join.

## The results that stand, each with its tree

| From | Tree |
|---|---|
| l181a | `534cc49`, item 59's package, item 26 as of l177a, the join |
| l185a | the same three packages on `534cc49` |
| s857a | `7e81968`, item 26 with l186a, the join before the correction |
| **s881a** | `c6ed5ce`, item 26 as of l225a, **the corrected join** |
| **s883a** | the same as s881a; line 1 only, 70 of 70 |
| **s888a** | the same programs, line 1's file with its new assertions; line 1 only, 73 of 73 |
| **s890a** | the same programs, line 56's file corrected; line 56 only, 21 of 21 (20 of 21 before) |

The first three tested the join before the correction (`cc3efe9f...`); their counts are overtaken for lines 1 to 5 and 7, and still the only ones for lines 9 and 34. s881a and s883a tested the package `ca48b8ac...`; the one that lands (`eebeba53...`) differs from it only in line 1's file, which s888a tested, and in line 56's, which s890a tested.

| # | Group | File | Form | Machine | git | Passed so far with the join | Notes | Result on the landing base |
|---|---|---|---|---|---|---|---|---|
| 1 | A | `tests/test_practice_loop_item54.py` | pytest | SER8 | 1 | 73 (s888a; 70 before its three new cases: s881a, s883a) | **first**; CHANGED; `tests` on `PYTHONPATH`; `WL_SELFTEST_DIR` in scratch | `ijoinb`: not red |
| 2 | A | `tests/test_b140_loop_staged_name.py` | pytest | SER8 | 0 | 35 (s881a) | **first**; CHANGED | `ijoinb`: not red |
| 3 | A | `tests/test_watcher_trigger_approval.py` | pytest | SER8 | 0 | 248 (s881a) | **first** | `ijoinb`: not red |
| 4 | A | `tests/test_retrain_histories.py` | pytest | SER8 | 0 | 236 (s881a, without the real-vote cases: `-k "not real_vote"`) | **first** | `ijoinb`: not red |
| 5 | A | `tests/test_watcher_loop_lane_a.py` | script | SER8 | 1 | 30 (s881a) | **first**; `WL_SELFTEST_DIR` in scratch; pytest collects nothing; G03 unsteady on main too | `ijoinb`: not red |
| 6 | A | `tests/test_chapter13_storage_errors.py` | pytest | SER8 | 0 | 180 (s881a, three parts) | **first**; new with item 20 part b, drives Chapter 13 and names the loop | `ijoinb`: not red |
| 7 | A | `tests/test_why_report_flags.py` | pytest | SER8 | 7 | 32 (s881a) | also core list | `ijoinb`: not red |
| 8 | A | `tests/test_item54_inputs.py` | pytest | SER8 | 1 | none with the join | imports line 1's file | `ijoinb`: not red |
| 9 | A | `tests/test_walk_forward_gate_loop_hook.py` | pytest | SER8 | 0 | 17 (l181a) | `U3_TEST_TMP` under `/var/tmp`; it refuses `/tmp` | `ijoinb`: not red |
| 10 | A | `tests/test_practice_streams.py` | script | SER8 | 3 | none with the join | only with `PRACTICE_SELFTEST_DIR` under `data/` of NEW; one test needs CuPy (this row said VM101 only before) | `ijoinb`: not red |
| 11 | A | `tests/test_stage_release_k3.py` | script | SER8 | 1 | none with the join | `K3_SELFTEST_DIR` under NEW; control KX0 red on main | `ijoinb`: not red |
| 12 | A | `tests/test_loop_entry_replay.py` | pytest | VM101 | 2 | none with the join | alone; E09 and E28 red on main | VM101, 2026-12-26: 10 passed, E09 and E28 red with main's failing lines |
| 13 | A | `tests/attack2_item7/test_io_apply.py` | pytest | SER8 | 0 | none with the join |  | **red** (`ijoinb`), red in BASE with the same failure |
| 14 | A | `tests/test_attack_s519a.py` | pytest | SER8 | 0 | none with the join |  | `ijoinb`: not red |
| 15 | A | `tests/test_b136_step5_all_families_failed.py` | pytest | SER8 | 2 | none with the join | also reads the to-do list | `ijoinb`: not red |
| 16 | A | `tests/test_b179_no_final_before_target.py` | pytest | SER8 | 0 | none with the join | `K3_SELFTEST_DIR` under NEW | `ijoinb`: not red |
| 17 | A | `tests/test_b183_ledger_header.py` | pytest | SER8 | 2 | none with the join |  | `ijoinb`: not red |
| 18 | A | `tests/test_dataset_histories.py` | pytest | SER8 | 0 | none with the join |  | `ijoinb`: not red |
| 19 | A | `tests/test_item50a_step6_same_bytes.py` | pytest | SER8 | 0 | none with the join |  | `ijoinb`: not red |
| 20 | A | `tests/test_proof_select.py` | pytest | SER8 | 1 | none with the join | also reads the to-do list | `ijoinb`: not red |
| 21 | A | `tests/test_step3_history_guard.py` | pytest | SER8 | 1 | none with the join |  | `ijoinb`: not red |
| 22 | A | `tests/test_walk_forward_gate_apply.py` | pytest | SER8 | 0 | none with the join |  | `ijoinb`: not red |
| 23 | A | `tests/test_walk_forward_gate_blind.py` | pytest | SER8 | 1 | none with the join |  | `ijoinb`: not red |
| 24 | A | `tests/test_watcher_b109_loopback.py` | pytest | SER8 | 0 | none with the join |  | `ijoinb`: not red |
| 25 | A | `tests/test_watcher_halt_persistence.py` | pytest | SER8 | 0 | none with the join |  | not run, held by the owner's word of 2026-12-25, 11:41 AM |
| 26 | B | `scripts/todo_landing_check.py` | script | VM101 | 1 | none with the join | `--base <main> --include-untracked`; all marks filled in first | passes (VM101, 2026-12-26) |
| 27 | B | `tests/test_switch_check.py` | pytest | SER8 | 10 | none with the join | `E2E_SELFTEST_DIR` under NEW | `ijoinb`: not red |
| 28 | B | `tests/test_registry_repair.py` | pytest | SER8 | 1 | none with the join |  | `ijoinb`: not red |
| 29 | B | `tests/test_registry_ll_register.py` | pytest | SER8 | 2 | none with the join | `test_ll_argv_behaviour` red on main | **red** (`ijoinb`), red in BASE with the same failure |
| 30 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | SER8 | 1 | none with the join |  | `ijoinb`: not red |
| 31 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | SER8 | 0 | none with the join |  | `ijoinb`: not red |
| 32 | B | `tests/test_b107_trial_end_flush.py` | pytest | SER8 | 0 | none with the join |  | `ijoinb`: not red |
| 33 | B | `tests/test_step23_auto_proof.py` | pytest | VM101 | 1 | none with the join | checks the host name | 21 passed (VM101, 2026-12-26) |
| 34 | B | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | SER8 | 0 | none with the join | 35 (l178a, before l181a) | `ijoinb`: not red |
| 35 | B | `tests/test_watcher_retries_zero_r18.py` | pytest | SER8 | 0 | none with the join |  | `ijoinb`: not red |
| 36 | B | `tests/test_benching_switch.py` | pytest | SER8 | 7 | none with the join | alone | `ijoinb`: not red |
| 37 | B | `tests/test_r19_score_carryover.py` | pytest | SER8 | 1 | none with the join |  | `ijoinb`: not red |
| 38 | B | `tests/test_walk_forward_gate_core.py` | pytest | SER8 | 0 | none with the join |  | `ijoinb`: not red |
| 39 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest | SER8 | 1 | none with the join |  | `ijoinb`: not red |
| 40 | C | `tests/test_proof_select_measured.py` | pytest | SER8 | 2 | none with the join |  | `ijoinb`: not red |
| 41 | C | `tests/test_s81b_stale_chunk_off.py` | script | SER8 | 2 | none with the join | alone; `--out` in scratch | `ijoinb`: not red |
| 42 | C | `tests/test_selfplay_trend_record.py` | script | SER8 | 1 | none with the join |  | `ijoinb`: not red |
| 43 | C | `tests/test_step3_stale_chunk_repro.py` | script | SER8 | 2 | none with the join | alone; `--out logs/...`; names the home tree | `ijoinb`: not red |
| 44 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | SER8 | 1 | none with the join | alone | `ijoinb`: not red |
| 45 | C | `tests/test_todo_landing_check.py` | pytest | VM101 | 2 | none with the join | always in NEW | 23 passed (VM101, 2026-12-26) |
| 46 | A | `tests/s109h_dispatch_nollm_notify_mutants.py` | script | SER8 | 0 | none with the join | mutant runner | `ijoinb`: not red |
| 47 | A | `tests/test_c13_audit_result_g.py` | pytest | SER8 | 0 | none with the join | `G_SELFTEST_DIR` in scratch | `ijoinb`: not red |
| 48 | A | `tests/test_grading_link.py` | pytest | VM101 | 2 | none with the join | red on main too on SER8 (item 59); `GRADING_SELFTEST_DIR` in scratch | VM101, 2026-12-26: 61 passed, G61 red with main's failing lines |
| 49 | A | `tests/test_outcome_known_k125.py` | pytest | SER8 | 1 | none with the join | `OK_SELFTEST_DIR` in scratch | `ijoinb`: not red |
| 50 | A | `tests/test_s172_run4_routing_patch.py` | script | SER8 | 1 | none with the join | red on main too on SER8 (item 59); names the home tree | **red** (`ijoinb`), red in BASE with the same failure |
| 51 | A | `tests/test_selfplay_nn.py` | pytest | SER8 | 5 | none with the join |  | `ijoinb`: not red |
| 52 | A | `tests/test_step0_switches_item6c.py` | script | SER8 | 2 | none with the join |  | `ijoinb`: not red |
| 53 | A | `tests/test_watcher_b143_b144.py` | pytest | SER8 | 0 | none with the join |  | `ijoinb`: not red |
| 54 | A | `tests/test_watcher_b143_b144_proposal.py` | pytest | SER8 | 0 | none with the join |  | `ijoinb`: not red |
| 55 | A | `tests/test_watcher_followup_repairs.py` | script | SER8 | 1 | none with the join |  | `ijoinb`: not red |
| 56 | A | `tests/test_watcher_safety_repairs.py` | script | SER8 | 1 | 21 of 21 (s890a) | CHANGED by s890a; 21 of 21 with item 26 alone (l177a) | `ijoinb` red (R3-SCAN, the package's own); corrected by s890a; green on the final package (`ijoinc`, 2026-12-26, 5:36 AM) |
