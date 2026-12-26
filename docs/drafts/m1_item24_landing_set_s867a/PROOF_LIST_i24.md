# M1 item 24 landing, switch on: targeted proof list (s867a)

Base: `53f2404` with 26, the join, 27, 19, 4, 43 + 35, 8 and M2 beneath. NEW = that plus `package_i24_land.diff`, `beside_item19_tests.diff`, the edited to-do and this folder. BASE is the cache of main's commit at the landing.
Rule: `CLAUDE.md`, proof routine item 1: NEW only, one form per file. `land_defaults` is not run: neither Step 5 nor the landing path changes.

**How it was made** (last tree, `docs/` left out): **A**, every test file that imports or names a changed path: `grep -rlE 'release_wait|pool_contract|stage_release|release_publication|test_dataset_release|test_item24_release_wait|test_practice_loop_item54|test_seal_damaged_b133'`, plus the changed test files themselves. **C**, every test file that names `TODO_CONSOLIDATED`. **K**, `docs/PROOF_CORE_LIST.md` (`tests/test_walk_forward_gate_core.py` and `tests/test_proof_select.py` stand under A). Taken out: `tests/test_s172_attempt6_remediation.py` and `tests/test_s172_d6_liveness_gate.py`, which only have a function or word of their own that contains `release_wait`.

"Any" means VM101, SER8 or the Kamrui under their memory rules. Run with `CUDA_VISIBLE_DEVICES=` and the torch venv. No line needs a GPU. Every s867a result is on the last tree with the switch on, on the Kamrui. "Not run with item 24 switched on" is a gap in what is known, not a red.

**Needed first:** lines 1 to 8. A red there stops the landing.

| # | Group | File | Form | Machine | Last result |
|---|---|---|---|---|---|
| 1 | A, new | `tests/test_item24_release_wait.py` | script | any | s867a: 65 of 65, 2 s, 47 MB |
| 2 | A, changed | `tests/test_stage_release_u3.py` | pytest | any | s867a: 335 passed, 11 s, 79 MB |
| 3 | A, changed; git | `tests/test_stage_release_k3.py` | script, `K3_BASELINE_REV=b7c5e93`, `K3_SELFTEST_DIR=<scratch>` | any | s867a: 15 of 15, control passes, 5 s, 81 MB. `--mutants`: 22 of 22 (l193a). With the default revision its control fails |
| 4 | A, changed; git: the new files must be in the index | `tests/test_practice_loop_item54.py` | pytest | any | s867a: 65 passed in three parts, 82 + 39 + 298 s, 610 MB |
| 5 | A, changed | `tests/test_dataset_release.py` | pytest | any | **not run by s867a (left out by order)**; 46 passed (l193a, l196a), without the row |
| 6 | A, changed; git | `tests/test_seal_damaged_b133.py` | script, `B133_SELFTEST_DIR=<scratch on disk>` | any | not run by s867a; 56 of 56, `--mutants` 87 of 87 (l193a) |
| 7 | A, changed by the file beside, only behind item 19 | `tests/test_outcome_known_setup.py` | pytest | any | s867a, both files together: 181 passed; without the file beside 5 red |
| 8 | A, the same | `tests/test_outcome_known_setup_command.py` | pytest | any | see the line above |
| 9 | A | `tests/attack_s439a/test_attack_s439a.py` | pytest | any | not run with item 24 switched on |
| 10 | A | `tests/attack_s445a/test_attack_s445a.py` | pytest | any | not run with item 24 switched on |
| 11 | A | `tests/attack_s450a/test_attack_s450a.py` | pytest | any | not run with item 24 switched on |
| 12 | A | `tests/test_attack_s474a.py` | pytest | any | 13 passed, switch on (l193a) |
| 13 | A | `tests/test_attack_s490a.py` | pytest | any | 8 passed, switch on (l193a) |
| 14 | A | `tests/test_attack_s495a.py` | pytest | any | 6 passed, switch on (l193a) |
| 15 | A | `tests/test_attack_s503a.py` | pytest | any | s867a: 7 passed, 1 expected failure, 1 s |
| 16 | A | `tests/test_attack_s514a.py` | pytest | any | s867a: 14 passed, 1 skipped, 1 s |
| 17 | A | `tests/test_attack_s519a.py` | pytest | any | 7 passed, switch on (l193a) |
| 18 | A | `tests/test_b140_loop_staged_name.py` | pytest | any | not run with item 24 switched on |
| 19 | A | `tests/test_b161_sealed_write_back.py` | pytest | any | not run with item 24 switched on |
| 20 | A | `tests/test_b179_no_final_before_target.py` | script | any | 13 of 13, switch on (l193a) |
| 21 | A | `tests/test_b183_ledger_header.py` | pytest | any | not run with item 24 switched on |
| 22 | A | `tests/test_b183_reader_survey.py` | pytest | any | not run with item 24 switched on |
| 23 | A | `tests/test_b189_attack_s529a.py` | pytest | any | s867a: 57 passed, 2 expected failures |
| 24 | A | `tests/test_b189_stream_id_newline.py` | pytest | any | not run with item 24 switched on |
| 25 | A | `tests/test_c13_audit_result_g.py` | pytest | any | not run with item 24 switched on |
| 26 | A | `tests/test_grading_code_gates.py` | script | any | git |
| 27 | A | `tests/test_grading_link.py` | pytest | **VM101 only** | red on main too (item 26's list); only its nine G0 gates run by l188a |
| 28 | A | `tests/test_item54_inputs.py` | pytest | any | s867a: 67 passed, 15 s, 564 MB |
| 29 | A | `tests/test_k3_lineage_ascii_digits.py` | pytest | any | not run with item 24 switched on |
| 30 | A | `tests/test_k3_lineage_ascii_digits_s485a.py` | pytest | any | not run with item 24 switched on |
| 31 | A | `tests/test_k4_outcome_known_backfill.py` | pytest | any | s867a: 117 passed, 4 s |
| 32 | A | `tests/test_loop_entry_replay.py` | pytest | **VM101 only** | E09 and E28 red on main (item 27's list); alone |
| 33 | A | `tests/test_loop_wiring.py` | pytest | **VM101 only** | checks the host name |
| 34 | A | `tests/test_lost_receipt_b193.py` | pytest | any | 14 passed, switch on (l193a) |
| 35 | A | `tests/test_outcome_known_k125.py` | pytest | any | not run with item 24 switched on |
| 36 | A | `tests/test_owner_notice_attack_s572a.py` | pytest | any | not run with item 24 switched on |
| 37 | A | `tests/test_play_once.py` | pytest | any | not run with item 24 switched on |
| 38 | A | `tests/test_practice_streams.py` | script | any | s867a: 33 of 33, 1 s, 94 MB; needs git |
| 39 | A | `tests/test_proof_select.py` | pytest | any | not run with item 24 switched on |
| 40 | A | `tests/test_release_status.py` | pytest | any | not run with item 24 switched on |
| 41 | A | `tests/test_retrain_swap.py` | pytest | any | not run with item 24 switched on |
| 42 | A | `tests/test_scraper_u4.py` | pytest | any | s867a: 162 passed, 12 s |
| 43 | A | `tests/test_staged_label_attack_s526a.py` | pytest | any | not run with item 24 switched on |
| 44 | A | `tests/test_state_backup_defer.py` | pytest | any | not run with item 24 switched on |
| 45 | A | `tests/test_u1_attack_s476a.py` | pytest | any | not run with item 24 switched on |
| 46 | A | `tests/test_u1_attack_s483a.py` | pytest | any | not run with item 24 switched on |
| 47 | A | `tests/test_u1_attack_s489a.py` | pytest | any | not run with item 24 switched on |
| 48 | A | `tests/test_u2_walk.py` | pytest | any | not run with item 24 switched on |
| 49 | A | `tests/test_u5_grading_output.py` | pytest | any | not run with item 24 switched on |
| 50 | A | `tests/test_walk_forward_gate_core.py` | pytest | any | not run with item 24 switched on |
| 51 | A | `tests/test_walk_forward_gate_loop_hook.py` | pytest | any | scratch under `/var/tmp` (`U3_TEST_TMP`): under `/tmp` ten of 17 are red |
| 52 | A | `tests/test_watcher_loop_lane_a.py` | script | any | needs a clone with git; 40 of 40 without item 24 (s858a) |
| 53 | A | `tests/test_watcher_trigger_approval.py` | pytest | any | not run with item 24 switched on |
| 54 | C, K | `scripts/todo_landing_check.py` | script | any, a clone with history | s867a: passes with the edited list, on a stand-in hash |
| 55 | C | `tests/test_todo_landing_check.py` | pytest | any | not run |
| 56 | C | `tests/test_proof_select_measured.py` | pytest | any | not run |
| 57 | C | `tests/test_b136_step5_all_families_failed.py` | pytest | any | not run |
| 58 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | any | not run; LightGBM: alone |
| 59 | C | `tests/test_s81b_stale_chunk_off.py` | script | any | not run; script; `--out` under the clone's `logs/` |
| 60 | C | `tests/test_selfplay_trend_record.py` | script | any | not run; script |
| 61 | C | `tests/test_step3_stale_chunk_repro.py` | script | any | not run; script; names `/home/michael` in three lines: read them first; `--out` under the clone's `logs/` |
| 62 | K | `tests/test_why_report_flags.py` | pytest | any | not run |
| 63 | K | `tests/test_switch_check.py` | pytest | any | not run |
| 64 | K | `tests/test_registry_repair.py` | pytest | any | not run |
| 65 | K | `tests/test_registry_ll_register.py` | pytest | any | not run |
| 66 | K | `tests/test_b39_s149_no_alias_write.py` | pytest | any | not run |
| 67 | K | `tests/test_b106_finalizer_alias_guard.py` | pytest | any | not run |
| 68 | K | `tests/test_b107_trial_end_flush.py` | pytest | any | not run |
| 69 | K | `tests/test_step23_auto_proof.py` | pytest | **VM101 only** (host name) | not run |
| 70 | K | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | any | not run |
| 71 | K | `tests/test_watcher_retries_zero_r18.py` | pytest | any | not run |
| 72 | K | `tests/test_benching_switch.py` | pytest | any | not run |
| 73 | K | `tests/test_r19_score_carryover.py` | pytest | any | not run |

**73 distinct files.**
**Only VM101 may run:** `tests/test_grading_link.py`, `tests/test_loop_entry_replay.py`, `tests/test_loop_wiring.py`, `tests/test_step23_auto_proof.py`.
**Paths:** in A only `tests/test_watcher_loop_lane_a.py` holds `/home/michael`, in two comments.
