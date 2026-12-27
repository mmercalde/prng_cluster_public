# Correction 1 of the training alignment: targeted proof list (s904a, 2026-12-26)

Base: main at the landing, with items 16 and 18, the random control pools and the training history on the page in front of it. NEW = that plus `package_align_correction1_land.diff`, the edited to-do list and this folder.

**Lines 1 to 7 come first: they are owed on a git checkout.** A red there stops the landing, except a red that main has too.

**How it was made,** on the tree with all packages: **A** names a changed program or stand-in (`e2e_grader|e2e_vote_harness|retrain_check|attack_wf|fake_wf`); **I** names a changed test file; **F** uses the gate's made-up fixtures or the loop harness that the change reaches (`wf_gate|loop_harness`); **C** names `TODO_CONSOLIDATED`; **K** is `docs/PROOF_CORE_LIST.md`. `grep -rlE` over `*.py`, without `docs/`; test files only. s899a ran 33 files one at a time (1003 green, 81 red, the same 81 on main) and does not name each, so some lines below may be among them.

Rule: `CLAUDE.md`, proof routine item 1: NEW only, one form per file, reds compared with the cached BASE of main's commit at the landing.

**The command:** `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY python3 -m pytest -q -p no:cacheprovider --basetemp=<scratch> <file>`; for a script the same `env` in front of `python3 <file>`. `CUDA_VISIBLE_DEVICES=`, the torch venv, `PYTHONPATH=.:tests`, `node` on the PATH (`~/.local/node/bin` on the Kamrui).

Forms were read from the files. Machines are the older lists' where they have the file, else a proposal. The last column is open on purpose; no result was guessed. "s904a" results are from the Kamrui, on the tree with all five packages. "not run with this package" means that the records name no run of it.

| # | Group | File | Form | Machine | Known so far | Result on the landing base |
|---|---|---|---|---|---|---|
| 1 | A, I | `tests/test_practice_loop_item54.py` | pytest | SER8 | s899a: 62 cases red without a git checkout, on main too; item 26 runs here | |
| 2 | A, I | `tests/test_grading_link.py` | pytest | **VM101 only** | G30 now sorts its made-up rows; s903a rebuilt it: green. **The real file: never run with it.** Trains; red on main too (item 26's list); git | |
| 3 | I | `tests/test_loop_wiring.py` | pytest | **VM101 only** | not run by s899a, s903a, s904a; git | |
| 4 | A, I | `tests/test_e2e_vote_ordering.py` | script | SER8 | trains a small model; its new grader sum was checked by comparison only; `--out-root` | |
| 5 | A, I | `tests/mutate_e2e_grader.py` | script | SER8 | not run; its anchors in the grader are still found once (s899a) | |
| 6 | A | `tests/test_e2e_vote_harness.py` | script | SER8 | trains a small model; not run with this package; git | |
| 7 | A | `tests/test_e2e_vote_ll5.py` | script | SER8 | not run with this package | |
| 8 | A, I | `tests/test_e2e_grader.py` | script | SER8 | s904a: 42 of 42, script form, 33 s, 488 MB, in a tree with a `.git`; it refuses to write under `/tmp` and `/var/tmp` | |
| 9 | A | `tests/test_retrain_histories.py` | pytest | SER8 | s904a: 257 passed, 75 s, 590 MB | |
| 10 | A, I | `tests/test_step1_screen.py` | script | SER8 | s904a: gates 16/16, mutants 15/15, 41 s, 580 MB; git | |
| 11 | K | `scripts/todo_landing_check.py` | script | any; always NEW | s904a: passes on the edited list in the dry staging; git | |
| 12 | A | `scripts/diagnostics/e2e_walk_forward_selftest.py` | script | **VM101 only** | not run with this package; git | |
| 13 | A | `scripts/diagnostics/e2e_wf_retrain_selftest.py` | script | **VM101 only** | not run with this package | |
| 14 | F | `tests/attack2_item7/test_gate_core.py` | pytest | SER8 | not run with this package | |
| 15 | F | `tests/attack2_item7/test_io_apply.py` | pytest | SER8 | s899a: 1 red on main and with it | |
| 16 | F | `tests/attack2_item7/test_res_leak.py` | pytest | SER8 | names the real draw file: read first | |
| 17 | F | `tests/attack_s294a/test_attack_s294a.py` | pytest | SER8 | not run with this package | |
| 18 | F | `tests/attack_s298a/test_attack_s298a.py` | pytest | SER8 | not run with this package | |
| 19 | F | `tests/attack_s304a/test_attack_s304a.py` | pytest | SER8 | s899a: red on main and with it, the same cases | |
| 20 | A | `tests/attack_s304a/test_attack_s304a_run.py` | pytest | SER8 | s899a: red on main and with it, the same cases | |
| 21 | F | `tests/attack_s307a/test_attack_s307a.py` | pytest | SER8 | s899a: 2 red on main and with it | |
| 22 | A | `tests/test_1b_step6_nn_refusal.py` | script | SER8 | not run with this package | |
| 23 | K | `tests/test_b106_finalizer_alias_guard.py` | pytest | SER8 | not run with this package | |
| 24 | K | `tests/test_b107_trial_end_flush.py` | pytest | SER8 | not run with this package | |
| 25 | I | `tests/test_b120_default_obj_scratch.py` | pytest | **VM101 only** | not run with this package | |
| 26 | C | `tests/test_b136_step5_all_families_failed.py` | pytest | SER8 | not run with this package; git | |
| 27 | I | `tests/test_b161_sealed_write_back.py` | pytest | SER8 | not run with this package; git | |
| 28 | I | `tests/test_b183_ledger_header.py` | pytest | SER8 | 2 red on main (27's list); git | |
| 29 | K | `tests/test_b39_s149_no_alias_write.py` | pytest | SER8 | not run with this package; git | |
| 30 | K | `tests/test_benching_switch.py` | pytest | SER8 | not run with this package; git | |
| 31 | A | `tests/test_compare_settings.py` | pytest | SER8 | not run with this package | |
| 32 | A | `tests/test_console_map_practice.py` | pytest | SER8 | s904a: 14 passed, 10 s, 508 MB | |
| 33 | F | `tests/test_gate_fix_s296a.py` | pytest | SER8 | not run with this package | |
| 34 | F | `tests/test_gate_fix_s301a.py` | pytest | SER8 | not run with this package | |
| 35 | A | `tests/test_gate_fix_s301a_run.py` | pytest | SER8 | not run with this package | |
| 36 | F | `tests/test_gate_fix_s302a.py` | pytest | SER8 | not run with this package | |
| 37 | F | `tests/test_gate_fix_s306a.py` | pytest | SER8 | not run with this package | |
| 38 | A | `tests/test_gate_fix_s306a_run.py` | pytest | SER8 | not run with this package | |
| 39 | F | `tests/test_gate_fix_s312a.py` | pytest | SER8 | not run with this package | |
| 40 | F | `tests/test_gate_reservation.py` | pytest | SER8 | not run with this package | |
| 41 | A, I | `tests/test_grading_code_gates.py` | script | SER8 | not run with this package; git | |
| 42 | F | `tests/test_hash_fields_b7_b9_b10_b11.py` | script | SER8 | not run with this package; git | |
| 43 | A, I | `tests/test_hash_policy_b1_b6.py` | pytest | SER8 | not run with this package; git | |
| 44 | I | `tests/test_item4_step2_reach.py` | script | SER8 | not run with this package; git | |
| 45 | I | `tests/test_ll6_inference_bundle.py` | script | **VM101 only** | not run with this package; git | |
| 46 | F | `tests/test_loop_entry_replay.py` | pytest | **VM101 only** | alone; E09 and E28 red on main (27's list); git | |
| 47 | I | `tests/test_outcome_known_k125.py` | pytest | SER8 | not run with this package; git | |
| 48 | C | `tests/test_proof_select.py` | pytest | SER8 | not run with this package; git | |
| 49 | C | `tests/test_proof_select_measured.py` | pytest | SER8 | not run with this package; git | |
| 50 | K | `tests/test_r19_score_carryover.py` | pytest | SER8 | not run with this package; git | |
| 51 | A, K | `tests/test_registry_ll_register.py` | pytest | SER8 | 9 cases red without a git checkout (s899a); red on main (27's list) | |
| 52 | K | `tests/test_registry_repair.py` | pytest | SER8 | not run with this package; git | |
| 53 | C | `tests/test_s81b_stale_chunk_off.py` | script | SER8 | `--out` under the clone's `logs/`; git | |
| 54 | I | `tests/test_seal_damaged_b133.py` | pytest | SER8 | not run with this package; git | |
| 55 | F | `tests/test_search_horizon.py` | pytest | SER8 | not run with this package | |
| 56 | A | `tests/test_selfplay_nn.py` | pytest | SER8 | not run with this package | |
| 57 | C | `tests/test_selfplay_trend_record.py` | script | SER8 | not run with this package; git | |
| 58 | I | `tests/test_step1_random_screen.py` | script | SER8 | not run with this package; git | |
| 59 | K | `tests/test_step23_auto_proof.py` | pytest | **VM101 only** | host name; git | |
| 60 | F | `tests/test_step2_provenance.py` | pytest | SER8 | not run with this package | |
| 61 | C | `tests/test_step3_stale_chunk_repro.py` | script | SER8 | `--out` under the clone's `logs/`; names `/home/michael`: read those lines first; git | |
| 62 | A, C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | SER8 | not run with this package; git | |
| 63 | A, K | `tests/test_switch_check.py` | pytest | SER8 | names the main tree: read first; git | |
| 64 | C | `tests/test_todo_landing_check.py` | pytest | SER8 | s904a: 23 passed; git | |
| 65 | F | `tests/test_walk_forward_gate_apply.py` | pytest | SER8 | not run with this package | |
| 66 | F | `tests/test_walk_forward_gate_attack_apply.py` | pytest | SER8 | not run with this package; git | |
| 67 | A | `tests/test_walk_forward_gate_attack_bar.py` | pytest | SER8 | not run with this package | |
| 68 | F | `tests/test_walk_forward_gate_attack_failopen.py` | pytest | SER8 | not run with this package | |
| 69 | A | `tests/test_walk_forward_gate_attack_leak.py` | pytest | SER8 | not run with this package | |
| 70 | F | `tests/test_walk_forward_gate_attack_res.py` | pytest | SER8 | not run with this package; git | |
| 71 | A | `tests/test_walk_forward_gate_blind.py` | pytest | SER8 | not run with this package; git | |
| 72 | A, K | `tests/test_walk_forward_gate_core.py` | pytest | SER8 | s899a: 28 passed | |
| 73 | F | `tests/test_walk_forward_gate_crosscheck_s106a.py` | pytest | SER8 | not run with this package | |
| 74 | A | `tests/test_walk_forward_gate_e2e.py` | pytest | SER8 | not run with this package; git | |
| 75 | F | `tests/test_walk_forward_gate_final3_s105a.py` | pytest | SER8 | not run with this package | |
| 76 | F | `tests/test_walk_forward_gate_loop_hook.py` | pytest | SER8 | not run with this package | |
| 77 | F | `tests/test_walk_forward_gate_owner_s104a.py` | pytest | SER8 | names the gate's real state folder: read first | |
| 78 | F | `tests/test_walk_forward_gate_retrain_s284a.py` | pytest | SER8 | not run with this package | |
| 79 | F | `tests/test_walk_forward_gate_s99f3.py` | pytest | SER8 | not run with this package | |
| 80 | F | `tests/test_walk_forward_gate_stats.py` | pytest | SER8 | not run with this package | |
| 81 | K | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | SER8 | not run with this package | |
| 82 | K | `tests/test_watcher_retries_zero_r18.py` | pytest | SER8 | not run with this package | |
| 83 | K | `tests/test_why_report_flags.py` | pytest | SER8 | not run with this package; git | |
| 84 | A | `tests/test_why_report_runner.py` | script | SER8 | not run with this package; git | |

**84 lines. Only VM101 may run:** lines 2, 3, 12, 13, 25, 45, 46, 59.
**Left out:** `tests/test_ch14_diag_land_defaults.py` (it names a changed test file, but runs only when Step 5 or the landing path changes; neither does). `scripts/diagnostics/e2e_wf_retrain_selftest.py` and the vote files train models: never two of them together on SER8.
