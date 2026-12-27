# The random control pools: targeted proof list (s902a, brought current by s906a, 2026-12-26)

Base: main at the landing (`e1cc0be`, item 16 is on it). NEW = that plus `package_random_control_land.diff`, the edited to-do list and this folder.

Rule: `CLAUDE.md`, proof routine item 1: NEW only, one form per file, reds compared with the cached BASE of main's commit at the landing.

**How it was made,** on the tree with both packages: **A** names a changed program, page or settings file (`grep -rlE 'import_practice|observation_console/serve|observation_console import|serve\.py|import serve|app\.js|random_control|run_practice_loop|watcher_policies'` over `*.py`, `*.sh`, `*.js`, without `docs/drafts/`; test files only); **I** imports a changed test file; **C** names `TODO_CONSOLIDATED`; **K** is `docs/PROOF_CORE_LIST.md`. Forms, machines and known reds come from `docs/drafts/b128c_landing_set_s889a/PROOF_LIST_history.md` where that list has the file; else the form was read from the file and the machine is a proposal.

**The command:** `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY python3 -m pytest -q -p no:cacheprovider --basetemp=<scratch> <file>`; for a script the same `env` in front of `python3 <file>`. `CUDA_VISIBLE_DEVICES=`, the torch venv, `PYTHONPATH=.:tests`, and `node` on the PATH (`~/.local/node/bin` on the Kamrui), else the page cases are skipped. No line needs a card, except where it says so.

The last column is open on purpose; no result was guessed. "s902a" results are from the Kamrui, on the tree with item 16 and both packages; "s906a" results are on `e1cc0be` with this package as it now stands.

| # | Group | File | Form | Machine | Known so far | Result on the landing base |
|---|---|---|---|---|---|---|
| 1 | A, I, changed | `tests/test_practice_random_control.py` | pytest | SER8 | s906a: 34 passed in two parts, 96 s and 94 s, 632 MB | |
| 2 | A, I, changed | `tests/test_console_random_control.py` | pytest | SER8 | s906a: 10 passed | |
| 3 | A, changed | `tests/test_practice_loop_item54.py` | pytest | SER8 | s906a: the 13 link and refusal cases passed; s897a, input package: all 74 in four parts; git | |
| 4 | A, changed | `tests/test_practice_streams.py` | script | SER8 | s906a: 33 of 33 gates; git | |
| 5 | A, changed | `tests/test_console_o2_practice.py` | pytest | SER8 | s902a: 28 passed; with this package alone 21 | |
| 6 | I, changed | `tests/test_console_map_practice.py` | pytest | SER8 | s902a: 14 passed; with this package alone 13 | |
| 7 | C, K | `scripts/todo_landing_check.py` | script | any; always NEW | s902a: see its report; git | |
| 8 | A | `test_phase_8_soak.py` | pytest | SER8 | not run with this package | |
| 9 | A | `tests/ch14_wave2_mutants.py` | script | SER8 | not run with this package | |
| 10 | A | `tests/phase6/sampler_control_arm.py` | script | SER8 | not run with this package | |
| 11 | A | `tests/s109b_watcher_fixes_mutants.py` | script | SER8 | not run with this package | |
| 12 | A | `tests/s109h_dispatch_nollm_notify_mutants.py` | script | SER8 | not run with this package | |
| 13 | A | `tests/test_attack_s451a_b143_b144.py` | pytest | SER8 | not run with this package | |
| 14 | A | `tests/test_attack_s467a_b143_b144.py` | pytest | SER8 | not run with this package; git | |
| 15 | A | `tests/test_attack_s478a_b143_b144.py` | pytest | SER8 | not run with this package | |
| 16 | K | `tests/test_b106_finalizer_alias_guard.py` | pytest | SER8 | not run with this package | |
| 17 | K | `tests/test_b107_trial_end_flush.py` | pytest | SER8 | not run with this package | |
| 18 | A, C | `tests/test_b136_step5_all_families_failed.py` | pytest | SER8 | not run with this package; git | |
| 19 | K | `tests/test_b39_s149_no_alias_write.py` | pytest | SER8 | not run with this package; git | |
| 20 | A, K | `tests/test_benching_switch.py` | pytest | SER8 | not run with this package; git | |
| 21 | A | `tests/test_c13_lineage_ll13.py` | pytest | SER8 | not run with this package; git | |
| 22 | A | `tests/test_ch14_diag_land_defaults.py` | script | **VM101 only** | not run with this package; Optuna; git | |
| 23 | A | `tests/test_ch14_diag_wave1.py` | pytest | SER8 | not run with this package; git | |
| 24 | A | `tests/test_ch14_diag_wave2.py` | pytest | SER8 | not run with this package; git | |
| 25 | A | `tests/test_chapter13_storage_errors.py` | pytest | SER8 | not run with this package | |
| 26 | A, I | `tests/test_console_attribution_view.py` | pytest | SER8 | s897a, input package: 17 passed | |
| 27 | A | `tests/test_console_o2_ingest.py` | pytest | SER8 | not run with this package | |
| 28 | A | `tests/test_console_o2_serve.py` | pytest | SER8 | s897a, input package: 88 passed; listens on 127.0.0.1 | |
| 29 | A | `tests/test_console_o2_trust.py` | pytest | SER8 | not run with this package | |
| 30 | A | `tests/test_console_o2_view.py` | pytest | SER8 | s902a: 65 passed, 2 skipped (no headless Chrome) | |
| 31 | A | `tests/test_flag_model_binding.py` | pytest | SER8 | not run with this package; git | |
| 32 | A | `tests/test_g2_grade_scope_fix.py` | pytest | SER8 | not run with this package; git | |
| 33 | A | `tests/test_hash_fields_b7_b9_b10_b11.py` | script | SER8 | not run with this package; git | |
| 34 | I | `tests/test_item54_inputs.py` | pytest | SER8 | not run with this package; git | |
| 35 | A | `tests/test_ll8_attribution_cycle.py` | script | SER8 | not run with this package; git | |
| 36 | A, I | `tests/test_loop_attribution.py` | pytest | SER8 | not run with this package | |
| 37 | A | `tests/test_loop_entry_real.py` | pytest | SER8 | not run with this package; git | |
| 38 | A | `tests/test_loop_entry_replay.py` | pytest | **VM101 only** | not run with this package; E09 and E28 red on main (27's list); git | |
| 39 | A | `tests/test_loop_real_mode.py` | pytest | SER8 | not run with this package | |
| 40 | A | `tests/test_observation_console_o1.py` | pytest | SER8 | not run with this package | |
| 41 | A | `tests/test_play_once.py` | pytest | SER8 | not run with this package | |
| 42 | A, C | `tests/test_proof_select.py` | pytest | SER8 | not run with this package; git | |
| 43 | C | `tests/test_proof_select_measured.py` | pytest | SER8 | not run with this package; git | |
| 44 | K | `tests/test_r19_score_carryover.py` | pytest | SER8 | not run with this package; git | |
| 45 | K | `tests/test_registry_ll_register.py` | pytest | SER8 | not run with this package; red on main (27's list); git | |
| 46 | K | `tests/test_registry_repair.py` | pytest | SER8 | not run with this package; git | |
| 47 | A | `tests/test_retrain_histories.py` | pytest | SER8 | not run with this package | |
| 48 | A | `tests/test_retrain_swap.py` | pytest | **VM101 only** | not run with this package; one case needs an NVIDIA driver | |
| 49 | A | `tests/test_s172_run4_routing_patch.py` | script | SER8 | not run with this package; git | |
| 50 | C | `tests/test_s81b_stale_chunk_off.py` | script | SER8 | not run with this package; `--out` under the clone's `logs/`; git | |
| 51 | C | `tests/test_selfplay_trend_record.py` | script | SER8 | not run with this package; git | |
| 52 | A | `tests/test_stage_release_k3.py` | script | SER8 | not run with this package; `K3_BASELINE_REV=b7c5e93`, `K3_SELFTEST_DIR=<scratch>`; git | |
| 53 | A | `tests/test_step1_random_screen.py` | script | SER8 | not run with this package; git | |
| 54 | K | `tests/test_step23_auto_proof.py` | pytest | **VM101 only** | not run with this package; host name; git | |
| 55 | C | `tests/test_step3_stale_chunk_repro.py` | script | SER8 | not run with this package; `--out` under the clone's `logs/`; git | |
| 56 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | SER8 | not run with this package; git | |
| 57 | A, K | `tests/test_switch_check.py` | pytest | SER8 | not run with this package; git | |
| 58 | C | `tests/test_todo_landing_check.py` | pytest | SER8 | s906a: 23 passed; git | |
| 59 | K | `tests/test_walk_forward_gate_core.py` | pytest | SER8 | not run with this package | |
| 60 | A | `tests/test_watcher_b109_loopback.py` | pytest | **VM101 only** | not run with this package; Optuna | |
| 61 | A | `tests/test_watcher_b109_round_a.py` | pytest | SER8 | not run with this package | |
| 62 | A | `tests/test_watcher_b109_round_b.py` | pytest | SER8 | not run with this package | |
| 63 | A, K | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | SER8 | not run with this package | |
| 64 | A | `tests/test_watcher_fixes_r14_r15_r17_b21.py` | pytest | SER8 | not run with this package | |
| 65 | A | `tests/test_watcher_loop_lane_a.py` | script | SER8 | not run with this package; `WL_SELFTEST_DIR=<scratch>`; git | |
| 66 | A, K | `tests/test_watcher_retries_zero_r18.py` | pytest | SER8 | not run with this package | |
| 67 | A | `tests/test_watcher_trigger_approval.py` | pytest | SER8 | not run with this package | |
| 68 | A | `tests/test_why_report_auto.py` | script | SER8 | not run with this package; git | |
| 69 | A, K | `tests/test_why_report_flags.py` | pytest | SER8 | not run with this package; git | |
| 70 | A | `tests/test_why_report_runner.py` | script | SER8 | not run with this package; git | |

**70 lines. Only VM101 may run:** lines 22, 38, 48, 54, 60.
