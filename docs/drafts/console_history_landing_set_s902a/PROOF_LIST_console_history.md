# The console's training history: targeted proof list (s902a, 2026-12-26)

Base: main at the landing, with the random control pools (`docs/drafts/random_control_landing_set_s902a`) in front of it. NEW = that plus `package_console_history_land.diff`, the edited to-do list and this folder.

Rule: `CLAUDE.md`, proof routine item 1: NEW only, one form per file, reds compared with the cached BASE of main's commit at the landing.

**How it was made,** on the tree with both packages: **A** names a changed program, page or settings file (`grep -rlE 'O2_OBSERVATION_CONTRACT|RUNBOOK_SER8_CACHE|app\.js|style\.css|_run_node_app'` over `*.py`, `*.sh`, `*.js`, without `docs/drafts/`; test files only); **I** imports a changed test file; **C** names `TODO_CONSOLIDATED`; **K** is `docs/PROOF_CORE_LIST.md`. Forms, machines and known reds come from `docs/drafts/b128c_landing_set_s889a/PROOF_LIST_history.md` where that list has the file; else the form was read from the file and the machine is a proposal.

**The command:** `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY python3 -m pytest -q -p no:cacheprovider --basetemp=<scratch> <file>`; for a script the same `env` in front of `python3 <file>`. `CUDA_VISIBLE_DEVICES=`, the torch venv, `PYTHONPATH=.:tests`, and `node` on the PATH (`~/.local/node/bin` on the Kamrui), else the page cases are skipped. No line needs a card, except where it says so.

The last column is open on purpose; no result was guessed. "s902a" results are from the Kamrui, on the tree with item 16 and both packages.

| # | Group | File | Form | Machine | Known so far | Result on the landing base |
|---|---|---|---|---|---|---|
| 1 | A, I, changed | `tests/test_console_o2_practice.py` | pytest | SER8 | s902a: 28 passed | |
| 2 | A, I, changed | `tests/test_console_map_practice.py` | pytest | SER8 | s902a: 14 passed | |
| 3 | A, changed | `tests/test_console_o2_view.py` | pytest | SER8 | s902a: 65 passed, 2 skipped (no headless Chrome) | |
| 4 | C, K | `scripts/todo_landing_check.py` | script | any; always NEW | s902a: see its report; git | |
| 5 | K | `tests/test_b106_finalizer_alias_guard.py` | pytest | SER8 | not run with this package | |
| 6 | K | `tests/test_b107_trial_end_flush.py` | pytest | SER8 | not run with this package | |
| 7 | C | `tests/test_b136_step5_all_families_failed.py` | pytest | SER8 | not run with this package; git | |
| 8 | K | `tests/test_b39_s149_no_alias_write.py` | pytest | SER8 | not run with this package; git | |
| 9 | K | `tests/test_benching_switch.py` | pytest | SER8 | not run with this package; git | |
| 10 | A, I | `tests/test_console_attribution_view.py` | pytest | SER8 | l232a, earlier form: 17 passed | |
| 11 | A | `tests/test_console_o2_cache_swap.py` | pytest | SER8 | not run with this package | |
| 12 | A | `tests/test_console_o2_serve.py` | pytest | SER8 | l232a, earlier form: 88 passed; listens on 127.0.0.1 | |
| 13 | A, I | `tests/test_console_o2_trust.py` | pytest | SER8 | l232a, earlier form: 56 passed, 1 skipped | |
| 14 | I | `tests/test_console_random_control.py` | pytest | SER8 | s902a: 10 passed | |
| 15 | A | `tests/test_observation_console_o1.py` | pytest | SER8 | l232a, earlier form: 51 passed, 6 skipped | |
| 16 | C | `tests/test_proof_select.py` | pytest | SER8 | not run with this package; git | |
| 17 | C | `tests/test_proof_select_measured.py` | pytest | SER8 | not run with this package; git | |
| 18 | K | `tests/test_r19_score_carryover.py` | pytest | SER8 | not run with this package; git | |
| 19 | K | `tests/test_registry_ll_register.py` | pytest | SER8 | not run with this package; red on main (27's list); git | |
| 20 | K | `tests/test_registry_repair.py` | pytest | SER8 | not run with this package; git | |
| 21 | I | `tests/test_s263a_console_o2_attack.py` | pytest | SER8 | l232a, earlier form: 6 passed | |
| 22 | I | `tests/test_s271a_console_o2_attack.py` | pytest | SER8 | l232a, earlier form: 3 passed | |
| 23 | C | `tests/test_s81b_stale_chunk_off.py` | script | SER8 | not run with this package; `--out` under the clone's `logs/`; git | |
| 24 | C | `tests/test_selfplay_trend_record.py` | script | SER8 | not run with this package; git | |
| 25 | K | `tests/test_step23_auto_proof.py` | pytest | **VM101 only** | not run with this package; host name; git | |
| 26 | C | `tests/test_step3_stale_chunk_repro.py` | script | SER8 | not run with this package; `--out` under the clone's `logs/`; git | |
| 27 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | SER8 | not run with this package; git | |
| 28 | K | `tests/test_switch_check.py` | pytest | SER8 | not run with this package; git | |
| 29 | C | `tests/test_todo_landing_check.py` | pytest | SER8 | s902a: 23 passed; git | |
| 30 | K | `tests/test_walk_forward_gate_core.py` | pytest | SER8 | not run with this package | |
| 31 | K | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | SER8 | not run with this package | |
| 32 | K | `tests/test_watcher_retries_zero_r18.py` | pytest | SER8 | not run with this package | |
| 33 | K | `tests/test_why_report_flags.py` | pytest | SER8 | not run with this package; git | |

**33 lines. Only VM101 may run:** lines 25.
