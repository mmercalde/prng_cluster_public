# The run's story on the console: targeted proof list (s904a, 2026-12-26)

Base: main at the landing, with items 16 and 18, the random control pools, the training history on the page and correction 1 in front of it. NEW = that plus `package_console_story_land.diff`, the edited to-do list and this folder.

**How it was made,** on the tree with all packages: **A** names a changed program or page (`import_practice|observation_console/serve|observation_console import|serve.py|import serve|app.js|index.html|O2_OBSERVATION_CONTRACT|RUNBOOK_SER8_CACHE`); **I** names a changed test file; **C** names `TODO_CONSOLIDATED`; **K** is `docs/PROOF_CORE_LIST.md`. `grep -rlE` over `*.py`, without `docs/`; test files only.

Rule: `CLAUDE.md`, proof routine item 1: NEW only, one form per file, reds compared with the cached BASE of main's commit at the landing.

**The command:** `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY python3 -m pytest -q -p no:cacheprovider --basetemp=<scratch> <file>`; for a script the same `env` in front of `python3 <file>`. `CUDA_VISIBLE_DEVICES=`, the torch venv, `PYTHONPATH=.:tests`, `node` on the PATH (`~/.local/node/bin` on the Kamrui).

Forms were read from the files. Machines are the older lists' where they have the file, else a proposal. The last column is open on purpose; no result was guessed. "s904a" results are from the Kamrui, on the tree with all five packages. "not run with this package" means that the records name no run of it.

| # | Group | File | Form | Machine | Known so far | Result on the landing base |
|---|---|---|---|---|---|---|
| 1 | I | `tests/test_console_run_story.py` | pytest | SER8 | s904a: 7 passed | |
| 2 | A, I | `tests/test_console_run_story_more.py` | pytest | SER8 | s904a: 3 passed; with the copy and its new test, launcher, 3:29 PM: green | |
| 3 | A, I | `tests/test_console_o2_practice.py` | pytest | SER8 | s904a: 28 passed, 9 s, 485 MB | |
| 4 | A, I | `tests/test_console_o2_view.py` | pytest | SER8 | s904a: 65 passed, 2 skipped (no headless Chrome), 19 s | |
| 5 | A | `tests/test_console_o2_serve.py` | pytest | SER8 | l235a: 88 passed; listens on 127.0.0.1 | |
| 6 | A | `tests/test_console_o2_ingest.py` | pytest | SER8 | l234a: 75 passed, before the corrections | |
| 7 | A, I | `tests/test_console_o2_trust.py` | pytest | SER8 | l234a: 56 passed, 1 skipped, before the corrections | |
| 8 | A | `tests/test_console_o2_cache_swap.py` | pytest | SER8 | **not finished by l234a:** `LiveFolder` over 100 s; alone, with time | |
| 9 | K | `scripts/todo_landing_check.py` | script | any; always NEW | s904a: passes on the edited list in the dry staging; git | |
| 10 | K | `tests/test_b106_finalizer_alias_guard.py` | pytest | SER8 | not run with this package | |
| 11 | K | `tests/test_b107_trial_end_flush.py` | pytest | SER8 | not run with this package | |
| 12 | C | `tests/test_b136_step5_all_families_failed.py` | pytest | SER8 | not run with this package; git | |
| 13 | K | `tests/test_b39_s149_no_alias_write.py` | pytest | SER8 | not run with this package; git | |
| 14 | K | `tests/test_benching_switch.py` | pytest | SER8 | not run with this package; git | |
| 15 | I | `tests/test_console_attribution_view.py` | pytest | SER8 | l235a: 17 passed | |
| 16 | I | `tests/test_console_map_practice.py` | pytest | SER8 | s904a: 14 passed, 10 s, 508 MB | |
| 17 | I | `tests/test_console_random_control.py` | pytest | SER8 | s904a: 10 passed | |
| 18 | A, I | `tests/test_observation_console_o1.py` | pytest | SER8 | changed by this package; launcher, 3:29 PM: green | |
| 19 | C | `tests/test_proof_select.py` | pytest | SER8 | not run with this package; git | |
| 20 | C | `tests/test_proof_select_measured.py` | pytest | SER8 | not run with this package; git | |
| 21 | K | `tests/test_r19_score_carryover.py` | pytest | SER8 | not run with this package; git | |
| 22 | K | `tests/test_registry_ll_register.py` | pytest | SER8 | red on main (27's list); git | |
| 23 | K | `tests/test_registry_repair.py` | pytest | SER8 | not run with this package; git | |
| 24 | I | `tests/test_s263a_console_o2_attack.py` | pytest | SER8 | l234a: 6 passed, before the corrections | |
| 25 | I | `tests/test_s271a_console_o2_attack.py` | pytest | SER8 | l234a: 3 passed, before the corrections | |
| 26 | C | `tests/test_s81b_stale_chunk_off.py` | script | SER8 | `--out` under the clone's `logs/`; git | |
| 27 | A | `tests/test_scraper_mask_saved_pages.py` | pytest | SER8 | not run with this package | |
| 28 | C | `tests/test_selfplay_trend_record.py` | script | SER8 | not run with this package; git | |
| 29 | K | `tests/test_step23_auto_proof.py` | pytest | **VM101 only** | host name; git | |
| 30 | C | `tests/test_step3_stale_chunk_repro.py` | script | SER8 | `--out` under the clone's `logs/`; names `/home/michael`: read those lines first; git | |
| 31 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | SER8 | not run with this package; git | |
| 32 | K | `tests/test_switch_check.py` | pytest | SER8 | names the main tree: read first; git | |
| 33 | C | `tests/test_todo_landing_check.py` | pytest | SER8 | s904a: 23 passed; git | |
| 34 | K | `tests/test_walk_forward_gate_core.py` | pytest | SER8 | not run with this package | |
| 35 | K | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | SER8 | not run with this package | |
| 36 | K | `tests/test_watcher_retries_zero_r18.py` | pytest | SER8 | not run with this package | |
| 37 | K | `tests/test_why_report_flags.py` | pytest | SER8 | not run with this package; git | |

**37 lines. Only VM101 may run:** lines 29.
**Left out:** `tests/test_ch14_diag_land_defaults.py` (Step 5 is not changed).
