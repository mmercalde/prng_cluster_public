# The console's practice view: targeted proof list (l216a, corrected by l220a)

Base: `c6ed5ce`, nothing beneath. NEW = main at the landing plus `package_console_practice_view.diff`, the edited to-do and this folder. BASE is the cache of main's commit at the landing. Rule: `CLAUDE.md`, proof routine item 1: NEW only, one form per file. `land_defaults` is not run: neither Step 5 nor the landing path changes.

**How it was made:** l213a's list, with the new map test added and compared with `grep -rlE 'import_practice|observation_console|RUNBOOK_SER8_CACHE_l191a|practice_attribution_l207a|test_console_o2_view|test_console_attribution_view|test_console_map_practice|O2_OBSERVATION_CONTRACT|TODO_CONSOLIDATED' --include=*.py --include=*.sh .`, without `docs/drafts/`: no other test file. **A** names a changed path or the console, **C** names the to-do list, **K** is the rest of `docs/PROOF_CORE_LIST.md`.
All with the torch venv, node on the PATH (`~/.local/bin`), `PYTHONPATH=.:tests` and `CUDA_VISIBLE_DEVICES=`. No line needs a GPU. "Any" means VM101, SER8 or the Kamrui under their memory rules. "Not run here" is a gap in what is known, not a red.

**Needed first:** lines 1 to 9. A red there stops the landing, except a red that main has too.

| # | Group | File | Form | Machine | On the Kamrui, on `c6ed5ce` alone; l220a (corrected set) where not marked |
|---|---|---|---|---|---|
| 1 | A, new | `tests/test_console_map_practice.py` | pytest | any | 13 passed, 11 s, 0.51 GB |
| 2 | A, new | `tests/test_console_attribution_view.py` | pytest | any | 17 passed, 8 s, 0.47 GB |
| 3 | A | `tests/test_console_o2_practice.py` | pytest | any | 17 passed, 7 s, 0.46 GB |
| 4 | A, changed | `tests/test_console_o2_view.py` | pytest | any | 65 passed, 2 skipped (no Chrome), 21 s, 0.15 GB |
| 5 | A | `tests/test_console_o2_serve.py` | pytest | any | 88 passed, 7 s, 0.06 GB |
| 6 | A | `tests/test_console_o2_cache_swap.py` | pytest | any | l216a, before the corrections: 25 passed, 128 s, 0.49 GB |
| 7 | A | `tests/test_observation_console_o1.py` | pytest | any | 51 passed, 6 skipped (no Chrome), 4 s, 0.05 GB |
| 8 | A | `tests/test_console_o2_ingest.py` | pytest | any | l216a, before the corrections: 69 passed, 13 s, 0.43 GB |
| 9 | C, K | `scripts/todo_landing_check.py` | script | any; git history; always NEW | pass, with `c6ed5ce` as the landing before |
| 10 | A | `tests/test_console_o2_trust.py` | pytest | any | not run here |
| 11 | A | `tests/test_console_o2_split_seed.py` | pytest | any | not run here |
| 12 | A | `tests/test_console_o2_metric_receiver.py` | pytest | any | not run here |
| 13 | A | `tests/test_console_o2_metric_receiver_s161r.py` | pytest | any | not run here |
| 14 | A | `tests/test_console_o2_metric_receiver_s164r.py` | pytest | any | not run here |
| 15 | A | `tests/test_s263a_console_o2_attack.py` | pytest | any | not run here |
| 16 | A | `tests/test_s271a_console_o2_attack.py` | pytest | any | not run here |
| 17 | C | `tests/test_todo_landing_check.py` | pytest | any | not run here |
| 18 | C | `tests/test_proof_select.py` | pytest | any; git | not run here |
| 19 | C | `tests/test_proof_select_measured.py` | pytest | any | not run here |
| 20 | C | `tests/test_b136_step5_all_families_failed.py` | pytest | any | not run here |
| 21 | C | `tests/test_s81b_stale_chunk_off.py` | script, `--out` under the clone's `logs/` | any | not run here |
| 22 | C | `tests/test_selfplay_trend_record.py` | script | any | not run here |
| 23 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest, alone (LightGBM) | any | not run here |
| 24 | C | `tests/test_step3_stale_chunk_repro.py` | script, `--out` under the clone's `logs/` | any | not run here; names `/home/michael`: read those lines first |
| 25 | K | `tests/test_why_report_flags.py` | pytest | any; git history | not run here |
| 26 | K | `tests/test_switch_check.py` | pytest, never with GIT_DIR set | any | not run here |
| 27 | K | `tests/test_registry_repair.py` | pytest | any | not run here |
| 28 | K | `tests/test_registry_ll_register.py` | pytest | any | not run here; one red on main by the list of s870a |
| 29 | K | `tests/test_b39_s149_no_alias_write.py` | pytest | any | not run here |
| 30 | K | `tests/test_b106_finalizer_alias_guard.py` | pytest | any | not run here |
| 31 | K | `tests/test_b107_trial_end_flush.py` | pytest | any | not run here |
| 32 | K | `tests/test_step23_auto_proof.py` | pytest | **VM101 only** (host name) | not run here |
| 33 | K | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | any | not run here |
| 34 | K | `tests/test_watcher_retries_zero_r18.py` | pytest | any | not run here |
| 35 | K | `tests/test_benching_switch.py` | pytest, alone | any; git history | not run here |
| 36 | K | `tests/test_r19_score_carryover.py` | pytest | any | not run here |
| 37 | K | `tests/test_walk_forward_gate_core.py` | pytest | any | not run here |

Forms and machines of the lines not run here are taken from l213a's list, not tried here. `utils/rule_a_cap.py` and `utils/discovery_boundary.py` answer the search but are not test files.
