# M1 item 8 part A: targeted proof list (s837a)

## Prior record

- Searches: `grep -rlE 'ITEM8A|item 8 part A|item8a|state_backup_defer' docs scripts tests *.py` at `e08f9ba`: no test file names the new test file. `docs/PROOF_CORE_LIST.md`, whole. Item 54's list and proof record (`docs/drafts/m1_item54_landing_set_s825a/PROOF_LIST_i54.md`, groups B and C; `PROOF_RECORD.md`).
- Labels: forms, machines, last results and known reds: ALREADY RECORDED there. This list: NEW.
- **Not searched:** a new search of the test tree for files that read the changed documents **was refused and not tried again**. Group C is therefore item 54's recorded list, made on `1b618e0` plus item 54. A test file that landed after `1b618e0` from another item, or one that reads `docs/exchange/GEMINI_LEDGER.md`, could be missing.

24 lines. Nothing was run here. NEW only, one form per file; BASE cache = main at the landing. No line needs a GPU. No program of the repository changes; `land_defaults` is not run.

## Needed first

| # | File | Form | Machine | Last result | Notes |
|---|---|---|---|---|---|
| 1 | `tests/test_state_backup_defer.py` | script: `python3 -B tests/test_state_backup_defer.py <new_masked.sh> --baseline <installed_masked.sh> -v` | any | 18 of 18, 18 s, 43 MB (s830a) | Both scripts come from the lead's folder, not from the repository. The lead took the three lines of the report on 2026-12-25; plain pytest then gives 18 skipped |

Its fixed paths: `/mnt/scratch/` (`:114`) and `/usr/local/bin/cluster_notify.sh` (`:115`), both replaced by stand-ins before the script runs. Its `daily3*` files are made up in a temporary folder.

## The rest

B = core list, C = names the to-do or its check. "Not named red" = not among the reds that item 54's proof record names.

| # | Group | File | Form | Machine | Last result | Known red on main |
|---|---|---|---|---|---|---|
| 2 | B,C | `scripts/todo_landing_check.py` | script, `--base <base> --include-untracked` | a clone with history | passes (item 41) | none known; always NEW |
| 3 | C | `tests/test_todo_landing_check.py` | pytest | a clone with history | 23 passed (item 54, VM101) | none known; always NEW |
| 4 | B | `tests/test_why_report_flags.py` | pytest | a clone with history | 32 passed (item 54, VM101) | none known |
| 5 | B | `tests/test_switch_check.py` | pytest | any | green; not named red | none known; `E2E_SELFTEST_DIR` under NEW |
| 6 | B | `tests/test_registry_repair.py` | pytest | any | green; not named red | none known |
| 7 | B | `tests/test_registry_ll_register.py` | pytest | any | red (item 54, SER8) | **`test_ll_argv_behaviour`** |
| 8 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | any | green; not named red | none known |
| 9 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | any | green; not named red | none known |
| 10 | B | `tests/test_b107_trial_end_flush.py` | pytest | any | green; not named red | none known |
| 11 | B | `tests/test_step23_auto_proof.py` | pytest | **VM101 only** | 21 passed (item 54, VM101) | none there; red elsewhere (host name) |
| 12 | B | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | any | 35 passed (item 59's list); not named red | none known |
| 13 | B | `tests/test_watcher_retries_zero_r18.py` | pytest | any | 32 passed (l109a); not named red | none known |
| 14 | B | `tests/test_benching_switch.py` | pytest, alone | a clone with history | green; not named red | none known |
| 15 | B | `tests/test_r19_score_carryover.py` | pytest | any | green; not named red | none known |
| 16 | B | `tests/test_walk_forward_gate_core.py` | pytest | any | green; not named red | none known |
| 17 | C | `tests/test_b136_step5_all_families_failed.py` | pytest | any | 210 passed (item 17, VM101); not named red | none known |
| 18 | C | `tests/test_proof_select.py` | pytest | any | green; not named red | none known |
| 19 | C | `tests/test_proof_select_measured.py` | pytest | any | green; not named red | none known |
| 20 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest | any | green; not named red | none known |
| 21 | C | `tests/test_s81b_stale_chunk_off.py` | script, `--out <NEW>/logs/...`, alone | any | green; not named red | none known |
| 22 | C | `tests/test_selfplay_trend_record.py` | script | any | green; not named red | none known |
| 23 | C | `tests/test_step3_stale_chunk_repro.py` | script, `--out logs/...`, alone | any | green; not named red | none known |
| 24 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest, alone | any | green; not named red | none known |

## Not run plainly

- `tests/test_preflight_cleanup_r1_fixes.py`: it removes cache folders on the machine that runs it (item 54's list).
- The relay's two test files: not opened here. This landing adds one line to `docs/exchange/GEMINI_LEDGER.md`; the lead decides, as for item 54.
- `tests/test_ll_feature_settings.py`, `scripts/diagnostics/e2e_walk_forward_selftest.py`: as in item 54's list.
