# M2, one play by itself: targeted proof list (s836a)

## Prior record

- Searches: item 54's list and proof record on main (`docs/drafts/m1_item54_landing_set_s825a/PROOF_LIST_i54.md`, `PROOF_RECORD.md`), `docs/PROOF_CORE_LIST.md`, and by line the two gates in `tests/test_practice_streams.py`.
- Labels: forms, machines and last results are ALREADY RECORDED there; the two reds expected below are NEW. Nothing changes a ruling.
- **Not searched: the test tree.** The search for every test that names a changed file was refused, because its exclude options named the relay's test files. It was not tried again. Lines 1 to 3 come from the package and from item 54's list; group C is item 54's search for readers of the to-do. **A test on main that names `play_once`, or counts all files, and is not in item 54's list would be missing here.**

Base: main with the seven sets before this one; NEW is that plus the two diffs, the to-do edit, the ledger line and the documents. 27 lines; nothing was run by s836a. Run with `CUDA_VISIBLE_DEVICES=`, one form per file.

## Needed first (2)

Lines 1 and 2. A red there stops the landing.

## Which tests can go red by two new files alone

- **`tests/test_practice_streams.py`: will go red, by reading.** `test_opt_in_no_importer` (`:825-836`) and `test_default_path_unchanged` (`:918-925`) hold exact lists of names. With `package_m2_names.diff` both lists have the new files: 33 of 33 on the last tree (s863a, the Kamrui).
- `tests/test_s172_phase4_coordinator.py`, Gate 22: red while any `.py` file is untracked (item 54's list), so it runs on the landed commit.
- `tests/test_gate12_cleantree_admission.py`: wants a clean tree (item 54's proof record), so it runs on the landed commit.
- `scripts/todo_landing_check.py`: a new program needs a change of the to-do; this set has one.
- Item 54 also added one program in `scripts/practice/` and two test files. Of the lists of all files, its package had to change only `tests/test_practice_streams.py`. That is a sign that there are no others, not a proof.

## The list

"i54: no red" means that the file is on item 54's list and not among the reds its proof record names. B is the core list; C reads the to-do.

| # | Group | File | Form | Machine | Last result | Known red on main, notes |
|---|---|---|---|---|---|---|
| 1 | package | `tests/test_play_once.py` | pytest | any | 59 passed, 29 s, 172 MB (s835a) | **NEEDED FIRST.** New |
| 2 | names `scripts/practice` | `tests/test_practice_streams.py` | script | VM101 (one test needs CuPy) | 33 passed (l115a, with item 54) | **NEEDED FIRST. Two reds expected without `package_m2_names.diff`.** Needs git history; `PRACTICE_SELFTEST_DIR` under NEW |
| 3 | all files | `tests/test_s172_phase4_coordinator.py` | script | any | no result in my inputs | On the landed commit |
| 4 | all files | `tests/test_gate12_cleantree_admission.py` | script | VM101 | no result in my inputs | On the landed commit |
| 5 | B, C | `scripts/todo_landing_check.py` | script, `--base <main> --include-untracked` | any, a clone | passes (item 41) | Always in NEW; the to-do edit made first |
| 6 | B | `tests/test_why_report_flags.py` | pytest | any, a clone | 32 passed (item 54, VM101) | none |
| 7 | B | `tests/test_switch_check.py` | pytest | any, a clone | i54: no red | `E2E_SELFTEST_DIR` under NEW |
| 8 | B | `tests/test_registry_repair.py` | pytest | any, a clone | i54: no red | none |
| 9 | B | `tests/test_registry_ll_register.py` | pytest | any, a clone | red (item 54, SER8) | **Red on main:** `test_ll_argv_behaviour` |
| 10 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | any, a clone | i54: no red | none |
| 11 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | any | i54: no red | none |
| 12 | B | `tests/test_b107_trial_end_flush.py` | pytest | any | i54: no red | none |
| 13 | B | `tests/test_step23_auto_proof.py` | pytest | VM101 only | 21 passed (item 54, VM101) | Red on other machines (host name) |
| 14 | B | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | any | i54: no red | none |
| 15 | B | `tests/test_watcher_retries_zero_r18.py` | pytest | any | i54: no red | none |
| 16 | B | `tests/test_benching_switch.py` | pytest | any, a clone | i54: no red | Alone |
| 17 | B | `tests/test_r19_score_carryover.py` | pytest | any, a clone | i54: no red | none |
| 18 | B | `tests/test_walk_forward_gate_core.py` | pytest | any | i54: no red | none |
| 19 | C | `tests/test_todo_landing_check.py` | pytest | any, a clone | 23 passed (item 54, VM101) | Always in NEW |
| 20 | C | `tests/test_b136_step5_all_families_failed.py` | pytest | any, a clone | i54: no red | none |
| 21 | C | `tests/test_proof_select.py` | pytest | any, a clone | i54: no red | none |
| 22 | C | `tests/test_proof_select_measured.py` | pytest | any, a clone | i54: no red | none |
| 23 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest | any, a clone | i54: no red | none |
| 24 | C | `tests/test_s81b_stale_chunk_off.py` | script, `--out <NEW>/logs/...` | any, a clone | i54: no red | Alone |
| 25 | C | `tests/test_selfplay_trend_record.py` | script | any, a clone | i54: no red | none |
| 26 | C | `tests/test_step3_stale_chunk_repro.py` | script, `--out logs/...` | any, a clone | i54: no red | Alone |
| 27 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | any, a clone | i54: no red | Alone (LightGBM) |

"Any" means VM101, the Kamrui or SER8 under their memory rules (`CLAUDE.md` 3a).

## Not run plainly (the brief's list; none was opened here)

- `tests/test_preflight_cleanup_r1_fixes.py`: it deletes caches on the machine that runs it (item 54's list).
- The relay's two test files: not opened. This set adds one line to the Gemini ledger.
- `tests/test_ll_feature_settings.py`: depends on the machine and leaves many files.
- `scripts/diagnostics/e2e_walk_forward_selftest.py`: uses every core and leaves data behind.

Nothing here measures hit rate.
