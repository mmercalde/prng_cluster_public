# M1 item 19 landing, the set-up command: targeted proof list (s853a)

## Prior record

- Searches (s853a, on a tree of `56a15b1` with `package_i19_land.diff`): `grep -lE 'outcome_known_backfill|outcome_known_setup|m1_item19_setup'` over every `.py` file whose path has `test_`, `tests/`, `selftest` or `e2e_` (637 on main; the relays' two test files left out, not opened): 7 files; the same with `TODO_CONSOLIDATED|todo_landing_check`; `docs/PROOF_CORE_LIST.md`; Package A's list (`docs/drafts/m1_item19_landing_set_s772a/PROOF_LIST_i19.md`).
- Labels: groups B and C and the forms: ALREADY RECORDED (Package A's list). Lines 1 to 3 with their results: ALREADY RECORDED (`records/READY_s849a.md`). The list: NEW. Changes a ruling: none.
- Not searched: the BASE cache of main, VM101 beyond this worktree, the Kamrui, SER8, the private repository.

NEW = main at the landing plus `package_i19_land.diff`, the to-do edit, the exchange and this folder, in a **clone with history** (the command asks git for the revision). **30 lines, one form each. Not run here.** The proof is the finisher's.

## Machines (`CLAUDE.md` section 3a)

- **VM101 only:** `tests/test_step23_auto_proof.py` (host name).
- Every other line: VM101, the Kamrui (`MemoryMax=4G`, `MemorySwapMax=0`, at most five jobs, 8 GB available at start) or SER8 (`~/tfm_proofs/`, `capjob.sh`, 6 GB cap, two jobs). No line needs a GPU; run with `CUDA_VISIBLE_DEVICES=`. Lines 1 to 3 peaked at 85 MB (s849a).
- Keep the tree clean: line 6 goes red when a stray `.py` outside `tests/`, `build/` and `docs/` names `_is_known_empty`. This package adds none.

## The list

| # | Group | File | Form | Machine | Last result | Notes |
|---|---|---|---|---|---|---|
| 1 | A | `tests/test_outcome_known_setup_command.py` | pytest | any | 91 passed (s849a, final files) | **Needed first.** NEW file; compare with 91, not with BASE |
| 2 | A | `tests/test_outcome_known_setup.py` | pytest | any | 90 passed (s849a, final files) | **Needed first.** NEW file; compare with 90 |
| 3 | A | `tests/test_k4_outcome_known_backfill.py` | pytest | any | 117 passed (s849a, final files) | **Needed first.** CHANGED; compare with 117 |
| 4 | A | `tests/attack_s439a/test_attack_s439a.py` | pytest | any | 172 passed, 6 skipped (l049a, Package A only) | loads K4, which the package changes |
| 5 | A | `tests/attack_s445a/test_attack_s445a.py` | pytest | any | 238 passed, 2 expected failures (l049a, Package A only) | the same |
| 6 | A | `tests/attack_s450a/test_attack_s450a.py` | pytest | any | 46 passed, 4 expected failures in a clean tree (l049a, Package A only) | the same; a clean tree |
| 7 | A | `tests/test_b183_reader_survey.py` | pytest | any | 16 passed (l049a, Package A only) | the same |
| 8 | B,C | `scripts/todo_landing_check.py` | script, `--base <base> --include-untracked` | any | passed on Package A's staged tree | Always NEW |
| 9 | B | `tests/test_why_report_flags.py` | pytest | any | green on main | |
| 10 | B | `tests/test_switch_check.py` | pytest | any | green on main | `E2E_SELFTEST_DIR` under the NEW copy |
| 11 | B | `tests/test_registry_repair.py` | pytest | any | green on main | |
| 12 | B | `tests/test_registry_ll_register.py` | pytest | any | **red on main:** `test_ll_argv_behaviour` | |
| 13 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | any | green on main | |
| 14 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | any | green on main | |
| 15 | B | `tests/test_b107_trial_end_flush.py` | pytest | any | green on main | |
| 16 | B | `tests/test_step23_auto_proof.py` | pytest | **VM101 only** | 21 passed (item 59's proof record) | red elsewhere (host name) |
| 17 | B | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | any | green on main | |
| 18 | B | `tests/test_watcher_retries_zero_r18.py` | pytest | any | green on main | |
| 19 | B | `tests/test_benching_switch.py` | pytest | any | green on main | alone |
| 20 | B | `tests/test_r19_score_carryover.py` | pytest | any | green on main | |
| 21 | B | `tests/test_walk_forward_gate_core.py` | pytest | any | green on main | |
| 22 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest | any | green on main | |
| 23 | C | `tests/test_b136_step5_all_families_failed.py` | pytest | any | 210 passed (item 6's proof record) | |
| 24 | C | `tests/test_proof_select_measured.py` | pytest | any | green on main | |
| 25 | C | `tests/test_proof_select.py` | pytest | any | green on main | |
| 26 | C | `tests/test_s81b_stale_chunk_off.py` | script | any | green on main | `--out <NEW>/logs/...`; alone |
| 27 | C | `tests/test_selfplay_trend_record.py` | script | any | green on main | |
| 28 | C | `tests/test_step3_stale_chunk_repro.py` | script | any | green on main | `--out logs/...` (relative); alone |
| 29 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | any | green on main | alone (LightGBM) |
| 30 | C | `tests/test_todo_landing_check.py` | pytest | any | 23 passed (item 59's proof record) | Always NEW |

Groups: **A** names a changed path; **B** the core list; **C** names the to-do list or its check. "Green on main" = the earlier landing lists and proof records say so; not seen run by s853a.

## Left out

- `tests/test_b183_ledger_header.py`: names `test_b183_reader_survey.py`, which this package does not change.
- Twelve test files hold the text `docs/exchange` or `from_gemini` or name the Gemini ledger; not on the list, because only documents change there. Not opened.
- `docs/drafts/d7b_measured_selection_20261214/attack_inputs/test_s387a_attacks.py`: an attack's input copy of line 22, not a test of the repository.
- `land_defaults`: Step 5 and the landing path do not change.

Nothing here measures hit rate.
