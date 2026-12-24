# M1 item 19 Package A landing: targeted proof list (s772a)

Base: `36c0a3b2cd6ee8789cc7208d7c1de34379e16c2d`. **29 lines. Not run here**: s772a runs no test. The proof is the finisher's. Rule: `CLAUDE.md` proof routine item 1, NEW only, one form per file (pytest where pytest collects something, else the script form). BASE results must be those of `36c0a3b`, or of a docs-only commit after it, such as the exchange commit (proof routine item 2).

**No test has ever run on `36c0a3b`**, nor on `496fa25` or `16b1e35`. The builder ran on `b7c5e93`, the last attack (l049a) on `c33d31d`; Gemini ran nothing. Between `b7c5e93` and `36c0a3b` none of the three changed files nor `pool_contract.py` changed.

Changed paths: `scripts/outcome_known_backfill.py`, `tests/test_b183_reader_survey.py`, `tests/test_k4_outcome_known_backfill.py`, and `docs/TODO_CONSOLIDATED.md`. The exchange commit changes `docs/exchange/GEMINI_LEDGER.md` and adds documents only.

## How the list was made (on a `git archive 36c0a3b` tree with Package A applied)

- **A**, every file that imports or names a changed code path: `/bin/grep -rlE 'outcome_known_backfill|test_b183_reader_survey|test_k4_outcome_known_backfill' --include='*.py' --include='*.sh' .` gives 7 hits; the module itself is left out, so 6 test files. Root `test_*.py`: none.
- **B**, `docs/PROOF_CORE_LIST.md`: 14 entries, none already in A.
- **C**, because the to-do changes, every test file that names `TODO_CONSOLIDATED` or `todo_landing_check`: `/bin/grep -rlE 'TODO_CONSOLIDATED|todo_landing_check' --include='*.py' --include='*.sh' .`, kept to `tests/` and root `test_*.py`: 9 files, none already in A or B. The other hits are drafts, `scripts/` and `utils/` modules.
- **Not searched (blocked):** test files that name the Gemini ledger or the Gemini relay script. The search command was refused by the session's permission check (its text named the relay script); per the brief it was not tried another way. The lead decides whether that group is needed for a ledger-only documents commit.
- Forms: a file with `def test_` is pytest; a file with none is a script. Where earlier landing lists (item 25, `PROOF_LIST_i25.md`) give a form or a note for the same file, it is kept.
- Fixed paths: `/bin/grep -noE "/home/michael[^\"' ]*|~/[A-Za-z_./-]+|/tmp/[A-Za-z_./-]*|/dev/shm[^\"' ]*"` on each file, first four hits. A hit may sit in a docstring or a default; they were not read further. The six group A files have none: their files sit under `tmp_path` (l049a, section 3, by reading).
- "git" counts lines that call git (`git log|show|rev-parse|diff|cat-file` or a `"git"` argv). A file with a count may need a clone with history, not an archive tree.
- `land_defaults`: not run. Step 5 and the landing path do not change.

## Machines (`CLAUDE.md` section 3a)

- **VM101 only:** `tests/test_step23_auto_proof.py` (host name; item 25's list).
- Every other file: VM101, the Kamrui (`MemoryMax=4G`, at most four test jobs, 6 GB free at start) or SER8 (a fresh clone under `~/tfm_proofs/`, `capjob.sh`, 6 GB cap, two jobs, never two training suites together). Peaks are not measured here; l049a's whole job peaked near 0.5 GB on the group A files. A file killed at the limit on the Kamrui is told to the owner at once and may be rerun on VM101 alone.
- No line needs a GPU. Run with `CUDA_VISIBLE_DEVICES=` as the builder did.

| # | Group | File | Form | git | Fixed paths found | Notes |
|---|---|---|---|---|---|---|
| 1 | A | `tests/attack_s439a/test_attack_s439a.py` | pytest | 0 | none | 172 P, 6 S on main and Package A (l049a) |
| 2 | A | `tests/attack_s445a/test_attack_s445a.py` | pytest | 0 | none | 238 P, 2 X (l049a) |
| 3 | A | `tests/attack_s450a/test_attack_s450a.py` | pytest | 0 | none | 46 P, 4 X in a clean tree (l049a). Its source scan (`:337-345`) goes red if any stray `.py` naming `_is_known_empty` sits in the tree: keep the tree clean |
| 4 | A | `tests/test_b183_ledger_header.py` | pytest | 3 | none | Names `test_b183_reader_survey.py` in its docstring only (`:15`). Needs git history (`git show` of `e0b341c` at `:116`, `:966`): a clone, not an archive tree. Writes under `<repo>/data/b183_selftest/` unless `B183_SELFTEST_DIR` is set (`:51`): set it under NEW. Loads `tests/test_grading_link.py` (`:81`) and `tests/test_watcher_loop_lane_a.py` (`:97`). Not run by l049a or the builder |
| 5 | A | `tests/test_b183_reader_survey.py` | pytest | 0 | none | CHANGED. 16 P with Package A; main 11 P, 3 X |
| 6 | A | `tests/test_k4_outcome_known_backfill.py` | pytest | 0 | none | CHANGED. 98 P with Package A; main 75 P. Starts the K4 module itself (`:318`, `:325`, `:524`) with `cwd` the tree |
| 7 | B | `scripts/todo_landing_check.py` | script, `--base <base> --include-untracked` | — | — | Always NEW |
| 8 | B | `tests/test_why_report_flags.py` | pytest | 7 | none |  |
| 9 | B | `tests/test_switch_check.py` | pytest | 10 | `~/tfm_test_fixtures/switch_check` `:11`, `:34`; `/dev/shm` `:13`; `~/distributed_prng_analysis` `:36` | `E2E_SELFTEST_DIR` under the NEW copy |
| 10 | B | `tests/test_registry_repair.py` | pytest | 2 | `~/distributed_prng_analysis` `:33` |  |
| 11 | B | `tests/test_registry_ll_register.py` | pytest | 3 | none | Red on main: `test_ll_argv_behaviour` |
| 12 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | 2 | none |  |
| 13 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | 0 | none |  |
| 14 | B | `tests/test_b107_trial_end_flush.py` | pytest | 0 | none |  |
| 15 | B | `tests/test_step23_auto_proof.py` | pytest | 1 | `/dev/shm` `:24`, `:108`, `:218`, `:553` | **VM101 only** (host name) |
| 16 | B | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | 0 | none |  |
| 17 | B | `tests/test_watcher_retries_zero_r18.py` | pytest | 0 | none |  |
| 18 | B | `tests/test_benching_switch.py` | pytest | 7 | none | Alone; needs a clone with history |
| 19 | B | `tests/test_r19_score_carryover.py` | pytest | 1 | none |  |
| 20 | B | `tests/test_walk_forward_gate_core.py` | pytest | 0 | `/tmp/gate_STOP` `:64` |  |
| 21 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest | 1 | `~/d` `:24`; `/tmp/x` `:60`, `:61` |  |
| 22 | C | `tests/test_b136_step5_all_families_failed.py` | pytest | 2 | none |  |
| 23 | C | `tests/test_proof_select_measured.py` | pytest | 2 | `/tmp/input` `:124`, `:236` |  |
| 24 | C | `tests/test_proof_select.py` | pytest | 1 | none |  |
| 25 | C | `tests/test_s81b_stale_chunk_off.py` | script | 2 | `/dev/shm` `:36` | `--out <NEW>/logs/...`. Alone |
| 26 | C | `tests/test_selfplay_trend_record.py` | script | 1 | none |  |
| 27 | C | `tests/test_step3_stale_chunk_repro.py` | script | 2 | `/dev/shm/prng/step3` `:44-48`; `/dev/shm` `:17` | `--out logs/...` (relative). Alone |
| 28 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | 2 | none | Alone (LightGBM) |
| 29 | C | `tests/test_todo_landing_check.py` | pytest | 2 | none | Always NEW |

## Files that are not run

- `tests/test_grading_link.py`: names no changed path. It is loaded inside line 4 (`test_b183_ledger_header.py:81`); its known red on main is G61.
- `tests/test_watcher_loop_lane_a.py`: names no changed path; loaded inside line 4 (`:97`).
- `tests/test_outcome_known_setup.py` and `utils/outcome_known_setup_state.py`: not in this landing; they wait for the set-up command.
- The first attack's probe file (`inputs_launcher/attack/test_l023a_built.py`) and l049a's probes: not in the repository.
- `tests/test_loop_entry_replay.py` (E09, E28 red on main) and `tests/test_c13_audit_result_g.py` (GA2 without its base tree), named in item 25's list: they name no changed path here.
- `land_defaults`: Step 5 and the landing path do not change.

## Known reds, to compare with BASE

- From earlier records on main: `test_registry_ll_register.py::test_ll_argv_behaviour` (line 11); `test_grading_link.py` G61 if it shows inside line 4. `test_step23_auto_proof.py` is red off VM101.
- `tests/attack_s450a/test_attack_s450a.py::test_known_empty_seam_is_patched_only_by_tests` goes red when a stray `.py` naming `_is_known_empty` is in the tree (READY_lf19; l049a section 3). A clean archive tree keeps it green.
- `tests/test_b183_reader_survey.py` and `tests/test_k4_outcome_known_backfill.py` are changed by the package: compare their counts with the package's own numbers above, not with BASE.

Nothing here measures hit rate.
