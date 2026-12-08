# s146a — Step 1 land package staged (B106, B107, Run 3 option i), 2026-12-08

## Prior record
- **Searches:** `/bin/grep -n "B106\|B107\|Run 3\|option i\|X-STEP1-RESUME"` on `docs/TODO_CONSOLIDATED.md`; `/bin/grep -ln "X-STEP1-RESUME\|B106\|B107"` on `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/BACKLOG.md docs/LEADS.md`, plus `grep -rln` on `docs/exchange/`. Main is at `6b7f2c3`.
- **Found:** TODO row B106 (`:286`) and row B107 (`:287`) say "BUILT, NOT LANDED... lands after the Step 5 rerun". The Run 3 row (`:106`) gives the lead's order: R-22 lands, then the Step 5 rerun, then the Step 1 package lands, then Run 3. The Run 3 option (i) ruling is `OWNER_RULING_run3_option_i_20261207.txt`. TODO `:107` (the completed/total display) is recorded as cosmetic and ships as-is. TODO `:108` (Beta R3 Finding 1: the prior record left out governing docs) is open, docs only. None of the other searched files mentions the package. Before this copy, main had no X-STEP1-RESUME rows in its exchange records.
- **Labels:** every item below is ALREADY RECORDED (rows above). This is assembly only, and nothing here CHANGES A RULING.
- **Not searched:** the host, the ser8 archives, the private repo, project files outside the repo, and `logs/e2e_session/` ruling text (cited from the TODO, not read).

## Files (16). Base af03612; main af03612..6b7f2c3 touches none of them, so no conflicts
| path | source | sha256 (first 16) | same as R3 list | main changed since base |
|---|---|---|---|---|
| convert_survivors_to_binary.py | s134b | cbd2a987161355433 | yes | no |
| window_optimizer.py | s134b | 60d50dad62f1e49b0 | yes | no |
| window_optimizer_bayesian.py | s134b | dbbaea69edb5ecd0f | yes | no |
| window_optimizer_integration_final.py | s134b | f40ded8b01d9607c5 | yes | no |
| utils/step1_search_ledger.py | s134b | f965f4c5957df26b1 | yes | no |
| tests/test_b106_finalizer_alias_guard.py (new) | s134b | 45da85408a6b3ec6c | yes | no (new) |
| tests/test_b107_trial_end_flush.py (new) | s134b | 76d210b5a6eca3102 | yes | no (new) |
| tests/test_step1_random_screen.py | **s135a** | **59e41be5b7bbeebc** | **no (intended)**: the list has s134b's 5b205e0a; s135a's R3 Finding 2 fix (`_DECL_RE` matches top-level keys only, plus new mutant Q6c) replaces it | no |
| tests/test_step1_search_record_stage1.py | s134b | c018c2f800504415b | yes | no |
| tests/test_pwc_backup_stage3.py | s134b | f394cdc6a443dbf8d | yes | no |
| tests/test_s172_phase5_d6_production_adapter.py | s134b | 93ca443dafce80a57 | yes | no |
| tests/test_miner_skip_switch.py | s134b | 8e81d7545702c76a2 | yes | no |
| tests/test_discovery_boundary.py | s134b | 5597a4654bbb5cc16 | yes | no |
| tests/test_s172_d6_1_flush_durability.py | s134b | fb1b2dc7f9e0c19bd | yes | no |
| tests/test_s172_d6_2_checkpoint_reconciliation.py | s134b | f2617159960440a38 | yes | no |
| tests/test_s172_phase5_d3_25_candidate_ingress.py | s134b | f86f15c6ee82c8643 | yes | no |

The full hashes are in `sha_list.txt`, next to this report. I re-hashed all 16 files after the test runs: 15 match the list, and random_screen matches 59e41be5…baeb. The copies are byte-for-byte (`cp -p`). Unchanged since base: `git log af03612..6b7f2c3 -- <path>` is empty for all 16 paths.

## Exchange files and ledger rows
- Copied byte-for-byte from s134b: `to_beta/X-STEP1-RESUME_R1_ALPHA_REVIEW_REQUEST_code_before_commit.md` (1541334f…), `R2_ALPHA_REPLY` (5c3a8d86…) and `R3_ALPHA_REPLY` (26d30b07…); `from_beta/X-STEP1-RESUME_R1/R2/R3_BETA_REVIEW.md` (0bef5a9c…, c46214c7…, 894e0718…).
- **LEDGER.md:** s134b added one row, and I appended it: `| X-STEP1-RESUME | R3 | 2026-12-07 17:10 PST | 26d30b07… | 894e0718… | Q1 · Two accumulators against one study OBJECTION (THEORETICAL); Q2 · … NO OBJECTION | REVIEW RECEIVED | — |`. s134b's ledger has no R1 or R2 row for this thread. The relay never recorded them, and I did not make them up. The R3 row's hashes match the copied files. s134b's copy did not have main's three X-R22-FINALFIT rows; they stay.
- **DEFERRED.md (outside the brief, flagged):** s134b also added the relay's deferred row for R3 Q1 (THEORETICAL). I appended it the same way; the file is now identical to s134b's. If the owner does not want it, drop the last line.

## Suites (venv; 6 parallel lanes plus the 4 S172 suites one after another; logs in `logs/`)
| suite | result | vs record |
|---|---|---|
| pytest b106 + b107 | 46 passed | green |
| miner_skip_switch | 32/32 gates, 49/49 mutants, PASS | green |
| step1_search_record_stage1 | 46/46 gates, 45/45 mutants, PASS | green |
| s172_d6_1 / d6_2 / d3_25 | PASS / PASS / all green | green |
| step1_random_screen | **run alone with a clean scratch folder: 24/24, 70/70, PASS** (`_alone3.log`) | matches s135a |
| discovery_boundary | 27/28 + 82/83, G-NONSCREEN pins 549b73a | pre-existing, as R1 recorded |
| pwc_backup_stage3 | 9/14 gates, 12/28 mutants (21 pass, 21 fail) | pre-existing (R1: same as pristine main) |
| s172_phase5_d6_production_adapter | wholesale red: `MinerMetadataError` on window_anchor/generator_phase | pre-existing (R1, TODO:466) |

Random screen: the first two runs were red, for causes outside the package.
- **Run 1** ran alongside discovery_boundary in the same tree. Both suites mutate `window_optimizer.py` in place, and G-RANDOM-ARM failed.
- **Run 2** ran alone but in the scratch folder run 1 left behind. Mutant R5 survived.
- **Run 3** ran alone on a clean folder, and G-DEFAULT-OBJ failed with `FileNotFoundError optimal_window_config.tmp`. Two child processes run at once (`ThreadPoolExecutor(max_workers=2)`), both `chdir(scratch)`, and both write the same relative `.tmp` from `window_optimizer_bayesian.py:403-406`. That save code is not changed by the package. The same harness is on main (`HEAD:tests/test_step1_random_screen.py:664`, `gate_default_obj`). This is a pre-existing flaky test, NEW as a record; it is a fix for a later round, not a land blocker.
- **Run 4** ran alone on a clean folder and passed (24/24, 70/70; the `_alone3.log` row in the table).

## Landing check
`python3 scripts/todo_landing_check.py` gives **rc=1**: `FAIL C1: 14 non-doc file(s) differ from HEAD ... but docs/TODO_CONSOLIDATED.md does not`. This is expected: the land commit has to update rows B106 and B107 (and `:106`) to LANDED. I did not edit the TODO here.

## Manifest wording for the owner to hand-land (`agent_manifests/window_optimizer.json`, untouched)
- `:312` `param_docs.study_name.description`. Now: "Optuna study DB name to resume (e.g. 'window_opt_1772507547'). Empty = auto-select most recent incomplete study."
  - s127b's text (repeated in R1 `:279`): "Optuna study DB name to resume (e.g. 'window_opt_1772507547'). Empty = auto-select the most recent study whose recorded dataset / PRNG / seed-range identity matches this run; the run refuses (naming the study) if none matches. Only used when --resume-study is set."
  - s132a supersedes it (R2 reply `:160`, "the `--study-name` help text above, verbatim"). That text, from `window_optimizer.py:1836-1845`: "Optuna study DB name to resume (e.g. window_opt_1772507547). Empty string, serial runs (--n-parallel 1) = auto-select the most recent eligible study holding a COMPLETE trial whose recorded dataset / PRNG / seed-range identity matches this run and that no named resume under another identity has marked mixed; the run refuses (naming each study) if studies were checked and none matches, and starts fresh if there was none to check. --n-parallel > 1 auto-selects by sampler record only (no identity check). A named study is resumed as given. Only used when --resume-study is set."
- `:142` `window_trials.description`. Now: "Number of Optuna trials for window parameter optimization." Becomes, per s132a (R2 `:159`): "Number of NEW Optuna trial attempts this run adds, fresh or resumed (a pruned attempt uses one without completing)."
- `:139` `window_trials.min` is 10. Run 3 uses `--trials 1`, so this is a value for the owner to decide (R2 `:161`). I am not proposing a value.

## git status --short (worktree)
```
 M convert_survivors_to_binary.py  docs/exchange/DEFERRED.md  docs/exchange/LEDGER.md
 M tests/test_{discovery_boundary,miner_skip_switch,pwc_backup_stage3,s172_d6_1_flush_durability}.py
 M tests/test_{s172_d6_2_checkpoint_reconciliation,s172_phase5_d3_25_candidate_ingress,s172_phase5_d6_production_adapter}.py
 M tests/test_step1_random_screen.py  tests/test_step1_search_record_stage1.py  utils/step1_search_ledger.py
 M window_optimizer.py  window_optimizer_bayesian.py  window_optimizer_integration_final.py
?? docs/drafts/step1_land_20261208/{sha_list.txt,todo_landing_check.txt}  (+ this report)
?? docs/exchange/{to_beta,from_beta}/X-STEP1-RESUME_R{1,2,3}_*.md (6)
?? tests/test_b106_finalizer_alias_guard.py  tests/test_b107_trial_end_flush.py
```
The `logs/*.log` files and the five copied `daily3*.json` dataset files are git-ignored. Test scratch folders were removed.

## Still needed before land
1. The Step 5 rerun, per the lead's order (TODO `:106`). R-22 is already on main (`d6b2e54`).
2. The TODO update in the land commit (B106, B107, `:106` and `:108`), so the landing check goes green.
3. TODO `:108`: add the governing docs Beta R3 named to the package's landing record (docs only).
4. The owner hand-lands the manifest wording above and decides on `window_trials.min`.
5. The lead's fresh-copy proof of the full suite list. This run covered only the 11 touched suites.
6. The owner decides whether to keep the appended DEFERRED.md row.
7. Optional, not blocking: fix the random-screen G-DEFAULT-OBJ race (give each child its own scratch folder).
