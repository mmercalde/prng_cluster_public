## Prior record

Base `8b4c015` (the first command printed it). Delta attack l106a on row B196, fix round 2 of 2, Codex cx-ld196. I wrote none of it. READY's own base is `ebb6f68`; none of the package's six paths changed between the two (`git diff --name-only ebb6f688e HEAD`).

**Searches.** `grep -nE '\| B196 /|\| B119 /' docs/TODO_CONSOLIDATED.md`; `git grep`-style search for `B196`, `test-holdout` and `one validation row` over `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/CHAPTER_*.md`, `docs/PROJECT_FILE_CATALOG.md`; `B196` over `docs/exchange` and `docs/drafts`; `k_folds|test_holdout|WatcherConfig(` over the Python files; `docs/PROOF_CORE_LIST.md:1-30`; `docs/CHAPTER_6_AUDIT.md:160-190`; `scripts/proof_main_reds.json:5-20`.

**Found.** Rows B119 and B196 (`docs/TODO_CONSOLIDATED.md:430,508`); the fold and share gaps (`docs/CHAPTER_6_AUDIT.md:179-189,318`); the known red of `test_registry_ll_register.py` on main (`scripts/proof_main_reds.json:5-19`); `ATTACK_l075a.md`; Gemini's review X-B196-HOLDOUT R1.

| Item | Label |
|---|---|
| G1 to G8, N1 to N4, D1, D2, M1 to M6 | ALREADY RECORDED (`ATTACK_l075a.md`) |
| Q3, Q4, Q5 | ALREADY RECORDED (Gemini's review) |
| A1 to A3, T1, T2 below | NEW |

Nothing here changes a ruling.

**Not searched.** The host, ser8 archives, the private repository, the owner ruling files (git-ignored). `docs/exchange` and `docs/drafts` only by the word B196.

**Inputs.** `sha256sum -c --quiet SHA256SUMS_lead`: exit 0. The package applies clean on this base (`--whitespace=error-all` too), needs no refit, and gives the six hashes in READY. The package before this round plus the delta gives the same bytes. The brief says l075a's probes, faults and logs are in `attack1/`; only its report and Gemini's review are there, so I rebuilt its probes and faults from its report.

## Result

**BREAK 0, GAP 3, NIT 5.** Gemini's objection is fixed. No share that would have trained is refused, and none that is let through ends in a failure caused by the share. The warning changes no score, study, identity or record.

### GAP

- **A1. The warning's row count is not tested.** If the line counts all rows instead of the training and validation rows, all 26 tests pass (fault W5). The test sets the two equal (`tests/test_b196_compare_test_holdout.py:377`). The code itself is right (`meta_prediction_optimizer_anti_overfit.py:2892`).
- **A2. The numbers in the new refusal are not tested.** With the held-out count printed as the train+val count, all 26 tests pass (fault U7). The test reads the start and the end of the line only (`:360-364`). The code is right (`meta_prediction_optimizer_anti_overfit.py:607-610`).
- **A3. READY does not say that the warning can also appear with no new option.** A direct run on 10 rows with the default 5 folds now prints it; main prints nothing. It appears below 10 train+val rows at 5 folds. WATCHER's 50 rows are never that few. Scores and files are unchanged.

### NIT

- **T1.** The line says "some folds" also when every fold has one row (17 rows, 17 folds).
- **T2.** Three line numbers in READY hold on its own base only: `watcher_dispatch.py:929` is 971 here, `watcher_agent.py:5372` is 5423, `TODO_CONSOLIDATED.md:502,424` are 508 and 430.
- **M1, M3, M4 (l075a) are unchanged:** faults P10, K9 and C3 still pass.
- **M6 (l075a) is unchanged:** the texts at `docs/TODO_CONSOLIDATED.md:430,508` and `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md:985,1257` become untrue at landing.
- **D2 (l075a) is unchanged:** `test_registry_ll_register.py` reads the manifest from `HEAD` and is red on main already (`scripts/proof_main_reds.json:5-19`). Not run here.

## 1. The earlier findings, run again

| Finding | State | By which run |
|---|---|---|
| Gemini Q4, l075a G7: a share too large starts all families | **fixed** | 0.6 on 10 rows, 0.985 and 0.9999999999999999 on 200: exit 1, no family; main's single model: exit 3 at 0.985, raw `ValueError` at 0.995 |
| Gemini Q3, G3: one-row folds score 0 | changed: now warned; the scores are still 0 | 21 rows, 20 folds: 17 one-row folds, both trials 0.0, one line |
| Gemini Q5, D1: child record below 0.2 | **fixed** | fault B2 caught; the old tests pass with it |
| Gemini Q5: empty loop | **fixed** | fault Q5b caught; the old tests pass with it |
| G1, G2: two red test files | stay fixed | 210 and 33 passed, both trees |
| G4: repeated 20-fold runs open new studies | not fixed, known | 5, 20, 20 folds: three studies; the first file keeps its sha256 |
| G5, G6: tests for shipped settings, below 0.2, single model | stay fixed | 26 passed |
| G8: time on real rows | not measured, stated in READY | made-up rows only |
| N1: a typed 0.2 leaves no record | unchanged | section 7 |
| N2, M5: old READY | gone | |
| N3, M6: texts | not fixed | read |
| N4: registry default is false | unchanged | `agents/registry/parameter_registry.py:381` |
| D2 | unchanged | read |
| M1, M3, M4 | unchanged | P10, K9, C3 |
| M2: unclear text when the switch is missing | unchanged | the test file has the same bytes; P2 is red |

l075a's P faults against the two repaired tests give the same table as before (P11 and P12 not repeated):

| Fault | B136 test | guard test |
|---|---|---|
| none | green | green |
| P1 another new option; P2 switch missing; P3 switch twice | red | red |
| P4 19 folds asked; P5 children get 19; P6 one child without it; P7 twice; P8 another child option; P13 no child gets it | green | red |
| P9 old script accepts unknown options, a new one is there | green | red |
| P10 the same, switch left in | green | green |

## 2. The upper end

`p2_grid.py` compares the real check with the real `_create_splits`, the real fold count and `KFold` at 3, 5 and 20 folds, and the final slices. It covers 1 to 300 rows and 38,310 shares: every cut and the next number on each side up to 80 rows; above that, the cuts near both ends and every seventh.

| | Count |
|---|---:|
| Refused although it would have trained | **0** |
| Let through, then an empty or failing split (6 rows or more) | **0** |
| 5 rows or fewer, left to the fit-failure path as before | 57 |
| Refused at the lower end / at the upper end | 899 / 3,883 |
| Row counts at which 0.2 is refused | none |

Real commands at the edge, 2 trials:

| Command | Exit | Families started |
|---|---:|---|
| compare, 200 rows, 0.975 (5 rows left) | 0 | four, all trained |
| the same, target almost always 0 | 0 | four, all trained |
| compare, 6 rows, 0.2 | 0 | four, all trained |
| single xgboost, 10 rows, just below 0.6 | 0 | trained |
| each of the four single models, 10 rows, 0.6 | 1 | none |
| single xgboost, 1 trial, 10 rows, 0.6 | 1 | none |
| compare, 10 rows, 0.6; 200 rows, 0.985 and 0.9999999999999999 | 1 | none |
| compare, 10 rows, 0.05 (lower end) | 1 | none |
| single xgboost, 5 rows, 0.6 | 3 on both trees | window too small, as before |

A refusal writes no file. Both ends use the same opening and closing words (`logs/p3_refusals.txt`).

## 3. The warning

- **Once per family run.** A compare run shows **four lines**, one from each child. A single run shows one. A one-trial run has no folds and shows none.
- **The numbers are true.** For 2 to 120 rows and 3 to 20 folds the line appears exactly when a fold has one row. 50 rows at 0.30 and 20 folds: "35 training rows across 20 folds".
- **"Scores 0" is true** in real runs of all four families.
- **No effect, with the real Optuna 4.4.0.** 13 rows, 8 folds, 2 trials, with and without the line:

| | Same with and without |
|---|---|
| Trees: stored trials, scores, settings, fit identity, study names | yes |
| LightGBM and XGBoost model files | byte for byte |
| CatBoost | all 559 trees and the scale; its file differs between two equal runs too |
| Neural net, seed fixed by my harness | study and model file byte for byte |
| Records | all but run times and the hashes that contain them |

Without a fixed seed the neural net differs between two equal runs as well. That is main's behaviour.

## 4. WATCHER's own command

It carries no `--test-holdout`. At 0.2 the check refuses none of 50 to 399, 1,000, 5,000 and 20,000 rows. Its options on 50 made-up rows with 2 trials: exit 0, four families at 20 folds, no warning, 190 s on this machine. Against main it gains `--apply-compare-k-folds`, as before this round.

## 5. The two test holes

Closed. Both of Gemini's faults pass the old nine tests and fail the new ones.

## 6. Test files, one at a time

| File | main | package |
|---|---|---|
| test_step5_old_vmap_guard | 33 passed | 33 passed |
| test_b136_step5_all_families_failed | 210 passed | 210 passed |
| test_why_report_flags | 32 passed | 32 passed |
| test_b119_compare_k_folds | 7 passed | 7 passed |
| test_b149_attack_s472a | 20 passed, 2 xfailed | 20 passed, 2 xfailed |
| test_b196_compare_test_holdout | not there | 26 passed |
| test_b35_step2_pin_default | not run | 87 passed |

READY's 29, 8 and 1 failures in the guard, B136 and B149 files do not occur here on either tree. For the first two READY names its clone's Python packages as the cause.

Fixed paths: no file names the main checkout. `test_step5_old_vmap_guard.py:495` has the dataset's name inside a stub, with the working folder in the test's own scratch (`:116`). The B136 rig works in its temporary folder (`test_watcher_b109_loopback.py:69`) and writes its ledger and halt file there. `test_why_report_flags.py:428` has "pointer" in quoted text only.

## 7. Off is off

Main against package, real runs; the neural net's seed fixed in both:

| Run | Difference |
|---|---|
| compare, 100 rows, no new option | run times and the hashes that contain them; CatBoost's file as in section 3 |
| compare, 60 rows, `--test-holdout 0.2 --k-folds 20`, switch not given | the same |
| single LightGBM, 100 rows, 0.3 | run times |
| single neural net, 1 trial | run times |
| single xgboost, 10 rows | run times **and the new warning line** (A3) |

Exit codes are equal in all five. With the shipped manifest, WATCHER's children go from 5 to 20 folds. That is the owner's decision.

## 8. Withdrawn test

No line of the package or READY holds "counted test", "commitment", "independent schedule" or "uncounted".

## 9. Planted faults: 28 of 32 caught

`logs/p9_plants.txt` has each with its test.

| Faults | Caught by |
|---|---|
| U1, U2, U3, U4, U6, U8, U9 (the refusal) | `test_holdout_cut_before_any_family` |
| X2 exit 3; X3 compare skips the refusal | `test_invalid_parent_never_starts_child` |
| W1, W2, W3, W4, W6, W7, W8, X1 (the warning) | `test_single_row_fold_warning` |
| H1, H5, H6 (share or record missing) | `test_every_family_splits_and_records_requested_fraction` |
| H2 share rounded; Q5b | `test_precise_fraction_and_study_identity` |
| H3 only above 0.2; B2 | `test_requested_fraction_below_default` |
| H4 default share sent too | `test_default_command_and_files` |
| J1, J2 (manifest) | `test_keep_other_manifests_have_no_bool_flag_args_and_apply_off` |
| U5 check also made for 5 rows or fewer | not by the new file; by main's `test_b1_real_compare` |
| **U7, W5, C3, K9** | **not caught** (A2, A1, M4, M3) |

## 10. READY's sentences

True as far as I ran or read them: the six brief points, the cut table, 8 failed and 18 passed before the change, 26 after, the file hashes, "once per family", the limits on time and on `watcher_dispatch.py`. The line numbers in T2 hold on its own base only. Its sentence that real Optuna was outside its run is now covered by section 3. Not checked: its logs in `/tmp/ld196.wYM7Al`, its memory figures and its runs of the other B119, B149 and B150 files.

What is left, on this base:

- A1: `tests/test_b196_compare_test_holdout.py:377`
- A2: `tests/test_b196_compare_test_holdout.py:360`
- A3, T1: `meta_prediction_optimizer_anti_overfit.py:2894-2898`
- M6: `docs/TODO_CONSOLIDATED.md:430,508`; `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md:985,1257`
- 120-minute default for a hand-started dispatch: `agents/watcher_dispatch.py:971`
- G4, G8: known limits

## 11. The smallest part that does the job

| Hunk | Needed | Why |
|---|---|---|
| Step 5: refusal at the upper end | yes | advisor's request; Gemini's objection |
| Step 5: warning | yes | advisor's request |
| Step 5: share kept when not the default, handed over, sent to each child | yes | the fix of B196 |
| Step 5: share in the summary and in the child's record | no | `step5_split.n_test` shows the count already; useful |
| Manifest: `default_params` true | yes | turns the 20 folds on |
| Manifest: bounds `default` true | no for the run | keeps the two lines in agreement |
| B35, B136 and guard test edits | yes | those tests are red without them |
| New tests for the cut and the warning | yes | the only ones that catch U1 and W1 |
| The two strengthened tests | yes | the only ones that catch B2 and Q5b |

## Limits

- Made-up rows, processor only, 2 trials. Nothing here measures hit rate.
- My first runs started Step 5 from outside its own folder, so every neural net trial failed (score -999), on main as well. I corrected the harness and repeated all of those runs. The first logs are in `logs/first_try/` and are not used.
- `probes/cpu/sitecustomize.py` puts CatBoost on the processor and fixes the neural net's seed, in both trees alike.
- One test process at a time. The largest single process reported was 0.62 GB. No memory kill.
- Two trees plus a small folder with copies of the changed files, all in `/tmp/l106a.D6sBKK`, removed at the end. Each tree held a pointer file to this worktree's git data so that tests could run `git show`.
