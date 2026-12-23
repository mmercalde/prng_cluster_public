# READY B149 + B150 — landing record (s535a)

Team Alpha (Claude), 2026-12-22. Landing preparation for rows B149 and B150 (one package), after Beta X-B150-NN-NAN-FILL
R2 (no LIVE objection) and the owner's 10:35 AM block. No production line changed in this job. One test added. Nothing
here measures hit rate.

Base: 381be5316c9bdb1930c4517639637445ac6bb8c1 (worktree HEAD checked equal as the first command)
Proof and scratch folders: no proof was run. Scratch on VM101 only: `~/s535a_scratch/` (details under "Scratch").
Other machines (Kamrui, SER8): none.

## Prior record

Searches (worktree with the package applied; `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_*
docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`):

```
grep -rl -- "<p>" $S    for p in B150 B149 B199 nn_nan_fill train_mean@v1 shadowed OWNER_RULING_r22_package_finish B196
git show 381be53:docs/TODO_CONSOLIDATED.md | grep -c "B199\|^| B196"     # 0: neither row is on main
```
Ruling file lines read from `~/b150_land_inputs/RULINGS_b150.txt` (RF = `OWNER_RULING_four_track_lanes_20261209.txt`) and
`RULING_1035.txt` (owner 2026-12-22 10:35 AM block). The earlier rounds' two searches (item words; mechanisms) are in
`X-B150-NN-NAN-FILL_R2_ALPHA_REVIEW_REQUEST_fix_round.md` "Prior record" and are not repeated here.

Found, deciding or recording the subject:
- Rows B149 `TODO:399`, B150 `:400`, B194 `:444`, B190 `:440`, B119 `:369`; `DEFERRED.md:59` (R1 Q5); `LEDGER.md:166`.
- Beta R1 and R2 (`docs/exchange/from_beta/X-B150-NN-NAN-FILL_R1_BETA_REVIEW.md`, `..._R2_BETA_REVIEW.md`); the R1 and
  R2 requests (`docs/exchange/to_beta/`).
- **The 07:42 R-22 ruling Beta R2 found missing (R2 finding 1):** `logs/e2e_session/OWNER_RULING_r22_package_finish_20261207.txt:1`
  (git-ignored; not on this machine's main checkout, not read). Recorded at `TODO:163` ("package finish with the seeded
  split (07:42)") and `X-R22-FINALFIT_R3_BETA_REVIEW.md:11`. Beta R2: it specifies a fresh name, warning and record in
  `best_model.meta.json` for incompatible reuse, and the ordinary mismatch path meets it. ALREADY RECORDED.
- R-22 no-halt ruling (07:37) `OWNER_RULING_r22_r1_no_halt_20261207.txt:1`; X-R22-FINALFIT R2 `:62-66`, R3 `:56-60`.
- RF:3189, :3335, :3406-3411, :3477-3481, :3520, :3654-3659, :3779, :4042-4044, :4059, :4209, :4225; 10:35 AM block 1-3.
- B196 (compare drops `--test-holdout`): written in the B193 to-do edit (`todo_edit_b193.diff`), not on main. B195, B196
  are reserved by it and not used here.

Labels: B149/B150 closed, every limit below, and the rulings: ALREADY RECORDED (cited at each). The trainer-level test:
NEW (a test; owner 10:35 item 1). Row B199: NEW row, ordered by the owner (10:35 item 2). Nothing CHANGES A RULING; the
B199 limit is stated as falling short of RF:3335 and RF:4209, as the owner ruled.

Not searched: the Zeus and rig hosts, ser8 and Kamrui archives, the private repository, project files outside the
repository, the ruling files under `logs/` other than the read-only lines given, other worktrees.

## What lands

`package_s535a.diff` = `package_s525a.diff` (the package Beta R2 read, 94 files) + `tests/test_b150_trainer_fill_fixed_numbers.py`
(new) + `todo_edit.diff`. Applied on BASE with `git apply`: rc 0, no offsets, no fuzz, 17 whitespace warnings in
earlier rounds' drafts logs (as READY_s525a). Production files equal Beta R2's table byte for byte (R2 request
`:75-84`; Beta R2 Q7 "all ten requested hashes matched"):

| File | sha256 (this worktree) | Beta R2 table |
|---|---|---|
| `meta_prediction_optimizer_anti_overfit.py` | `daf873aa…0d9922b1` | equal |
| `models/inference_bundle.py` | `eeafa632…c83be2d9` | equal |
| `prediction_generator.py` | `b313c27b…942809d2` | equal |
| `utils/nn_nan_fill.py` | `db75df1d…cb525613` | equal |
| `train_single_trial.py` | `534d097a…3ca58621` | not in R2's table (unchanged since R1); equal to `package_s525a.diff` |
| `utils/step2_config.py` | `dce0976c…2f08adbd` | same |
| `agents/registry/parameter_registry.py` | `9e26ce31…00c44aa5` | same |
| `agents/watcher_applied_types.py` | `1add95c5…7ec4ca7f` | same |

Full hashes: `SHA256SUMS` and `~/s535a_scratch/beta_r2_shas.txt` (`sha256sum -c`: 10 of 10 OK, the six test files too).

## Rulings

- RF:3335 (B150 (ii) with B149: record every non-finite cell, refuse only in the effective target); RF:3406 (default on);
  RF:3477-3481 (Beta's four concerns as conditions); RF:3520 (B149 F1 limit, F4 own row = B190); RF:3654-3659 (j6 and
  the selfplay test); RF:3779 (round 3b); RF:4042-4044 (fix round; Q2 own row for Alpha's position); RF:4209 (tests
  only; pin test; F4-F6 limits; F2 = B194).
- 10:35 AM block: item 1, no code change, Q1-Q3 limits worded as Beta's case, corrected sizes, the one test; item 2,
  row B199, stated limit; item 3, this landing prep, no proof run.

## The new test (Beta R2 Q5; owner 10:35 item 1)

`tests/test_b150_trainer_fill_fixed_numbers.py`, 4 tests, CPU. One real `train_neural_net` fit (`train_single_trial.py:493`)
of a 4-row train, 2-row validation, 3-column fold with `nan_fill="train_mean"`. The expected column mean
`[3, 3, 0]`, scale `[1, 2, 1]`, zero columns `[2]`, train inputs and validation inputs are written in the test and worked
out by hand in its comments. Inputs are read where the trainer hands them to `torch.FloatTensor`
(`train_single_trial.py:623`, `:625`). The identity `train_mean@v1` is read by `ast` from
`meta_prediction_optimizer_anti_overfit.py:355-356`. Every failure message says: if wanted, bump
`B150_NN_FILL_POLICY_VERSION`, then write the new numbers and identity into the test.

| Mutant (`train_single_trial.py:576-578`) | Result |
|---|---|
| T1 Beta's: `_nf.fit(X_train)` → `_nf.fit(np.nan_to_num(X_train))` | KILLED, 3 failed (mean `[3, 1.5, 0]`, zero columns `[]`) |
| T2 fit over train and validation together | KILLED, 3 failed (mean `[3, 4.33, 9]`) |
| T3 validation rows not transformed | KILLED, 1 failed (validation inputs raw, with NaN) |
| V1 `B150_NN_FILL_POLICY_VERSION = 2`, numbers unchanged | KILLED, 1 failed (identity test) |

Driver `~/s535a_scratch/mutants_s535a.py` (farm copy per mutant, `B150_ROOT`; edit must hit once). On BASE: 1 failed,
3 errors (no fill code). On NEW: 4 passed.

## Suites (step 3)

Each file in its own process, at most two at once, threads 2, CPU, `-p no:cacheprovider`, basetemp and `TMPDIR`
under `~/s535a_scratch/`. NEW = this worktree (land_defaults: `~/s535a_scratch/newld/`, the same tree, since it writes
its `--out` under the clone's `data/`). BASE = a clean clone at `381be53` (`~/s535a_scratch/base/`), its own versions.
Logs `~/s535a_scratch/logs/<side>__<suite>.log`, summary `logs/summary.txt`.

| Suite | BASE | NEW |
|---|---|---|
| `tests/test_ch14_diag_land_defaults.py --part single` (changed) | 104/104 gates, 13/13 mutants (564 s) | 117/117 gates, 18/18 mutants (672 s) |
| `tests/test_ch14_diag_land_defaults.py --part compare` | 36/36 gates, 2/2 mutants | 36/36 gates, 2/2 mutants |
| `tests/test_b136_step5_all_families_failed.py` (changed) | 210 passed | 210 passed |
| `tests/test_b149_attack_s472a.py` (new) | absent | 20 passed, 2 xfailed (strict: F1, F4) |
| `tests/test_b149_long_int_guard.py` (new) | absent | 35 passed |
| `tests/test_b150_attack_s518a.py` (new) | absent | 29 passed |
| `tests/test_b150_fill_module_pin.py` (new) | absent | 2 passed |
| `tests/test_b150_fix_s512a.py` (new) | absent | 26 passed |
| `tests/test_b150_nn_nan_fill.py` (new) | absent | 24 passed |
| `tests/test_b150_r2c_s481a.py` (new) | absent | 13 passed |
| `tests/test_b150_r3_attack_s496a.py` (new) | absent | 36 passed |
| `tests/test_b150_r3b_s499a.py` (new) | absent | 9 passed |
| `tests/test_b150_selfplay_nan_token_s492a.py` (new) | absent | 1 passed |
| `tests/test_b150_trainer_fill_fixed_numbers.py` (new, s535a) | 1 failed, 3 errors (no fill code) | 4 passed |

These are every test file the package adds or changes; every file that names `nn_nan_fill` is among them. No red on
NEW. The worktree's `git status --porcelain --ignored` showed no file written by the runs.

**To-do check** (`scripts/todo_landing_check.py --base 381be53`, scratch clone `~/s535a_scratch/tlc/`): BASE 3 findings
(C2: rows B78, B192, C25 say "this commit"); NEW the same 3, plus two NOTEs for B149 and B150 ("hash to fill in after
landing"). Nothing new.

**Conflict to expect:** `todo_edit.diff` and the B193 to-do edit both add a "Brought current" line at the top and rows
after B194. Whichever lands second needs those two hunks placed by hand (or refit); no other overlap.

## Beta R1, point by point

- Finding 1 (prior record): carried into the R2 request. Q1 NO OBJECTION. **Q2 LIVE** (compare drops `--test-holdout`):
  own row, HIGH, after B119, owner for Alpha's position (RF:4042-4043); row B196 in the B193 to-do edit.
- Q3 SUGGESTION (refuse lost fill): built in the fix round; R2 Q4 NO OBJECTION. **Q4 LIVE** (locations, warnings): built;
  R2 Q2 and Q3 confirm, with the limits below. Q5 THEORETICAL: deferred (`DEFERRED.md:59`). Q6 NO OBJECTION.
- Q7 SUGGESTION (gate): built; R2 Q6 NO OBJECTION. Q8 NO OBJECTION. **Q9 LIVE** (study reuse): built (identity carries
  `nn_nan_fill_policy`); R2 Q1 confirms sequential reuse, with the concurrent case below.

## Beta R2, point by point

- Finding 1: the 07:42 R-22 ruling, in Prior record above. Q1 THEORETICAL, Q2 THEORETICAL, Q3 SUGGESTION: limits below.
- Q4 NO OBJECTION. Q5 SUGGESTION: the new test above. Q6 NO OBJECTION (F5 acceptable). Q7 NO OBJECTION.
- Additional finding 2 (L1 size): corrected below.

## Limits (every one, by name)

- **Beta R2 Q1** (Beta's case, marked THEORETICAL by Beta, not rerun by the lead): two optimizers that open the same
  empty NN study before either records a trial, one with fill on and one off, both reuse it; the off trial fails and
  its best trial carries `train_mean@v1`; with finite inputs both settings complete in one study. Needs two
  independent overlapping opens; Beta found no evidence of that in normal operation.
- **Beta R2 Q2** (Beta's case, marked THEORETICAL by Beta, not rerun by the lead): a finite target outside float32 range
  (`1e39`, `-1e39`) passes B136, which checks Python float finiteness before the loader casts to float32; the loaded
  target holds +/-Infinity and no location is recorded. The current producer writes a bounded quality.
- **Beta R2 Q3** (Beta's suggestion, not rerun by the lead): `warnings_complete: true` can stand beside a missing final
  record, and beside a synthetic disagreement between trials for one fold index; only the first record feeds the
  summaries. Beta found no ordinary path that produces the disagreement.
- **Cells outside the trained matrix are not recorded** (was L2): a non-finite cell in a column that is not trained on
  (for example `features.score`) or in a target hidden behind another (a shadowed top-level target) gets no record.
  This falls short of the owner's ruling that every non-finite cell is recorded (RF:3335, RF:4209) until row B199
  lands. Training is not affected: those cells are not in what the model trains on.
- **L1, corrected sizes** (Beta R2 additional finding 2): the sidecar is indented, so the worst case Beta built
  (alternating NaN and +Infinity, 66,577 rows x 91 columns) is **374 MB on disk** (82.8 MB compact). Alternating finite
  and NaN: 186.8 MB on disk. Five fully empty columns: **607 bytes** on disk (192 compact). No evidence of the
  alternating case from the current producer.
- **L3** the B136 complete record is one stderr line. **L4** the Q9 tests run the trainer in-process. **L5** an off or
  pre-B150 model with a damaged checkpoint is not checked. **L6** `cells_filled_listed` holds both kinds (split in
  `cells_filled_nonfinite`, `cells_finite_zeroed`). **L7** `cv_folds_omitted` counts fold indexes.
- **F4** cell totals leave out folds past 100 (WATCHER: 10 today, 20 after B119). **F5** the full-mode gate does not
  compare the final call's own arguments. **F6** the zero-column list's contents are not checked.
- **Pin (F3):** the version is a manual rule. The pin guards `utils/nn_nan_fill.py`; the new test guards what one fixed
  fold trains on through the trainer. A change elsewhere that this fold does not reach is not caught.
- Standing: READY_s481a L1 (= B149 F1, deep nesting refused), L2 (= B190), L3 (two NN paths with no scaler), L4, L5;
  READY_s499a N2-N5. Separate rows: B194 (bundle loader fill count), B196 (compare `--test-holdout`), B199.

## Files in this folder

`package_s535a.diff`, `todo_edit.diff`, `PROOF_LIST_B150.md`, `run_b150_proof.sh` (`bash -n` ok; not run),
`landing_paths.txt`, this READY, `SHA256SUMS` (not listing itself).

## Scratch

VM101 `~/s535a_scratch/`: `base/` (clean clone at BASE), `newld/` (BASE + package + test; land_defaults ran in its
`data/`), `tlc/`, `pk/` and `applycheck/` (to-do check, diff build and fresh apply check clones; `git clone --shared`, no ref, no commit), `logs/`, `bt/`, `tmp/`, `collect/`, `plist/`,
scripts. Remove at landing: byte-check, then `chmod -R u+w ~/s535a_scratch && rm -rf ~/s535a_scratch`.

## Stopped on

Nothing. Every item of the brief was done. Notes:
- The B150 rows' "What" cells are unchanged; the status cell gets the DONE text and keeps the old status after
  "Earlier:". The record cell gets the landing record and the 10:35 block.
- `git apply --check` of `package_s535a.diff` in the fresh clone was first given a relative path from `git -C` and
  could not open it (rc 128); the apply with the absolute path then ran: rc 0, 96 of 96 files byte-equal.
