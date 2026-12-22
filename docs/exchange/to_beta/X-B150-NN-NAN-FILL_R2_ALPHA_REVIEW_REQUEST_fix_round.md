# X-B150-NN-NAN-FILL R2: Alpha review request. CODE review before commit (rows B149 and B150, the fix round)

## Prior record

**Thread.** Round 2 of X-B150-NN-NAN-FILL. R1 is `docs/exchange/to_beta/X-B150-NN-NAN-FILL_R1_ALPHA_REVIEW_REQUEST_nan_fill.md` and `docs/exchange/from_beta/X-B150-NN-NAN-FILL_R1_BETA_REVIEW.md` (`docs/exchange/LEDGER.md:166`, REVIEW RECEIVED). R1 Q5 is deferred (`docs/exchange/DEFERRED.md:59`). The owner ordered this round as the last: "one fix round ... Then a Claude attack, then Beta R2 on the fix-round diff only, then the landing proof. This is B150's last round." (RF:4042).

**Where the governing rules are.** RF = `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (git-ignored; 4,255 lines when searched, 4,313 now: blocks were only appended, and the later ones change nothing about B150 except its place in the relay order; line numbers are the file's). The records folder holds the lead's word-for-word copies of the blocks this request cites (`RULINGS_b150_fix.txt`; `blk1450.txt`, the 2:50 PM block from RF:4036; `blk1723.txt`, the 5:23 PM block from RF:4202; `blk1748.txt`, the 5:48 PM block from RF:4215).

**Scope `S`** (worktree at BASE `92813f9` + the package): `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`. Commands: `/bin/grep -rl -- "<p>" $S` and `/bin/grep -n -- "<p>" RF`.

**Search 1: the item's own words.**

| Pattern | Files in `S` | What the hits are | RF lines |
|---|---|---|---|
| `B150` | 5 | Row B150 (`TODO_CONSOLIDATED.md:400`); B194 (`:444`); `DEFERRED.md:59` (Q5); `LEDGER.md:166`; the R1 pair | 46 lines. Deciding: :3189 (ruling F, superseded by :3335), :3335 (every location), :3406-3408 (default on), :3477-3481 (Beta's four conditions), :3655-3657 (j6, land_defaults, 0.5), :3779 (round 3b), :4042-4044 (this round; Q2), :4209 (tests only; F2 own row), :4225 (relay order). The rest are slot and order lines |
| `B149` | 3 | Row B149 (`:399`); the R1 pair | 15 lines: the same blocks plus :3337, :3520 (F1 limit, F4 own row = B190), :3544 |
| `nan_fill` | 2 | the R1 pair | :3656 (land_defaults may allow `nn_nan_fill`), :4209 |
| `nn-nan-fill` | 1 | the R1 request | :3657 (0.5 default of `--nn-nan-fill-warn-fraction`) |
| `non-finite` | 9 | Row B150, B94 threads, X-PWC-STAGE4, `DEFERRED.md` (B94 Q8), the R1 pair | :3189, :3335, :4209 |
| `every location` | 1 | Beta R1 Q4 (`:101`, "RF:3335 requires every location") | 0 (the ruling says "every non-finite cell", :3335) |

**Search 2: the mechanisms the code touches** (owner RF:4059: "search two things and list both").

| Mechanism, pattern | Files in `S` | What the hits are | RF lines |
|---|---|---|---|
| Study reuse: `study reuse\|reuse identity\|study_identity` | 17 | X-R22-FINALFIT R1-R3 (the governing design); Step 1 search-record threads (another subject) | :4059 only (the prior-record rule itself) |
| Fit identity: `fit_identity\|fit identity` | 6 | TODO; X-R22-FINALFIT R2/R3 replies and R3 review; Beta R1; X-CONSOLE-O2-TRUST R2 (another subject) | 0 |
| R-22: `R-22\|_r22` | 15 | TODO `:163` (R-22 landed `d6b2e54`), `:168` (backend row), `:194` (Step 5 study identity row); X-R22-FINALFIT R1-R3; sync and proof threads | 0. The R-22 ruling is its own file, `OWNER_RULING_r22_r1_no_halt_20261207.txt`, cited by `docs/TFM_SESSION_HANDOFF_20261207_ADDENDUM_19.md:8` |
| Compare forwarding: `compare mode\|compare forwarding\|_s88_run_compare` | 22 | `CHAPTER_6_AUDIT.md:179-189` (B2: compare drops `--k-folds`); TODO `:369` (B119), `:386` (B136); B94 threads | :4059 |
| `test-holdout` | 5 | `CHAPTER_6_ANTI_OVERFIT_TRAINING.md`, `CHAPTER_6_AUDIT.md:318` (D17, flag table), TODO `:386` (B136), Beta R1 Q2 | 0 |
| `B119` | 2 | Row B119 (`TODO:369`, "compare mode passes `--k-folds` to its children", OPEN); Beta R1 | 29 lines, :2442-:3718. B119 is in its fourth round and refit after B143i (:3546, :3652); not landed |
| Scaler route: `as_written` | 7 | X-1B-STEP6-NN R1, X-LL6-BUNDLE R1, X-LL7-LL8 R1 (request, review), Beta R1 Q3 | 0 |
| `scaler_source\|load_nn_scaler` | 8 | `CHAPTER_7_AUDIT.md`, `CHAPTER_7_PREDICTION_GENERATOR.md`, the LL-6/LL-7/LL-8, 1B-STEP6-NN and SELFPLAY-NN threads | 0 |
| Bundle loader: `inference_bundle\|bundle loader` | 22 | X-LL6-BUNDLE and its sequels; TODO `:444` (B194) | :4209 (F2 own row) |
| `B194` | 1 | TODO `:444`, OPEN, not placed | 0 (the row cites RF:4209) |
| `land_defaults` | 42 | TODO rows (B147 and others); CH14-DIAG, SELFPLAY-NN, VMAP-GUARD, B94, R22, LL7-LL8 reviews | :3656 (B150's amendment); :2091 (it runs at landing only when Step 5 or the landing path changes); the rest are proof scheduling (:962-:2201) |

**Documents that decide or record the subject.**
- Q9's design: `X-R22-FINALFIT_R2_BETA_REVIEW.md:62-66`, `X-R22-FINALFIT_R3_BETA_REVIEW.md:56-60`; TODO `:163`, `:194`.
- Q4: RF:3335, "Record the location of every non-finite cell and refuse only when one is in the effective target."
- Q3: `X-1B-STEP6-NN_R1_BETA_REVIEW.md:57-59` and `X-LL7-LL8_R1_BETA_REVIEW.md:54-60` keep `as_written` as a historical replay.
- Q2: `CHAPTER_6_AUDIT.md:179-189` and B119 (`TODO:369`) are the same family of fault (compare drops a flag). RF:4043.
- F2 of the attack: B194 (`TODO:444`), RF:4209.

**Labels.**

| Item | Label |
|---|---|
| Q9: the NN fit identity carries `nn_nan_fill_policy` | ALREADY RECORDED (Beta R1 Q9; RF:4042) |
| Q4: every location, every target row, every warning | ALREADY RECORDED (RF:3335; Beta R1 Q4; RF:4042) |
| Q3: refuse a fill-on model whose scaler read lacks the policy or zero list | ALREADY RECORDED (Beta R1 Q3; RF:4042) |
| Q7: land_defaults full-mode gate tightened | ALREADY RECORDED (Beta R1 Q7; RF:4042) |
| Q2: compare drops `--test-holdout` | ALREADY RECORDED: its own HIGH row, built after B119 lands (RF:4043). Not built here |
| Q5: schema selection | ALREADY RECORDED, deferred (`DEFERRED.md:59`) |
| The attack's tests, landed with the package; the pin test of `utils/nn_nan_fill.py` | ALREADY RECORDED (RF:4209) |
| F4, F5, F6 as stated limits; F2 as row B194 | ALREADY RECORDED (RF:4209; `TODO:444`) |
| The pin test's form (sha256 plus three constants, a message naming what to do) | NEW (a test; no code) |

No item CHANGES A RULING.

**Not searched.** The Zeus and rig hosts, ser8 archives, the private repository, project files outside the repository, other `logs/e2e_session/OWNER_RULING_*` files (only the read-only copy of the four-track ruling file), other worktrees, and `docs/TFM_SESSION_HANDOFF_*` (except `ADDENDUM_19.md:8`, cited above).

## Request

- **Review class:** BEFORE COMMIT. `AGENTS.md` section 2 lists "coordinator, worker and kernel code" and "the verifier and launch path for runs that count"; this is Step 5 training and Step 6 prediction for the neural net, which R1 also took as BEFORE COMMIT (R1 request `:52`). Same class as R1.
- **What to review:** `fix_round_s525a.diff` only (owner RF:4042, "Beta R2 on the fix-round diff only"): the s512a fix round plus two test files. The rest of the package is what R1 read; it is unchanged.
- **Base commit:** `92813f9b289a66af9bc6af0e1b5e89a3ac9b8858` (main). The package was made on `34caccf`; main has since moved by two exchange landings and U2 (`92813f9`). Main is now `2ae040c`, one docs-only exchange landing after `92813f9`; the review clone stays at `92813f9`. `package_s525a.diff` applies clean to `92813f9` (17 trailing-whitespace warnings, all in earlier rounds' drafts logs).
- **Where the work is:** `/home/michael/tfm_worktrees/b150-beta-r2-20261222`, a clone of `92813f9` made by the lead, with `package_s525a.diff` applied and uncommitted.
  - Records (read-only, not under review): `docs/drafts/b150_r2_20261222/` (this request, `READY_s525a.md`, both diffs, `SHA256SUMS`), and the earlier rounds' folders, including `docs/drafts/b150_fix_20261221/` (READY_s512a, `mutants_s512a.py`).
  - **Boundary:** write nothing in the clone or in the main checkout except your review file. Run anything under `/tmp`. Every fixture is synthetic; open no real survivors file, model folder or dataset.
- **Files under review** (sha256 from the s525a worktree; `M` below = `meta_prediction_optimizer_anti_overfit.py`):

| File | Lines | sha256 |
|---|---|---|
| `meta_prediction_optimizer_anti_overfit.py` | 5206 | `daf873aa7bfe2a3f4414bd3cf4a311dea652fa63d16e2298292944a80d9922b1` |
| `models/inference_bundle.py` | 333 | `eeafa632870f95f393a4f37d155ac21f3d1615aed6328b4d0f5ebcf1c83be2d9` |
| `prediction_generator.py` | 2042 | `b313c27bcb3a4769b2d1de82bb6115a95611d0a6f51fc2211544b7d2942809d2` |
| `tests/test_b150_fix_s512a.py` (new) | 591 | `a7fb6d5f460ce40a1a0fa44a7a3f557067f32dc21f50f4ff9024babf748a69be` |
| `tests/test_b150_attack_s518a.py` (new; the attack's `tests_s518a.py`, byte for byte) | 450 | `bbc530711229d97f5ef01d258f51e430fb181e4a68eebe19206084d9552ce597` |
| `tests/test_b150_fill_module_pin.py` (new) | 74 | `bd95ace4f220b53c5aa69003c69e18990268f9e85ff6f39a9943e3fbe2c96e2f` |
| `tests/test_b150_nn_nan_fill.py` (2 lines amended) | 622 | `1bb8d3e5d986f12f15e092b2c8acd13083cb6542fab00d14cf61d9075c73ef71` |
| `tests/test_b150_r2c_s481a.py` (1 line amended) | 349 | `da4748ffb256129f93f5397878324c43eaa054f7a4a58ae40268823196905923` |
| `tests/test_ch14_diag_land_defaults.py` (gate block) | 1818 | `01367b27fb48a8b6d07e49d4d9831e04505b6c80733b19382442c40611fadd23` |
| `utils/nn_nan_fill.py` (unchanged since R1; pinned) | 120 | `db75df1d5fdb60f1f384a53ac885477b7dc802b71a3901ba44afbd20cb525613` |

## Beta's R1 points, one by one

| R1 point | What was built | Code | Tests |
|---|---|---|---|
| **Q9 LIVE**, off can reuse an on trial | `nn_nan_fill_policy` joins the NN fit identity: `"train_mean@v1"` when the NN workers get `--nan-fill`, else `None`. Absent (a study made before B150) reads `None`, the same as off. A mismatch takes the existing R-22 warning and fresh-study path. Trees: no key. The warn fraction is not in it. The marker stays `_r22`. | M:355-356, M:3029, M:3032-3040; existing M:3065, M:3084 | `test_b150_fix_s512a.py` `test_q9_*` (:140-:200, your four cases plus same-policy and warn-fraction controls); `test_b150_attack_s518a.py:89` (on, off, on, off with ±Infinity) |
| **Q4 LIVE**, locations | Beside the 20-cell display: `locations` (per column, per kind, inclusive row ranges) and `locations_sha256` in `step5_nonfinite_features`. B136's refusal keeps every target row with its kind and prints one complete line to stderr. | M:361, M:403-432, M:474-496, M:4975 | `test_q4_two_matrices_with_201_nans_...` (:209, your pair), `_recover_every_cell_and_kind` (:234), `_b136_refusal_keeps_every_target_row_recoverable` (:339); attack :144, :164, :193, :217, :422 |
| **Q4 LIVE**, warnings | No cut: every fold and the final fit are named in the sidecar and the log; a missing child record is recorded and logged; zeroed finite cells are counted (`cells_finite_zeroed`), `warnings_complete: true`. | M:447, M:4178, M:4210-4258 | `test_q4_beta_case_200_rows_two_all_nan_columns_10_folds` (:422, your 22/22, 2 final), `_equality_boundary_...` (:387), `_folds_past_the_sidecar_bound_...` (:405), `_zeroed_..._missing_record_...` (:413); attack :253, :264, :283 |
| **Q3 SUGGESTION**, `as_written` bypasses fill | A sidecar declaring fill on is refused when the scaler read has no scaler, no policy, another policy, or no zero-column list: in `load_inference_bundle` (both sources) and in Step 6 before any forward. Off and pre-B150 models: as before. | `models/inference_bundle.py:157-178`, `:320`; `prediction_generator.py:688`, `:725-726` | `test_q3_*` (:475-:526, your moved-folder case at :483); attack :341, :352, :439 (the passing Step 6 control, F1) |
| **Q7 SUGGESTION**, full-mode gate | Equal call counts, and the adjacent `--diagnostics-level full` on the final call. | `tests/test_ch14_diag_land_defaults.py:1604-1608` | `test_q7_...` (:588, your two cases among six); the real run passed it (READY_s512a, 117/117) |
| **Q5 THEORETICAL** | Not in this round: deferred (`DEFERRED.md:59`). | — | — |
| **Q2 LIVE**, compare drops `--test-holdout` | **Not in this round.** Its own HIGH row, built after B119 lands (RF:4043). Positions below. | M:4998-5035 (no `test_holdout` in the handoff), M:916-931 (child command), M:4776 (default 0.2) | — |

**Q2, both positions (owner RF:4043, "Both positions go in the row and in the R2 request").**
- **Beta's:** hold B150 for it. A compare run asked for `--test-holdout 0.30` uses 0.2, so the requested holdout rows enter the final and CV scalers (R1 Q2, LIVE).
- **Alpha's:** the fault is on main today (at `92813f9` the compare handoff, `meta_prediction_optimizer_anti_overfit.py:4545-4585` in that commit, carries no `test_holdout` either), B150 does not make it worse, and the same file already has three open items.
- **The owner ruled for Alpha's** (RF:4043: "The owner's approval of this block is his ruling for Alpha's position"). The row is HIGH, built after B119 lands. Its number will be **B196**; it is written at the next master-list edit and **is not on main yet**.
- **Beta's measured fact, recorded in the row:** on the split a run really uses, nothing leaks. R1 Q2: "I changed the actual holdout in a 200-row fixture. All ten fold scalers and the final scaler stayed equal. Changing each fold's validation values left its own train statistics unchanged."

## What is new since s512a (tests only, owner RF:4209)

- `tests/test_b150_attack_s518a.py`: the attack's 29 tests. No line changed (it finds the tree by walking up to `meta_prediction_optimizer_anti_overfit.py`, `:30-37`).
- `tests/test_b150_fill_module_pin.py`: pins the sha256 of `utils/nn_nan_fill.py` together with `B150_NN_FILL_POLICY`, `B150_NN_FILL_POLICY_VERSION` (M:355-356) and `NAN_FILL_POLICY` (`utils/nn_nan_fill.py:33`), read by `ast`, no import (`:38-48`). When any changes, it goes red and says what to do: decide whether the change alters what a fold trains on, bump the version if it does, then update the pin (`:27-35`). A second test asserts the two policy names are equal (`:70`). Shown red with one byte of the module changed and with the version bumped and the pin untouched.

## Evidence

- **Suites, NEW** (each file alone, at most two at once, CPU): `test_b150_fill_module_pin` 2, `test_b150_attack_s518a` 29, `test_b150_fix_s512a` 26, `test_b150_nn_nan_fill` 24, `test_b150_r2c_s481a` 13, `test_b150_r3_attack_s496a` 36, `test_b150_r3b_s499a` 9, `test_b150_selfplay_nan_token_s492a` 1, `test_s115_study_reuse` 31, `test_r22_nn_final_fit_settings` 9; all passed. **BASE + R1 package** (the tree R1 read, on `92813f9`): the seven shared suites give the same counts (24, 13, 36, 9, 1, 31, 9 passed; the two amended test files each ran in their own side's version). The new files are red there: the pin 2 failed, s512a's 23 failed and 3 passed (the controls), the attack's 24 failed and 5 passed (the five pin behaviour R1 already had: the Step 6 control, F6, B194, off writes no block, F5).
- **Not run here** (the landing proof runs them): `test_ch14_diag_land_defaults.py` (READY_s512a: 117/117 gates, 18/18 mutants), j6, the B149 suites, the LL-6/LL-7/LL-8 and Step 6 suites.
- **Mutants.** s512a's 18: 18 killed (READY_s512a; six rerun by the attack, 6/6). The attack's 11, rerun here with the tests at their shipped path: N1-N11 give the attack's table exactly: s512a's tests kill 3, the attack's 9, together 10 of 11; N2 is equivalent (`NN_SUBPROCESS_ROUTING_ENABLED = True`, M:1252). Pin test: red on a one-byte change to the module and on a version bump with the pin untouched.
- **Attack s518a:** no BREAK. F1 (no passing Step 6 control) and F7 (six fix-round mutants survived s512a's tests) are closed by shipping its tests. F3 (the identity is not tied to the fill code) has the pin test. F2 is row B194. F4, F5, F6 are stated limits (RF:4209).

## Questions

Answer each with `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION` or `NEEDS EVIDENCE`.

**Q1. `None` for off.** Off and legacy share the identity value `None`, so an off run reuses a study made before B150, and a default (on) run never does. BASE has no fill in Step 5 or the trial module. Find a legacy NN study whose trials an off run would score differently, or an on and an off trial that end up in one study.

**Q2. Every location, in the trained matrix.** Does `locations` plus B136's complete target line meet RF:3335 ("Record the location of every non-finite cell") for the matrix Step 5 trains on? Find a non-finite cell of that matrix, or a non-finite effective target row, that the record does not recover. Cells outside the matrix are limit L2 below: say whether you read the ruling as covering them.

**Q3. Every warning.** Find a fold or the final fit with a column filled above the warn fraction that is not named in both the sidecar and the log, or a filled cell no count includes (folds past 100 excepted, F4).

**Q4. The refusal in Q3 of R1.** Find a fill-on model that `load_inference_bundle` or Step 6 scores without its fill, or an intact fill-on, off, or pre-B150 model that is now refused.

**Q5. The pin as the guard for F3.** Is a test that goes red on any byte change to `utils/nn_nan_fill.py`, with a message telling the next agent to decide on a version bump, enough, given that the version is the only thing that keeps an old-fill study from being reused? Name a change to what a fold trains on that would not turn it red.

**Q6. The gate.** Does the tightened gate (`tests/test_ch14_diag_land_defaults.py:1604-1608`) now fail Beta's two cases and pass the real run, and is F5 (the final call's own arguments are not compared) acceptable as a limit?

**Q7. Anything in the fix-round diff** that should hold this commit.

## Stated limits (not asked to fix; say if any is wrong)

From READY_s512a:
- **L1** `locations` worst case: one range per run of non-finite rows; a column alternating finite and non-finite row by row on 66,577 x 91 would put about 42 MB in the sidecar. The measured producer (whole NaN columns) gives 192 bytes.
- **L2** Cells outside the trained matrix (an excluded `score`, a shadowed top-level target with a finite nested target) get no location record (your R1 Q4 point 1).
- **L3** B136's complete record is one stderr line, kept only in the run's log.
- **L4** The Q9 tests replace fold dispatch with the real CPU trainer in-process; the child process and final publication are not run there.
- **L5** An off or pre-B150 model with a damaged checkpoint is not checked by Q3's refusal (nothing declares a policy to miss).
- **L6** `cells_filled_listed` now counts both kinds; the parts are `cells_filled_nonfinite` and `cells_finite_zeroed`.
- **L7** `cv_folds_omitted` counts distinct fold indexes past the bound (it counted fits before).

From the attack (owner RF:4209, stated limits):
- **F4** Cell totals leave out folds past `B150_FILL_MAX_FOLDS` (100); their warnings are named. WATCHER's fold range tops out at 10 today (`agents/registry/parameter_registry.py:371-379`) and at 20 once B119 lands (owner RF:3268: "3–20, everywhere WATCHER or the loop can set it"); only the CLI can reach 101.
- **F5** The full-mode gate does not compare the final call's own arguments (a changed `--params` with the full pair passes).
- **F6** The zero-column list is checked for presence, not contents (`[-1]` from a damaged file zeroes the last column).

Standing: two NN paths with no scaler (READY_s481a L3: the inline fallback and the in-process comparison, off the default path); READY_s481a L1 (B149 F1, strict xfail), L2 (= B190), L4 (Infinity filled like NaN), L5 (the regular-file check is by path); READY_s499a N2-N5 (the `nn_nan_fill` subtree set aside in land_defaults; whitespace warnings; the selfplay case's columns; a thin mutant message).

## Not asked

Q2 of R1 (row B196, after B119), Q5 of R1 (deferred), B194 (the bundle's fill count, its own row), the default and the fill method (R1 Q1, no objection), selfplay (R1 Q8), and anything outside the fix-round diff. Nothing here measures hit rate, touches the sieve, or runs on a GPU or rig.
