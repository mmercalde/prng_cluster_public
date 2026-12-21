# X-B150-NN-NAN-FILL R1: Alpha review request. CODE review before commit (rows B149 and B150, one Step 5 package)

## Prior record

**Thread check.** `docs/exchange/LEDGER.md` and `DEFERRED.md` hold no X-B150 or X-B149 thread. This is a new thread, R1. Your four preliminary concerns on default NaN handling (2026-12-20 12:27 PM, relayed by the owner: "a preliminary review concern, not a LIVE objection") are answered here as conditions 1-4.

**Searches run** on main `8bb2939` with `grep -rliE`, scope `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ CLAUDE.md`:

| Pattern | Files | Reading |
|---|---|---|
| `B150` | 1 | Row B150 (`docs/TODO_CONSOLIDATED.md:400`), open |
| `B149` | 3 | Row B149 (`:399`), open; two X-STEP1-RESUME files that name it beside another subject |
| `nn_nan_fill`, `train.fold mean`, `median.fill`, `missing.indicator`, `_b149_long_int_fault` | 0 | Nothing decided there |
| `zero.fill` | 14 | Chapter 4 and its audit, the to-do list, and other threads. The owner's rule on it is quoted below |
| `value_constant` | 3 | X-SELFPLAY-NN R1 (request and review) and X-NN-CARD-PACK R1: selfplay's scaler guard, a different switch, not changed here |
| `non.finite` | 7 | X-B94-COMPARE R1/R2, `DEFERRED.md` (B94 Q8, THEORETICAL: a fallback can promote an excluded family when the only successful child has a non-finite score), X-PWC-STAGE4 |

**Searches of the owner ruling file and the handoff addenda** (new rule, owner 2026-12-21 1:12 PM):
- `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (git-ignored) for `B150`, `B149`, `B136`, `nan.fill`, `non-finite`, `NaN-safe`, `median fill`, `ijson`, `nn_nan`, `zero.fill`, `scaler`, `value_constant`, `imput`, `missingness`. The hits that decide something are quoted below.
- `docs/TFM_SESSION_HANDOFF_*` for `B150`, `B149`, `NaN`, `nan.fill`, `zero.fill`, `scaler`, `value_constant`, `non.finite`. Hits that bear on this package:
  - `20261127.md:24` and `20261126_ADDENDUM.md:23-24` (landed `8128dcb`, your X-1B-STEP6-NN): Step 6 refuses a neural net whose scaler is missing, damaged or not finite. This package keeps that refusal; the saved scaler is now finite when a train column holds NaN.
  - `20261122_ADDENDUM_3.md:27`: Step 5 takes feature names from the first record and zero-fills absent ones. Unchanged here; an absent feature is not a NaN.
  - `20261125.md:10`: the `scale_guard=value_constant` question. A separate item.

**Owner rulings that decide this package** (from the ruling file; line numbers are that file's):
- **`:902-904`, 2026-12-12:** "Selfplay keeps its zero-fill."
- **`:3335-3336`, 2026-12-20:** "(ii) now, with B149, in round 1. Record the location of every non-finite cell and refuse only when one is in the effective target. Option (i), the Step 3 guarded value, is its own row."
- **`:3406-3413`, 12:00 PM block:** "Q1 B150: (b), with the safe setting on by default. The NN giving NaN scores on these five columns is a broken fit today, not a valid result ... a NaN-safe mean and std, computed on the train fold only. Each NaN cell is then filled with the train mean, which is 0 after scaling ... No missing-indicator columns in this round ... Beta is asked directly whether train-fold mean fill is the right default."
- **`:3477-3481`, 12:30 PM block:** your four concerns are conditions on the fix: no leakage; the same at prediction; no hidden defect (counts per column per fold, and a named warning above a set fraction); missingness kept visible (a registered setting that can be switched off).
- **`:3520`, 1:05 PM block:** B149: "F1 is a limit (hand-made input only). F2: reword. F3: refuse non-regular files. F4 becomes its own new row, not part of B150."
- **`:3654-3659`, 3:48 PM block:** amend gate j6 so it allows "exactly the B150 fallback lines", with selfplay's output shown unchanged; amend `land_defaults` to allow exactly `--nan-fill train_mean` and `nn_nan_fill`; 0.5 accepted as the default warning fraction; the two NN paths with no scaler are a limit; the path-against-descriptor question and median fill go to you.
- **`:3779`, 6:48 PM block:** round 3b, test-only.

**Labels**

| Item | Label |
|---|---|
| NaN fill for the NN, on by default (`--nn-nan-fill`) | NEW (code), carrying out the 12:00 PM ruling |
| Conditions 1-4 | NEW (code), answering your 12:27 PM concerns |
| B150 (ii): location record; one result on both read paths | NEW (code), carrying out the ruling at `:3335` |
| B149: refusal of over-long integers (R0), F2 wording, F3 non-regular files | NEW (code) |
| Two amended gates (j6 in the B136 file, `land_defaults`) | NEW (tests), owner 3:48 PM and 6:48 PM |
| B149 F1; the two NN paths with no scaler; `--part compare` (row B147) | ALREADY RECORDED limits |
| B149 F4; Step 3's guarded value; missing-indicator columns | ALREADY RECORDED as their own rows or work, not in this package |

No CHANGES A RULING item. If you advise a default other than train-fold mean, that goes to the owner, because it would change his 12:00 PM ruling.

**Not searched:** the rigs, the SER8 archives, the private repository, and project files outside the repository.

## Request

- **Review class:** BEFORE COMMIT. This is Step 5 training and Step 6 prediction for the neural net.
- **Base commit:** `8bb2939029db4b02303ada9cae48ebc06a14458a`. The package was built on `590a7cb`; main has since moved only by two docs-only exchange landings. It applies unchanged. B133 (`pool_contract.py`, `chapter_13_diagnostics.py`, `scripts/stage_release.py`) may land first; the two packages share no code file.
- **Where the work is:** `/home/michael/tfm_worktrees/b150-beta-r1-20261221`.
  - A clone with no remote. Its commit and push hooks refuse. The package is applied and uncommitted: nine modified and eight new files outside `docs/drafts/`.
  - Records: `docs/drafts/b150_beta_r1_20261221/` (`READY_s481a.md` for the build, `ATTACK_s496a.md`, `READY_s499a.md` for the last test-only round, the cumulative diff and the last round's diff; `SHA256SUMS_lead`). Round 3's READY, the mutant drivers and the measurement files are in `docs/drafts/b149_b150_r*_20261220/`.
  - **Boundary:** write nothing in that clone or in the main checkout except your review file. Run anything under `/tmp`. CPU only.
  - Every fixture is synthetic. Do not open any real dataset, pointer, draw, survivor or model file in the main tree.
- **Files under review** (+/- against main; sha256):

| File | Lines | +/- | sha256 |
|---|---|---|---|
| `meta_prediction_optimizer_anti_overfit.py` | 5,093 | +404/-57 | `4af495b7404d893f38dcf06784f38c26af9d8010f582a34bb1ec49346dfe2246` |
| `train_single_trial.py` | 1,259 | +39/-1 | `534d097a97177e6848c5fc31cc2998fcfa38e87a4af9fbcc73f5b09a3ca58621` |
| `utils/nn_nan_fill.py` (new) | 120 | new | `db75df1d5fdb60f1f384a53ac885477b7dc802b71a3901ba44afbd20cb525613` |
| `prediction_generator.py` | 2,035 | +11/-0 | `f43ec399ca42870fe10b8d0ab83356a1a7c182261db4a30d1749c3f3bf6ec338` |
| `models/inference_bundle.py` | 304 | +13/-1 | `22e99ef8045a4f518345d06ed0e3fd5939f74c82d0aea7c9fe993afe0ce99650` |
| `utils/step2_config.py` | 987 | +18/-4 | `dce0976ca7bd3f69e4c2f24b78c728b8d512d4e1b0accc4f7df1dcf12f08adbd` |
| `agents/registry/parameter_registry.py` | 607 | +27/-0 | `9e26ce3182b25d4ab0b892e1548489a6686f8d988223053fa025979600c44aa5` |
| `agents/watcher_applied_types.py` | 153 | +2/-0 | `1add95c559d4c44ed6b817c9736c9540eaf132368c728ad8cae84e507ec4ca7f` |
| `tests/test_b136_step5_all_families_failed.py` | 1,287 | +142/-8 | `94a59ace92941b09720ec4b3cc0c6cc02aa4dfd287ff972125ebc01010b7428a` |
| `tests/test_ch14_diag_land_defaults.py` | 1,815 | +129/-12 | `53b3ff41adc8dda7518cde61d4bce77e563745db70505abc3b23a7c07c6fa36d` |
| `tests/test_b149_long_int_guard.py` (new) | 247 | new | `7633a5548ac52e92b05fba09d86da97f84e80b12ad94645ae4d1752d7a528eb1` |
| `tests/test_b149_attack_s472a.py` (new) | 207 | new | `ebf38afdf2ad74d59f83ab1fa015499a71e40c55a25541a76d917fcc1e50e049` |
| `tests/test_b150_nn_nan_fill.py` (new) | 621 | new | `ecf4290c11fad92e38a74716d10f7c2b53860a79f37cd8268841175af3f99070` |
| `tests/test_b150_r2c_s481a.py` (new) | 349 | new | `7e2022a80c43c9b8b4084cc8953df11f7a326c0248df7ec7ab5d863f110e6eb4` |
| `tests/test_b150_selfplay_nan_token_s492a.py` (new) | 128 | new | `885a72ad33849ea71d8a93ec6fbe72d4d8ce5d0b7db8d02257c49c1f28ff8285` |
| `tests/test_b150_r3_attack_s496a.py` (new) | 347 | new | `d9603556c1e8c03c8d66ae73f9b2073e297623c9cf91ebe12ab3944b22c600dd` |
| `tests/test_b150_r3b_s499a.py` (new) | 120 | new | `935839e4cc2b84620677645e893e2eb541c6b68c37a4f1e4f3d6a8efce2227a7` |

- **Who wrote what:** all code was built by Claude agents (s461a, s475a, s481a), the later test rounds by s492a and s499a. s472a attacked the first B149 code and s496a attacked round 3; neither wrote any of it. **The round 2 code itself (the NaN fill) had no separate Claude attack round.** s496a checked it only where round 3 touched it (its item 6 and the two gates). Please weigh your reading of the fill code accordingly.

## What the package does

**The problem.** Step 3 can write NaN in five columns when a run has one temporal window or a one-draw train history: `temporal_stability_std`, `temporal_stability_trend`, `pred_std`, `residual_std`, `actual_std`. All five are trained features. Trees read NaN as missing. The NN's plain mean and std turn the whole column NaN, and its predictions with it: exit 3 on a single trial, exit 1 under Optuna, and the NN is dropped from a comparison.

**The fix (NN only; `--nn-nan-fill on|off`, default on).**
- `utils/nn_nan_fill.py` `fit(X_train)`: mean and std over the finite train cells. `transform`: the old scaling line, then every non-finite cell becomes 0, which is the train mean. A column with no finite train cell is 0 everywhere.
- **Condition 1, no leakage:** `train_single_trial.py:576` fits on the child's `X_train` only. Validation rows are transformed; the holdout never reaches the NN child. `test_b1` changes every validation and holdout row and finds the saved scaler byte-equal; its control changes one train row and finds only that column moved.
- **Condition 2, same at prediction:** the checkpoint carries `nan_fill` and `nan_fill_zero_columns` beside the scaler. Step 6 (`_build_prediction_pool`) and `InferenceBundle.transform` fill after the unchanged scaling line. An older checkpoint has no key and behaves as before. `test_b2` round-trips a real saved model on a NaN row.
- **Condition 3, no hidden defect:** the sidecar block `nn_nan_fill` counts filled cells per column per CV fold and for the final fit. A column filled in strictly more than `--nn-nan-fill-warn-fraction` (default 0.5) of a fold's train or validation rows raises `B150_NN_FILL_ABOVE_FRACTION` in the sidecar and the log. It never refuses.
- **Condition 4, missingness visible:** both settings are registered. Off reproduces the old broken fit. No input column is added.

**B150 (ii).** A NaN or Infinity token outside the target used to end in a traceback on the ijson path and pass silently on the plain json path. Now both paths read the file and give the same X, y and record (`step5_nonfinite_features`, first 20 cells). A non-finite effective target is still refused (B136), now with its row number.

**B149.** An integer token over 4,300 digits is refused before ijson's C backend can crash on it. A path that is not a regular file is refused before it is read.

## Evidence, with its limits

CPU only, tiny synthetic arrays (200 rows, 12 features). **Nothing here measures hit rate.**

| Check | Result |
|---|---|
| Measurement, fill on, 52 runs over 13 NaN/Infinity and finite cases | 52 of 52 exit 0; validation r2 0.79-0.96; predictions distinct and finite |
| Same, fill off | Every NaN case reproduces the old failure (exit 3, or 1 under Optuna) |
| Finite file, on against the old code | NN weights, scaler and y statistics equal; tree models equal (CatBoost's file bytes differ between any two runs, so only its r2 was compared) |
| `test_b150_nn_nan_fill` / `test_b150_r2c_s481a` | 24 / 13 passed |
| `test_b149_long_int_guard` / `test_b149_attack_s472a` | 35 passed / 20 passed, 2 strict xfails (F1, F4) |
| `test_b136_step5_all_families_failed` (holds j6) | 210 passed |
| `test_ch14_diag_land_defaults --part single` | 117/117 gates, 18/18 mutants |
| `test_b150_selfplay_nan_token_s492a` / `_r3_attack_s496a` / `_r3b_s499a` | 1 / 36 / 9 passed |
| Package mutants | s475a 28/28, s481a 14/14, s499a K1-K6 all killed |
| 65 suites, main against package (round 2, on `74878fb`) | One new red, j6, amended since as ruled; everything else the same on both sides |

**Not yet run:** the landing proof on current main. It runs after this review.

**Stated limits:**
- Two NN paths have no input scaler and are unchanged, so a NaN there stays NaN: the inline fallback `MultiModelTrainer._train_neural_net` (only with `--allow-inline-nn-fallback` after a child fails) and the in-process `_run_model_comparison`.
- Infinity is filled like NaN. So is a finite value too large for float32.
- 0.5 is a judgement, not a measurement.
- B149 F1: a valid file with a very long digit string and a value nested about 1,000 levels deep is refused.
- `land_defaults` sets the whole `nn_nan_fill` block aside in the sidecar; its content is tested in `test_b150_nn_nan_fill.py`.
- The selfplay test covers the file read, X and y in both profiles and `InnerEpisodeTrainer.train` for four families, not the orchestrator end to end.
- `test_b150_selfplay_nan_token_s492a.py:27` compares against `9b735e2`, not current main.

## Questions

Answer each with `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL` and one sentence why), `SUGGESTION` or `NEEDS EVIDENCE`.

**Q1. The default (the owner asks this directly).** Is train-fold mean fill the right default for the NN? Set beside it: train-fold median fill, which resists outliers but is no longer 0 after scaling, so the checkpoint and Step 6 would carry one more saved vector. `READY_s481a.md` "Question for Beta" lists four more options. Which would you choose, and what walk-forward measurement would settle it?

**Q2. Leakage.** Is there any path by which a validation or holdout value reaches the mean, the std or the fill, in the final fit, in the CV folds, or in a comparison child?

**Q3. Same at prediction.** Can a model trained with the fill on be scored anywhere without it, or the reverse? Please check Step 6, `InferenceBundle`, a model folder that has been moved, an older checkpoint, and every other reader of `scaler_mean`.

**Q4. Hidden defects.** Is a named warning strictly above half of a fold's rows, per column, in the sidecar and the log only, enough to satisfy your concern? Is there a case where cells are filled and nothing records it?

**Q5. Both read paths.** Do ijson and plain json now give the same X, y, schema and record for every file with a NaN or Infinity token, including a file whose first row has no `features`? `ATTACK_s496a.md` names the schema rule inside `get_feature_schema_from_data` as not measured.

**Q6. The regular-file check (B149 F3).** `_b149_long_int_fault` checks the path with `os.stat`, then the file is opened by path. A swap to a FIFO between the two is not caught. F2's pointer read opens once and checks the descriptor. Is the check by path enough here, or should it be the descriptor form?

**Q7. The two amended gates.** Does j6 now allow exactly the B150 lines and nothing else, including `_b150_json_rows`? Does `land_defaults` still catch any other change to the child command or the sidecar? Is it acceptable to set the whole `nn_nan_fill` block aside there?

**Q8. Selfplay.** Is the scope of the selfplay test enough to say its output is unchanged for an input with a NaN token?

**Q9. Anything else** that should hold this commit.
