# READY s481a — B149 + B150, round 2 CONTINUED (2026-12-20)

Items B149 and B150, one package. Team Alpha build; next: a Claude attack, then Beta before commit. Nothing here
measures hit rate.

Base: 74878fb4235340a0dd4a128d34e4361fca8710ab (HEAD checked = BASE_SHA)
Proof and scratch: `~/s481a_work/` (details under "Proof and scratch locations").

## Progress
- [x] Inputs checked: `sha256sum -c SHA256SUMS_lead` all 9 OK.
- [x] `git apply --check` then `git apply` of s475a_partial.diff on BASE: applied clean (3 trailing-whitespace warnings
  from the diff's own `+` lines, no rejects).
- [x] Inventory of the first run's work (s475a): utils/nn_nan_fill.py (fit/transform/fold_record/fill_scaled);
  train_single_trial.py nan_fill path + checkpoint keys + --nan-fill flag; MPO: --nn-nan-fill (default on),
  B150 (ii) location record, both-read-path fallback (ijson parse error -> json.load), target location on refusal,
  sidecar nn_nan_fill block, child argv; registry + watcher_applied_types row; Step 6 fill in prediction_generator and
  models/inference_bundle; step2_config.iter_rows fallback; tests/test_b150_nn_nan_fill.py (24 tests); mutants_s475a.py;
  measurement scripts written but NOT run (no result files). Not done by s475a: READY, measurement results, mutant
  run, suites BASE vs NEW, cost run, package diffs.
- [x] Re-verified by running: tests/test_b150_nn_nan_fill.py 24 passed (82 s); tests/test_b149_long_int_guard.py 35
  passed (50 s). Logs ~/s481a_work/logs/t150_initial.log, t149_initial.log.
- [x] Item 1 trace re-done: every NN normalisation site found. Step 5 NN fits all go through train_single_trial.py
  (final fit `_run_nn_via_subprocess`, CV `_run_nn_optuna_trial`); the persistent-worker paths in nn_gpu_worker.py
  (`_train_fold`, `_train_batch`, `_serial_fallback`, `_run_worker`) all raise S96B_OLD_PATH_DISABLED_REASON at
  BASE, so no change there; the inline fallback `MultiModelTrainer._train_neural_net` has no scaler (Limits).
  Predict: prediction_generator.py and models/inference_bundle.py (built by s475a). Verified by tests (24 pass).
- [x] Item 2 built: Beta conditions 1-4 with tests in tests/test_b150_r2c_s481a.py (13 pass); the named warning
  B150_NN_FILL_ABOVE_FRACTION and the registered setting --nn-nan-fill-warn-fraction (default 0.5).
- [x] Item 3 built: F2 reworded, F3 refuses non-regular files before any read; s472a gates a1-a8 shipped
  (tests/test_b149_attack_s472a.py), f2 and f3 flipped to plain tests, f1 and f4 strict xfail. G1: in READY (Cost).
  tests/test_b149_attack_s472a.py: 20 passed, 2 xfailed (f1, f4) on NEW.
- [x] Round 1's measurement outputs (cli_trials1/2.json, direct.json, direct_summary.log), absent from
  s475a_partial.diff, restored from package_s470a.diff so the cumulative package holds rounds 0-2.
- [x] Measurement done (all five plans): ~/s481a_work/meas/measurement_summary.log, bytes_summary.log. Off reproduces round 1; on trains in every case.
- [ ] Suites BASE vs NEW: running, ~/s481a_work/proof (lane clones base_1-4, new_1-4).
- [x] READY body drafted (READY_s481a_body.md, merged at the end).
- [x] Mutants s481a N01-N14: 14/14 KILLED.
- [x] s475a's M01-M28: 28/28 KILLED (first run of these). Cost: cost_r2 done; read cost running (pid 825464).
- [x] Suites BASE vs NEW (65 files both sides + 4 package files and todo_landing_check on NEW): one NEW-only red,
  test_b136 test_j6 (byte freeze, by design; For the owner 2). Everything else equal to BASE.
- [x] Extra script-form suites (--out): LL6, grading gates, LL7, LL8, why_report_runner equal and green both sides;
  ll_feature_settings 50/51 both sides (host dataset absent); land_defaults --part single NEW 98/104, six NN reds from
  the default-on flag (For the owner 3).
- [x] READY complete; package_s481a.diff, r2_only_s481a.diff and SHA256SUMS written last (see SHA256SUMS).

## Base

Base: 74878fb4235340a0dd4a128d34e4361fca8710ab (worktree HEAD checked equal before any work). Main at launch: same.
Inputs `~/b150r2c_inputs/` checked against `SHA256SUMS_lead` (9 OK). `s475a_partial.diff` applied clean on BASE
(`git apply --check`, then `git apply`; 3 trailing-whitespace warnings from the diff's own `+` lines).
`package_s472a_tests.diff` (s472a's gates) applied clean on top.

## Prior record

### Searches run (worktree at BASE plus s475a_partial.diff)

```
grep -rln "B149"        docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* \
                        docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/
grep -rln "B150"        (same scope)
grep -rln "nn_nan_fill\|nn-nan-fill"   (same scope)
grep -rln "train-fold mean\|train fold mean\|missing-indicator\|missing indicator"   (same scope)
grep -rln "non-regular\|S_ISREG\|/dev/zero"   (same scope)
grep -rn  "scaler_mean" --include=*.py .     (every NN normalisation / predict site, code)
```

### Documents that already decide, schedule or record the subject

- `docs/TODO_CONSOLIDATED.md:399` row B149, `:400` row B150, `:386` row B136; `:19` and `:585` (the s354a note that
  opened B149/B150). Read in full for B149/B150.
- `docs/TODO_CONSOLIDATED.md:177` (hash open item S5: a FIFO given as `--config` hangs Step 6; landed `f2da380`) and
  row B147 (land_defaults `--part compare`, FIFO hang). Precedent for F3, not this file.
- `docs/exchange/to_beta/X-F2-POINTER-READ_R1_ALPHA_REVIEW_REQUEST_pointer_read_once.md:65,82` (F2 pointer read: one
  non-blocking open, `fstat` on that fd, non-regular refused). The stronger pattern; this package's F3 check is by
  path (Limits L5).
- Owner rulings quoted in the briefs (s475a.md: 12:00 PM block and 10:34 AM; this brief: 12:30 PM Beta block item 2,
  1:05 PM block item 2, 2:05 PM block item 1). Not found in any tracked file; `logs/` not read.
- Round inputs: READY_s470a.md (Step 1, Stopped on), ATTACK_s472a.md (F1-F4, G1, G2), s475a.md (build list).
- No hit for `nn_nan_fill`, train-fold mean fill or missing-indicator in the searched scope.

### Labels

| Item | Label |
|---|---|
| NN NaN-safe train-fold statistics and fill, `--nn-nan-fill` default on | ALREADY RECORDED as owner ruling 12:00 PM (s475a.md); built here |
| B150 (ii) location record, both read paths, refuse only on the effective target | ALREADY RECORDED (ruling 10:34 AM; row B150); built here |
| Beta condition 1-4 (12:30 PM block item 2) | ALREADY RECORDED (brief); built here |
| Named warning `B150_NN_FILL_ABOVE_FRACTION`, setting `--nn-nan-fill-warn-fraction` default 0.5 | NEW (the name, the default and the rule are this package's choice; the condition is Beta's) |
| B149 F2 reword, F3 non-regular refusal, G1, G2 | ALREADY RECORDED (owner 1:05 PM block item 2) |
| B149 F1, F4 | ALREADY RECORDED as limit / own new row (owner 1:05 PM); no change here |
| Persistent-worker NN paths disabled at BASE (nn_gpu_worker.py raises) | ALREADY RECORDED in code (`STEP5-VMAP-GUARD`); status |
| The inline NN fallback and the in-process comparison mode have no input scaler | NEW as a statement (code at BASE); Limits L3 |
| F3 check is by path, not by fd (stat then open) | NEW; Limits L5 |

No item CHANGES A RULING.

### Not searched

The Zeus and rig hosts, ser8 archives, the private repository, project files not in the repository, git-ignored
`logs/e2e_session/OWNER_RULING_*`, other worktrees.

## What changed

Cumulative package (`package_s481a.diff`, against BASE): round 0 (B149 guard), round 1 (nothing more in code; its
measurement), round 2 (s475a's work, then this run). Round 2 alone: `r2_only_s481a.diff` (against BASE plus
package_s470a.diff). Every round-2 hunk, line numbers on NEW, with its function:

Against BASE plus package_s470a (round 1), computed with difflib and `ast` (`~/s481a_work/hunks.py`):

```
meta_prediction_optimizer_anti_overfit.py:268-278 (replace, -1 +11) in _b149_long_int_fault
meta_prediction_optimizer_anti_overfit.py:329-332 (replace, -1 +4) in _b149_long_int_fault
meta_prediction_optimizer_anti_overfit.py:348-422 (replace, -1 +75) in (module level)
meta_prediction_optimizer_anti_overfit.py:449-450 (insert, -0 +2) in _reset
meta_prediction_optimizer_anti_overfit.py:458-462 (insert, -0 +5) in _see
meta_prediction_optimizer_anti_overfit.py:911-918 (insert, -0 +8) in _s88_run_compare_models
meta_prediction_optimizer_anti_overfit.py:1406-1406 (insert, -0 +1) in get_feature_schema_from_data
meta_prediction_optimizer_anti_overfit.py:1409-1409 (delete, -16 +0) in get_feature_schema_from_data
meta_prediction_optimizer_anti_overfit.py:1410-1427 (replace, -4 +18) in get_feature_schema_from_data
meta_prediction_optimizer_anti_overfit.py:1430-1430 (delete, -7 +0) in get_feature_schema_from_data
meta_prediction_optimizer_anti_overfit.py:1431-1447 (replace, -1 +17) in get_feature_schema_from_data
meta_prediction_optimizer_anti_overfit.py:1499-1499 (insert, -0 +1) in load_survivors_with_features
meta_prediction_optimizer_anti_overfit.py:1502-1504 (replace, -1 +3) in load_survivors_with_features
meta_prediction_optimizer_anti_overfit.py:1509-1532 (replace, -18 +24) in load_survivors_with_features
meta_prediction_optimizer_anti_overfit.py:1534-1537 (replace, -4 +4) in load_survivors_with_features
meta_prediction_optimizer_anti_overfit.py:1539-1540 (replace, -3 +2) in load_survivors_with_features
meta_prediction_optimizer_anti_overfit.py:2450-2456 (insert, -0 +7) in _load_data
meta_prediction_optimizer_anti_overfit.py:3104-3104 (insert, -0 +1) in _run_nn_optuna_trial
meta_prediction_optimizer_anti_overfit.py:3192-3192 (insert, -0 +1) in _run_nn_optuna_trial
meta_prediction_optimizer_anti_overfit.py:3810-3810 (insert, -0 +1) in _run_nn_via_subprocess
meta_prediction_optimizer_anti_overfit.py:3907-3907 (insert, -0 +1) in _run_nn_via_subprocess
meta_prediction_optimizer_anti_overfit.py:4071-4075 (insert, -0 +5) in _s115_sidecar_records
meta_prediction_optimizer_anti_overfit.py:4077-4150 (insert, -0 +74) in AntiOverfitMetaOptimizer
meta_prediction_optimizer_anti_overfit.py:4796-4808 (insert, -0 +13) in main
meta_prediction_optimizer_anti_overfit.py:4856-4857 (replace, -1 +2) in main
meta_prediction_optimizer_anti_overfit.py:4859-4863 (insert, -0 +5) in main
meta_prediction_optimizer_anti_overfit.py:4920-4923 (insert, -0 +4) in main
meta_prediction_optimizer_anti_overfit.py:5019-5021 (insert, -0 +3) in main
train_single_trial.py:498-498 (replace, -1 +1) in train_neural_net
train_single_trial.py:517-520 (insert, -0 +4) in train_neural_net
train_single_trial.py:554-561 (insert, -0 +8) in train_neural_net
train_single_trial.py:573-585 (insert, -0 +13) in train_neural_net
train_single_trial.py:843-846 (insert, -0 +4) in train_neural_net
train_single_trial.py:944-946 (insert, -0 +3) in train_neural_net
train_single_trial.py:1088-1091 (insert, -0 +4) in main
train_single_trial.py:1199-1200 (insert, -0 +2) in main
utils/step2_config.py:940-954 (insert, -0 +15) in iter_rows
utils/step2_config.py:956-958 (replace, -4 +3) in iter_rows
models/inference_bundle.py:147-151 (insert, -0 +5) in load_nn_scaler
models/inference_bundle.py:197-198 (insert, -0 +2) in InferenceBundle
models/inference_bundle.py:245-245 (insert, -0 +1) in transform
models/inference_bundle.py:247-249 (insert, -0 +3) in transform
models/inference_bundle.py:303-304 (replace, -1 +2) in load_inference_bundle
prediction_generator.py:685-687 (insert, -0 +3) in _load_nn_scaler
prediction_generator.py:1166-1166 (insert, -0 +1) in _build_prediction_pool
prediction_generator.py:1168-1174 (insert, -0 +7) in _build_prediction_pool
agents/registry/parameter_registry.py:441-467 (insert, -0 +27) in (module level)
agents/watcher_applied_types.py:129-130 (insert, -0 +2) in (module level)
```

New files: `utils/nn_nan_fill.py`, `tests/test_b150_nn_nan_fill.py`, `tests/test_b150_r2c_s481a.py`,
`tests/test_b149_attack_s472a.py`, `docs/drafts/b149_b150_r2_20261220/*`. The MPO module-level hunk `:348-422` holds
the constants and `_b150_nonfinite_record`, `_b150_fraction`, `_b150_fill_warnings`, `_b150_json_rows`; the class
hunk `:4077-4150` holds the methods `_b150_nan_fill_argv`, `_b150_note_fill`, `_b150_fill_sidecar`. For refits with
B119/B121: MPO hunks in `_b149_long_int_fault`, `_b136_input_fault` (`_reset`, `_see`), `_s88_run_compare_models`,
`get_feature_schema_from_data`, `load_survivors_with_features`, `_load_data`, `_run_nn_optuna_trial`,
`_run_nn_via_subprocess`, `_s115_sidecar_records`, three new methods, `main`; registry: one insert in the Step 5
block after `diagnostics_level` (two ParameterSpecs).

What each does:
- `utils/nn_nan_fill.py` (new, s475a): `fit` (legacy arithmetic on finite train columns; NaN-safe finite-only mean
  and std, ddof 0, elsewhere; a column with no finite train cell gets mean 0, scale 1 and is listed as a zero
  column), `transform` (legacy expression, then every non-finite cell and every zero column set to 0), `fold_record`
  (bounded per-column counts), `fill_scaled` / `apply_saved` (predict).
- `train_single_trial.py` `train_neural_net`: `nan_fill='train_mean'` takes the new branch (legacy_zero_std only);
  the checkpoint carries `nan_fill` and `nan_fill_zero_columns`; the result carries `nan_fill_record`. `main`:
  `--nan-fill train_mean` (omitted: keyword omitted, call as before).
- MPO: `--nn-nan-fill on|off` (default on); `_b150_nan_fill_argv` adds `--nan-fill train_mean` to both NN child
  commands under on; `_b150_note_fill` keeps CV fold records by fold index (bound 100) and the final fit's;
  `_b150_fill_sidecar` writes the sidecar block `nn_nan_fill`. (ii): `_b150_nonfinite_record` (sidecar
  `step5_nonfinite_features`, first 20 cells), `_b150_json_rows` and the ijson-error fallback in
  `get_feature_schema_from_data`, `load_survivors_with_features` and `utils/step2_config.iter_rows`; `_b136_input_fault`
  collects the rows of a NaN/Infinity effective target and `main` prints them (bound 20) before B136's unchanged
  message.
- **This run (s481a):**
  - Beta condition 3: `B150_FILL_WARNING = "B150_NN_FILL_ABOVE_FRACTION"`, `B150_FILL_WARN_FRACTION_DEFAULT = 0.5`,
    `_b150_fraction` (argparse type, [0, 1], NaN refused), `_b150_fill_warnings` (rule below), `--nn-nan-fill-warn-fraction`,
    threaded to the optimizer and, when not the default, to the compare NN child; the sidecar block gains
    `warn_fraction`, `warnings` (first 20), `warnings_total`, `warnings_bound`; each warning is also logged.
    Registered: `agents/registry/parameter_registry.py` (FLOAT, 0-1, default 0.5, Step 5 block) and
    `agents/watcher_applied_types.py` (`_f(0.0, 1.0)`).
  - B149 F3: `_b149_long_int_fault` stats the path first; a path that exists and is not a regular file is refused
    before any open ("is not a regular file (a FIFO, device or directory); it was not read"). Missing or unreadable:
    None, as before.
  - B149 F2: when json cannot read the file, the "ijson's C backend crashes on such an integer" tail is used only if
    an integer token over the limit was found before the error; otherwise "no integer token of that length was found
    before the read stopped (the run may be inside a string)".
  - Tests: `tests/test_b150_r2c_s481a.py` (new), `tests/test_b149_attack_s472a.py` (s472a's, f2 and f3 flipped to
    plain tests), `tests/test_b150_nn_nan_fill.py` (BASE_SHA constant to 74878fb; the round-2 files are byte-equal
    between 0d55b28 and 74878fb). `measurement/measure_r2.py`: `SITE` may come from `MEAS_SITE`.
  - Round 1's four measurement outputs restored into the cumulative package (s475a's partial diff had dropped them).

### The warning rule (Beta condition 3)

Per fold record (each CV fold index, and the final fit), per column with a filled cell: train fraction = (NaN +
Infinity train cells) / train rows (1.0 for a column with no finite train cell); validation fraction = (NaN +
Infinity validation cells + finite validation cells zeroed by a zero column) / validation rows. A column warns when
either fraction is **strictly above** the setting. Default **0.5**: above half, the train mean is the column's most
common input value, so the NN sees the column mostly as the fill; the by-construction case (a column NaN on every row
of a run, READY_s461a Step 0) is 1.0 and always warns. 1.0 never warns; 0 warns on any fill. It is a record, never a
refusal. The default is a judgement, not measured against hit rate; the owner or Beta may set another.

## Train-fold trace (Beta condition 1; line numbers on NEW)

- Holdout: `_create_splits` `meta_prediction_optimizer_anti_overfit.py:2503` `self.test_indices = indices[:n_test]`;
  `self.X_test` is never passed to any fit (grep: used only at `:2504` and its log line). It never reaches the NN.
- Single-model final fit, `_run_single_model` `:4220-4230`, and the Optuna final fit `:2808-2816`: train =
  `X_train_val[:-n_val]`, validation = `X_train_val[-n_val:]`, passed as separate arrays to `_run_nn_via_subprocess`
  (`:3776`), exported by `_export_split_npz` (`:3737`) as X_train / X_val.
- Optuna CV folds `_optuna_objective`: `KFold(...).split(self.X_train_val)` (`:3261`, `:3326`), `X_tr =
  X_train_val[train_idx]`, `X_vl = X_train_val[val_idx]`, to `_run_nn_optuna_trial` (`:3334`, `:3079`).
- In the child, `train_single_trial.py:576` `_nf.fit(X_train)` sees only the npz's X_train; `:577-578` transform
  train and validation with those statistics. No validation or holdout row enters `fit`.
- Persistent-worker paths (`nn_gpu_worker.py` `_train_fold :234`, `_train_batch :662`, `_serial_fallback :930`,
  `_run_worker :957`) raise `S96B_OLD_PATH_DISABLED_REASON` at BASE: no fit there.
- Tests: `test_u2` (unit: a far validation row moves nothing), `test_b1` (Step 5 end to end: every validation and
  holdout row's features changed, NaN toggled, `-1e6`, a whole column NaN; checkpoint `scaler_mean`, `scaler_scale`,
  `nan_fill_zero_columns` and train fill counts byte-equal; one train row changed moves that column's mean and no
  other), mutant N01 (fit on train + validation) killed by `test_b1`.

## Beta's four conditions, as built

| # | Condition | Built | Test |
|---|---|---|---|
| 1 | No leakage | statistics from `fit(X_train)` only; holdout never reaches the NN | `test_u2`, `test_b1` |
| 2 | Same at prediction | checkpoint keys `nan_fill`, `nan_fill_zero_columns` with `scaler_mean`/`scaler_scale`; Step 6 (`prediction_generator._build_prediction_pool`) and the shared loader (`InferenceBundle.transform`) fill after the unchanged scaling line; an older checkpoint has no key and no fill (NaN stays NaN, as before) | `test_u7`, `test_u8`, `test_u11`, `test_b2` (real Step 5 run, `load_inference_bundle`, a NaN row scores exactly as the row with the raw train mean; Step 6 transform equals the training transform cell for cell) |
| 3 | No hidden defect | per-column per-fold counts (s475a); named warning `B150_NN_FILL_ABOVE_FRACTION` in `nn_nan_fill.warnings` and the log; `--nn-nan-fill-warn-fraction` registered, default 0.5 | `test_c1`, `test_c2`, `test_b3_*` (unit rule incl. strictly-above and bound; Step 5 at 0.5 / 0.95 / 0.05; argparse refuses 1.5, -0.1, nan, x; registry = argparse; compare child gets it only when not default) |
| 4 | Missingness visible | `--nn-nan-fill` stays registered (CHOICE on/off, default on) and switchable; missing-indicator not built (own row); NN input width = feature count | `test_g1`, `test_b3_b4_registered_equal_to_argparse`, `test_b4` (first layer width = feature count; off gives round 1's NaN fit, exit 3) |

## Measurement

s475a's harness (`measurement/measure_r2.py`, `measure_direct_r2.py`, `summarize_r2.py`), first run here; only change:
`SITE` may be given by `MEAS_SITE` (the harness sitecustomize lives in `measurement/cpu_site_sitecustomize.py`; it was
copied to `~/s481a_work/cpu_site/sitecustomize.py`). 200 synthetic rows, 12 features (7 plain + the five Step 3
NaN-capable columns; target `holdout_quality`), CPU, `CUDA_VISIBLE_DEVICES=''`, ijson hidden unless named, 6 lanes. Load average 16-48
from the side-by-side suites. Full table: `measurement/measurement_summary_s481a.log` (one line per run, 104 runs in
`main` plus `paths`, `target`, `direct`); `measurement/bytes_summary_s481a.log`.

| Case (NEW tree) | `--nn-nan-fill on` | `--nn-nan-fill off` |
|---|---|---|
| finite file, NN `--trials 1` / `2` | rc 0, r2 0.960 / 0.843 | rc 0, r2 0.960 / 0.843 (same) |
| each of the five columns NaN in 10% of rows (5 cases), NN t1 | rc 0, r2 0.943-0.963, checkpoint `nan_fill=train_mean`, scaler finite, fill counts recorded | **rc 3** (r2=nan, B136/B94 loop-back) = round 1 |
| same, NN t2 | rc 0, CV fold counts per fold recorded | **rc 1** (Optuna ValueError) = round 1 |
| all five in the same rows / all five in every row, NN t1 | rc 0, r2 0.941 / 0.790 | rc 3 |
| `pred_std` Infinity in 10% of rows; `pred_std` NaN in every row | rc 0 (t1, t2), filled; every-row: zero column, r2 0.810 | rc 3 (t1), rc 1 (t2) |
| any case, CatBoost / XGBoost / LightGBM single | rc 0, r2 identical on and off | rc 0 |
| compare, NaN cases | NN scored; winner NN or LightGBM | NN child exit 3, not scored; LightGBM wins (= round 1) |

On: 52 of 52 runs rc 0. Off: every NaN/Infinity case reproduces round 1 (NN exit 3 at t1, exit 1 at t2).
Direct fits (`direct_r2.json`, 13 cases): `neural_net_off` loss and predictions NaN in all 12 NaN cases;
`neural_net_on` finite loss, 40 distinct finite validation predictions, r2 0.707-0.962 (not a constant predictor);
the three trees unchanged.

Read paths (`paths`): ijson present and hidden give the same rc, family, state_dict sha256 and fill / location
records for finite, `pred_std` 10%, all five every row (NN and CatBoost). BASE+round 1 on the NaN file: ijson path
traceback (`IncompleteJSONError`), rc 1; hidden: rc 0.
Target (`target`): a NaN effective target in rows 17 and 123: rc 1 on both paths, on and off, with
`ERROR: [B150] the effective target is NaN/Infinity at row 17 (features.holdout_quality), row 123 (...)` before B136's
unchanged message; BASE+round 1: rc 1, B136 message only.
Bytes (`bytes`, finite file, NEW on/off against BASE+round 1): NN (t1, t2), XGBoost, LightGBM model files equal and
r2 equal; sidecar key sets equal except `nn_nan_fill` added under on (NN and compare). CatBoost `.cbm` bytes differ
between every pair of runs, on against off on the same tree too, so that comparison carries no information (r2
equal). The NN weight-level equality is gated by `test_c5` (state_dict, scaler, y statistics).

## Tests

All run on NEW in the proof (each file its own process, clone and `--basetemp`):

| File | Result | What it holds |
|---|---|---|
| `tests/test_b149_long_int_guard.py` (round 0/1) | 35 passed | B149 guard |
| `tests/test_b149_attack_s472a.py` (s472a, shipped per G2) | 20 passed, 2 xfailed | a1-a8 plain; **f2, f3 flipped to plain tests** (fixed); f1, f4 strict xfail (limits L1, L2); a6 reference gate |
| `tests/test_b150_nn_nan_fill.py` (s475a) | 24 passed | u1-u11, r1-r3, g1, c1-c5 (fill, train fold, counts, predict, off = legacy, read paths, target refusal both paths, compare, byte equality with BASE) |
| `tests/test_b150_r2c_s481a.py` (this run) | 13 passed | b1 (no leakage, Step 5 end to end + positive control), b2 (saved-model round trip of a NaN row through `load_inference_bundle`), b3 (warning rule unit; sidecar + log at 0.5 / 0.95 / 0.05; argparse range x4; registry = argparse; compare child argv), b4 (switch off; no input column added), f3 x2 (FIFO, directory, symlink, missing, regular; Step 5 on a FIFO exits 1 with no traceback) |

`tests/test_b150_nn_nan_fill.py` change: `BASE_SHA` constant from 0d55b28 to 74878fb (test_c5 builds BASE from it; the
seven round-2 code files are byte-equal between the two shas, `git diff --stat 0d55b28 74878fb` on them is empty).

## Mutants

Each mutant: one text change in a farm copy of the tree (everything else symlinked), one pytest process with `-x`,
its own scratch folder, 4 lanes. Logs: `mutants_s481a_result.log`, `mutants_s475a_result.log` (this folder).

This run's guards (`mutants_s481a.py`): **14 of 14 KILLED**.

| Mutant | Killed by |
|---|---|
| N01 fit on train + validation | `test_b1` |
| N02 Step 6 bundle ignores `nan_fill` | `test_b2` |
| N03 validation fraction ignored | `test_b3_warning_rule_unit` |
| N04 `>=` for `>` (at threshold warns) | `test_b3_warning_rule_unit` |
| N05 warning bound ignored | `test_b3_warning_rule_unit` |
| N06 warning not logged | `test_b3_warning_named_in_the_sidecar_and_log...` |
| N07 fraction not threaded to the optimizer | same |
| N08 range not checked | `test_b3_fraction_out_of_range...[1.5]` |
| N09 compare child not told a non-default fraction | `test_b3_compare_child_gets_the_fraction...` |
| N10 registry default differs | `test_b3_b4_registered_equal_to_argparse` |
| N11 watcher type missing | same |
| N12 warning renamed | `test_b3_warning_rule_unit` |
| N13 F3 check off | `test_f3_fifo_and_directory_refused_without_opening` |
| N14 F2 always the integer tail | `test_f2_refusal_message_does_not_claim_an_integer...` (attack file) |

s475a's guards (`mutants_s475a.py`, against `tests/test_b150_nn_nan_fill.py`; first run): **28 of 28 KILLED**
(M01-M28; each killing gate is in the log).

s472a's own mutants (O1-O22, ATTACK_s472a.md "Own mutants") were not re-run; G2's point was that gates a1-a8 kill
O2, O3, O5, O7, O12, O18, O22. Those gates now ship and pass on NEW.

## Suites, BASE against NEW

Lane clones `~/s481a_work/proof/{base,new}_{1..4}` (`git clone --shared`, detached at BASE; NEW = BASE +
`package_s481a.diff` content), 4 lanes a side, both sides side by side; each file in its own process and scratch
folder (`run_proof.py`). Lists: `both.txt` (65 files: s475a's list, `docs/PROOF_CORE_LIST.md`, every test file that
imports or names a changed path, minus the excluded ones) and `new.txt` (+ the four package test files and
`scripts/todo_landing_check.py`). Excluded per brief: `land_defaults --part compare`, the R-22 suites,
`test_s115_study_reuse`; mutant drivers and runner helpers (`*_mutants.py`, `mutate_e2e_grader.py`,
`s115_step5_tree.py`, `ll6_step6_runner.py`) are not suites. Results: `suites_new_s481a.txt`, `suites_base_s481a.txt`.

- **59 of 65 files: identical result on both sides.** The other six differ only in time or output path
  (`test_e2e_vote_ordering`, `test_e2e_vote_harness`, `test_watcher_loop_lane_a`, `test_item4_step2_reach`), plus:
- **NEW-only red, 1 test:** `tests/test_b136_step5_all_families_failed.py::test_j6_selfplay_and_the_loader_keep_their_zero_fill`
  (209 passed, 1 failed; BASE 210 passed). Its first assertion freezes the source of `load_survivors_with_features`
  byte for byte at c832b4f; B150 (ii) changes that body (the ijson-error fallback), as the 10:34 ruling requires. Its
  behavioural half (absent target filled 0.0, X and y equal to selfplay's `survivors_to_xy_step5`, B136 refuses the
  same file) was run alone on NEW and holds. Not edited here (another item's gate); For the owner 2.
- `tests/test_b149_long_int_guard.py`: absent on BASE (round 0's file), 35 passed on NEW.
- **Red on both sides alike (pre-existing at BASE, not this package):** `test_registry_ll_register` (1, A-LL-ARGV
  manifest), `test_step23_auto_proof` (13), `test_hash_policy_b1_b6` (1), `test_loop_entry_replay` (12),
  `test_item4c_history_binding` (66/68 gates), `test_s115_step5_split_seed` (1 collection error),
  `test_step23_runtree_endpoints_proof` (12), `test_item4_step2_reach` (78/80), `test_loop_wiring` (5),
  `test_grading_link` (1), `test_step2_launcher_c1` (FileNotFoundError on a host path).
- `scripts/todo_landing_check.py` (NEW only, as the rule says): C1 (code changed without a to-do row change; the lead's
  at landing) and C2 line 370 (also red on BASE).
- Script-form files that need `--out` (their pytest form collects nothing) were run separately in their own clones:
  each in its own clone, `--out data/<name>_s481a`
  (logs `~/s481a_work/proof/extra*.log`):

  | File | BASE | NEW |
  |---|---|---|
  | `test_ll6_inference_bundle.py` (names `models/inference_bundle.py`) | 14/14 gates, 13/13 mutants | 14/14, 13/13 |
  | `test_grading_code_gates.py` | ALL PASS, all mutants killed | same |
  | `test_ll7_signed_attribution.py` | 16/16, 10/10 | 16/16, 10/10 |
  | `test_ll8_attribution_cycle.py` | 30/30, 23/23 | 30/30, 23/23 |
  | `test_why_report_runner.py` | 35/35, 11/11 | 35/35, 11/11 |
  | `test_ll_feature_settings.py` | 50/51 (LL2 needs a host dataset that is absent) | 50/51, same gate |
  | `test_ch14_diag_land_defaults.py --part single` (Step 5 changed; NEW only, it builds BASE itself) | — | **98/104 gates, 11/13 mutants** |

  land_defaults: every tree family passes (byte/content equal to BASE). The six reds are all the neural net and all
  follow from the ruled default on: `new_default_child_argv_equals_base` and `new_legacy_child_argv_equals_base`
  (the NN trial child gets `--nan-fill train_mean`), `new_default_structure_equals_base` and
  `new_legacy_structure_equals_base` (`best_model.meta.json` gains `nn_nan_fill`), and the meta-checks of mutants
  S05 and S06 ("missed by the R1 gate" no longer holds, since those R1 gates are already red). Its NN weights gate
  (`new_default_equals_base`, 4 files) passes. Also: `nonvacuity_full_changes_child_argv` now passes on
  `['--nan-fill', 'train_mean']`, so it no longer shows what it was written to show. land_defaults needs an
  amendment for the default-on flag (For the owner 3). `--part compare` not run (row B147).

## Cost

Size: the real scored file's class used since round 0 (row B136 F5): 66,577 rows, 91 float features; the NN final fit
sees 42,609 train and 10,652 validation rows (80% of the 80% train+val split). CPU, one thread, median of 7 repeats in
one process (`measurement/cost_r2.py`, result `measurement/cost_r2_s481a.json`). Load average about 48 at the time
(the suites ran beside it), so these are upper bounds.

| Matrix | legacy scaler (fit + transform train and val) | NaN-safe fit + transform + counts | `_b150_nonfinite_record` on the full matrix |
|---|---|---|---|
| finite | 0.088 s | 0.154 s | 0.003 s |
| five columns NaN in 10% of rows | 0.111 s | 0.153 s | 0.063 s |
| five columns NaN in every row | 0.092 s | 0.119 s | 0.063 s |

Added cost: about 0.03-0.07 s per NN fit, once per CV fold and once for the final fit; about 0.06 s once per run for the
location record. The warning rule runs once per sidecar over at most (folds + 1) x columns entries: negligible.

Read cost of the (ii) fallback (`measurement/cost_read_r2.py`; 232 MB file of that class, indent 2; NaN in the last
row, the worst case: ijson reads the whole file, fails, then json.load reads it again). One process each under
`/usr/bin/time -v`, load 20-48:

| Tree, file | `load_survivors_with_features` | Max RSS |
|---|---|---|
| BASE+round 1, finite | 24.7 s | 875 MB |
| NEW, finite | 22.0 s | 875 MB |
| BASE+round 1, NaN in last row | rc 1 (ijson `IncompleteJSONError`) | 850 MB |
| NEW, NaN in last row | 11.5 s, shape (66577, 90) | 850 MB |

The timings are dominated by machine load (NEW NaN, which reads twice, timed faster than either finite run); RSS is the
stable figure and is unchanged.

### G1 (owner 1:05 PM: "G1: add to READY"): the B149 confirming pass, from ATTACK_s472a.md G1 (measured by s472a, not re-run here)

| File (232 MB, 66,577 rows, 91 features, indent 2) | `_b149_long_int_fault` wall | Max RSS |
|---|---|---|
| plain (no long run), scan only | 0.355-0.365 s (READY_s470a: 0.188-0.190 s at load about 18) | 128 MB |
| one 4,301-digit **string** in row 0 (valid; trains as BASE) | 5.8-5.9 s | 850 MB |
| one 4,301-digit integer in the last row (refused) | 12.2-13.1 s (json.load, then `_b149_where` walks every row) | 847 MB |
| `_b136_input_fault`, plain, for scale | 7.6 s | 121 MB |

A valid file with a long digit string pays a full in-memory parse (about 6.6x its size in RSS). Step 3 writes floats,
not such strings (row B149). The F3 check adds one `os.stat` per run.

## Limits

- L1 (B149 F1, owner: "F1 is a limit (hand-made input only)"): a valid file holding a long digit string and a value
  nested deeper than about 1,000 levels is refused (the confirming json pass hits RecursionError). Gate `test_f1`
  stays strict xfail. Since F2's fix the message no longer claims an integer.
- L2 (B149 F4, owner: "F4 becomes its own new row, not part of B150"): a long exponent (`1e<30 digits>`) makes ijson
  raise `decimal.InvalidOperation`, uncaught; the read paths split. Not changed here; gate `test_f4` stays strict
  xfail, reference gate `test_a6` passes. The new row is the lead's to write.
- L3: two NN paths have no input scaler at all and are unchanged: the inline fallback
  `MultiModelTrainer._train_neural_net` (`:1724`, only under `--allow-inline-nn-fallback` after a subprocess
  failure) and the in-process `_run_model_comparison` (`:2588`, reached only with `S88_COMPARE_MODELS_CHILD` set and
  `--compare-models`; the real compare goes through `_s88_run_compare_models`). A NaN there is NaN, as at BASE.
- L4: Infinity is filled like NaN (the ruling names NaN; an Infinity in the legacy scaler spreads the same way). A
  finite float too large for float32 becomes Infinity at the loader's float32 cast and is filled too.
- L5 (F3): the check is by path (`os.stat`, then later opens by path). A file swapped for a FIFO between the stat and
  the open is not caught; the F2-pointer pattern (non-blocking open, `fstat` on the fd) would be. Not built: B136
  and the loaders open by path after it in any case.
- L6: the warn fraction is a record only; the default 0.5 is a judgement (above).
- L7: CPU only, tiny synthetic arrays; GPU not run. Nothing here measures hit rate.
- L8: Gate 22 is expected red on the new untracked `.py` files (tests, mutants, measurement scripts); the allowlist
  was not touched. `todo_landing_check` C1 is expected red on NEW (code changed without a row change; the row update is
  the lead's at landing).
- L9: `--nn-nan-fill on` on a file with no NaN: weights, scaler, y statistics and every other sidecar key equal
  BASE+round 1 (`test_c5`); the checkpoint gains `nan_fill`/`nan_fill_zero_columns` and the sidecar gains the
  `nn_nan_fill` block (with no columns). Byte equality holds for off and for the trees.

## Question for Beta

1. **Is train-fold mean fill the right default?** (owner: "Beta is asked directly whether train-fold mean fill is the
   right default.") Built: NaN-safe mean and std on the finite train-fold cells; each NaN/Infinity cell becomes the
   train mean (0 after scaling) in train, validation and predict; a column with no finite train cell is 0 everywhere.
   Alternatives considered, and what each would change:
   - (a) **Train-fold median fill**: robust to outliers in the column; needs a second saved vector (the fill value is
     no longer 0 after scaling), so the checkpoint and Step 6 carry one more array.
   - (b) **Zero in raw units before scaling**: simplest, but 0 is a real value for these columns (a std or a trend can
     be 0), so a missing cell would look like a measured "no spread".
   - (c) **Missing-indicator columns** (with any fill): keeps missingness visible to the NN; changes the NN input
     width and the feature manifest. Ruled its own row (owner 12:00 PM).
   - (d) **Refuse the NN on a non-finite feature** (selfplay's `value_constant` scaler does this): no NaN fit, but no
     NN either for such a window.
   - (e) **Drop rows with a non-finite feature from the NN only**: the NN trains on fewer rows than the trees; Step 6
     still needs a rule for such rows at predict.
   - (f) **Status quo (off)**: NaN fit, exit 3 / NN dropped from compare (round 1's measurement).
2. Is the warning rule (strictly above 0.5 of a fold's train or validation rows, per column, record and log only) the
   right shape for condition 3, and is 0.5 the right default?
3. Does the by-path F3 check (L5) meet the 1:05 PM ruling, or should it be the fd-based pattern?

## Proof and scratch locations

Proof and scratch, all under `~/s481a_work/` (outside the worktree; remove at landing: byte-check, `chmod -R u+w` on
the exact path, then `rm -rf`):
- `proof/` — lane clones `base_1..4`, `new_1..4`, `ex_base`, `ex_new`, `ex_ld`; `run_proof.py`, `both.txt`, `new.txt`,
  `pkg_for_proof.diff`, `run_extra.sh`, `run_extra2.sh`, `out_base/`, `out_new/` (logs, `results.json`, scratch),
  `extra*.log`. The clones hold their own local `main` (a throwaway clone's default branch, equal to origin main; no work on it).
- `meas/` (measurement runs, JSON, logs), `cpu_site/`, `mutants/` (`w/`, `w475/` farms and logs), `cost/` (two 232 MB
  synthetic files, read-cost logs), `base_r1/`, `base/` (BASE and BASE+round 1 trees from `git archive`), `logs/`,
  `idx/` (temporary git index files), `hunks.py`, `make_pkg.sh`, `make_final.sh`, `pkg_snapshot1.diff`, `r2_meta.diff`,
  one `tmp*` folder (the j6 behavioural check's file).
- `make_final.sh` writes `git write-tree` objects into the shared object store (loose objects, no ref).
- The proof clones' NEW content came from `pkg_for_proof.diff` (code and tests identical to the package; it lacked
  the git-ignored `.json`/`.log` result files of the drafts folders, which no suite reads).
- In the worktree: only the package files and this folder.

## For the owner

1. **Train-fold mean fill is built as ruled and goes to Beta with the question above.** With `--nn-nan-fill on`
   (default), the NN trains in every NaN/Infinity case measured (52 of 52 runs rc 0; 40 distinct finite validation
   predictions; not a constant). Off reproduces round 1 exactly. Nothing here measures hit rate; whether the filled
   NN's pools beat k/1000 is for walk-forward.
2. **One NEW-only red you should rule on:** `test_b136_step5_all_families_failed.py::test_j6` freezes
   `load_survivors_with_features` byte for byte at c832b4f (owner 12-12 09:38, "Selfplay keeps its zero-fill"). B150
   (ii) (ruling 10:34) must change that body to read a NaN token on the ijson path. The behavioural half of the gate
   still passes. Options: (a) amend j6 to freeze the body with the B150 fallback lines allowed (or to check behaviour
   only), as part of this package; (b) restructure so the loader body stays byte-identical (a caller-side retry with
   ijson hidden), a larger and less direct change. I recommend (a); I did not edit another item's gate.
3. **land_defaults goes red on the NN by design** (six gates, Suites): the default-on flag changes the NN child argv
   and adds the sidecar block. It needs an amendment that allows exactly `--nan-fill train_mean` and the
   `nn_nan_fill` key (and its non-vacuity gate fixed), in this package or as the land proof's step; your call. Not
   edited here.
4. **The warn fraction default 0.5 is my choice** (rule and reasons under "The warning rule"). Change it with
   `--nn-nan-fill-warn-fraction` or the registry default.
5. **F4 needs its new row** (your 1:05 PM ruling); not written here (`docs/TODO_CONSOLIDATED.md` is the lead's).
6. Two NN paths have no scaler at all (L3); a NaN there still gives NaN, as at BASE. They are off the default path.
7. F3 is checked by path, not on the opened fd (L5); question 3 for Beta.

## Stopped on

Nothing stopped. Every item of the brief was built and tested; the open points are rulings (For the owner 2-5).
