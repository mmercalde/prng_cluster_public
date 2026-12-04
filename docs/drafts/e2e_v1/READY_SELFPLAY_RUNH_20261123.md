# READY — first selfplay inner episode on run H, arms T and TN (2026-11-23)

**Status:**
- **First round (13:32–13:35):** arm TN's neural net FAILED fail-closed, and I stopped without retry as the task requires.
- **Update 14:05 (§8):** the lead decided the guard fix (`TASK_NN_SCALE_FIX.txt`, 13:50). Arm TN was re-run once with the fix as `arm_TN_scalefix`: the NN trained and passed NN-VERIFY. All four models have negative R². No hit rate, no verdict.
Nothing committed. Authority: owner go 13:26 (`~/distributed_prng_analysis/logs/e2e_session/OWNER_GO_vote_and_selfplay_20261123.txt`),
task `…/TASK_SELFPLAY_RUNH.txt`, device direction 08:19 (`…/OWNER_DIRECTION_ml_device_20261123.txt`). VM101 only.

## Prior record

**Searches run** (worktree `~/tfm_worktrees/selfplay-nn`, base `41ad509`; `/bin/grep -rIln -i`, so `.json` is included):
- Scope of every search: `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`,
  `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`.
- Patterns: `1e-12`, `Fix 3A-3`, `zero.scale`, `scaler_scale == 0`, `near-zero scale|tiny scale|near.constant`, plus
  `scale.*guard|clamp` in the TODO, LEADS and BACKLOG files.
- The task-NN searches are inherited: `READY_SELFPLAY_NN_20261123.md` "Prior record", S1–S6.

**Documents found that decide or record the subject:**
- Map §2.6 (`~/tfm_worktrees/e2e-map/docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md:307-345`):
  - the direct route and the first-episode plan;
  - blocker 3: target and features differ from Step 5, open, map Q4 unruled;
  - blocker 5 (Ch13 B14): episodes are identical.
- `docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md` §15.1 (`:3733-3747`): the A/B/C/D classes, and "36 of the 89 columns carry one value; the NN scaler maps each to exactly 0" (`:3746-3747`).
- `docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md:3837` (S10): a preflight for near-constant columns is requested, with no ruling; the owner decides.
- `docs/CHAPTER_14_AUDIT.md:296`: same subject as S10.
- `docs/CHAPTER_6_AUDIT.md:148`: NN StandardScaler, zero scale replaced with 1.0.
- `docs/TODO_CONSOLIDATED.md:117-118`: the NN in selfplay, status REVIEW.

**Labels:**

| Item | Label |
|---|---|
| The two-arm episode and its results | NEW (first run; owner go 13:26) |
| Features and target as built (91 keys incl. `score`, `confidence`; y = `holdout_hits`) | ALREADY RECORDED, map §2.6 blocker 3; unchanged here |
| 40 of the 91 inputs hold one value on this file | ALREADY RECORDED in kind (Ch14 §15.1 `:3746`); the count on run H is NEW |
| **The zero-scale guard differs between NN training and Step 6 inference** (`train_single_trial.py:490` `== 0` vs `prediction_generator.py:439` `< 1e-12`), measured to change NN predictions on run H | **NEW**. The Ch14 sentence "maps each to exactly 0" (`:3747`) does not hold for 9 columns here (§3) |
| `top_features_n` field and CLI flag (default 5 = old value) | NEW, built for this report (§5) |
| The per-worker RSS reading is contaminated (§4) | NEW (measurement limit) |

**Not searched:** host runtime state other than VM101 `nvidia-smi` and `/proc/meminfo`, ser8 archives, the private repository, project files outside the repository.

## 1. Null results first

- **No hit-rate evidence of any kind.** These are selfplay proxy metrics (R², fitness) for predicting `holdout_hits` on the label block, from 3-fold CV over the 12,156 Step 3 rows.
  - Nothing here measures pool hits against k/1000.
  - Nothing says any model is better, for TFM or otherwise.
- **Every model that trained has negative R²** (all three trees, both arms). Every fitness is negative. The episode's "best" is CatBoost at −0.0042, which only means least negative.
- **Arm TN's neural net failed.** `NN-VERIFY` stopped fold 0, and folds 1 and 2 never ran. The failure is real, not a test artefact: the net's inputs differ between training and the Step 6 inference path (§3). No NN metric from this run is valid.
- **The two arms do not compare as arms.** TN's trees are bit-identical to T's, and TN has no NN result. So TN answers no question T does not already answer.
- **The episode is identical to what a rerun would give.** Same file, empty policy, seed 42. This is map blocker 5 / Ch13 B14, still open.

## 2. Results per arm and per model

Both arms ran under the same declaration, with the run record written before the first run (`data/selfplay_runH/run_record.json`, sha `c87634cd…ea92`):
- input `~/tfm_worktrees/e2e-map/data/e2e_runH/step3_full/survivors_with_scores.json`, sha256 verified `37c8b146…7b187b`, read only;
- 12,156 rows, 91 features, y = `holdout_hits`;
- `KFold(3, shuffle, random_state=42)`, 100 estimators;
- the empty `baseline_empty` policy, with conditioning 12156 → 12156 rows;
- `--device-profile gpu`: LightGBM on CPU, XGBoost, CatBoost and the NN on `cuda:0`, each in subprocesses;
- `catboost_gpu_ram_part` 0.2, `gpu_fallback` fail;
- `n_jobs`: the config's 22 capped at the 8 cores present.

The fold arrays were checked equal across arms for every GPU fold, and the NN's fold 0 equals XGBoost's fold 0.

**Fitness terms.** Fitness = `max(0, R²−0.05) − 0.2·stability − 0.3·overfit` (`inner_episode_trainer.py:282-296`), where stability = `min(1, 10·fold_std)` and overfit = `max(0, (gap−1)·0.5)`. I recomputed every row from the recorded metrics and each matches the logged fitness.

| Arm | Model | Device | val R² | R² term | stability (fold_std) | overfit (gap) | fitness | val MAE | train time |
|---|---|---|---|---|---|---|---|---|---|
| T | lightgbm | cpu, 8 thr | −0.04254 | 0 | 0.0755 (0.00755) | 0.4046 (1.809) | −0.1365 | 6.11e-4 | 52.5 s |
| T | xgboost | cuda:0 | −0.02396 | 0 | 0.0368 (0.00368) | 0.1857 (1.371) | −0.0631 | 6.05e-4 | 8.0 s |
| T | catboost | cuda:0 | −0.00120 | 0 | 0.0137 (0.00137) | 0.0047 (1.009) | −0.0042 | 6.00e-4 | 11.6 s |
| TN | lightgbm | cpu, 8 thr | −0.04254 | 0 | 0.0755 | 0.4046 | −0.1365 | 6.11e-4 | **0.59 s** |
| TN | xgboost | cuda:0 | −0.02396 | 0 | 0.0368 | 0.1857 | −0.0631 | 6.05e-4 | 7.8 s |
| TN | catboost | cuda:0 | −0.00120 | 0 | 0.0137 | 0.0047 | −0.0042 | 6.00e-4 | 11.6 s |
| TN | neural_net | cuda:0 | **FAILED** at fold 0 (`NN-VERIFY`) | — | — | — | — | — | fold 0: 3.6 s |

- **TN's trees equal T's.** Every metric and the full 91-feature importance list are identical (`analysis.json`). Only the timings differ.
- **Target scale.** `holdout_hits` has mean 9.98e-4, std 7.48e-4 and 10 distinct values. The CatBoost prediction std is 1.8e-5, so its predictions are almost constant.
- **LightGBM took 52.5 s in T and 0.59 s in TN, with identical results.** The cause was not measured; it is not explained [UNVERIFIED]. Per-model wall-clock time from one run should not be read as a property of the model.
- **Telemetry** (`arm_*/telemetry/learning_health_latest.json`) gave two warnings, `LOW_THROUGHPUT` and `PREMATURE_CONVERGENCE` (policy entropy 0). Both are expected for one episode with an empty policy. Recorded, not judged.

**Resources** (`arm_*/time_v.txt`, `monitor.csv` sampled every 0.5 s, `status.txt`):

| Arm | Wall (whole process) | Peak RSS (largest process in the tree) | Card peak, whole card | Card peak per process (sampled) | Lowest MemAvailable |
|---|---|---|---|---|---|
| T | 81.1 s | 482,656 kB | 2,823 MiB | xgboost 294, catboost 2,556, sunshine 248 | 10,028 MB |
| TN | 31.9 s | 923,372 kB (the NN worker reported 894,756 kB) | 2,823 MiB | xgboost 326, catboost 2,556, NN 412, sunshine 248 | 10,109 MB |

- **Card checks.** Before each arm the card held only sunshine (`arm_*/card_before.txt`), and only sunshine afterwards (`card_after.txt`). I did not see another agent on the card.
- **Stop rules.** The 2 GB memory floor was never approached. The parent process never appeared on the card.

## 3. NN normalisation evidence from this run, and why the NN failed

The kept fold dir is `data/selfplay_runH/arm_TN/data/selfplay_subprocess_work/neural_net_147244_…_f0/`, holding `result.json`, `nn_fold.pth`, `fold_data.npz`, `preds.npz` and `worker_stderr.log`.

**What was applied, as designed:**
- **Input scaler.** `normalize_features=True` and `scaler_shape=[91]`, with `scaler_mean`/`scaler_scale` in the checkpoint. Stderr: "[CAT-B] Input normalization applied: 91 features, scale range [0.0000, 14595.6211]".
- **y-normalisation (S121).** `y_mean = 9.928347e-4` and `y_std = 7.470879e-4` are exactly `mean`/`std` of the training fold's y. Stderr: "[S121] Y normalization: mean=0.000993 std=0.000747 range=[-1.329, 4.597]".
- **Device.** cuda:0 (RTX 3080 Ti), 8 torch threads, full-batch mode. Early stopping took the best epoch, 16. The architecture was 256-128-64 with dropout 0.3.
- **Original-scale metrics from `train_single_trial`.** val MSE 8.83e-5, val MAE 9.36e-3 and **R² −156.0**, on a target whose std is 7.5e-4. Its validation predictions average 0.0104, about ten times the target mean.

**What failed.** The parent recomputes metrics from the checkpoint's predictions, which the worker makes the Step 6 way. It got val MSE 0.653 and R² −1.16e6; the predictions all sit near 0.809. These do not match the metrics above, so `NN-VERIFY` raised (`inner_episode_trainer.py:636-680`) and the NN result was dropped.

**Cause, reproduced offline** from the saved checkpoint and fold data, with nothing retrained:
- Nine class-C columns each hold one value on this input:
  - `global_marker_390_variance`, `global_marker_575_variance`, `global_marker_804_variance`;
  - `global_power_of_two_bias`;
  - `global_residue_1000_entropy`, `global_residue_125_entropy`, `global_residue_8_entropy`;
  - `global_suspicious_gap_percentage`;
  - `global_temporal_stability`.
- For each of them `X_train.std(axis=0)` (`train_single_trial.py:488`) returns float rounding residue, **1.4e-15 to 2.1e-13**, not 0.
- **Training** (`train_single_trial.py:490`) replaces only `scale == 0`. These nine columns are therefore divided by the residue. The net trained on them as constant inputs between **−4,330 and +345,000**.
- **Step 6 inference** (`prediction_generator.py:438-443`) clamps `scale < 1e-12` to 1.0. My worker copies it (`selfplay_fold_worker.py:136`). The same nine columns arrive as **0**.
- Applying each guard to the checkpoint reproduces both sets of numbers:

  | Guard applied | val MSE | MAE | R² | Reproduces |
  |---|---|---|---|---|
  | `== 0` | 8.826e-5 | 9.365e-3 | −156.05 | `train_single_trial`'s own figures |
  | `< 1e-12` | 0.6530 | 0.808 | −1.16e6 | the parent's figures |

- The other 31 constant columns have std exactly 0 and are handled the same way on both paths.

**What this shows:**
- **The fail-closed check caught a real fault.** On this input, the inputs a trained NN sees at Step 6 differ from those it saw in training.
- The Ch14 statement that the scaler maps every constant column to 0 (`:3746-3747`) is false for these nine columns on run H.
- **The same pair of code paths is Step 5 → Step 6** (`train_single_trial.py` trains Step 5's NN). This applies wherever Step 5's NN is trained on this kind of input and scored by Step 6. That is from reading the code; I did not run or open any Step 5 or Step 6 artefact. The vote's learned ranking is CatBoost, so the vote does not use an NN.

**What this does not show:**
- Whether the NN would do well or badly with the guards made consistent. `train_single_trial`'s own R² of −156 comes from training on those huge constant inputs. I cannot separate how much of it is due to them without a new run, so the share is [UNVERIFIED].

## 4. Top 15 features per model

These are mean importance over the 3 folds, in each library's own units, so the numbers are not comparable across models:
- LightGBM: split counts;
- XGBoost: `feature_importances_`;
- CatBoost: PredictionValuesChange.

Class is from Ch14 §15.1 (`:3733-3747`). "n" is the number of distinct values on this input. The NN has no importance: it failed, and the trainer collects no NN importance in any case. The 91-entry lists are in `arm_*/episode_record.json`, and are identical in T and TN.

| # | lightgbm | cls | n | xgboost | cls | n | catboost | cls | n |
|---|---|---|---|---|---|---|---|---|---|
| 1 | batt_ac_lag_08 (103.3) | A | 12156 | batt_ac_sig_lag_count (.0270) | A | 5 | expected_digit_match_count (16.74) | A | 618 |
| 2 | batt_ac_lag_04 (97.7) | A | 12156 | residual_std (.0269) | A | 11756 | batt_bf_popcount_bias (7.46) | A | 997 |
| 3 | batt_ac_lag_07 (95.0) | A | 12156 | batt_fft_spectral_conc (.0258) | A | 12156 | batt_cs_mean_excursion (7.41) | A | 12156 |
| 4 | batt_ac_lag_06 (94.3) | A | 12156 | residual_abs_mean (.0254) | A | 11379 | temporal_stability_mean (6.12) | A | 7 |
| 5 | batt_bf_hamming_mean (92.0) | A | 997 | pred_std (.0254) | A | 11496 | residue_125_kl_divergence (4.84) | A | 12131 |
| 6 | batt_ac_decay_rate (92.0) | A | 12156 | batt_fft_diff_peak (.0250) | A | 12156 | batt_ac_lag_02 (4.55) | A | 12156 |
| 7 | batt_ac_lag_02 (91.7) | A | 12156 | batt_fft_peak_mag (.0249) | A | 12156 | pred_mean (4.54) | A | 11556 |
| 8 | batt_ac_lag_05 (90.0) | A | 12156 | expected_digit_match_count (.0242) | A | 618 | hundreds_digit_agreement (4.46) | A | 238 |
| 9 | batt_ac_lag_09 (89.3) | A | 12156 | residue_8_coherence (.0241) | A | 6461 | batt_bf_hamming_mean (2.96) | A | 997 |
| 10 | batt_ac_lag_03 (88.3) | A | 12156 | batt_cs_zero_crossings (.0235) | A | 376 | batt_ac_sig_lag_count (2.96) | A | 5 |
| 11 | batt_ac_lag_01 (88.0) | A | 12156 | lane_consistency (.0235) | A | 430 | residual_std (2.76) | A | 11756 |
| 12 | batt_cs_zero_crossings (88.0) | A | 376 | batt_cs_max_excursion (.0234) | A | 12156 | residue_1000_coherence (2.73) | A | 11325 |
| 13 | ones_digit_agreement (87.7) | A | 235 | batt_ac_lag_07 (.0232) | A | 12156 | batt_ac_lag_09 (2.62) | A | 12156 |
| 14 | lane_agreement_125 (87.3) | A | 78 | batt_fft_diff_conc (.0231) | A | 12156 | residue_1000_kl_divergence (2.55) | A | 12095 |
| 15 | pred_std (85.0) | A | 11496 | tens_digit_agreement (.0229) | A | 233 | residual_max_abs (2.44) | A | 27 |

- **All 45 entries are class A.** No B, C or D column and neither flagged input appears in any top 15. `score` and `confidence` are inputs here (they are not among Step 5's 89, §15.1 `:3735`). `confidence` is constant on this file. `score` varies, but its importance is 0.0 in all three models (ranks 64, 64 and 62 of 91).
- **Non-zero importance:** LightGBM 46 of 91 features, XGBoost 45, CatBoost 43.
- **The 40 one-value inputs on this file, by class:**
  - all 17 of class C;
  - all 13 of class B;
  - all 6 of class D;
  - `confidence`;
  - 3 of class A: `pred_max`, `pred_min`, `temporal_stability_min`.

  Ch14 counts 36 constant columns among Step 5's 89. The count here is 40 because this run's 91 inputs include `confidence` and three class-A columns are also constant on this file.
- With R² below 0 for every model, these rankings describe what each library split on. They are not evidence that any feature carries signal.

## 5. What was built for this task, with anchors

- **`top_features_n`.** Before, the trainer recorded only the top 5 features (hard-coded `[:5]`). This task needs 15, so I made it a declared field, default 5, which leaves output unchanged:
  - `inner_episode_trainer.py:176`, validated `:190-191`, used `:873`;
  - CLI `--top-features-n` `:1266`, `:1300-1301`;
  - `SelfplayConfig` `selfplay_orchestrator.py:211`, pass-through `:810`.

  This run used 91, so nothing is cut.
- **CPU self-test re-run after the edit** (`logs/e2e_selfplay_nn/selftest_cpu_runh_prep.log`, summary `data/selfplay_nn_selftest/run_20261123_132846/summary.json`):
  - 9/9 gates pass, including G-TREE-IDENTITY against `git show HEAD:`;
  - 19/19 mutant checks killed;
  - wall 100.8 s, peak RSS 594,244 kB;
  - multi-core (`--parallel 3`), CUDA hidden.
- **Runner** `data/selfplay_runH/run_arm.sh` (sha `1d791731…3f21`):
  - checks the input sha, the card (only sunshine) and MemAvailable ≥ 2048 MB;
  - runs under `setsid /usr/bin/time -v` and records the PID;
  - samples the card and memory every 0.5 s;
  - kills the process group if memory falls below the floor;
  - never retries.
- **Analysis** `data/selfplay_runH/analysis.json` (sha `c39c7c7d…5faa9`). The script was in the scratchpad and was run with `python -I`.
- **Wrapper bug before the first launch.** The first launch of T died while sourcing the venv: `set -u` and an unset `LD_LIBRARY_PATH` (`activate:70`). The orchestrator never started.
  - The failed attempt is kept in `data/selfplay_runH/failed_prelaunch_T_133223/`.
  - The fix is recorded in `run_record_amendment_1.json` (sha `ccc7bc79…b97c`), and no setting changed.
  - I treated it as a fix to my own wrapper before any episode ran, not as an episode retry. If you read the stop rule otherwise, this is the one place I went on.
- Other evidence sha256: `arm_T/episode_record.json` `ae3ff557…2db9`; `arm_TN/episode_record.json` `aa3998ca…ce51`; `arm_T/orchestrator.log` `507b6ec4…0207`; `arm_TN/orchestrator.log` `2ece7643…8102`.
- `data/selfplay_runH/` is 113 MB, because the fold artefacts are kept. `data/` holds no `.py` files.

## 6. TODO list

- **TODO-E2E-NN-10: zero-scale guards differ**
  - Anchors: `train_single_trial.py:490` (`== 0`), `prediction_generator.py:439` (`< 1e-12`), `selfplay_fold_worker.py:136` (copies Step 6).
  - Not fixed: `train_single_trial.py` is Step 5's file.
  - A flag-selectable option would be a declared `scale_guard_eps` used on both sides, with the current behaviour as the default. This needs the owner and Beta.
- **TODO-E2E-NN-11: self-test gap.** G-ZERO-SCALE covers only exact-zero columns. Its fixtures have no constant column with float-residue std, which is the case that failed here.
- **TODO-E2E-NN-12: per-worker RSS is contaminated.** `selfplay_fold_worker.py:213` uses `ru_maxrss`. Linux keeps the parent's high-water mark across fork and exec, so XGBoost and CatBoost workers report the parent's 482,656 kB. Per-worker RSS is an upper bound; the arm-level `/usr/bin/time` figure stands.
- **TODO-E2E-NN-13: card peaks are sampled every 0.5 s.** Short folds can be missed: arm T's monitor saw 2 of 3 CatBoost workers.
- **TODO-E2E-NN-14: stale print.** `selfplay_orchestrator.py:603` says "Running inner episode (CPU ML)" under the gpu profile. The wording is unchanged.
- **Carried forward:** TODO-E2E-NN-1 to NN-9, from `READY_SELFPLAY_NN_20261123.md` §4.

## 7. Open questions (owner)

1. **The guard mismatch, which also affects Step 5 → Step 6 for any NN.** Options:
   - make the guard one declared threshold on both sides;
   - drop one-value columns before the scaler;
   - leave it as it is and keep it recorded.

   No retry of arm TN until you rule. A rerun of TN after a fix would need a new go.
2. **Should a declared `neural_net` failure fail the whole episode** (Beta draft Q8)? Here the episode went on and picked CatBoost.
3. **Map Q4 is still unruled.** Should a later episode use Step 5's 89 columns and `holdout_quality`? Every result above uses the as-built 91 columns, including `score` and `confidence`, with `holdout_hits`.
4. **Should the Beta review draft** (`docs/exchange/to_beta/X-SELFPLAY-NN_R1_…`, not sent) **gain a question on the guard mismatch** before it goes?

## 8. Update 2026-11-23 14:05: guard fix, Step 5 checkpoint facts, arm TN re-run

**Authority:**
- `~/distributed_prng_analysis/logs/e2e_session/TASK_NN_SCALE_FIX.txt` (lead decision 13:50, on §7 question 1);
- the owner direction of 08:14;
- the owner ruling of 10:40;
- the owner go of 13:26 for the episode.

The build and the tests are in `READY_SELFPLAY_NN_20261123.md` §7: 13/13 gates pass and 30/30 mutant checks are killed. The Prior record above covers this update. The fix is NEW, decided by the lead; Ch14 S10 (`:3837`) is the record for the near-constant question, and that rule stays OFF.

### 8.1 Null results first

- **No hit-rate evidence, again.** These are selfplay proxy metrics for `holdout_hits` on the label block.
- **All four models in the re-run have negative R².**
- **The NN's fitness, −0.0016, is the least negative of the four, so the episode names it "best".** That ranking comes from the penalty terms: the NN's R² of −0.0023 is below CatBoost's −0.0012. Neither number says either model is better for TFM.
- **The NN predicts almost a constant.** Its prediction std is 1.3e-5 against a target std of 7.5e-4.
- **Early stopping kept epoch 1, 1 and 4** across the three folds.

### 8.2 Re-run of arm TN (`data/selfplay_runH/arm_TN_scalefix/`)

**Declaration.** `run_record_amendment_2.json` (sha `433535f2…26a5`) was written before the run. The declaration is the same as arm TN except for the explicit `--nn-options '{"scale_guard": "value_constant"}'`, which equals the new default.

**Before the run:**
- the input sha was re-checked;
- the card held only sunshine (`card_before.txt`);
- MemAvailable was 11,151 MB.

**Run.** It ran 14:01:48–14:02:29 with rc 0, and there was no retry.

| Model | Device | val R² | stability (fold_std) | overfit (gap) | fitness | val MAE | train time |
|---|---|---|---|---|---|---|---|
| lightgbm | cpu, 8 thr | −0.04254 | 0.0755 (0.00755) | 0.4046 (1.809) | −0.1365 | 6.11e-4 | 0.44 s |
| xgboost | cuda:0 | −0.02396 | 0.0368 (0.00368) | 0.1857 (1.371) | −0.0631 | 6.05e-4 | 7.8 s |
| catboost | cuda:0 | −0.00120 | 0.0137 (0.00137) | 0.0047 (1.009) | −0.0042 | 6.00e-4 | 11.5 s |
| neural_net | cuda:0 | −0.00226 | 0.0068 (0.00068) | 0.0007 (1.0015) | −0.0016 | 6.02e-4 | 12.8 s |

- The R² term is 0 for every model.
- I recomputed every fitness from the recorded terms and each matches the logged value.
- **The three trees are identical to arm T** in every metric and in the full importance list.
- **The NN has no importance list.** The trainer collects no NN importance (TODO-E2E-NN-2), so the §4 top-15 table is unchanged and has no NN column.

**Resources:**
- wall 40.0 s;
- peak RSS 922,088 kB, largest process in the tree;
- card peak 2,821 MiB on the whole card;
- per process, sampled: catboost 2,554 MiB, NN 412 MiB, xgboost 292 MiB, sunshine 248 MiB;
- lowest MemAvailable 9,881 MB.

Afterwards the card held only sunshine (`card_after.txt`).

**NN normalisation evidence, per fold** (`episode_record.json` `model_details.folds`; the fold dirs are kept):

| Fold | y_mean / y_std recorded (= training fold's) | Constant by value | Scale guard | Inputs identical to Step 6 | Step 6 clamp fired | tst R² = parent R² | best epoch |
|---|---|---|---|---|---|---|---|
| 0 | 9.9283e-4 / 7.4709e-4 | 40 | value_constant | yes | 0 | −0.003125 = −0.003125 | 1 |
| 1 | 9.9065e-4 / 7.4244e-4 | 40 | value_constant | yes | 0 | −0.002202 = −0.002202 | 1 |
| 2 | 1.01161e-3 / 7.5421e-4 | 40 | value_constant | yes | 0 | −0.001467 = −0.001467 | 4 |

- **What was applied.** The input scaler is fitted on each training fold, and the y-normalisation equals each training fold's mean and std. Metrics are on the original scale, and `train_single_trial`'s own metrics equal the parent's recomputation.
- **What the net was fed.** Its training input bytes equal what Step 6's arithmetic makes from the checkpoint, for every train and validation row.
- **All 40 one-value columns of this file map to exactly 0.** Of these, 17 have a float32 std of exactly 0, and the other 23 are caught only by the value rule.

Evidence: `analysis_v2.json` (sha `89bab072…62d8`), `arm_TN_scalefix/episode_record.json` (sha `95006ed4…b866`), `arm_TN_scalefix/orchestrator.log` (sha `5af3fcfe…c2a1`).

### 8.3 Step 5's neural net checkpoint from this morning: facts only (read only, nothing run)

**Files:**
- `~/tfm_worktrees/e2e-map/data/e2e_runH/step45/neural_net/models/reinforcement/best_model.pth` (sha `62e2d15f…c5ad`), with its sidecar `best_model.meta.json`;
- the sidecar names the source file, the same Step 3 output (sha `37c8b146…`);
- 89 features (`score` and `confidence` excluded) and target `holdout_quality`.

**Checkpoint contents.** `normalize_features` is True. The scaler is float32 with shape (89,). It records `y_mean` 0.237096 and `y_std` 0.001882, and best epoch 3. It has no `scale_guard` key, as it predates the fix.

**Arithmetic used for the table.** Step 5 builds X as float32 (`meta_prediction_optimizer_anti_overfit.py:662`, `:688`), so its legacy scaler ran in float32:
- **fed in training** = `(float32(v) − mean) / scale`;
- **Step 6 feeds** = the same, after its `< 1e-12` clamp (`prediction_generator.py:439`, `:809`, `:818`).

**On the whole file, 39 of the 89 columns hold one value.** Full table: `data/selfplay_runH/step5_ckpt_onevalue_columns.txt` and `.json` (sha `2380158b…0c29`).

| Group | n | Stored scale | Fed in training | Step 6 feeds |
|---|---|---|---|---|
| Float32 std exactly 0, so the guard stored 1.0 | 17 | 1.0 | 0 | 0 |
| Float32 mean off the value, float32 std residue | 22 | 7.4e-8 … 84.25 | ±1.0000 (0.99995 … 1.00005 in magnitude) | the same as training |

- **The 17:** `best_offset`, `global_frequency_bias_ratio`, `global_high_variance_count`, `global_regime_age`, `global_regime_change_detected`, `global_reseed_probability`, `pred_max`, `pred_min`, `skip_entropy`, `skip_max`, `skip_mean`, `skip_min`, `skip_range`, `skip_std`, `survivor_velocity`, `temporal_stability_min`, `velocity_acceleration`.
- **The 22:** `actual_mean`, `actual_std`, `bidirectional_count`, `bidirectional_selectivity`, `forward_count`, `forward_only_count`, `intersection_count`, `intersection_ratio`, `intersection_weight`, `reverse_count`, `reverse_only_count`, `survivor_overlap_ratio`, `total_predictions`, and the nine `global_*` columns of §3.
- **Example.** `forward_count` holds 2368585, but its stored mean is 2368592.75 and its scale 7.75, so it is fed −1.0. `bidirectional_count` holds 12156; stored mean 12157.16, scale 1.162, fed −0.99998.

**What the facts show:**
- **Step 5 to Step 6 agree on all 39 columns.** Step 6's clamp fires on none of them. The train/inference mismatch found in selfplay does not occur in this Step 5 checkpoint, because Step 5 and Step 6 both use float32 here.
- **22 one-value columns enter this net as ±1, not 0.** Ch14's "maps each to exactly 0" (`:3746-3747`) does not hold for them.
- This checkpoint was trained before the fix. Under `value_constant` all 39 would be fed 0.

No verdict on what this does to that net's rankings or hit rate.

### 8.4 Status of §7 questions

- **Q1 (the guard): decided by the lead and built.** The old rule stays selectable (`scale_guard=legacy_zero_std`). Step 5's CLI does not expose it (TODO-E2E-NN-15).
- **Q2–Q4 stand.**
- **Q4 done:** the Beta draft gained Q9 on the guard, and it is still not sent.
- **New question 5.** Step 5's next NN will train under `value_constant`. That changes which inputs 22 one-value columns present (0 instead of ±1) and, slightly, the scales of the other columns (TODO-E2E-NN-16). Should a Step 5 retrain be run before the vote uses any NN, or is CatBoost the only learned ranking in play?
