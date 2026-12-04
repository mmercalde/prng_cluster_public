# READY — what moves Step 5 training on block 0 (TASK_LEARN_WHAT_MOVES_20261124)

DEVELOPMENT. Walk-forward block 0 = draws [3808, 4402), 594 draws. This block has now been looked at many times. Everything below is a map of what moves block 0's numbers. It is **not a pick of a winner**, and there is **no verdict on TFM or on any model**. Anything that looks good or bad is a lead for the walk-forward to test on other blocks. A p-value or z here closes nothing. Window c14l, worktree `ch14-learn`. CPU only, no card. Nothing written into e2e-map, no pipeline script changed, nothing committed or pushed.

## Plain summary

**The run-to-run noise is as big as the chance noise, and nothing tried here moves the hits clearly beyond it.**

- **How big the noise is.**
  - **Split seed:** retraining LightGBM with nothing changed except the 80/20 split, which is the one input production leaves unseeded, gives pool-300 hits from **138 to 174** over 9 splits. The SD is **13.1 hits**; the chance SD is 10.7. The mean is **154.2**, which equals the k/1000 expectation of 153.9. The mean rank is 500.2 (SD 10.5), against 500.5 expected.
  - **Pools 20 and 100:** the SDs are 2.8 and 5.1 hits.
  - **Split fixed, other seeds changed:** changing only the model seed or only the Optuna seed still moves pool-300 hits by an SD of 4.4–5.6.
  - **XGBoost on CPU:** 5 splits give an SD of 7.4 and a mean of 162.6.
  - **The recorded runs:** the LightGBM 167 that block 0 recorded is split seed 42 landing one SD high. The `01_sieve_on` changes (5 to 18 hits, one run each) are 0.4–1.4 noise SDs.
- **What does not move it at all:**
  - **The 37 constant columns.** Removing them gives tree models bit-identical scores on every split. A tree cannot split on a constant.
  - **The training-set size.** A 10 % or 40 % test holdout instead of 20 % leaves pool-300 within 0.1 SD of the floor.
- **What moves which survivors are chosen a lot, but not the hits.**
  - **Target and label variants pick almost entirely different survivors.** Training on hits instead of `holdout_quality`, the three ranker objectives, and every label window keep only 5–14 of the base's top 300 survivors. Their hits still stay within about 1.2 noise SDs of the floor, all on the low side (−0.1 to −1.3 SD at pool 300).
  - **The feature groups pick different survivors too.** Without `seed_history`, 55 of 300 are kept; without `battery`, 127. The changes are within about 0.5 SD at pool 300: +6.8 and −5.6 hits.
  - **The sieve columns move it little.** Adding the two per-seed sieve columns keeps 250 of 300 survivors. Pool-300 hits move by −1.4 (−0.1 SD).
- **What moves it a little, and by more than the rest:**
  - **Model capacity.** Fewer Optuna trials (5 instead of 20) gave +16.4 hits at pool 300 (+1.3 SD, z +1.9, 3 runs). Capping depth at 4 gave +7.8 (+0.6 SD). Both keep about 175 of 300 survivors. 50 trials gave +4.8.
  - **Two label windows.** The last 900 and last 1,200 label draws gave −15 and −17 hits at pool 300, and −7.6 and −7.2 at pool 100 (z about −2 at pool 100 and on mean rank, 3 runs each). The two windows share 900 draws, so they are not two findings.
  - **How to read these.** Of about 84 comparisons in table B, 6 reach |z| ≥ 2; about 4 would be expected by chance alone, and the comparisons are dependent. These are **open leads to test on other blocks**, not effects.
- **Answer to the owner's question.** On block 0, **the single biggest mover of the training result is which 80 % of survivors the split puts in training.** It is not the target, the features, the label window, the training size or the capacity. Every deliberate change tried here lands inside the spread that re-drawing the split gives. Until the split, model and Optuna seeds are fixed and recorded, or replicated, one run per variant cannot show what a variant does.
- **Checks that hold.**
  - The harness reproduces the recorded block-0 LightGBM model bit for bit, and 167 hits.
  - Retraining with the sieve columns at split 42 gives 160, the same as the `01_sieve_on` run.
  - Step 3's `holdout_hits` equals the Step 6 vote's hit count on all 12,156 rows (skip is 0 for every survivor).
- **Not done.**
  - **Neural net:** not retrained. 30 min per run on the card; CPU is too slow.
  - **CatBoost:** one CPU run only, no floor.
  - **Two LightGBM floor runs stopped by the lead:** split 1, and a repeat of split 42 at a different thread count. Each was at trial 11 of 20; results not used (§2).

## Prior record

**Searches run** (scope: `~/distributed_prng_analysis/docs`, read-only):
- `/bin/grep -rl -i "<pattern>"` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`. Patterns: `noise floor`, `run-to-run`, `split seed\|split_seed`, `TODO-E2E-21`, `unseeded`, `TPESampler(seed`, `random_state=42`, `label window`, `test-holdout\|test_holdout`.
- The same patterns over `ch14-learn/docs/drafts/` and `e2e-map/docs/drafts/loop_v1/`.

**Documents found that already record the subject:**
- **Unseeded 80/20 split:** `docs/CHAPTER_6_AUDIT.md:140` ("unseeded 80/20 split (`mpo:1509-1519`)"). The shim's docstring records TODO-E2E-21, seeding the split in the module (`e2e-map/scripts/diagnostics/e2e_step5_shim.py` §1).
- **TPE seed 42 and KFold `random_state=42`:** `docs/CHAPTER_6_AUDIT.md:143-144`.
- **Run-to-run noise:** `docs/drafts/ch14_v1/PLAN_CH14_LEARNING_LOOP.md` §4 item 6. It says Step 5 is not deterministic and calls for fixing seeds in the run record, or running R replicates per window.
- **`holdout_hits` as the target:** switched off by ruling S1 (`docs/CHAPTER_6_AUDIT.md` §5 S1). The owner answered Q1 "Yes train on hits" on 2026-11-24, and the `02_target_hits` run carries it. This note only measures it.
- **Ranker objectives:** `e2e-map/scripts/diagnostics/e2e_step5_ranker.py` (TASK_LOOP_ADDENDUM_2).
- **Earlier why-report:** `READY_WHY_BLOCK0_20261124.md` (target Spearman −0.002, Poisson-like labels).

**Labels for the items this note raises:**

| Item | Label |
|---|---|
| Step 5 is not deterministic run to run | ALREADY RECORDED (plan §4.6, Chapter 6 audit :140). The size measured on block 0 is NEW |
| Split seed is unseeded | ALREADY RECORDED (Chapter 6 audit :140; TODO-E2E-21) |
| TPE seed and model seeds fixed at 42 | ALREADY RECORDED (Chapter 6 audit :143-144). Their effect on hits is NEW |
| Constant columns don't change tree models | NEW as a measurement (expected from how trees split) |
| XGBoost and CatBoost give different results on CPU and GPU | NEW |
| Two OpenMP processes per core pair slow LightGBM about 100× (harness fact, §2) | NEW |
| `holdout_hits` equals the Step 6 vote hit count (skip 0) | NEW check |
| Label-window and capacity observations | NEW, open leads (§5) |
| Anything that changes a ruling | none |

**Not searched:** the host, ser8 archives, the private repository, project files that are not in the repository.

## 1. What was run, and the cost

- **Harness:** `data/ch14_learn/what_moves/`.
  - `wm_step5.py` (`7f5f7e2e…`) runs the production Step 5 CLI unchanged: `meta_prediction_optimizer_anti_overfit.py` (`16cd3ae5…`, identical in e2e-map and here) through the e2e shim (`e2e_step5_shim.py` `75288805…`, pinned).
  - **Only when asked**, it patches three things in-process:
    - the TPE seed (`--tpe-seed`; hard-coded 42 at `mpo:1794`);
    - the model seed (`--model-seed`; 42 at `:1011/:1053/:1110`, set before every fit, with the fits counted);
    - the depth upper bound (`--depth-max`; the search space at `:2499/:2508/:2517`).

    Everything else is a setting: `--target-field`, `--exclude-feature-groups`, `--exclude-features`, `--trials`, `--test-holdout`, `--survivors`. All runs use `--device cpu`, `--trials 20 --k-folds 20 --enable-diagnostics` unless varied, and `S88_FORCE_LGBM_CPU=1` as in the base run.
  - `wm_ranker.py` (`ac74f258…`) runs the built ranker arm unchanged, with labels [2001, 3808), 200 negatives per group, `--workers 1`.
  - `wm_labelvotes.py` (`6a89af0e…`) builds Step 6's vote on [1308, 3808) and the label-window target files.
- **Scoring with no new votes.** `wm_score.py` (`a8559034…`) takes each retrained model's prediction on all 12,156 Step 3 survivors. It ranks with Step 6's rule (`argsort(scores)[::-1]`) and builds nested pools from the saved block-0 vote matrix (`why_block0/rebuild/votes_block0.npz`, `3fc2150b…`). A hit is the outcome being in the pool; mean rank follows TABLE.md's rule at depth 300. Outcomes come from the grader's `per_draw.jsonl` (`block0_outcomes.json`, `3d7a444a…`).
- **Self-check:** on the four frozen block-0 models, the scorer gives the graded TABLE.md numbers exactly: 150/167/166/164 at pool 300, ranks 503.6/491.1/490.6/491.3, NN 13/59 at pools 20/100 (`wm_score_selfcheck.txt`).
- **Reproduction:**
  - **Base:** the LightGBM retrain at split 42 has scores identical to the frozen block-0 model (max abs difference 0.0) and the same 13/58/167 and 491.14 (`runs/lgb_base_s42`). Same first permutation `bb7f87a2…` as the run.
  - **Sieve columns:** the retrain at split 42 gives 160, the same as `01_sieve_on`.
- **Cost per variant**, on 2 cores, wall clock including scoring (scoring itself takes seconds):

  | Run type | Wall clock |
  |---|---|
  | LightGBM regressor, 20 trials | about 3.5–4 min |
  | LightGBM, 5 trials | 1 min |
  | LightGBM, 50 trials | 7.4 min |
  | Ranker | 1.1–2 min |
  | XGBoost CPU | about 23 min |
  | CatBoost CPU | 33 min |
  | Label votes on [1308, 3808), once | 36 s |
- **Counts and outputs:**
  - **Runs:** 95 queued runs finished (all exit 0), plus the hand-run base.
  - **Disk:** `runs/` 2.0 GB (models and Optuna databases), `labelwin/` 571 MB.
  - **Leak rule:** every label is a draw before 3808. Block 0 is used only to score.

## 2. Stopped by the lead, and a harness fact

- **Stopped runs.** `lgb_t1_split42` (PID 75783, a repeat of split 42 with `OMP_NUM_THREADS=1`) and `lgb_split1` (PID 89642, split seed 1) were stopped by the lead at 16:50. Both were incomplete at trial 11 of 20 (10 finished). Their results are not used.
  - Their 10 finished trial values for split 42 equal the base run's, so far as they went.
  - Split seed 1 therefore has no base run. Variant runs on split 1 count in the variant means but have no same-split base.
- **Why they were slow.** Each LightGBM process ran 2 OpenMP threads whatever `OMP_NUM_THREADS` said, and both were pinned to cores 6–7. Four spinning threads on 2 cores made each trial take about 15 minutes instead of 5 seconds.
  - The values were unchanged, and a single-process benchmark at 1 thread was normal (2.0 s, `lgb_thread_bench.py`).
  - Later batches gave each process its own core pair (0,1 / 2,3 / 4,5) and ran normally.

## 3. A. Noise floor (nothing changed but one random input)

| Family | What varies | Runs | Pool 20 mean (SD) | Pool 100 mean (SD) | Pool 300 mean (SD) | Mean rank mean (SD) | Pool 300 range |
|---|---|---|---|---|---|---|---|
| LightGBM | **split seed** (unseeded in production; 42, 2–9) | 9 | 10.6 (2.8) | 55.9 (5.1) | **154.2 (13.1)** | 500.2 (10.5) | 138–174 |
| LightGBM | model seed (split 42; 42, 1–5) | 6 | 12.8 (1.9) | 56.2 (2.3) | 159.8 (4.4) | 496.7 (3.5) | 155–167 |
| LightGBM | Optuna TPE seed (split 42; 42, 1–5) | 6 | 14.5 (1.2) | 58.7 (4.0) | 158.7 (5.6) | 496.5 (4.2) | 152–167 |
| XGBoost (CPU) | split seed (42, 1–4) | 5 | 10.0 (3.5) | 58.4 (8.4) | 162.6 (7.4) | 494.1 (6.9) | 153–170 |
| CatBoost (CPU) | split 42 only | 1 | 6 | 51 | 158 | 499.1 | — |

**Background for reading this:** chance gives 153.9 expected hits at pool 300 (SD 10.7), 56.5 at pool 100 (7.2) and 11.8 at pool 20 (3.4). The SDs are binomial with the pools' distinct counts measured and the draws assumed independent and uniform.

**Which seeds exist per family.**
- **Split** (`np.random.permutation`, `mpo:1531`): unseeded in the module, seeded by the shim. It is the same for all families.
- **KFold:** fixed at 42 for all families. Not varied here.
- **TPE:** fixed at 42 for all families.
- **Model seeds** (all 42): `random_state` for LightGBM and XGBoost, `random_seed` for CatBoost.
- **LightGBM note:** `subsample` has no effect without `subsample_freq`, so its model seed acts through `colsample_bytree` only.
- **Neural net:** its seeds live in the child `train_single_trial.py`. Not varied, not run.

**Survivor overlap.** Different splits share on average 97 of their top 300 survivors. Model-seed runs share 199–276 with the base, Optuna-seed runs 158–211.

**Device effect.** The frozen block-0 models were trained on the card, my retrains on CPU at the same split 42:
- XGBoost: 166 on the card, 170 on CPU;
- CatBoost: 150 on the card, 158 on CPU.

LightGBM was CPU in both and matches exactly. So the device is itself a change for XGBoost and CatBoost.

## 4. B. One change at a time (LightGBM), against the split-seed floor

Each variant ran on split seeds 42, 1, 2, 3, 4 (B1–B2) or 42, 1, 2 (B3–B5); the rankers ran on ranker seeds 42, 1, 2.

How to read the table:
- **Δ** = the variant's mean minus the floor mean.
- **SD units** = Δ divided by the floor SD.
- **z** = Δ / (SD·√(1/n + 1/9)). This treats runs as independent, which is right when the top-300 overlap is small. Runs with high overlap are positively dependent, so their z is conservative.
- **Overlap** = the mean top-300 survivors shared with the same-split base. Split 1 has no base, so its runs are left out of this column.
- Paired differences are in `what_moves_floor_and_paired.md`.

| Variant | Runs | Pool 20 | Pool 100 | Pool 300 | Mean rank | Δ pool 20 (SD units, z) | Δ pool 100 | Δ pool 300 | Δ rank | Overlap |
|---|---|---|---|---|---|---|---|---|---|---|
| **floor** (base, splits 42, 2–9) | 9 | 10.6 (SD 2.8) | 55.9 (SD 5.1) | 154.2 (SD 13.1) | 500.2 (SD 10.5) | — | — | — | — | 97 (pairwise) |
| **B1 target** | | | | | | | | | | |
| `holdout_hits` (shim `--target-field`) | 5 | 9.4 | 53.4 | 149.6 | 504.2 | −1.2 (−0.41, z −0.7) | −2.5 (−0.49, z −0.9) | −4.6 (−0.35, z −0.6) | +4.0 (+0.38, z +0.7) | 5 |
| ranker `lgbm_lambdarank` | 3 | 11.3 | 50.7 | 143.3 | 509.5 | +0.8 (+0.27, z +0.4) | −5.2 (−1.03, z −1.5) | −10.9 (−0.83, z −1.2) | +9.4 (+0.89, z +1.3) | 8 |
| ranker `xgb_rank_ndcg` | 3 | 8.0 | 55.7 | 147.0 | 506.5 | −2.6 (−0.90, z −1.4) | −0.2 (−0.04, z −0.1) | −7.2 (−0.55, z −0.8) | +6.3 (+0.60, z +0.9) | 8 |
| ranker `xgb_rank_pairwise` | 3 | 11.0 | 55.3 | 152.7 | 502.2 | +0.4 (+0.16, z +0.2) | −0.6 (−0.11, z −0.2) | −1.6 (−0.12, z −0.2) | +2.0 (+0.19, z +0.3) | 9 |
| ranker `catboost_yetirank` | 1 | 10.0 | 56.0 | 139.0 | 510.6 | −0.6 (−0.20, z −0.2) | +0.1 (+0.02, z +0.0) | −15.2 (−1.16, z −1.1) | +10.4 (+0.99, z +0.9) | 14 |
| **B2 features** | | | | | | | | | | |
| without `seed_history` | 5 | 11.0 | 59.4 | 161.0 | 494.8 | +0.4 (+0.16, z +0.3) | +3.5 (+0.69, z +1.2) | +6.8 (+0.52, z +0.9) | −5.4 (−0.51, z −0.9) | 55 |
| without `battery` | 5 | 9.6 | 50.2 | 148.6 | 506.2 | −1.0 (−0.34, z −0.6) | −5.7 (−1.12, z −2.0) | −5.6 (−0.43, z −0.8) | +6.0 (+0.57, z +1.0) | 127 |
| without the 37 constants | 5 | 9.8 | 53.4 | 154.2 | 500.9 | −0.8 | −2.5 | −0.0 | +0.7 | **300**: scores bit-identical to base on splits 42, 2, 3, 4 (split 1 has no base); its Δ reflects only which splits were run (42, 1–4 against the floor's 42, 2–9) |
| with the 2 sieve columns (`01_sieve_on` Step 3 file) | 5 | 9.2 | 54.0 | 152.8 | 501.9 | −1.4 (−0.48, z −0.9) | −1.9 (−0.37, z −0.7) | −1.4 (−0.11, z −0.2) | +1.7 (+0.16, z +0.3) | 250 |
| **B3 label window** (target = Step 6 vote hit rate over the window) | | | | | | | | | | |
| [2001, 3808), L = 1,807 (scores identical to the `holdout_hits` runs) | 3 | 10.7 | 54.0 | 148.0 | 505.0 | +0.1 (+0.04, z +0.1) | −1.9 (−0.37, z −0.6) | −6.2 (−0.48, z −0.7) | +4.8 (+0.46, z +0.7) | 5 |
| last 300 [3508, 3808) | 3 | 10.3 | 52.3 | 154.7 | 500.5 | −0.2 (−0.08, z −0.1) | −3.6 (−0.70, z −1.1) | +0.4 (+0.03, z +0.1) | +0.3 (+0.03, z +0.0) | 13 |
| last 600 [3208, 3808) | 3 | 9.0 | 59.3 | 152.3 | 500.8 | −1.6 (−0.55, z −0.8) | +3.4 (+0.68, z +1.0) | −1.9 (−0.14, z −0.2) | +0.6 (+0.06, z +0.1) | 7 |
| last 900 [2908, 3808) | 3 | 13.0 | 48.3 | 139.0 | 514.3 | +2.4 (+0.86, z +1.3) | −7.6 (−1.49, z −2.2) | −15.2 (−1.16, z −1.7) | +14.1 (+1.34, z +2.0) | 9 |
| last 1,200 [2608, 3808) | 3 | 12.3 | 48.7 | 137.3 | 515.1 | +1.8 (+0.63, z +0.9) | −7.2 (−1.43, z −2.1) | −16.9 (−1.29, z −1.9) | +14.9 (+1.42, z +2.1) | 9 |
| first 900 [2001, 2901) | 3 | 11.0 | 55.7 | 147.3 | 505.3 | +0.4 (+0.16, z +0.2) | −0.2 (−0.04, z −0.1) | −6.9 (−0.53, z −0.8) | +5.1 (+0.48, z +0.7) | 9 |
| longer, L = 2,500 [1308, 3808): **overlaps the Step 3 / sieve history [0, 2001)** | 3 | 13.0 | 56.3 | 151.3 | 501.9 | +2.4 (+0.86, z +1.3) | +0.4 (+0.09, z +0.1) | −2.9 (−0.22, z −0.3) | +1.7 (+0.16, z +0.2) | 5 |
| **B4 training-set size** | | | | | | | | | | |
| `--test-holdout 0.1` (train 72 % instead of 64 %) | 3 | 11.3 | 56.7 | 153.0 | 502.2 | +0.8 (+0.27, z +0.4) | +0.8 (+0.15, z +0.2) | −1.2 (−0.09, z −0.1) | +2.0 (+0.19, z +0.3) | 154 |
| `--test-holdout 0.4` (train 48 %) | 3 | 7.3 | 50.0 | 154.3 | 502.2 | −3.2 (−1.14, z −1.7) | −5.9 (−1.16, z −1.7) | +0.1 (+0.01, z +0.0) | +2.1 (+0.19, z +0.3) | 107 |
| **B5 capacity** | | | | | | | | | | |
| `--trials 5` | 3 | 12.7 | 58.7 | 170.7 | 487.6 | +2.1 (+0.75, z +1.1) | +2.8 (+0.55, z +0.8) | +16.4 (+1.26, z +1.9) | −12.6 (−1.20, z −1.8) | 176 |
| `--trials 50` | 3 | 13.0 | 58.7 | 159.0 | 496.7 | +2.4 (+0.86, z +1.3) | +2.8 (+0.55, z +0.8) | +4.8 (+0.36, z +0.5) | −3.4 (−0.33, z −0.5) | 172 |
| depth at most 4 (`--depth-max 4`) | 3 | 14.7 | 56.0 | 162.0 | 493.8 | +4.1 (+1.45, z +2.2) | +0.1 (+0.02, z +0.0) | +7.8 (+0.59, z +0.9) | −6.3 (−0.60, z −0.9) | 171 |

Notes on the table:
- **Pool-300 hits per run:**

  | Variant | Split 42 | Split 1 | Split 2 |
  |---|---|---|---|
  | `--trials 5` | 184 | 170 | 158 |
  | last 900 | 138 | 144 | 135 |
  | last 1,200 | 122 | 146 | 144 |
  | depth at most 4 | 159 | 164 | 163 |

  Every run is in `what_moves_final.json`.
- **The 0.8 × 0.8 split.**
  - The outer 20 % is the `--test-holdout` setting.
  - The inner 20 %, used for the final-fit validation set, is hard-coded (`mpo:1835`). It was not varied, and it is not a setting.
  - The final model is fitted on 64 % of the survivors (7,780 rows) and then scores all 12,156. For LightGBM that validation set is passed as `eval_set` without early stopping.
- **Label windows.** Every window's hit counts are Poisson-like, with variance/mean between 0.978 and 0.993 (`labelwin/labelvotes.json`, `b1212763…`). Rank correlation with the full 1,807-draw hits is 0.37 (last 300) to 0.84 (L = 2,500).
- **Not run:**
  - XGBoost and CatBoost variants;
  - feature-group variants for the rankers;
  - variants on more than 3–5 splits.

## 5. Leads and what would settle them

Per the lead-handling skill, a background figure closes nothing, and nothing below is closed. In each z, the floor mean and SD are measured on this block; independence between runs and the normal approximation are assumed.

| Proposed ID | What | Where | Follow-ups run | Open | Status |
|---|---|---|---|---|---|
| L-move-1 | Labels from the last 900 / 1,200 label draws gave fewer hits at pools 100 and 300 and a worse mean rank. The windows overlap; z about −2 | block 0, LightGBM, 3 splits each | the other windows: last 300 and last 600 near 0, first 900 −0.5 SD | the same windows on walk-forward blocks 1+; more splits on block 0 | OPEN |
| L-move-2 | Fewer Optuna trials (5) gave more pool-300 hits; depth 4 gave a smaller rise | block 0, LightGBM, 3 splits | trials 50: +0.4 SD; depth 4: +0.6 SD | more splits; other blocks; XGBoost | OPEN |
| L-move-3 | XGBoost and CatBoost give different results on CPU and GPU at the same split (166→170, 150→158) | block 0, split 42 | none | repeat the GPU training once, to see whether the card itself is deterministic | OPEN (device determinism, not a hit lead) |

The why-report leads (L-why-0) are unchanged; nothing here tested them. This note proposes register text only. `docs/LEADS.md` is in the main tree, read-only for me.

## 6. What this means for the walk-forward variants

These are measured facts and settings to propose; there is no verdict.
- **One run per variant cannot show an effect smaller than about 25 hits at pool 300**, roughly 2 split-seed SDs. On block 0 that covers every change tried here.
- **Two settings would make variants readable.** These are proposals, as flag-selectable settings, with today's behaviour as the baseline:
  - a recorded `--split-seed` set with R replicates per variant, for example R = 5 as here;
  - or the same split, model and TPE seeds shared across variant pairs. The model and Optuna SDs are 4–6, so pairing on these seeds lowers the noise but does not remove it.

  A seeded split in the module is TODO-E2E-21 (already recorded).
- **The 37 constants can be dropped or kept for tree models; it makes no difference to them.** For the neural net it is the scaler question (Q2, owner "yes in principle, later").

## 7. Files

All under `data/ch14_learn/what_moves/`:
- **Harness:** `wm_step5.py`, `wm_ranker.py`, `wm_score.py`, `wm_labelvotes.py`, `wm_queue.py` (`fcb13be2…`), `wm_analyze.py` (`8dd4e345…`), `wm_final.py` (`8390fa43…`).
- **Results:** `what_moves_final.json` (`613fb959…`), `what_moves_numbers.json` (`1dd8ccf4…`), `what_moves_tables.md`, `what_moves_floor_and_paired.md`.
- **Inputs:** `exclude_constants.json` (`ccba4239…`, the default 4 plus the 37), `jobs_*.jsonl`.
- **Run outputs and logs:** `runs/<name>/result.json` and `scores.npy`; `logs/queue.log`, which records the lead's stop.

No commit, no push. Nothing is running.
