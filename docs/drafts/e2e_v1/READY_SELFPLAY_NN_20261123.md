# READY: neural net in the selfplay inner episode (TASK NN, 2026-11-23)

**Plain summary**
1. **No hit-rate evidence. 0 pools graded, 0 run H rows touched.** This change only makes the neural net (NN) trainable inside a selfplay episode. Every number below comes from 300–400-row synthetic fixtures. None of them says whether the NN, or any model, ranks better or worse on real draws.
2. **One limit breach, recorded first.** The first GPU check (08:33) let CatBoost reserve **11,198 MiB** of the card. The owner's limit was 3 GB. CatBoost's GPU default reserves 95 % of the card. The run took about 3 s per fold and finished normally. I added a declared cap, `catboost_gpu_ram_part`, default 0.2. On the rerun (08:37) the largest process used 2,556 MiB and the whole card peaked at 2,823 MiB, including `sunshine`'s 248 MiB. Step 5's own CatBoost GPU call sets no such cap (`train_single_trial.py:381-393`, by reading). That is recorded as TODO-E2E-NN-9.
3. **Built, in one change:**
   - a `neural_net` builder that trains each fold in a fresh subprocess through `train_single_trial.train_neural_net`. That is Step 5's code, called, not copied: input scaler and S121 y-normalisation on the training fold, and the inverse transform before metrics;
   - the guard narrowed: `neural_net` is now allowed and `random_forest` stays forbidden;
   - a declared device setting per the 08:19 direction;
   - `n_jobs` capped at the cores present;
   - an episode record that stores all models, not only the best one.
   - **Defaults are unchanged:** three trees, CPU.
4. **Tests.** CPU: **9 of 9 gates pass and 19 of 19 mutant checks are killed** (16 mutants), each one proven applied, run and red at its credited assertion. Wall time 103.7 s on 3 parallel gates of 2 threads each (multi-core). Largest process 593,664 kB RSS.
   - **GPU, under the 08:29 owner go, fixture only:** NN, XGBoost and CatBoost all ran on `cuda:0` with no CPU fallback, and the NN cross-check passed. Wall time 41.8 s, peak RSS 915,144 kB, card memory as in item 2.
5. **NN-Q and NN-A are not passed and not claimed** (§5). The change supplies one thing NN-Q needs: all four models in one run, on the same folds, scored with the same metric functions on the original scale. It supplies nothing for NN-A.
6. **Nothing committed, nothing landed.** No pipeline step and no run H data. The Beta request is drafted and not sent.

> **Update 2026-11-23 14:05 (TASK_NN_SCALE_FIX, §7).**
> - `train_single_trial.py` is now **modified**: a shared NN input-scale helper, `utils/nn_feature_scaler.py`, is selected by the declared setting `scale_guard`. Statements above that call Step 5's code "unchanged" describe the state before this update.
> - The self-test is now **13/13 gates and 30/30 mutant checks killed** (§7.3).

- **Author / scope:** Claude (Team Alpha), worktree `/home/michael/tfm_worktrees/selfplay-nn`, branch `selfplay-nn` at `41ad509`, uncommitted.
- **Binding direction:**
  - `logs/e2e_session/OWNER_DIRECTION_selfplay_nn_20261123.txt` (08:14);
  - `OWNER_DIRECTION_ml_device_20261123.txt` (08:19);
  - `OWNER_GO_gpu_fixture_checks_20261123.txt` (08:29);
  - `TASK_COMMON.txt`, `TASK_SELFPLAY_NN.txt` (main tree).
- **Yardstick:** seeds are vehicles. Nothing here tests for or mentions a "true seed". R² and fitness are selfplay's proxy metrics (`inner_episode_trainer.py` header), not the verdict.

## Prior record

**Searches run** (worktree at `41ad509`). `SET` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`, with `docs/exchange/` searched recursively alongside it:

| # | Command | Hits read |
|---|---|---|
| S1 | `/bin/grep -lniE "NN-Q\|NN-A\|neural_net guard\|forbidden model\|500,000\|500000" $SET; … -r docs/exchange` | `TODO_CONSOLIDATED.md:117`. The other hits are "500,000 s/s" throughput lines (`TB_RULING_REQUEST_IPC_SERIALIZATION_S150.md:165`, RANGE-MINER proposals) and not this subject |
| S2 | `/bin/grep -lniE "inner_episode_trainer" $SET; … docs/exchange` | `CHAPTER_13_AUDIT.md:44`, `:139-141` (fitness/R², B13); `CHAPTER_14_AUDIT.md` Q1, Q2, S8; `PROJECT_FILE_CATALOG.md:726`; none in `docs/exchange/` |
| S3 | `/bin/grep -lniE "selfplay.{0,40}(nn\|neural)\|(nn\|neural).{0,40}selfplay" $SET; … docs/exchange` | Ch13/Ch14 audits, `TODO_CONSOLIDATED.md`; none in `docs/exchange/` |
| S4 | `ls docs \| grep -iE "selfplay\|nn_status\|NN_"` | `TFM_SELFPLAY_NN_STATUS_20261119.md` (read in full) |
| S5 | `/bin/grep -rn "NN-Q\|NN-A\b" docs --include=*.md` | `TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md:237`, `SESSION_CHANGELOG_20260728_S1.md:73` (the only definitions) |
| S6 | `/bin/grep -rn "gpu_ram_part" --include=*.py .`; `/bin/grep -rln gpu_ram_part docs` | `models/wrappers/catboost_wrapper.py:148` only; no doc hit |
| R | Read in full, as the task lists: `TODO_CONSOLIDATED.md:105-125`; system map §12; `SESSION_CHANGELOG_20260307_S121.md:15-45`; `DESIGN_INVARIANT_GPU_ISOLATION.md`; `TODO_MASTER_S145.md:70-95`; `CHAPTER_14_AUDIT.md`; the map's §2.6 and the rest of it | — |

**Documents that record or decide the subject:**
- `TODO_CONSOLIDATED.md:117`: selfplay NN enablement (remove the guard, port y-normalisation), status REVIEW, conditional on NN-Q/NN-A.
- `:118`: `train_best()` with NN needs subprocess isolation.
- `TODO_MASTER_S145.md:73-86`: the two-part fix and the deferred `train_best()`.
- `SESSION_CHANGELOG_20260307_S121.md:20-42`: the y-normalisation fix, commit `6e5f76c`.
- System map `:237`: NN-Q and NN-A (Beta's condition).
- `TFM_SELFPLAY_NN_STATUS_20261119.md`: the owner's position (2026-11-19) and the order of work (port first, or both in one change).
- `DESIGN_INVARIANT_GPU_ISOLATION.md`: every GPU model in its own subprocess.
- `CHAPTER_14_AUDIT.md` S8 and Q2: selfplay diagnostics are off by default, and selfplay's target and features differ from Step 5's.
- The map `MAP_E2E_THIN_PATH_20261122.md` §2.6 row 2 and route "the NN port".

**Labels:**

| Item | Label |
|---|---|
| NN builder, guard narrowed, y-norm through Step 5's code, subprocess isolation | **ALREADY RECORDED** (TODO `:117`, `:118`; S145 `:73-86`). This is the implementation |
| Stale 500,000× comment corrected to cite S121 | **ALREADY RECORDED** (status file 2026-11-19) |
| Declared device profile, `n_jobs` cap | **NEW**, by owner direction 08:19 |
| CatBoost GPU reserves ~95 % of the card in selfplay (observed); Step 5 likewise uncapped (by reading) | **NEW** (S6: no record) |
| Fail-closed NN cross-check (parent metrics vs `train_single_trial`'s) | **NEW** |
| NN diagnostics disabled from selfplay (they would write WATCHER's health-check file) | **NEW** |
| Selfplay target/features ≠ Step 5 | **ALREADY RECORDED** (Ch14 audit Q2; map Q4). Unchanged |
| NN-Q / NN-A | **ALREADY RECORDED**. Not changed. Whether they apply is the owner's ruling |
| **CHANGES A RULING** | **none**. The default stays trees only and CPU |

**Not searched:** the host main tree's runtime state, the ser8 archives, the private repository, project files outside the repository, and the bodies of `SELFPLAY_ARCHITECTURE_PROPOSAL_v1_0.md` and `CHAPTER_13_IMPLEMENTATION_PROGRESS_v1_6.md`, which are cited by the status file as stale.

## 1. What was built

| Piece | Anchor | What it does |
|---|---|---|
| Thread cap | `inner_episode_trainer.py:84-102` (`cores_present`, `cap_n_jobs`); `TrainerConfig.__post_init__`; `selfplay_orchestrator.py:244` (`SelfplayConfig.cap_n_jobs`), CLI `:1253` | `n_jobs` = min(request, cores this process may use). The request is kept as `n_jobs_requested`. The tracked config asks for 22, so VM101 uses 8 |
| Device profiles | `inner_episode_trainer.py:104-118` `DEVICE_PROFILES`; `:204` `resolve_model_device` | `cpu` (default) puts every model on CPU. `gpu` puts NN, XGBoost and CatBoost on `cuda:0` and keeps LightGBM on CPU (as Step 5, `meta_prediction_optimizer_anti_overfit.py:265-266`). Per-model override `model_devices`. LightGBM on a GPU is refused. `gpu_fallback`: `fail` (default) or `cpu` (Step 5 style, recorded) |
| Config fields | `TrainerConfig` `:135-200`; `SelfplayConfig` `selfplay_orchestrator.py:184-252` | `device_profile`, `model_devices`, `gpu_fallback`, `nn_options`, `subprocess_work_dir`, `subprocess_timeout_s`, `keep_subprocess_artifacts`, `catboost_gpu_ram_part`. All declared with defaults. `nn_options` defaults to Step 5's forced NN settings (normalize and LeakyReLU on, `meta_prediction_optimizer_anti_overfit.py:240-246`) and `train_single_trial`'s own hyper-parameters |
| Stale comment | `inner_episode_trainer.py:138-142` | Cites S121 and commit `6e5f76c` in place of "500,000x worse MSE" |
| Guard | `:399` `FORBIDDEN_MODEL_TYPES = {'random_forest'}`; `:926` | `neural_net` allowed; `random_forest` unchanged |
| NN builder | `:378` `build_neural_net`; `MODEL_BUILDERS` `:389` | Returns the subprocess spec. The parent never imports torch |
| GPU builder kwargs | `:339` XGBoost (`device`), `:359` CatBoost (`task_type`, `devices`, `gpu_ram_part`) | Added only when the device is not `cpu`, so the CPU parameters are unchanged |
| Dispatch | `:415` `train_single_fold`; `:452` `_train_single_fold_inprocess` (the old body, verbatim apart from the builder call) | CPU trees train in-process as before. The NN, and any tree on a GPU, go to `_train_fold_subprocess` |
| Fold subprocess | `:611` `subprocess_env_for_device`; `:682` `_train_fold_subprocess` | `cpu` sets `CUDA_VISIBLE_DEVICES=''`. `cuda:N` sets `CUDA_VISIBLE_DEVICES=N` with in-process `cuda:0` (Step 5's [S95] pattern). Per fold the parent writes `fold_data.npz` and `spec.json`, runs `python3 -B selfplay_fold_worker.py --spec …` with cwd set to the fold dir and a timeout, and reads `result.json` and `preds.npz`. Any failure raises, which gives `TrainingResult(success=False)` and keeps the fold dir |
| NN verification (fail-closed) | `:636` `_verify_nn_fold`, called `:785` | (1) the `y_mean`/`y_std` that `train_single_trial` recorded equal the **training fold's** mean and std, with its <1e-8 guard; (2) a scaler with one entry per feature; (3) the parent's sklearn metrics on the worker's original-scale predictions equal `train_single_trial`'s own original-scale metrics (rtol 1e-3) |
| Recorded fields | `TrainingResult.model_details` (`:1032`), only for subprocess models, so tree `to_dict()` is unchanged | Per fold: device requested and used, `CUDA_VISIBLE_DEVICES`, worker pid, peak RSS, wall time, torch threads, the full `train_single_trial` return dict (`y_mean`, `y_std`, `scaler_shape`, `normalize_features`, `use_leaky_relu`, `best_iteration`, `architecture`, `checkpoint_validated`, …), `nn_options`, parent metrics, verification, and zero-scale feature count |
| Worker | `selfplay_fold_worker.py` (new, stdlib at module level) | NN path (`:73`): refuses CPU when CUDA is visible (`:82`); seeds torch and numpy; `torch.set_num_threads(n_jobs)`; `inspect.signature` check of `train_neural_net` (`:44`); calls it (`:103`) with `enable_diagnostics=False`. It then predicts from the saved checkpoint with Step 6's pattern: checkpoint scaler arrays, zero clamp (`:136`; `prediction_generator.py:438-443`), `NeuralNetWrapper.load/predict`, which applies the S121 inverse (`neural_net_wrapper.py:355-359`, with `y_mean`/`y_std` loaded at `:437-441`). Tree path (`:149`): `_train_single_fold_inprocess` with the in-process GPU device, with an optional recorded CPU fallback (`:172`) |
| Orchestrator | `selfplay_orchestrator.py:795-810` (pass-through), `:837` `inner_run_record`, CLI `--model-types` `:1219`, device flags (shared `add_device_arguments`), `--episode-record` `:1225` | The record holds the device map, threads used, requested and present, and every model's `to_dict()`. `--episode-record` is not written unless asked |
| Trainer CLI | `inner_episode_trainer.py:1225`, `:1240`, `:1265`; `--model neural_net`, `--model-types` | Same flags |

**Multi-core:** trees use `n_jobs` threads, as before. NN CPU folds use `torch.set_num_threads(n_jobs)`, verified as `[ISO-THREADS]`. The self-test runs 3 gates in parallel.

## 2. Test results

`python3 -B tests/test_selfplay_nn.py all --parallel 3` (CUDA hidden). Log `logs/e2e_selfplay_nn/selftest_cpu_083915.log` (sha256 `2c2efb96…88f5`). Summary `data/selfplay_nn_selftest/run_20261123_083915/summary.json` (sha256 `25366022…245a`). Code sha256 at that run:
- `inner_episode_trainer.py` `91fb9e97…eda3`
- `selfplay_orchestrator.py` `06ee93f9…cc`
- `selfplay_fold_worker.py` `05c027f7…adc`
- `tests/test_selfplay_nn.py` `00d7a6ed…9df`

| Gate | Result | What it shows |
|---|---|---|
| G-DEFAULT | PASS | The defaults are the three trees and `cpu` (`TrainerConfig`, `SelfplayConfig`, tracked `configs/selfplay_config.json`). The orchestrator CLI on the tracked config trained exactly the three trees, spawned no fold subprocess and created no work dir |
| G-TREE-IDENTITY | PASS | For LightGBM, XGBoost and CatBoost on two fixtures, `TrainingResult.to_dict()` minus `training_time_ms` is **equal to HEAD's** `inner_episode_trainer.py` (from `git show HEAD:`). Example: CatBoost `val_r2` 0.7593228724552281 in both |
| G-NN-NORM | PASS | The S121 scale check, with production verification switched off. At S121's scale (y mean 0.274, std 0.002) and at mean 5000/std 800: \|mean(pred) − mean(y)\| / std = 0.066 and std(pred)/std(y) = 0.79 on both; limits ≤ 0.5 and [0.1, 2] |
| G-NN-VERIFY | PASS | Production path. Each fold's recorded `y_mean`/`y_std` equals that fold's training mean and std (rtol 1e-9) and not the whole-data mean. The Step 5 fields are recorded and the cross-check passed |
| G-ORIG-SCALE | PASS | Large-scale fixture: val_mse 108,672 against var(y) 640,000 (ratio 0.17). In normalised units it would be about 1e-6. Per-fold val_mse recomputed from the saved predictions equals the parent's (rtol 1e-9) and `train_single_trial`'s (rtol 1e-3) |
| G-ZERO-SCALE | PASS | A constant feature column trains finite, recorded `n_zero_scale_features = 1`. A constant target records `y_std = 1.0` with the guard flag set |
| G-ISOLATION | PASS | `torch` is not in the parent's `sys.modules` after a NN + LightGBM run. Each NN fold ran in another pid with `CUDA_VISIBLE_DEVICES=''` on `cpu`, and torch threads equal `n_jobs`. Worker about 515 MB RSS and about 4.1 s per fold |
| G-DEVICES | PASS | The `gpu` and `cpu` maps resolve as declared; overrides work; LightGBM on a GPU is refused; environments are right for `cuda:1` and `cpu`; the GPU builders carry `device`, `task_type`, `devices` and `gpu_ram_part`, and the CPU builders carry none of them; `n_jobs` 22 → 8 (8 cores) in both configs; bad declarations are refused |
| G-SELECTABLE | PASS | `random_forest` is still refused. `--model-types …,neural_net` trains all four, with complete NN fold records. The episode's best model and fitness equal `ProxyMetrics.fitness` recomputed from the recorded metrics. A config file that names `neural_net` also works |

| Mutant (file) | Killed at |
|---|---|
| M-NO-YNORM: y_mean=0, y_std=1 (`train_single_trial.py:504-505`) | G-NN-NORM `[NORM-SCALE]` **and** G-NN-VERIFY `[VERIFY-SUCCESS]` (NN-VERIFY y-normalisation error) |
| M-NO-INVERSE-TST (`:689-690`) | G-ORIG-SCALE `[ORIG-RECOMPUTE]`; G-NN-VERIFY |
| M-NO-INVERSE-WRAPPER (`neural_net_wrapper.py:359`) | G-ORIG-SCALE `[ORIG-MAGNITUDE]`; G-NN-VERIFY |
| M-WORKER-NO-SCALER (validation predicted unscaled) | G-NN-VERIFY |
| M-NO-XGUARD (`:490` zero-scale guard removed) | G-ZERO-SCALE `[ZERO-SUCCESS]` |
| M-NO-YGUARD (`:507`) | G-ZERO-SCALE `[ZERO-YGUARD]` |
| M-PARENT-TORCH (`import torch` in the trainer) | G-ISOLATION `[ISO-NO-TORCH]` |
| M-INPROC (dispatch off) | G-ISOLATION `[ISO-SUCCESS]` |
| M-TREE-LR (LightGBM lr 0.1 → 0.11) | G-TREE-IDENTITY |
| M-DEFAULT-NN, M-DEFAULT-PROFILE (`gpu`) | G-DEFAULT `[DEF-TRAINER]` |
| M-DEFAULT-CONFIG (tracked JSON names neural_net) | G-DEFAULT `[DEF-CONFIG]` (proof that the mutated path ran: the gate printed the mutated file's sha) |
| M-NOCAP | G-DEVICES `[DEV-NCAP]` |
| M-LGBM-GPU | G-DEVICES `[DEV-LGBM-GPU-REJECT]` |
| M-GUARD (neural_net forbidden again) | G-SELECTABLE `[SEL-RC]` |
| M-RF-ALLOWED | G-SELECTABLE `[SEL-RF]` |

Each mutant was proven three ways: the anchor matched once and the sha changed; a `MUTANT_HIT` marker (written by the mutated statement) was found in the gate's output or worker logs; and the gate stopped at the credited assertion id. The mutant code copies are deleted after the run (no stray `.py`, so Gate 22 is not tripped by `data/`). `find data -name '*.py'` returns 0.

**Self-test run time and memory:** 103.7 s wall; the largest single process was 593,664 kB RSS (`/usr/bin/time -v` on the harness, children included); 3 gates in parallel × 2 threads.

## 3. GPU path (owner go 08:29; fixture only; card checked first)

`nvidia-smi` before each run showed only `sunshine` (248 MiB, allowlisted). One wait: at 08:35 another agent's `tests/test_e2e_vote_harness.py --gpu` (pid 24080) was on the card. I ran the CPU suite instead and started the GPU rerun after it left.

**Exact smoke command** (as run, from a fixture dir under `data/`):

```
cd /home/michael/tfm_worktrees/selfplay-nn/data/selfplay_nn_gpucheck/<run>
python3 -B -c "import sys; sys.path.insert(0,'/home/michael/tfm_worktrees/selfplay-nn/tests'); import test_selfplay_nn as t; t.write_survivors_fixture('survivors.json')"
/usr/bin/time -v timeout 300 python3 -B -u /home/michael/tfm_worktrees/selfplay-nn/selfplay_orchestrator.py \
  --config missing.json --survivors survivors.json --single-episode --no-emit-candidate --n-jobs 8 \
  --model-types lightgbm,xgboost,catboost,neural_net --device-profile gpu \
  --keep-subprocess-artifacts --subprocess-work-dir work --episode-record record_gpu.json
```

Card memory was sampled every 0.5 s by an `nvidia-smi` loop, stopped by its recorded PID.

| Run | Result | Wall | Peak RSS | Card peak |
|---|---|---|---|---|
| `run_083304` (before the cap) | rc 0; all GPU folds on `cuda:0` | 44.9 s | 915,004 kB | **CatBoost 11,198 MiB per fold: over the 3 GB limit** (`gpu_apps.csv` sha256 `bfa7979c…e787`) |
| `run_083711` (cap 0.2) | rc 0. XGBoost ×3, CatBoost ×3 and NN ×3 on `cuda:0`; `gpu_fallback_error` None on every fold; NN `train_single_trial` device `cuda:0 (NVIDIA GeForce RTX 3080 Ti)`; NN cross-check pass | 41.8 s | 915,144 kB | total 2,823 MiB; per process XGBoost 250–324, CatBoost 2,556, NN 332 MiB; the parent never appeared on the card |

Evidence for `run_083711`:
- `record_gpu.json` `52971e9a…3b22`
- `gpu_samples.csv` `5a441b28…3871`
- `gpu_apps.csv` `6bc9a84c…7d401`
- `orch.log` `0c462409…ee54`

After this run, the only edits were comments and the TODO renames; the code that ran is otherwise unchanged.

Fixture metrics, recorded and **not** judged: the NN's R² is 0.7570 on CPU and 0.7686 on GPU, and CatBoost's 0.6472 and 0.6378, on the same fixture and folds. XGBoost and LightGBM are equal across devices. These are algorithm or device differences on synthetic data.

## 4. TODO list (shortcuts and untested paths)

| TODO | Item | Anchor |
|---|---|---|
| E2E-NN-1 | NN-Q has no definition beyond one line, so there is no gate to pass. This change only produces comparable inputs | system map `:237` |
| E2E-NN-2 | NN attribution: NN `top_features` is empty (`NeuralNetWrapper.get_feature_importance` returns `{}`), so nothing exists for NN-A | `neural_net_wrapper.py:446-452`; `inner_episode_trainer.py` `train_model_kfold` top-features |
| E2E-NN-3 | Worker applies the checkpoint scaler inline, mirroring Step 6 (no reusable function there); a mismatch is an error here, where Step 6 skips | `selfplay_fold_worker.py:125-141`; `prediction_generator.py:814-824` |
| E2E-NN-4 | Selfplay target and features still differ from Step 5 (`holdout_hits`, all keys incl. `score`/`confidence`); the NN inherits that | `selfplay_orchestrator.py` `_survivors_to_xy`; map Q4 |
| E2E-NN-5 | One subprocess per fold (torch import about 2 s each); one per model would be faster | `inner_episode_trainer.py:682` |
| E2E-NN-6 | GPU profile tested on a 300-row fixture only; not at run H size (12,156 × 91). The default stays `cpu` until the owner rules | `:111`; `selfplay_orchestrator.py:199-202` |
| E2E-NN-7 | Untested: `gpu_fallback=cpu` (no GPU failure occurred), and the worker's refusal when CPU is requested but CUDA is visible (production always sets `CUDA_VISIBLE_DEVICES=''`) | `selfplay_fold_worker.py:82`, `:160-172` |
| E2E-NN-8 | NN diagnostics are never enabled from selfplay: they would overwrite `diagnostics_outputs/training_diagnostics.json`, the file WATCHER's Step 5 health check reads | `inner_episode_trainer.py:721-722`; `train_single_trial.py:101-107` |
| E2E-NN-9 | Step 5's CatBoost GPU sets no `gpu_ram_part` and would reserve about 95 % of the card. By reading; Step 5 not run here | `train_single_trial.py:381-393` |
| E2E-NN-10 | The parent still imports lightgbm, xgboost and catboost at module level (pre-existing). No CUDA context was observed in the parent | `inner_episode_trainer.py:59-61` |
| E2E-NN-11 | Stale docs still say the NN is forbidden; not edited | `SELFPLAY_ARCHITECTURE_PROPOSAL_v1_0.md`; `CHAPTER_13_IMPLEMENTATION_PROGRESS_v1_6.md:150` |
| E2E-NN-12 | The `n_jobs` cap changes what the tracked config's 22 does (8 on VM101). Whether LightGBM's last bits differ at 8 vs 22 threads is [UNVERIFIED] | `inner_episode_trainer.py:92-102` |
| E2E-NN-13 | NN uses `train_single_trial`'s default hyper-parameters (`nn_options.params` empty), as Step 5's final NN does (Ch6 B3); no tuning | `NN_OPTION_DEFAULTS` `:124` |

## 5. Gates NN-Q and NN-A (Beta's conditions on reinstatement)

- **What the repository says.** NN-Q is a quality gate and NN-A is "attribution utility beyond tree SHAP"; both are required (system map `:237`; S1 changelog `:73`). No threshold, dataset, metric or procedure is written for either.
- **NN-Q would require at least:**
  - a declared quality measure and threshold;
  - all four families in one run on one dataset;
  - by the project yardstick, pool hits against `k/1000` on draws nothing upstream saw (status file 2026-11-19).
- **NN-A would require:**
  - an NN attribution path, which does not exist here (E2E-NN-2);
  - a comparison against tree SHAP or `pred_contribs` on the same rows;
  - the attribution blockers (system map §4.2) cleared.
- **What this change shows** (synthetic fixtures only):
  - the NN path normalises on the training fold;
  - its metrics are on the original scale and cross-checked against Step 5's own;
  - the four models are scored in one run with the same folds and metric functions;
  - nothing ran in the parent's GPU context.
- **What it does not show:** any NN quality on real data, anything about attribution, or any hit rate. It does not say the NN is better or worse.
- **Who decides.** Whether NN-Q and NN-A still bind is the owner's ruling. Until he rules, the default list stays trees only, and the NN is opt-in via `--model-types` or the config.

## 6. Open questions (owner)

1. **First approved episode.** Should it run trees-only and trees+NN as two arms on the same Step 3 output, both on CPU, or on the `gpu` profile?
2. **Default device profile.** Should it stay `cpu`? Or, per 08:19 ("first choice is GPU"), flip to `gpu` after a run-H-sized check (E2E-NN-6)?
3. **CatBoost GPU memory.** Is `catboost_gpu_ram_part` 0.2 acceptable as the selfplay default? Should Step 5 get the same cap (E2E-NN-9, a separate change)?
4. **NN-Q / NN-A.** Do they still apply? If so, what defines NN-Q?

Beta request drafted, not sent: `docs/exchange/to_beta/X-SELFPLAY-NN_R1_ALPHA_REVIEW_REQUEST_selfplay_neural_net.md`.

## 7. Update 2026-11-23 14:05: NN input scale guard (TASK_NN_SCALE_FIX)

**Authority:**
- the lead decision of 13:50 on open question 1 of `READY_SELFPLAY_RUNH_20261123.md`, in `~/distributed_prng_analysis/logs/e2e_session/TASK_NN_SCALE_FIX.txt`;
- the owner direction of 08:14;
- the owner ruling of 10:40.

The run H results and the fault itself are in `READY_SELFPLAY_RUNH_20261123.md` §3 and §8.

### 7.1 Prior record

The searches are those of `READY_SELFPLAY_RUNH_20261123.md` "Prior record". No document records the two-guard mismatch; it was labelled NEW there.

| Item | Label |
|---|---|
| The shared helper and the `scale_guard` setting | NEW (lead decision 13:50) |
| The near-constant rule, default OFF | ALREADY RECORDED as a question: Ch14 S10, `docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md:3837`. The setting does not answer it; it only makes it movable |
| `prediction_generator.py` | Not changed, as instructed |

### 7.2 What was built, with anchors

**`utils/nn_feature_scaler.py`** (new, numpy only):
- `SCALE_GUARD_MODES` and `SCALE_GUARD_DEFAULT = 'value_constant'` are at `:38-39`.
- **Near-constant rule.** `NEAR_CONSTANT_REL_SPREAD_DEFAULT = None` (OFF) is at `:40`. `validate_near_constant(None)` resolves to that default (`:51`).
- **Constant columns** (`fit_feature_scaler`, `:63`). A column is constant when its training max equals its training min (`:74`); there is no epsilon. Its mean is stored as the value and its scale as exactly 1.0 (`:75-78`).
- **Near-constant columns.** With the rule turned on, a column whose spread is small relative to its magnitude gets scale 1.0.
- **Tiny scales.** Any remaining non-constant scale below 1e-12, the clamp at `prediction_generator.py:439`, is set to 1.0 and counted (`:85`). Step 6's clamp therefore has nothing left to change.
- **`transform`** (`:100-103`) is Step 6's arithmetic: float32 X minus float32 mean, divided by float32 scale (`prediction_generator.py:809`, `:818`).
- **`array_sha256`** (`:106`) hashes the bytes the net is fed.

**`train_single_trial.py`:**
- `train_neural_net` gains `scale_guard` and `near_constant_rel_spread` (`:453-454`, docstring `:466-469`).
- `value_constant` uses the helper (`:497-507`). `legacy_zero_std` runs the original lines verbatim (`:508-518`).
- It records `train_input_sha256` and `val_input_sha256` (`:538-539`) and `scale_guard` plus `scaler_record`, in the checkpoint (`:748-749`) and in the result (`:811-815`).
- New CLI flags `--scale-guard` and `--near-constant-rel-spread`, passed through at `:997-998`.

**Step 5's route.** `meta_prediction_optimizer_anti_overfit.py` passes neither flag, so Step 5's NN gets the new default (TODO-E2E-NN-15).

**`inner_episode_trainer.py`:**
- `NN_OPTION_DEFAULTS` gains `scale_guard` and `near_constant_rel_spread` (`:133-134`). `resolve_nn_options` validates them (`:230-234`).
- **NN-VERIFY step 4** (`:680-697`), fail-closed in `value_constant` mode:
  - the recorded `scale_guard` must equal the requested one;
  - the bytes fed in training must equal the bytes Step 6's arithmetic makes from the checkpoint, for train and validation rows;
  - Step 6's clamp must fire on 0 stored scales.

  In legacy mode the input identity is recorded, not enforced.
- New verification fields: `n_constant_by_value`, `train_inputs_identical_to_step6` and `step6_clamp_fired` (`:712-715`).

**`selfplay_fold_worker.py`:**
- passes both settings through (`:47`, `:112-113`);
- records `worker_inputs`: the Step 6-style input shas and the clamp count (`:139-152`).

**Not changed:** `prediction_generator.py`, `models/wrappers/neural_net_wrapper.py` and `meta_prediction_optimizer_anti_overfit.py`.

### 7.3 Tests

Run: `tests/test_selfplay_nn.py all --parallel 3`.
- **Result:** 13/13 gates pass and 30/30 mutant checks are killed (26 mutants). Each was proven applied, run, and red at its credited assertion.
- **Cost:** wall 125.5 s, largest child RSS 689,644 kB, multi-core, CUDA hidden.
- **Evidence:** log `logs/e2e_selfplay_nn/selftest_cpu_scalefix.log` (sha `5603418f…d1aa`), summary `data/selfplay_nn_selftest/run_20261123_135813/summary.json`.

**The `tinystd` fixture** (TODO-E2E-NN-11 closed):
- six constant columns, 2368592.75, 2368592.7, 0.1, 0.7310585786300049, 3.3333333333333335 and 0.017. Under `std(axis=0)`, four give a residue std (2e-17 to 1e-14), 2368592.75 gives 0, and 2368592.7 gives 4.7e-10, above Step 6's clamp;
- one near-constant column;
- one 1-ulp column.

New gates:
- **G-SCALE-CONST:**
  - CONST-FIXTURE: the legacy rule reproduces the run H case;
  - CONST-SCALE: mean equals the value and scale is 1.0;
  - CONST-ZERO: constant columns become exactly 0 for train and validation rows;
  - CONST-TINY;
  - CONST-NEAR: OFF by default, works when opted in, rejects bad values;
  - CONST-STEP6: Step 6's real `PredictionGenerator._load_nn_scaler` leaves the stored arrays unchanged, and its arithmetic gives the same bytes.
- **G-SCALE-IDENT:**
  - IDENT-TRAIN: `train_single_trial`'s recorded training and validation input shas equal Step 6's from the saved checkpoint;
  - IDENT-RECORD.
- **G-SCALE-VERIFY:**
  - SVERIFY-SUCCESS and SVERIFY-FIELDS: the selfplay NN on `tinystd` passes NN-VERIFY;
  - SVERIFY-INPUTS and SVERIFY-CLAMP: a mismatched sha, or a clamp count of 2, fails closed.
- **G-SCALE-LEGACY:**
  - LEGACY-IDENT: `scale_guard=legacy_zero_std` is bit-identical to HEAD's `train_single_trial` (metrics, scaler arrays, weights) on `constcol` and `s121`;
  - TST-TREE-SRC: the tree trainers' source and LightGBM's result equal HEAD's;
  - LEGACY-REACH: the old rule through selfplay `nn_options` reproduces the run H NN-VERIFY failure;
  - LEGACY-CLI: both CLI modes are reachable, and the default is `value_constant`.

Tree paths are unchanged: G-TREE-IDENTITY passes against HEAD, and TST-TREE-SRC passes.

**New mutants:**
- M-NO-XGUARD, now on the helper, killed at ZERO-SUCCESS and CONST-SCALE;
- M-NO-XGUARD-LEGACY;
- M-CONST-BY-STD;
- M-NO-TINY;
- M-NEAR-ON;
- M-TRANSFORM-F64;
- M-DEFAULT-LEGACY, killed at two gates;
- M-LEGACY-ROUTE;
- M-NO-INPUT-CHECK;
- M-NO-CLAMP-CHECK.

**Two recorded limits:**
- **M-CONST-MEAN, which drops `mean[constant] = value`, is equivalent on every fixture I could build.** The float32 cast of a constant column's float64 mean equalled float32(value) in 200,000 random values and 378 values just above a float32 rounding tie. It is not in the suite. The line stays as the lead specified.
- **M-CONST-BY-STD is killed only at CONST-SCALE, not at NN-VERIFY.** Float32 arithmetic plus the tiny-scale rule already keeps training and Step 6 consistent without it. The value-based rule is what makes such columns exactly 0.

### 7.4 TODO added

| TODO | Item | Anchor |
|---|---|---|
| E2E-NN-15 | Step 5 (`meta_prediction_optimizer_anti_overfit.py`) passes no `--scale-guard`, so Step 5's NN takes the new default with no way to select legacy from Step 5's CLI. The optimizer was not changed | `meta_prediction_optimizer_anti_overfit.py:245`, `:1879`, `:2568` |
| E2E-NN-16 | In `value_constant` mode the helper computes mean and std in float64, then casts. Step 5's float32 X therefore gets slightly different scales on non-constant columns than under legacy, which used float32 accumulation | `utils/nn_feature_scaler.py:67`, `:75-76` |
| E2E-NN-17 | Importing `utils.nn_feature_scaler` runs `utils/__init__`, which imports `survivor_loader`, then `prng_encoding`, then `prng_registry`. All are light, and torch is loaded lazily, but the chain is a dependency of every NN fold | `utils/__init__.py:4` |
