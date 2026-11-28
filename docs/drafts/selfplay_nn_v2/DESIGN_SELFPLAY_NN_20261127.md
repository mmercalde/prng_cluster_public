# DESIGN: selfplay trains the neural net, not only the trees (to-do item 3, lane 1)

Date 2026-11-27. Author: Claude (Team Alpha task agent). Base: main `33f21ea`. Earlier work: private branch
`origin/selfplay-nn` (tip `1338194`, base `41ad509`, "not reviewed, not landed"). **Nothing is built in this task.**
No code, no run, no commit. Anchors are on main `33f21ea` unless marked `branch:` (= `origin/selfplay-nn` at `1338194`).

**Null result first.** This note has no hit-rate evidence and makes no claim that the neural net, or any model, ranks
survivors better. Every number quoted from the branch comes from its own notes, on synthetic fixtures or on one run H
episode scored by selfplay's proxy fitness. None of it was rerun for this note.

Scope, set by the lead under the owner's delegation
(`/home/michael/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_item3_scope_20261127.txt`):
- **In:** lane 1 of the branch. The neural net in selfplay, trained through Step 5's own
  `train_single_trial.train_neural_net` in a fold subprocess, guard narrowed to `random_forest`, fail-closed NN-VERIFY,
  trees-only default kept.
- **Out, moved to to-do item 6 (loop wiring):** lane 3. `selfplay_proposer.py`, `chapter_13_hit_validation.py`, the
  `transforms` field and `promote_lineage` in `chapter_13_acceptance.py`, and `modules/learning_telemetry.py`
  `record_event` (LL-12, LL-13, LL-14, CD-17).
- **Not gates:** NN-Q and NN-A. The neural net is judged like the trees, by the walk-forward on unseen draws (to-do
  item 7). Same ruling file, item 2.
- **Device:** card first when the neural net is named; processor multi-core otherwise
  (`OWNER_DIRECTION_ml_device_20261123.txt`, verbatim: "if there is no advantage to running the ml on CPU they must be
  run multi core/thread. If needed we can all locate more cores. The first choice is GPU.").

---

## 0. Prior record

### 0.1 Searches run (worktree at `33f21ea`)

| # | Command | Scope |
|---|---|---|
| S1 | `git grep -l -i -E 'NN-Q\|NN-A\b\|selfplay.{0,40}(nn\|neural)\|(nn\|neural).{0,40}selfplay\|scale_guard\|value_constant\|1e-12\|zero.scale\|nn_feature_scaler\|selfplay_fold_worker\|SELFPLAY-NN'` | `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, `docs/drafts/` |
| S2 | `git grep -n -i -E '1e-12\|zero.scale\|selfplay\|value_constant\|scale_guard'` | the three `docs/exchange/` hits of S1, read in context |
| S3 | `/bin/grep -l -i -E 'selfplay\|neural\|scale\|NN-Q\|item 3'` | main tree `logs/e2e_session/OWNER_RULING*.txt`, `OWNER_DIRECTION*.txt`, `OWNER_GO*.txt`; hits read |
| S4 | `git diff --stat 41ad509 origin/selfplay-nn`; `git show origin/selfplay-nn:<path>` | the branch files named in the task, read |
| S5 | Read in full | the two agent reports `~/tfm_worktrees/_review/s20261127e/175057-s3a-selfplay-record.md` and `175100-s3b-shared-path.md` (outside the repo); every fact used from them re-read at source below |
| S6 | `/bin/grep -n '\[1b\] NN normalisation present'` | `/home/michael/tfm_worktrees/check0_33f21ea/logs/check0/watcher.log` |

S1 matched 28 files. Read in context: the ones in 0.2. Not read beyond the keyword hit: `CHAPTER_12_WATCHER_AGENT.md`,
`CHAPTER_13_LIVE_FEEDBACK_LOOP*.md`, `CHAPTER_3_SCORER_META_OPTIMIZER.md`, the four `PROPOSAL_*` hits (EPISTEMIC_AUTONOMY,
LLM_Infrastructure, STEP2_OBJECTIVE, STRATEGY_ADVISOR), `drafts/anchor_v1/*`, `drafts/loop_v1/SWITCH_CHECK*` and its
patches. By the keyword lines alone none decides this subject; that is a reading of hit lines only.

### 0.2 Documents that decide, authorise, schedule or record the subject

- **Scope and gates:** `logs/e2e_session/OWNER_RULING_item3_scope_20261127.txt` items 1 and 2 (main tree, git-ignored).
- **Order of work:** `OWNER_RULING_next_work_20261126.txt` (item 3 = "selfplay with the neural net", item 6 = loop
  wiring, item 7 = walk-forward comparison).
- **Device:** `OWNER_DIRECTION_ml_device_20261123.txt`.
- **Selfplay reports, never changes the main pipeline:** `OWNER_RULINGS_pending_list_20261124.txt:14`.
- **To-do rows:** `docs/TODO_CONSOLIDATED.md:117` (remove the guard, port y-normalisation; held on NN-Q and NN-A) and
  `:118` (`train_best()` with the neural net needs subprocess isolation).
- **Order inside the change:** `docs/TFM_SELFPLAY_NN_STATUS_20261119.md:64` (port first, or both in one change).
- **NN-Q and NN-A as Beta's position:** `docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md:237`.
- **Inputs differ from Step 5 (map Q4):** `docs/drafts/e2e_v1/MAP_E2E_THIN_PATH_20261122.md:339`.
- **Constant columns in the scaler:** `docs/CHAPTER_14_TRAINING_DIAGNOSTICS.md:3746-3747` ("maps each to exactly 0");
  the near-constant preflight request with no ruling, `:3837` (S10).
- **Step 6 refuses a damaged scale:** `docs/exchange/from_beta/X-1B-STEP6-NN_R1_BETA_REVIEW.md:53`;
  `docs/exchange/to_beta/X-1B-STEP6-NN_R1_ALPHA_CLOSING_NOTE.md:12`; commit `8128dcb`.
- **The `1e-12` clamp kept through LL-6:** `docs/exchange/from_beta/X-LL6-BUNDLE_R1_BETA_REVIEW.md:38`.
- **GPU isolation rule:** `docs/DESIGN_INVARIANT_GPU_ISOLATION.md:9`.
- **The branch's own record:** `branch:docs/drafts/e2e_v1/READY_SELFPLAY_NN_20261123.md` (sections 1 to 7),
  `branch:docs/drafts/e2e_v1/READY_SELFPLAY_RUNH_20261123.md` section 3 (the two-guard fault), and its drafted, unsent
  request `branch:docs/exchange/to_beta/X-SELFPLAY-NN_R1_ALPHA_REVIEW_REQUEST_selfplay_neural_net.md`.

### 0.3 Labels

| Item | Label |
|---|---|
| Neural net in selfplay through Step 5's `train_neural_net`, in a fold subprocess, guard narrowed | ALREADY RECORDED (`TODO_CONSOLIDATED.md:117-118`; branch READY section 1). This note designs its landing on `33f21ea` |
| Fail-closed NN-VERIFY | ALREADY RECORDED as branch work (READY section 1); not yet reviewed |
| Lane 3 moved to item 6 | ALREADY RECORDED (ruling file item 1) |
| NN-Q and NN-A not used as gates | ALREADY RECORDED (ruling file item 2). It sets aside Beta's position at system map `:237`; that is the owner's delegated decision, so Beta is asked for its view (request Q1) |
| Device: card first when the neural net is named | ALREADY RECORDED (device direction). The setting that carries it is NEW |
| Training's `== 0` scale rule against Step 6's `< 1e-12` | ALREADY RECORDED (branch RUNH section 3, labelled NEW there). Its link to Step 6's refusal from `8128dcb` is NEW here, by reading |
| `utils/nn_feature_scaler.py` and `scale_guard` | ALREADY RECORDED as branch work (READY section 7). Options A and B in section 3 are NEW. Option B changes Step 5's default output; it CHANGES no recorded ruling that I found, but it changes Step 5 behaviour and needs the lead and owner |
| Today's check: Step 6 loaded the Step 5 net's scaler without refusal | NEW (log line, section 3.4) |
| Input setting (91 vs 89 columns, target) | ALREADY RECORDED (map Q4, `MAP_E2E_THIN_PATH_20261122.md:339`). The setting design is NEW |
| Run-scoped fold folder with a settable root | NEW |
| The three `train_single_trial.py` conflicts | ALREADY RECORDED (agent report s3a section b). Resolution here is NEW |
| Pinning the tree identity gate to `33f21ea`, not `HEAD` | NEW |

### 0.4 Not searched

The Proxmox host, the rigs, ser8 archives, the private repository beyond the branch files named above, project files
outside the repository (including the `claude/` handoffs of 2026-11-23 to 11-26), and any live `models/`,
`diagnostics_outputs/` or `data/` on VM101 other than the one check log in S6.

---

## 1. As built on `33f21ea`

### 1.1 Selfplay

- **The guard.** `inner_episode_trainer.py:497-503` raises on `{'neural_net', 'random_forest'}` with the text "Neural
  networks are 500,000x worse on tabular data." Comment at `:71`. That reason predates the S121 y-normalisation fix
  (`TFM_SELFPLAY_NN_STATUS_20261119.md:62-64`).
- **Default models.** `TrainerConfig.model_types` = three trees (`inner_episode_trainer.py:72`);
  `SelfplayConfig.model_types` the same (`selfplay_orchestrator.py:189`); tracked `configs/selfplay_config.json:4` the
  same. Trees train on the processor (`inner_episode_trainer.py:191`, `device='cpu'`).
- **How X and y are built.** `_survivors_to_xy` (`selfplay_orchestrator.py:895`). When a survivor has a `features`
  dict, every key in it is a column, with no exclusion (`:912-917`); names sorted (`:917`). Target is `holdout_hits`,
  else `score`, else `label` (`:933`). Returned as `np.array(X)`, so float64 from Python floats (`:936`).
- **Folds.** `KFold(n_splits=k_folds, shuffle=True, random_state=...)` over all rows (`inner_episode_trainer.py:400`);
  `k_folds` 3 (`:76`, `selfplay_orchestrator.py:191`). No holdout and no final fit.
- **Selection.** `train_best` takes the highest `ProxyMetrics.fitness` among models that succeeded
  (`inner_episode_trainer.py:635-660`); fitness = `max(0, val_r2 - 0.05) - 0.2*stability - 0.3*overfit` (`:146-158`).
- **Where the trainer is made.** `selfplay_orchestrator.py:765-772` builds `TrainerConfig` from four fields only and
  calls `train_best` at `:778`.
- **What it writes.** Telemetry through `LearningTelemetry` (`:361-365`, `:580-582`), and
  `learned_policy_candidate.json` (`DEFAULT_CANDIDATE_PATH`, `:165`; written at `:1019-1026`, history copy `:1034`).
  No model file is saved by selfplay today.
- **Who reads it.** `chapter_13_acceptance.py:59-60` (candidate and active file names). WATCHER can start selfplay
  (`agents/watcher_dispatch.py:116`). By the s3b report, `prediction_generator.py` and `models/inference_bundle.py` never
  read selfplay output; I re-checked only that the candidate file name appears in `inner_episode_trainer.py`,
  `policy_conditioned_episode.py`, `selfplay_orchestrator.py`, `chapter_13_acceptance.py`,
  `modules/learning_telemetry.py` and `agents/watcher_dispatch.py` (`git grep -l learned_policy_candidate`).

### 1.2 Step 5's neural-net fit path

- Step 5 runs `train_single_trial.py` as a child with `--normalize-features --use-leaky-relu --batch-mode auto`
  (`meta_prediction_optimizer_anti_overfit.py:2686-2695`) for the final fit, and the same for Optuna folds (`:1992`,
  `:1997`). W3 binding flags are added only for the final model when diagnostics are on (`:2715-2720`).
- Step 5's inputs: features exclude `score`, `confidence`, `holdout_hits`, `holdout_quality` (`:695`); target
  `holdout_quality` (`:678`); X and y cast to float32 (`:728-729`).
- `train_neural_net` signature on main: `train_single_trial.py:493-497` (adds `diagnostics_options` and `binding`).
- **Input scaler:** mean and std of the training rows, cast to float32; only a scale exactly 0 becomes 1.0
  (`train_single_trial.py:530-536`, the rule at `:534`).
- **y-normalisation (S121):** `y_mean`, `y_std` from the training targets, std below 1e-8 becomes 1.0 (`:548-553`).
- **Checkpoint keys:** `state_dict`, `feature_count`, `hidden_layers`, `dropout`, `best_epoch`, `normalize_features`,
  `use_leaky_relu`, `y_mean`, `y_std`, plus `scaler_mean`, `scaler_scale` (`:757-775`); W3 staging at `:784-792`.
- The CLI call into `train_neural_net` passes `diagnostics_options` and `**_w3_kw` (`:1083-1093`; `_w3_kw` built at
  `:1067-1073`).
- Prediction undoes y-normalisation in the wrapper (`models/wrappers/neural_net_wrapper.py:355-359`); load at `:387`.

### 1.3 Step 6's scaler rule from `8128dcb`

- The loader `models/inference_bundle.py:68` (`load_nn_scaler`) casts to float32 and clamps any stored scale below
  `1e-12` to 1.0, counting them (`:131-138`).
- Since `8128dcb` ("1b: Step 6 refuses a neural net without its scaler or y_mean/y_std"), Step 6 refuses a net whose
  checkpoint stored any such value (`prediction_generator.py:482-490`, count set at `:447`). The comment there says
  training replaces a zero scale with 1.0 before saving, so a stored value below `1e-12` "is damage".

---

## 2. What the branch built, and what this design does with each piece

Branch: `git diff --stat 41ad509 origin/selfplay-nn` = 15 files, +5,828 lines, three lanes.

| Piece (branch anchor) | Decision | Why, and the change |
|---|---|---|
| Guard narrowed to `random_forest` (`branch:inner_episode_trainer.py:413`) | **Carried as is** | Ruling scope. Stale "500,000x" comment replaced with a pointer to S121 |
| NN builder returning a subprocess spec; parent never imports torch (`branch:inner_episode_trainer.py:395`, `:741` `_train_fold_subprocess`) | **Carried as is** | `TODO_CONSOLIDATED.md:118`; `DESIGN_INVARIANT_GPU_ISOLATION.md:9` |
| Fold worker `selfplay_fold_worker.py` | **Carried with changes** | (a) its `inspect.signature` list (`branch:selfplay_fold_worker.py:44-51`, check at `:67-71`, `:98`) must match main's `train_neural_net` (`train_single_trial.py:493-497`); as written it expects `scale_guard` and would stop on main, by reading. (b) Read the checkpoint scaler through `models.inference_bundle.load_nn_scaler` (LL-6), not its own copy (`branch:selfplay_fold_worker.py:125-141`), so selfplay and Step 6 share one reader. (c) Pass no `diagnostics_options` and no `binding`, so W3 and Chapter 14 never fire from selfplay (`enable_diagnostics=False` kept, `branch:selfplay_fold_worker.py:107`) |
| NN-VERIFY, fail-closed (`branch:inner_episode_trainer.py:671`) | **Carried with one change** | Add: `load_nn_scaler`'s clamp count must be 0, the same condition under which Step 6 refuses (`prediction_generator.py:482-490`). The other checks stay: recorded `y_mean`/`y_std` equal the training fold's; one scaler entry per column; parent metrics equal `train_single_trial`'s within rtol 1e-3 |
| Device profiles `cpu`/`gpu`, `model_devices`, `gpu_fallback` (`branch:inner_episode_trainer.py:104-118`, `:164`) | **Carried with changes** | Owner device rule: when `neural_net` is named, its folds go to the card first (`cuda:0` via `CUDA_VISIBLE_DEVICES`), and to the processor with `torch.set_num_threads(n_jobs)` only when no card is visible, recorded. Trees keep today's processor path by default; the branch's `gpu` profile for XGBoost and CatBoost is carried as opt-in, not default (trees on the card are to-do item 5) |
| `catboost_gpu_ram_part` 0.2 (`branch:inner_episode_trainer.py:177`) | **Carried as is** | Applies only when CatBoost is put on the card (opt-in). Step 5's own CatBoost cap is not touched (branch TODO-E2E-NN-9 stays a status) |
| `n_jobs` cap to cores present (`branch:inner_episode_trainer.py:92`) | **Carried with change: off by default** | On, it changes what the tracked `n_jobs: 22` does on VM101 (branch TODO-E2E-NN-12), so it breaks "with defaults, as on `33f21ea`". Kept as a setting, default off |
| Episode record, `--episode-record`, `top_features_n` (orchestrator) | **Carried as is** | Written only when asked; `top_features_n` default 5 = today. Record path goes under the run folder (section 6) |
| Fold work dir default `<cwd>/data/selfplay_subprocess_work` (`branch:inner_episode_trainer.py:168`) | **Carried with change** | Run-scoped folder under a settable root (section 6) |
| `utils/nn_feature_scaler.py` and `scale_guard` in `train_single_trial.py` | **Carried; default open** | Section 3, options A and B |
| `tests/test_selfplay_nn.py` | **Carried with changes** | Section 7 |
| Orchestrator lane-3 hunks (proposer, `LOOP_RESULT_FIELDS`, `episode_transforms`) inside `branch:selfplay_orchestrator.py` | **Dropped here** | Lane 3, to item 6. The orchestrator diff mixes both lanes, so lane 1 is re-applied hunk by hunk, not file by file |
| `selfplay_proposer.py`, `chapter_13_hit_validation.py`, `chapter_13_acceptance.py` changes, `tests/test_selfplay_loop.py`, `READY_LOOP_SELFPLAY` | **Dropped here** | Lane 3, item 6 |
| `modules/learning_telemetry.py` `record_event` (CD-17) | **Dropped here** | Listed in the ruling's lane 3 (CD-17) |

### 2.1 The three `train_single_trial.py` conflicts with main

All three are add-beside-add (agent report s3a section b; the branch diff hunks at `train_single_trial.py` signature,
argparse and call site, read above).

1. **Signature.** Main: `..., batch_mode='auto', diagnostics_options=None, binding=None` (`:493-497`, from Chapter 14
   `ba1d73e` and W3 `2b03fe8`). Branch: `..., batch_mode='auto', scale_guard=None, near_constant_rel_spread=None`.
   **Resolve:** keep main's order and append the branch's two as keyword arguments after `binding`. Positional callers
   are unchanged.
2. **Argparse.** Main's Chapter 14 and W3 flags (`--diagnostics-level` at `:961` and after) against the branch's
   `--scale-guard` and `--near-constant-rel-spread`. **Resolve:** keep both blocks; the branch flags go after main's.
3. **Call site.** Main passes `diagnostics_options=_diag_opts, **_w3_kw` (`:1090-1092`); the branch passes its two
   arguments. **Resolve:** pass all four; the branch's two as explicit keywords before `**_w3_kw`.

Under option A, the default of `--scale-guard` is `legacy_zero_std`; under B it is `value_constant` (section 3).

---

## 3. The scale-guard question

### 3.1 The two rules

- **Training** replaces a feature scale only when it is exactly 0: `scaler_scale[scaler_scale == 0] = 1.0`
  (`train_single_trial.py:534`).
- **Step 6** clamps a stored scale below `1e-12` (`models/inference_bundle.py:135`) and, since `8128dcb`, **refuses** the
  net if any stored value was below `1e-12` (`prediction_generator.py:482-490`).

A one-value column can get a float rounding residue for its std that is not 0. Training then divides by it and stores
it. If the stored float32 value is below `1e-12`, Step 6 refuses the net. If it is above, Step 6 uses it, the same as
training (so they agree, but the column is fed as a large constant, not 0).

### 3.2 What the branch measured (branch notes; not rerun)

- Selfplay path, run H Step 3 output, float64 X: nine one-value columns gave residues 1.4e-15 to 2.1e-13; training fed
  them as constants up to 3.45e5, the Step 6 arithmetic fed 0; NN-VERIFY failed closed
  (`branch:READY_SELFPLAY_RUNH_20261123.md` section 3).
- Step 5 path, float32 X: on one Step 5 checkpoint, training and Step 6 agreed on all 39 one-value columns and the clamp
  never fired, but 22 of those columns were fed as plus or minus 1.0, not 0
  (`branch:X-SELFPLAY-NN_R1_...md` Q9, "Step 5 facts").
- Whether a float32 residue can fall below `1e-12` on other data is UNVERIFIED.

### 3.3 The branch's fix

`branch:utils/nn_feature_scaler.py`, selected by `scale_guard`, default `value_constant`:
- a column is constant when its training max equals its training min; it is stored as mean = value, scale = 1.0, so it
  is exactly 0 in training and at Step 6 (`:63-78`);
- any other scale below `1e-12` is set to 1.0 and counted (`:86-87`), so Step 6's clamp has nothing to change;
- it refuses a non-finite training value (`:70-71`), where the legacy lines do not check;
- the transform is Step 6's float32 arithmetic (`:100-103`);
- mean and std are computed in float64, then cast (branch TODO-E2E-NN-16), so non-constant scales differ slightly from
  the legacy float32 rule;
- near-constant rule declared and OFF (`:40`);
- `legacy_zero_std` runs main's lines unchanged;
- the checkpoint gains `scale_guard` and `scaler_record`; the result dict gains those plus `train_input_sha256`,
  `val_input_sha256` (branch diff of `train_single_trial.py`, checkpoint and return hunks).

**What it changes by default if it is the default (branch as written):** Step 5 passes no `--scale-guard`
(`meta_prediction_optimizer_anti_overfit.py:2686-2695`), so every Step 5 neural net, Optuna folds and the final fit,
would train with `value_constant`. Its saved checkpoints would differ: one-value columns fed as 0 (not plus or minus
1.0), slightly different non-constant scales, two new keys; and a training set holding a non-finite value would stop
with an error where today it trains. Step 6's code would not change. Step 6 would load the new
checkpoints without a clamp; old checkpoints load as today. Whether Step 6, the inference bundle and Chapter 13 ignore
the two new keys is UNVERIFIED and needs a gate.

### 3.4 Today's fact

In the lead's WATCHER check run on `33f21ea` (run H Step 3 output, 2 trials x 2 folds), Step 6 loaded the Step 5 neural
net's scaler without refusal:
`/home/michael/tfm_worktrees/check0_33f21ea/logs/check0/watcher.log:1461`, "[1b] NN normalisation present: scaler 89
features, ...". File sha256 `cfe6f65b71665d7de0e619fd539d719e5717e12fb7f81d9d327096ba5546df7d`. One small run; it does
not show the refusal can never fire on Step 5 output.

### 3.5 Two options (the lead decides; this note does not)

- **(A) Fix on the selfplay path only.** `train_single_trial.py` gains `scale_guard`, default `legacy_zero_std`, so
  Step 5 and Step 6 behave byte for byte as on `33f21ea`. Selfplay's fold worker passes `value_constant`. (A variant
  inside A: the setting exists but nothing passes it yet, and selfplay casts X to float32 like Step 5; that is UNVERIFIED
  to remove the run H fault and is not proposed.)
- **(B) New default for both.** `value_constant` becomes the default in `train_single_trial.py`. Selfplay and Step 5
  both get it; `legacy_zero_std` stays selectable from the child CLI.

**Trade-off, in plain words.**
- A changes nothing that runs today. Its cost: selfplay's neural net and Step 5's neural net are no longer trained the
  same way on one-value columns, so what selfplay learns about the net is not exactly what Step 5 would do; and Step 5
  keeps feeding some one-value columns as plus or minus 1.0, and keeps the (unmeasured) chance of a residue below
  `1e-12` that Step 6 would refuse.
- B makes the two paths the same and removes the residue case at the source. Its cost: it changes every future Step 5
  neural net, including its Optuna trials, with no measurement yet of what that does to Step 5 or to pools; Step 5 has no
  CLI switch to go back (branch TODO-E2E-NN-15) unless `meta_prediction_optimizer_anti_overfit.py` is also changed; and
  it widens this item's review to Step 5.

---

## 4. Inputs

- Today: selfplay feeds every key of `features` (91 on the file the branch used: `branch:READY_SELFPLAY_RUNH` section
  2), including `score` and `confidence`, with target `holdout_hits` (`selfplay_orchestrator.py:912-933`). Step 5
  feeds 89, excluding `score`, `confidence`, `holdout_hits`, `holdout_quality`, with target `holdout_quality`
  (`meta_prediction_optimizer_anti_overfit.py:678`, `:695`, read from `features` first then the item, `:719-724`).
- **Setting** `input_profile` on `SelfplayConfig` (and CLI):
  - `selfplay` (**default**): exactly today's `_survivors_to_xy` output, same columns, order, target, dtype.
  - `step5`: the exclude list and target of Step 5, read the same way (`features` first, then the item). Preferably by
    calling Step 5's own schema helper (`get_feature_schema_from_data`, `:697`) rather than a copy; whether it can be
    imported without side effects is UNVERIFIED.
- **Which columns the neural net path uses:** the episode's X and y, the same as the trees in that episode. There is no
  neural-net-only column set, so all models in one episode are scored on the same rows, folds and columns. With
  defaults that is 91 columns and `holdout_hits`; with `input_profile=step5` it is 89 and `holdout_quality` for every
  model.
- The X dtype stays as today in both profiles (float64). The worker hands it to `train_neural_net` unchanged.

---

## 5. Change table

"Michael commits" = agent-built, lead-reviewed, owner commits. "Owner by hand" = the owner-landed set
(`agents/watcher_agent.py`, `agent_manifests/`, `watcher_policies.json`, `miner/`).

| File | What changes | Who lands it | Default behaviour after the change |
|---|---|---|---|
| `inner_episode_trainer.py` | Guard narrowed; NN subprocess builder and dispatch; NN-VERIFY; device fields; `n_jobs` cap (off); work-root field | Michael commits | Three trees, processor, in-process, same results as `33f21ea` |
| `selfplay_orchestrator.py` | Lane-1 hunks only: pass-through of new fields, `input_profile`, `fold_work_root`, run id, `--model-types`, device flags, `--episode-record` | Michael commits | Same X, y, models, files as `33f21ea` |
| `selfplay_fold_worker.py` (new) | Fold worker, NN and opt-in GPU trees | Michael commits | Not run unless `neural_net` or a GPU tree is named |
| `utils/nn_feature_scaler.py` (new) | Scale helper | Michael commits | Used only by `value_constant` |
| `train_single_trial.py` | `scale_guard`, `near_constant_rel_spread` args and CLI; record fields | Michael commits; governed status UNVERIFIED | A: Step 5 unchanged. B: Step 5 nets train with `value_constant` |
| `tests/test_selfplay_nn.py` (new) | Suite, section 7 | Michael commits | n/a |
| `meta_prediction_optimizer_anti_overfit.py` | None (open question 10.4) | n/a | unchanged |
| `prediction_generator.py`, `models/inference_bundle.py`, `models/wrappers/neural_net_wrapper.py` | None | n/a | unchanged |
| `configs/selfplay_config.json` | None | n/a | unchanged (trees, `n_jobs` 22) |
| `agents/watcher_agent.py`, `agent_manifests/`, `watcher_policies.json`, `miner/` | None | Owner by hand (not touched) | unchanged |

---

## 6. Forward compatibility with item 6

- **No new fixed paths.** Every file the neural-net path writes lives under
  `<fold_work_root>/<selfplay_run_id>/`, where `fold_work_root` is a setting (default `data/selfplay_runs`, relative to
  `SelfplayConfig.project_root`) and `selfplay_run_id` is made once per orchestrator run (timestamp plus pid, recorded in
  the episode record). Folds go in `.../folds/<model>_e<episode>_f<k>/`; the episode record, when asked, in
  `.../episode_record.json` unless a path is given.
- Nothing is written to `/tmp`, `diagnostics_outputs/`, `models/` or the code root by the neural-net path.
- The candidate and telemetry paths are not moved (they are today's settings, `selfplay_orchestrator.py:202-203`).
- A future per-lottery folder (item 6) can own the run by setting `fold_work_root`. What item 6 will need is
  UNVERIFIED: its design does not exist yet, and nothing here assumes its layout.

---

## 7. Gates and mutants planned

Suite: `tests/test_selfplay_nn.py`, CPU only in the agent build (CUDA hidden); the card is used only in an owner-approved
smoke. Every gate prints its assertion ids; every mutant is proven applied, run, and red at its credited assertion
(branch method, READY section 2).

**Absent-is-today gates (new or changed):**

| Gate | Checks |
|---|---|
| G-DEFAULT (kept) | Defaults are three trees, processor; the CLI on the tracked config spawns no fold subprocess and creates no work folder |
| G-TREE-IDENTITY (changed) | Tree `to_dict()` minus timings equals the **`33f21ea` blob** of `inner_episode_trainer.py` (pinned sha, not `git show HEAD:`, which after landing would compare the new code with itself) |
| G-XY-DEFAULT (new) | `input_profile` absent: X, y, names, dtype equal `33f21ea`'s `_survivors_to_xy` on fixtures |
| G-TST-DEFAULT (new) | Option A: `train_neural_net` with no `scale_guard` is bit-identical to `33f21ea` (scaler arrays, weights, metrics, checkpoint key set), with and without the W3 `binding` and Chapter 14 `diagnostics_options`. Option B: the same check runs with `legacy_zero_std` |
| G-STEP6-SAME (new) | Step 6 on a checkpoint made by `33f21ea` gives identical output before and after; a checkpoint made by the new default loads with no refusal and no clamp |
| G-NO-SIDE-WRITES (new) | A selfplay NN fold writes nothing outside `<fold_work_root>/<run_id>/`: no `diagnostics_outputs/`, no W3 staging, no `models/` |

**Neural-net gates (kept from the branch, some changed):** G-NN-NORM, G-NN-VERIFY (plus clamp count 0), G-ORIG-SCALE,
G-ZERO-SCALE, G-ISOLATION, G-SELECTABLE, G-SCALE-CONST, G-SCALE-IDENT, G-SCALE-VERIFY, G-SCALE-LEGACY (as per option).
G-DEVICES changed to G-DEVICE-NN: `neural_net` named with a card visible goes to the card; with none, to the processor
with torch threads = `n_jobs`, recorded; a processor request with a card visible is refused (branch worker rule). New
G-SIG: the worker's signature list matches main's `train_neural_net`. New G-XY-STEP5: `input_profile=step5` gives the
same 89 names and target values as Step 5's loader on one fixture. New G-PATHS: root setting honoured, run id folder used.

**Mutants:** the branch's 26 kept where their target still exists, plus: M-IDENTITY-HEAD (identity gate reads `HEAD`),
M-TST-DEFAULT-FLIP (default `scale_guard` flipped), M-XY-DEFAULT-FLIP (default profile `step5`), M-FIXED-PATH (root
setting ignored), M-NN-CPU-WITH-CARD, M-NO-CLAMP-ZERO (NN-VERIFY drops the clamp-count check), M-DIAG-ON (worker passes
`enable_diagnostics=True`), M-NJOBS-CAP-ON (cap on by default).

---

## 8. What does not change

- The default model list, the processor device for trees, folds, fitness, `train_best`'s choice rule, the candidate file,
  telemetry, Chapter 13 acceptance, WATCHER dispatch.
- Step 5's Optuna, final fit, W3 identity, Chapter 14 diagnostics; under option A, also Step 5's neural-net bytes.
- Step 6 code, its refusal rules from `8128dcb`, the inference bundle.
- Selfplay never feeds Step 6 and never changes the main pipeline (`OWNER_RULINGS_pending_list_20261124.txt:14`).
- Lane 3 (proposer, hit validation, transforms, `promote_lineage`, `record_event`): untouched, item 6.

## 9. Landing and proof plan

1. Fresh worktree at `33f21ea`. Re-apply lane 1 from `origin/selfplay-nn` hunk by hunk; resolve the three conflicts as in
   2.1; apply the changes in section 2.
2. Agents in parallel, one worktree each (build; suite). Then an attack agent that did not write the code.
3. Each agent runs only the suites it touched: `tests/test_selfplay_nn.py`, plus the existing suites that exercise
   `train_single_trial.py` (`tests/test_1b_step6_nn_refusal.py`, `tests/test_ll6_inference_bundle.py`, `tests/test_flag_model_binding.py`,
   `tests/test_ch14_diag_wave1.py`, `tests/test_ch14_diag_wave2.py`, `tests/test_ch14_diag_land_defaults.py`; the list is
   re-read from `tests/` at build time). Run sequentially.
4. Lead's fresh-copy proof runs the full list once.
5. Beta code review before commit (requested, not a required class). Michael commits.
6. First real episode only on the owner's go: run H Step 3 output, `--model-types` with `neural_net`, card first.
   Expected peak RSS about 1 GB per NN worker plus the parent (branch run H: 923,372 kB largest process). No agent
   launches it.
7. The neural net's worth is measured by the walk-forward (item 7), not here.

## 10. Open questions for the lead

1. Option A or B (section 3.5).
2. Should an episode where a named `neural_net` fails NN-VERIFY fail the whole episode, or go on with the trees as today
   for any failed model (branch Q8)?
3. `input_profile` default stays `selfplay`; should the first owner-approved episode use `step5`?
4. Under B, should `meta_prediction_optimizer_anti_overfit.py` gain `--scale-guard` so Step 5 can go back (TODO-E2E-NN-15)?
5. With no card visible and `neural_net` named: fall back to the processor (recorded), or refuse?
6. Turn the `n_jobs` cap on by default later, given "every core used" (item 5 work)?
7. Is `train_single_trial.py` a governed file under any landing rule? I did not find it in the owner-landed set.
