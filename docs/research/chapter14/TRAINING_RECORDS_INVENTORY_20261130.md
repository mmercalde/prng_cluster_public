# Training records inventory: what is kept on disk, and what is written and then lost (2026-11-30)

Read-only investigation for the Chapter 14 frontier-review line (owner ruling 2026-11-30 evening, item 3:
`logs/e2e_session/OWNER_RULING_evening_diagnostics_frontier_20261130.txt`). Code read at `2eb65de`
(worktree `sub/20261130-212814-s26b_trainrecords`). Disk read on VM101, 2026-11-30 about 22:00 PST, using
`ls`, `stat`, `find -maxdepth`, `du` and `wc -l` only. No file contents printed, no draw values. The census
script and its raw output are in `/home/michael/agent_lanes_20261130/s26b_trainrecords/` (`census.sh`,
`census.out`, `step5_dbs_scratch.txt`, `wf.txt`).

## Prior record

**Searches run** (`/bin/grep -l -i`, worktree at `2eb65de`), over `docs/PROJECT_FILE_CATALOG.md`,
`docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
`docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, plus `grep -rl` over `docs/exchange/` and `docs/research/`.
Patterns: `training record`, `diagnostics_outputs`, `optuna_studies`, `trial_history`, `retain|retention`.
`ls docs/research/chapter14/`. Also `grep -n 'chapter 14'` on `docs/TODO_CONSOLIDATED.md`.

**Documents found that already record this subject (I read the cited parts):**
- `docs/CHAPTER_14_AUDIT.md` maps the diagnostics producers and consumers. Row 3 (`:161`): the per-run archive `diagnostics_outputs/history/` is never pruned (B10). `:186`: the stale NN file stays on disk and keeps getting graded. `:232`: B10, the FIFO pruner is only called from a class nothing instantiates. `:281`: "the canonical file is a single path that each writer overwrites, `tst:106-107`". `:86`: `holdout_feature_autocorr.json` is never written by a pipeline run.
- `docs/exchange/from_beta/X-CH14-DIAG_R3_BETA_REVIEW.md:99-109` and `docs/exchange/to_beta/X-CH14-DIAG_R3_ALPHA_REPLY.md:156-198`: output roots (`diagnostics_outputs`, `models`, `optuna_studies`, `data`) in test run copies.
- `docs/TODO_CONSOLIDATED.md:169`: the Chapter 14 diagnostic-guided learning row (research, after item 7). `:170-174`: Ch14 phases 4, 5, 8 and 9 still open.
- `docs/research/chapter14/`: proposal v2.0, owner selfplay correction, Alpha read. Beta's frontier research note (`TFM_RESEARCH_NOTE_FRONTIER_INTELLIGENCE_20261130.md`, ruling item 2) is **not in this checkout**. It lands with 4c.
- `meta_prediction_optimizer_anti_overfit.py:2033-2034`: "TB Trim #1: No --enable-diagnostics on Optuna folds". Owner ruling item 1 (`:3374` default legacy) and the piece-3 deferral.

**Labels for what this report raises:**
| item | label |
|---|---|
| Fixed-name diagnostics files overwritten each run | ALREADY RECORDED (`CHAPTER_14_AUDIT.md:281`) |
| Health archive `history/` never pruned | ALREADY RECORDED (B10, `CHAPTER_14_AUDIT.md:161,232`) |
| No diagnostics on Optuna fold trials | ALREADY RECORDED (`mpo:2033-2034`; owner ruling item 1, piece 3) |
| Per-fold scores not stored in the Step 5 Optuna study, only the mean | NEW (as a retention fact) |
| Live tree holds no Step 5 Optuna study at all; all 539 are in agent worktrees | NEW |
| Live tree's newest Step 5 / Ch13 / selfplay records are from Feb–Mar 2026 | NEW (disk fact) |
| Selfplay fold folders deleted after success by default | NEW (as a retention fact) |
| None of this changes a ruling | — |

**Not searched:** the Zeus Proxmox host, the rigs, ser8 archives, the private repo's history, project files
outside the repo, `/tmp` beyond depth 1, anything under `/home/michael/agent_lanes_20261130/proof4c/` and
`/home/michael/tfm_worktrees/_proof/` (the running self-test; excluded on purpose), and git history of
deleted files.

## 1. Writers and what they keep (from source)

"Overwrite" = fixed path, replaced every run. "Per run" = new file or folder each run, never deleted by code.
"Append" = one growing file.

| step | writer (file:line) | path | content | kept? |
|---|---|---|---|---|
| 3 | `run_step3_full_scoring.sh:176,330,453` | `full_scoring_results/full_scoring_results_*/chunk_*.json` | per-survivor scores and features, per chunk | per run |
| 3 | `run_step3_full_scoring.sh:381,559` | `survivors_with_scores.json` | merged 91-feature rows | overwrite |
| 4 | `adaptive_meta_optimizer.py:1065-1072` | `optimization_results/meta_optimization_<ts>.json` | capacity search results | per run |
| 4 | `adaptive_meta_optimizer.py:1077-1079` | `optimization_results/meta_optimization_results.json` | same, fixed name | overwrite |
| 4 | `adaptive_meta_optimizer.py:1003-1007, 1052` | `reinforcement_engine_config.json` (+ `.backup.<ts>.json` if `backup_previous`) | chosen capacity | overwrite (+ optional backup) |
| 4 | `adaptive_meta_optimizer.py:969-990` | `optimization_results/<history_file>` | config before a regime change | append-style list |
| 5 | `mpo:1883-1921` | `optuna_studies/step5_<model>_<feat10>_<data10>[_catb22].db` (journal `.log` when n_jobs>1, `:1902-1905`) | per-trial params + one value = mean CV R² | **kept, and reused**: `load_if_exists=True` (`:1920`), so same features+data add trials to the same study |
| 5 | `mpo:2177-2263` | (none) | per-fold R² list `fold_r2` | **lost**: only the mean is returned (`:2261-2263`); folds go to the log line only |
| 5 | `mpo:2033-2034`, `:2012-2020` | (none) | fold trial runs: no `--enable-diagnostics`, no `--save-model` | **lost** by design (TB Trim #1) |
| 5 | `mpo:2139`, `:2849` | temp `*.npz` split files | the exact fold/final split data | deleted after each fold |
| 5 | `mpo:1344-1383`, `:2773-2776`; `train_single_trial.py:1102-1110, 833-835` | `models/reinforcement/best_model.{cbm,json,txt,pth}` | final model | overwrite |
| 5 | `mpo:1433-1435`, `:2826`, `:3164-3167` | `models/reinforcement/best_model.meta.json` | sidecar: features, hash, data_context, training_input (`:3596-3599`, default on) | overwrite |
| 5 compare | `mpo:226-235, 341-346` | `models/reinforcement/compare_models/S88_<ts>/<family>/` + `baseline_backup/` | every family's final model + sidecar | per run |
| 5 compare | `mpo:392-395` | `diagnostics_outputs/compare_models_summary_S88_<ts>.json` | per-family score, winner | per run |
| 5 compare | `mpo:398-403` | `diagnostics_outputs/compare_models_summary_latest.json` (level full only) | pointer copy | overwrite |
| 5 diag | `train_single_trial.py:105-107, 130-131, 184-185, 203-204, 870-873`; `mpo:2920-2923`; `training_diagnostics.py:659-680` | `diagnostics_outputs/{model}_diagnostics.json` and `training_diagnostics.json` | final-model report: NN per-epoch curves, gradient and dead-unit probes; tree importance/curves at level full | overwrite (one file per family, one canonical) |
| 5 diag W3 | `training_diagnostics.py:140-150, 687-705`; `mpo:318-335` | `diagnostics_outputs/<run id>/<model id>/` (report, checkpoint, `identity*.json`) | report and model bytes bound to a run | per run, only when WATCHER passes `--binding-run-id` |
| 5 health | `training_health_check.py:1548-1566` | `diagnostics_outputs/history/{model}_<ts>.json` | the graded report + severity + issues | per run; prune is off by default (`:102`, `:1064-1067`) |
| 5 health | `training_health_check.py:59` | `diagnostics_outputs/model_skip_registry.json` | consecutive-critical counter | overwrite |
| 6 | `prediction_generator.py:1029-1033, 1062-1069` | `predictions/next_draw_prediction.json` + `predictions/history/predictions_<ts>.json` | pool and scores | canonical overwrite + per-run copy |
| 6 | `pool_contract.py:381-396` (help `prediction_generator.py:1381`) | `predictions/sealed_pools.jsonl` (+ receipts, `:366`) | sealed pool records | append |
| Ch13 | `pool_contract.py:1342` → `:300-306`; default `chapter_13_diagnostics.py:71` | `predictions/pool_grades.jsonl` | grades | append |
| Ch13 | `pool_contract.py:510-557`; default `chapter_13_diagnostics.py:74` | `predictions/outcome_known.jsonl` | outcome-known log (K1+K2+K5, inactive) | append |
| Ch13 | `chapter_13_diagnostics.py:1109-1115` | `post_draw_diagnostics.json`, `.previous_diagnostics.json` | last post-draw check | overwrite (one step of history) |
| Ch13 | `chapter_13_orchestrator.py:83, 538` | `chapter13_cycle_history.jsonl` | one line per cycle | append |
| Ch13 | `chapter_13_orchestrator.py:936-937` / `:973-974` | `diagnostics_outputs/tier_comparison.json` / `history/root_cause_<ts>.json` | tier compare / root cause | overwrite / per run |
| Ch13 | `chapter_13_acceptance.py:57, 628` | `acceptance_decisions.jsonl` | accept/reject decisions | append |
| selfplay | `modules/learning_telemetry.py:96, 662-663` | `telemetry/learning_health.jsonl` | per-episode health records | append, no rotation found |
| selfplay | `modules/learning_telemetry.py:97, 759-760` | `telemetry/learning_health_latest.json` | snapshot | overwrite |
| selfplay | `selfplay_orchestrator.py:183, 1653-1655` | `learned_policy_candidate.json` | best candidate | overwrite |
| selfplay | `selfplay_orchestrator.py:1661-1672` | `policy_history/<policy_id>.json` | every emitted candidate | per policy |
| selfplay | `selfplay_orchestrator.py:1521-1538, 232, 564` | `data/selfplay_runs/<run_storage_id>/…episode record` | all episode results + config | per run, only when lane-1 details are asked for (`:1524`) |
| selfplay | `inner_episode_trainer.py:990-1044, 1129-1131`; `selfplay_fold_worker.py:245, 317-318` | fold folder: `fold_data.npz`, spec, stdout/stderr logs, `preds.npz`, `result.json` | per-fold data, preds, metrics | **deleted after success** unless `keep_subprocess_artifacts` (default False, `inner_episode_trainer.py:189`; `selfplay_orchestrator.py:222`) |
| selfplay | `inner_episode_trainer.py:1126-1128` | in-memory `_FOLD_DIAGNOSTICS_COLLECTOR` | fold diagnostic reports | where these land on disk: UNVERIFIED |
| walk-fwd | `scripts/diagnostics/e2e_walk_forward.py:1497-1503, 319, 994-1003, 1470, 1490` | `<worktree>/data/<out>/` with `driver.log`, `run_env.txt`, per-block `models/reinforcement/`, `TABLE.md`, `PLAN.md` | the whole per-block chain incl. Step 5 output | per run, but **only inside a worktree's `data/`**; Step 5 gets `--enable-diagnostics` at legacy by default (`:451`) |

## 2. On disk now (live tree `/home/michael/distributed_prng_analysis`)

| record | now | count | size | oldest → newest |
|---|---|---|---|---|
| `models/reinforcement/best_model.*` | present | 5 files | 0.7 MB | 2026-03-06 20:41 → 21:32 |
| `models/reinforcement/compare_models/S88_*` | present | 18 run dirs, 305 files | 46.5 MB | 2026-02-20 → 2026-03-06 |
| `diagnostics_outputs/compare_models_summary_S88_*` | present | 60 | <0.1 MB | 2026-02-15 → 2026-03-08 |
| `diagnostics_outputs/{family}_diagnostics.json` | only `neural_net_diagnostics.json` | 1 | 4.9 KB | 2026-03-06 21:32 |
| `diagnostics_outputs/training_diagnostics.json` | **absent** | 0 | | |
| `diagnostics_outputs/history/` | present | 114 (103 NN, 4 catboost, 7 root_cause, 0 xgb/lgbm) | 0.4 MB | 2026-02-08 → 2026-03-07 |
| `diagnostics_outputs/llm_proposals/` | present | 44 | 0.1 MB | 2026-02-12 → 2026-03-07 |
| W3 run-id folders | none | 0 | | |
| `diagnostics_history/` (advisor dir) | present | 233 | 0.5 MB | 2026-01-14 → 2026-02-15 |
| `optuna_studies/step5_*` | **none** | 0 | | dir holds 124 `window_opt_*` (Step 1) + `archive/` (10 `window_opt`), 15.1 MB, 2026-03-15 → 2026-11-19 |
| `optimization_results/` (Step 4) | present | 27 timestamped + 1 fixed + 3 `anti_overfit_*` | <0.1 MB | 2025-11-30 → 2026-03-07 |
| `reinforcement_engine_config.json` | **absent** | 0 | | |
| `full_scoring_results/` (Step 3) | present | 14 run dirs, 623 files | 2.0 GB | 2026-01-25 → 2026-03-11 |
| `survivors_with_scores.json` | present | 1 | 0.6 MB | 2026-03-11 17:03 |
| `predictions/history/` | present | 19 | 0.1 MB | 2026-02-08 → 2026-03-07 |
| `predictions/{sealed_pools,pool_grades,outcome_known}.jsonl` | **absent** | 0 | | (writers landed `d1dfa3f`, `2eb65de`) |
| `chapter13_cycle_history.jsonl` | present | 231 lines | 0.5 MB | last write 2026-02-15 |
| `acceptance_decisions.jsonl` | present | 229 lines | 51 KB | last write 2026-02-11 |
| `post_draw_diagnostics.json` | present | 1 | 2.4 KB | 2026-02-15 |
| `telemetry/learning_health.jsonl` | present | 173 lines | 81 KB | last write 2026-02-23 |
| `policy_history/` | present | 51 | <0.1 MB | 2026-02-02 → 2026-02-23 |
| `data/selfplay_runs/` | empty | 0 | | |
| Step 5 logs in `logs/` | 3 files (`s112_step5_4models.log` 3.1 MB Feb 25; `s120_step5_nn*.log`); `logs/reinforcement/` empty | | | |

**Outside the live tree (agent worktrees, `/mnt/scratch/tfm_worktrees`, `_proof`/`proof4c` excluded):**
539 `step5_*` Optuna files, 60.5 MB, 2026-11-23 → 2026-11-28, mostly `ch14diag-land/data` (197),
`ch14diag-land2/data` (186), `ch14-learn/data` (106). 4,083 `*_diagnostics.json` and 5,177
`diagnostics_outputs/history/` files, 2026-11-23 → 2026-11-29. 40 W3 `identity.json`. Walk-forward
`driver.log`: 147, of which 129 are self-test folders. The 18 non-self-test ones are under `e2e-map/data/`
(6) and `anchor-brief2` timing logs (12). These are test and proof runs. They are not the production loop.

## 3. Gaps

**Known facts:**
1. **Per-fold scores are never stored.** The Step 5 study keeps params and the mean CV R² per trial
   (`mpo:2261-2263`). The fold list lives in memory and in a log line. With `load_if_exists=True`, many runs on the
   same data share one study, and nothing in it marks which run added which trial. UNVERIFIED: whether Optuna's
   own trial timestamps are enough to split them.
2. **Fold trials leave no learning curves, no diagnostics and no models** (`mpo:2033-2034`; no `--save-model`
   in the fold argv, `:2012-2020`). Their split NPZs are deleted (`:2139`). A reviewer cannot see how any
   trial other than the final one trained.
3. **Final-model diagnostics are overwritten each run** (`training_diagnostics.py:670-680`;
   `train_single_trial.py:105-107`). Copies survive only through the health-check archive
   (`training_health_check.py:1548-1566`), and only for runs where the health check ran. On the live tree that
   archive holds 103 NN, 4 catboost and **0 xgboost/lightgbm** reports, which matches the audit's note that tree
   families wrote no reports at legacy level (`CHAPTER_14_AUDIT.md:186`).
4. **The live model and sidecar are overwritten** (`mpo:1433-1435`). Earlier ones survive only in compare-mode
   archives (`mpo:226-235`). The live archive covers 18 runs, while there are 60 compare summaries. Why 42 runs
   have no archive folder: UNVERIFIED.
5. **Selfplay fold artifacts are deleted after success** by default (`inner_episode_trainer.py:1129-1131`).
   The live tree has no selfplay episode record (`data/selfplay_runs/` is empty). Telemetry and policy history
   stop at 2026-02-23.
6. **The live tree holds no Step 5 Optuna study.** `optuna_studies/` starts at 2026-03-15, and Step 5 last ran
   live on 2026-03-06. All 539 Step 5 studies on disk are inside worktrees. Whether they survive depends on
   worktree cleanup, and that policy is UNVERIFIED.
7. **The loop's grading records (sealed pools, grades, outcome-known log) do not exist on the live tree yet.** The
   writers are new and the log is inactive.
8. **Most of these paths are gitignored** (`.gitignore:41` `*.json`, `:153` `optuna_studies/`, `:178`
   `models/`), so none of them is backed up through git.

**What a later reviewer could reconstruct from what is kept:** final-model NN curves and probes for about 103
Feb–Mar runs (graded archive copies); per-trial hyperparameters and the mean CV score (worktree studies only);
per-family final scores and models for 18 compare runs; Step 3 feature tables for 14 runs; 19 prediction pools;
231 Chapter 13 cycles and 173 selfplay telemetry lines. **What a reviewer could not reconstruct:** any fold-level
score, any fold or non-final trial learning curve, tree-family reports from legacy runs, the exact training
splits, which model produced which archived report before W3 (no run binding), and any selfplay episode
or fold detail.

## 4. What would have to be kept for a full review (each tied to its writer)

- Per-fold scores per trial, as study user attributes or a side file: `mpo:2177-2263`.
- Fold-trial diagnostics (the deferred piece 3): `mpo:2033-2034` → `train_single_trial.py:105-107, 203-204`.
- Per-run diagnostics files instead of fixed names (W3 already does this when it is on): `training_diagnostics.py:140-150, 659-680`.
- Every final model and sidecar per run, not only in compare mode: `mpo:1344-1383, 1433-1435`.
- A Step 5 study per run, or a run tag on each trial: `mpo:1883, 1915-1921`.
- The training split identity (the training-input record is already on by default): `mpo:3596-3599`; the deleted NPZs, `mpo:2139`.
- Selfplay fold folders and episode records: `inner_episode_trainer.py:189, 1129-1131`; `selfplay_orchestrator.py:1521-1538`.
- The walk-forward output folders kept outside a disposable worktree: `e2e_walk_forward.py:1497-1503`.
