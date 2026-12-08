# Step 5 rerun on run06r2c data, 2026-12-08: result (facts only)

## Prior record

- Searches: `/bin/grep -n 'B116\|B10 /\|R-22' docs/TODO_CONSOLIDATED.md` at `50222bb`; `ls logs/e2e_session/ | grep 20261208` (main checkout).
- Found: row B116 (run06r2c Step 5 finding, the run this reruns); row B10 (split-seed replicates); the R-22 row in §0 (landed `d6b2e54`); owner 08:56 "lets also -in parallel get run5 rerun going" (`logs/e2e_session/OWNER_RULING_run3_series_20261208.txt`).
- Labels: the rerun ALREADY RECORDED (B116, B10); XGBoost `final_fit_settings` absent: NEW (row B121); children at 5 folds: NEW (row B119).
- Not searched: the host, ser8 archives, the private repository, project files not in the repository.

## Source

`/mnt/scratch/step5_rerun_20261208/logs/step5_rerun.log`, 1425 lines, sha256 `cd8efc968cc9e8a1fa279ce76e4de1b5bcfc39692d54274d0d71b37b8e9dcc56`.
Script `docs/drafts/step5_rerun_20261208/run_step5_rerun.sh`, sha256 `88d7ce0cd9e11dab29ebd6211f163cb0c1c3c61d64d1659c2ea4bb088bab55ad` (the log's line 2 gives the same value).

## Run

- Clone `/mnt/scratch/step5_rerun_20261208/repo`, HEAD `6b7f2c3` (clean). VM 101, one RTX 3080 Ti, Python 3.10.12.
- Command (log :24): `meta_prediction_optimizer_anti_overfit.py --survivors survivors_with_scores.json --lottery-data train_history.json --compare-models --trials 20 --output-dir models/reinforcement --enable-diagnostics --model-type catboost --enable-vmap --k-folds 20 --binding-run-id s5-20261208T171028Z-86976d31 ... --diagnostics-level full`
- Split seed 42 (default), permutation sha256 prefix `ac97ad21fb7179ae`; n_test 2464; 12,323 survivors, 89 features, feature schema hash `7733d30a913545ca`.
- Wall time: Step 5 `rc=0 wall_seconds=1217`, 17:10:24Z to 17:30:45Z (09:10-09:30 PST).

## Input hashes (equal before and after; log `inputs.sha256`)

| File | sha256 |
|---|---|
| survivors_with_scores.json | `5e01f0a8eec2d7ed5b39eb3a5cd9d9b7f933ac0cbfbdaab3671a932a5c8fdfda` |
| train_history.json | `520843789e34481465729c36b3365cb225e2f36c61de3f5017f49b6dcf26b41d` |
| holdout_history.json | `68ce2e62b31386c91f5b2b7b16139d29912b4d8d94ccbcbbdf9295169dc86df1` |
| diagnostics_outputs/model_skip_registry.json | `e5efbcd23e0ac835175f1dd0a2d45ae0af9f714f615b00739c364a8c13ecbdbd` |
| watcher_policies.json | `520be288e135f0f4a0df2ac44f1c1faddcce56c67ad83320bd1dee34f609b37c` |

Code at `6b7f2c3`: `meta_prediction_optimizer_anti_overfit.py` `db3584b4…`, `train_single_trial.py` `ddf26774…`, `training_diagnostics.py` `53efad9d…`, `training_health_check.py` `35c012dc…`.

## Compare table (log :1298-1424; pre = run06r2c `S88_20261207_015929`, rerun = `S88_20261208_171031`)

| Family | test r2 pre | test r2 rerun | diff | duration s pre / rerun | final_fit_settings.match | split seed |
|---|---:|---:|---:|---|---|---|
| neural_net | -0.004797577857971191 | 0.003494441509246826 | +0.00829202 | 456.98 / 469.42 | true, mismatched [] | 42 |
| lightgbm | -0.002021068804082926 | 0.001016234929685389 | +0.0030373 | 72.52 / 84.78 | true, mismatched [] | 42 |
| xgboost | -0.003023862838745117 | 0.0012514591217041016 | +0.00427532 | 78.43 / 82.41 | (absent); chosen and built_with (absent) | 42 |
| catboost | 0.00583998881204173 | 0.0028650464007645704 | -0.00297494 | 95.12 / 532.90 | true, mismatched [] | 42 |

- Winner (best effort): pre catboost 0.00583998881204173; rerun neural_net 0.003494441509246826. All eight child return codes 0.
- NN Optuna best_value: pre 0.0018878698348999024, rerun 0.002605879306793213. Tree families: Optuna fields (absent) in both.
- CatBoost iterations: pre 362, rerun 524 (depth 8 both). Rerun `step5_study_marker` `_r22`; `optuna_study_reuse.reused` null.
- Summaries: pre `compare_models_summary_S88_20261207_015929.json` sha256 `e0073c5c…`, rerun `compare_models_summary_S88_20261208_171031.json` sha256 `fc8cd5d5…`.
- The pre run's split was unseeded (B10 note); the two splits are not the same, so each diff mixes the code change and the split change.
- Children ran at 5 folds although `--k-folds 20` was passed (row B119; kept for like-for-like).

## Not in this landing

Split-seed replicates (row B10; plan `docs/drafts/step5_replicates_20261208/`) are running: at 10:33 PST the POST lane had finished replicates 1-2 (rc 0) and was on 3 of 5. Their summary (`/mnt/scratch/step5_replicates_20261208/logs/summary.txt`) is not written yet and is not part of Land 9.
