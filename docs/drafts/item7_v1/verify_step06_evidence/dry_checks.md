# Dry checks behind VERIFY_STEP0_6_UNVERIFIED_POINTS_20261201.md

All run on VM101, CPU only (`CUDA_VISIBLE_DEVICES=""`), from a scratch folder beside the worktree
(`/mnt/scratch/tfm_worktrees/sub/20261201-104305-s35b_verify06.evaldry.YUm0`, deleted afterwards), at `32335aa`.
No step was dispatched, no ssh, no network, no draw value printed. Afterwards `git status` in the worktree was
clean and `find -newer` over the main tree and `~/skipsw_run_i` found no new file.

## D1. evaluate_results on synthetic files (B14)

`WatcherConfig(use_llm=False, manifests_dir=<worktree>/agent_manifests, halt_file=<scratch>/halt_dry)`.
For each step 0-6, three result dicts (`{"success": True, "return_code": 0}`, `{"success": False, "return_code": 1}`,
`{}`), each with the step's `success_condition` file present (synthetic, passes the content rules) and absent.
`evaluate_results(step, results, 1)` only; `execute_decision` was not called, so no halt file (checked: absent).

Result (action, parse_method):

| step | exit 0, file present | exit 0, file absent | exit 1 (either) | no `success` key, present / absent |
|---|---|---|---|---|
| 0 | proceed, file_exists | proceed, skip_on_fail | proceed, skip_on_fail | proceed / proceed (skip_on_fail) |
| 1-6 | proceed, file_exists | escalate, file_exists | escalate, step_failed | proceed / escalate |

No `retry` and no `heuristic` or LLM parse method appeared for any step.

## D2. The argv WATCHER builds for Steps 2-6 (B7, B11, B12, B13)

Real `WatcherAgent.run_step(step, params)` with these stubs only: `_ensure_execution_set` returns an object,
`_run_preflight_check` returns `(True, "stub")`, `check_output_freshness` returns stale,
`_P05_DATASET_PARAM_KEYS = ()` (so the dataset path is not rewritten), `_run_step_streaming` records `cmd` and
returns rc 0. `params` = the key set of `~/skipsw_run_i/logs/stage4/params.json` with placeholder values (the
seven pin keys left out: the CLI moves them out of ordinary params).

```
2: bash run_scorer_meta_optimizer.sh 100
3: bash run_step3_full_scoring.sh --survivors bidirectional_survivors_binary.npz --config optimal_scorer_config.json --train-history train_history.json --holdout-history holdout_history.json --chunk-size 1000 --jobs-file scoring_jobs.json --prng-type java_lcg --mod 1000 --batch-size 100
4: python3 adaptive_meta_optimizer.py --window-results optimal_window_config.json --lottery-data train_history.json --mode full --apply
5: python3 meta_prediction_optimizer_anti_overfit.py --survivors survivors_with_scores.json --lottery-data train_history.json --compare-models --trials 20 --output-dir models/reinforcement --enable-diagnostics --model-type catboost --enable-vmap --k-folds 20 --binding-run-id <new> --binding-run-started-at <now> --diagnostics-level full
6: python3 prediction_generator.py --config reinforcement_engine_config.json --survivors-forward forward_survivors.json --survivors-reverse reverse_survivors.json --lottery-history daily3.json --k 20 --k 20 --models-dir models/reinforcement
```

In a real run `daily3.json` in Step 6 is rewritten to the frozen absolute path by P0.5.

## D3. Step 5 refusal from fcd2aeb (B12)

```
A: meta_prediction_optimizer_anti_overfit.py --survivors <missing> --lottery-data <missing> --trials 1 --model-type catboost --persistent-workers --enable-vmap
   rc=1, the S96B_OLD_PATH_DISABLED_REASON line printed (step5_guard_with_persistent_workers.log)
B: same, without --persistent-workers, with --enable-vmap --k-folds 20 --enable-diagnostics --diagnostics-level full
   rc=1 from FileNotFoundError on the missing input; refusal text absent (step5_guard_manifest_defaults.log)
```

## D4. NN checkpoint keys (B12, 8128dcb)

`torch.load(map_location="cpu")`, key names only, of two existing NN checkpoints:
`~/tfm_worktrees/e2e-map/data/e2e_runH/step45/neural_net/models/reinforcement/best_model.pth` (run H, 2026-11-23) and
`~/distributed_prng_analysis/models/reinforcement/compare_models/S88_20260308_030811/neural_net/best_model.pth`
(a compare-models child, March). Both hold `normalize_features=True`, `scaler_mean`, `scaler_scale`, `y_mean`, `y_std`.

## D5. TRSE run time (B7)

`trse_step0.py --lottery-data ~/skipsw_run_i/daily3-20260801T145551443433Z-513648160d35.json --output <scratch> --k-clusters 5 --recommended-window-size 8 --force --quiet`,
twice: rc 0, wall 3.76 s and 4.07 s, RSS about 145 MB (`trse_step0_timing.txt`). The output went to scratch and was
not printed.
