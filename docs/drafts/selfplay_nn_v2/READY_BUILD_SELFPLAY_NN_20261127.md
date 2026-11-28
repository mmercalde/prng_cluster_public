# READY: build of item 3, lane 1 (selfplay trains the neural net)

Date 2026-11-27. Author: Claude (Team Alpha build agent). Worktree
`/home/michael/.local/state/api-agents/worktrees/20261127-195143-s3e-build`, base main `33f21ea`. Source of the
carried work: `origin/selfplay-nn` tip `1338194`, lane 1 only. Nothing was committed, pushed or launched. No GPU and no
rigs were used: every python and test command ran with `CUDA_VISIBLE_DEVICES=""`.

**Null result first.** This build makes no claim that the neural net, or any model, ranks survivors better. No episode
ran on real survivors. The only NN training was on synthetic CPU fixtures (120 rows by 6 columns, and 90 by 5). How
much the NN is worth is measured by the walk-forward (item 7), not here.

## Prior record

1. **Searches run.** None of my own beyond the reading list the lead gave me: `CLAUDE.md`; the design note
   `/home/michael/distributed_prng_analysis/docs/drafts/selfplay_nn_v2/DESIGN_SELFPLAY_NN_20261127.md` (its section 0
   holds the full prior-record search S1 to S6); Beta's review `.../docs/exchange/from_beta/X-SELFPLAY-NN_R1_BETA_REVIEW.md`;
   `logs/e2e_session/OWNER_RULING_item3_scope_20261127.txt`, `OWNER_DIRECTION_selfplay_nn_20261123.txt`,
   `OWNER_DIRECTION_ml_device_20261123.txt`; `git diff 41ad509 1338194` for the five lane-1 files.
2. **Documents that decide this subject:** the scope ruling (items 1 and 2), the device direction, Beta's R1 (Q1 to Q7,
   Finding 1), and lead decisions D1 to D7 in the task brief.
3. **Labels.** Every piece is ALREADY RECORDED as branch work (design section 2) or as a lead decision (D1 to D7).
   NEW in this build: the per-row trainer predictions in `train_single_trial`'s requested-guard return (section 3.3),
   the small-fold rule `NN_MIN_FOLD_ROWS = 3`, and the `cuda:N` mask rule (section 3.2). CHANGES A RULING: none.
4. **Not searched:** the Proxmox host, rigs, ser8 archives, the private repo beyond the branch files above, and any
   project files outside the repository.

## 1. Decisions D1 to D7

| Decision | Status | Where |
|---|---|---|
| D1 scope, lane 1 only | **Built.** The orchestrator's lane-1 hunks were re-applied one by one. Proposer, `LOOP_RESULT_FIELDS`, `episode_transforms`, `record_event` and the LL-12 `target_field`/`feature_set`/`step5_mirror` were not carried. The LL-12 `fit_predict_neural_net`, `X_score` and `_SUBPROCESS_SCORE_PREDS` were removed from the trainer and worker. No lane-3 file was touched | `git diff --stat 33f21ea`: 3 files changed, plus 2 new |
| D2 scale guard, option A | **Built and proven.** An omitted guard means `legacy_zero_std` in both the Python call and the CLI. The new record fields, input hashes and checkpoint keys appear only when a guard is requested. The CLI passes the two keywords only when their flags are given. Step 5 and Step 6 are unchanged. W3 staging and Chapter 14 forwarding were not touched | `train_single_trial.py:497`, `:539-541`, `:592`, `:810`, `:908`, `:1045`, `:1151`; proof in section 5 |
| D3 device | **Built, processor path only.** The caller's mask is never overwritten or widened. A named `neural_net` asks for the card first in every profile. With no CUDA device visible it falls back to the processor with torch threads = n_jobs, and records the requested device, actual device, reason and thread count. If a card was selected and then fails, the fold fails. torch is imported only in the child. Trees stay on the processor in-process; the `gpu` profile is opt-in. **The card path is UNVERIFIED** (no GPU was allowed) | `inner_episode_trainer.py:123`, `:715`; `selfplay_fold_worker.py:90-131` |
| D4 NN-VERIFY | **Built.** Checks: train and validation input hashes; trainer and loaded-wrapper y_mean finite and y_std positive and finite, equal to the training fold's (with the small-std guard); scaler read through `models.inference_bundle.load_nn_scaler` (flag set, finite, shape `(n_features,)`, clamp count 0); predictions finite, one per row, and equal row by row to the trainer's forward pass; aggregate metrics within rtol 1e-3 and atol 1e-6. R2 edge cases are defined up front: R2 = 0.0 on a constant target (the trainer's own rule), and folds under 3 rows are refused for the NN. On failure the NN is excluded, the cause is recorded, the trees finish, and `nn_arm.trees_plus_nn_comparison='incomplete'` | `inner_episode_trainer.py:648-672`, `:756`, `:1001`, `:1286`; `selfplay_orchestrator.py:906`; worker `:143`, `:173` |
| D5 inputs | **Built.** `input_profile`: `selfplay` (default) runs the old body unchanged. `step5` applies Step 5's four exclusions, ordered schema, features-first target lookup, zero-fill, and float32 X and y, on the in-memory survivors after conditioning. Every family in an episode shares one X, y, name list and KFold split. `xy_record` holds the profile, target, ordered schema and dtypes | `selfplay_orchestrator.py:215`, `:320-360`, `:1052`, `:1096` |
| D6 paths | **Built.** `fold_work_root` (default `data/selfplay_runs`) is resolved once against `project_root`. Storage goes under `<root>/<generated id>/folds/<model>_e<NNN>_f<k>/`, and the id is generated per invocation, never taken from `--run-id`. Folders are created exclusively; if one exists, `_r1` to `_r99` are tried, then the fold fails. Paths are absolute before the child's cwd is set. The child's TMPDIR, XDG_CACHE_HOME and MPLCONFIGDIR are inside its fold folder. The candidate, telemetry and policy_history paths are unchanged | `selfplay_orchestrator.py:218`, `:449`; `inner_episode_trainer.py:674-712`, `:857` |
| D7 n_jobs cap | **Built, off by default.** `n_jobs_cap=False`. Checked: the tracked config keeps n_jobs 22 (section 6) | `inner_episode_trainer.py:193`, `:205`; `selfplay_orchestrator.py:210` |

## 2. Beta R1 questions and Finding 1

| Item | Status |
|---|---|
| Q1 scope / NN-Q, NN-A | Built as D1. NN-Q and NN-A are not used as gates. The LL-12 seam was left out |
| Q2 option A | Built as D2, with the identity proof in section 5 |
| Q3 parity and NN-VERIFY | Built as D4. The effective params, seed, dropout_override, batch_mode, normalize/leaky flags, scale_guard and near_constant_rel_spread are recorded per fold (`record['effective']`). The worker calls with named arguments and `enable_diagnostics=False`, and passes no diagnostics_options or binding (`selfplay_fold_worker.py:143`). A G-SIG test of the real call is the test agent's job |
| Q4 LIVE objection (mask overwrite) | Fixed in code (`inner_episode_trainer.py:715`). An empty, `none` or `-1` mask is kept exactly as set. Unset becomes `'N'`. A list or UUID mask becomes its N-th entry; out of range raises. A processor request narrows to `''`. Only the empty-mask spawn was exercised (section 6). Unset, nonzero and UUID masks were not driven through a real spawn: **UNVERIFIED** |
| Q5 inputs | Built as D5 (float32 X and y; in-memory survivors; four exclusions) |
| Q6 default and mutants | **Not done by me.** That is the test agent's suite (`tests/test_selfplay_nn.py`, not written here). My own default checks are in sections 5 and 6 only |
| Q7 merge and paths | Built as D2 and D6. The new fields are absent on the omitted-guard path (proven). The W3 suite is green (section 4). The lane-1 records are only attached off the trees-only default |
| Finding 1 | A record item for the design and request documents. No code change. Not done in this build |

## 3. What was built

### 3.1 `train_single_trial.py` (D2)
- Two keywords appended after `binding` (`:497`). An omitted guard resolves to legacy, and no new import runs (`:539-541`).
- `value_constant` goes through `utils/nn_feature_scaler.py`. The legacy lines are unchanged.
- Hashes, checkpoint keys and return fields only when requested (`:592`, `:810`, `:908`).
- CLI `--scale-guard` (default None) and `--near-constant-rel-spread` come after main's blocks (`:1045`). The call site
  builds `_sg_kw` only from given flags (`:1151`).

### 3.2 `inner_episode_trainer.py`
- Guard narrowed to `random_forest` (`:438`).
- `DEVICE_PROFILES` set so the NN asks for `cuda:0` in both profiles (`:123`).
- `NN_OPTION_DEFAULTS['scale_guard']='value_constant'` (`:135`).
- Subprocess dispatch, `subprocess_env_for_device` (D3), `_verify_nn_fold` (D4), `_train_fold_subprocess` (D6
  folders), `nn_arm_status`, and the NN failure record in `train()` (`:1286`).
- CLI flag `--n-jobs-cap`.

### 3.3 `selfplay_fold_worker.py` (new)
- Signature check against main's `train_neural_net` plus the two D2 keywords (`:53`).
- Device discovery in the child (`:90-131`).
- Named-argument call (`:143`).
- Read-back through `load_nn_scaler` and `NeuralNetWrapper.load` (`:173`).
- The trainer's per-row predictions move to `preds.npz`, not into the JSON.

### 3.4 `utils/nn_feature_scaler.py` (new)
The branch file, with the default changed to `legacy_zero_std` and `SCALE_GUARD_SELFPLAY='value_constant'` added (`:44-45`).

### 3.5 `selfplay_orchestrator.py`
- Lane-1 fields (`:195-218`), `cap_n_jobs()` running only under the flag, `EpisodeResult.inner_run_record`, `xy_record` and
  `nn_arm`. All three are dropped from `to_dict()` while None.
- `survivors_to_xy_step5`.
- Run storage id and absolute root (`:449`).
- Lane-1 records attached only off the trees-only default or when `--episode-record` is given (`:1089`).
- CLI flags `--model-types`, the device flags, `--input-profile`, `--fold-work-root` and `--episode-record`. A relative
  record path goes under the run folder. `--subprocess-work-dir` is refused with a pointer to `--fold-work-root`.

## 4. Names changed against the branch (the test agent should read this)

- `utils.nn_feature_scaler.SCALE_GUARD_DEFAULT`: value `'value_constant'` → `'legacy_zero_std'`. New: `SCALE_GUARD_SELFPLAY`.
- `NN_OPTION_DEFAULTS['scale_guard']`: `None` → `'value_constant'`. `None` passed in still resolves to `value_constant`.
- `DEVICE_PROFILES['cpu']['neural_net']`: `'cpu'` → `'cuda:0'` (D3). An explicit `model_devices={'neural_net':'cpu'}` still works; it narrows the mask to `''`.
- `subprocess_env_for_device`: same signature and return `(env, inproc_device)`. The mask behaviour is new (D3).
- `TrainerConfig`: new `fold_work_root`, `run_storage_id`, `episode_tag`, `n_jobs_cap`. `subprocess_work_dir` is now the exact folds folder (a relative path resolves against code_root).
- `SelfplayConfig`: `subprocess_work_dir` **removed**. New: `input_profile`, `fold_work_root`, `n_jobs_cap`. Not carried: `proposer*`, `target_field`, `feature_set`, `exclude_features`.
- `EpisodeResult`: not carried: `episode_transforms`, `episode_policy_fingerprint`, `proposal_record`. `xy_record` content changed (D5). New: `nn_arm`. `LOOP_RESULT_FIELDS` → `LANE1_RESULT_FIELDS`.
- Removed: `fit_predict_neural_net`, `_SUBPROCESS_SCORE_PREDS`, the `X_score` parameter, `survivors_to_xy`, `resolve_step5_mirror`, `FEATURE_SETS`.
- New: `NNVerifyError`, `NNFoldTooSmallError`, `r2_trainer_convention`, `generate_run_storage_id`, `make_fold_dir`, `nn_arm_status`, `NN_MIN_FOLD_ROWS`, `NN_ROW_RTOL`, `NN_ROW_ATOL_REL`, `survivors_to_xy_step5`, `STEP5_EXCLUDE_FEATURES`, `STEP5_TARGET_FIELD`, `INPUT_PROFILES`, and worker `mask_allows_no_card`.
- `_verify_nn_fold` gains the keywords `worker_checks` and `row_preds`.
- Worker `EXPECTED_NN_PARAMS` gains `diagnostics_options` and `binding`.
- The worker result record gains `device_actual`, `device_fallback_reason`, `scaler_check`, `wrapper_y` and `effective`.
- The `train_single_trial` requested-guard return gains `train_preds_original_scale` and `val_preds_original_scale`.

## 5. sha256 of changed and new files

```
e9fd7fd360e5b085ec16c4d42408279310676252881aa02c479d4ff3f78705f7  inner_episode_trainer.py
5e5636c66670c0d90497d2794d7f465e3370acf823b0e6db44a583e1be8f0a3c  selfplay_orchestrator.py
7261132065e22dbb44a7cd3ad6624b26dd2286ca3d07399104d0ee601d19357b  selfplay_fold_worker.py        (new)
e9d92cc3daa30ce373bf3dc9f36aa6dd3dc5eee5e1065dcd8f7a30654df65c85  utils/nn_feature_scaler.py     (new)
37cb744c7a03590f199bfed49d5805d93343ab09e99496a1da90007667195670  train_single_trial.py
```

## 6. Suite runs (exact result lines, in order)

All runs used `CUDA_VISIBLE_DEVICES=""`, `taskset -c 0,1,7 nice -n 10`, and output under `data/s3e_build/suites/`. The
suites ran one after another.

1. `test_1b_step6_nn_refusal.py --out data/s3e_build/suites/1b` (relative path): `[1b] gates 7/8   mutants killed 9/9`.
   Red: `S6NN.cli_exit_codes`. **Cause: my invocation.** The runner does `chdir` and then reads relative paths. A manual
   rerun of the runner with absolute paths returned rc 4 as expected.
2. Same suite, absolute `--out .../1b_abs`: `[1b] gates 8/8   mutants killed 9/9` / `COMPLETION SENTINEL: PASS (8/8 gates, 9/9 mutants killed)`.
3. `test_ll6_inference_bundle.py --out .../ll6`: `13/14 gates pass; mutants killed 13/13`. Red: `LL6.no_write_outside_out`.
   **Cause: my invocation.** I redirected the log to `data/s3e_build/suites/ll6.log`, which is outside `--out`, and the
   gate saw it change.
4. Same suite, `--out .../ll6c`, log captured by the harness: `14/14 gates pass; mutants killed 13/13; wall 274.9 s; RSS self 582 MB, largest child 609 MB`.
5. `pytest tests/test_flag_model_binding.py`: `60 passed in 52.47s`.
6. `test_ch14_diag_land_defaults.py --out .../ch14_land`: `85/86 gates pass; mutants killed 9/9`. Red:
   `R2.worker.new_legacy_boundary_weights_predictions_equal_base`, boundary `(False, True, True)`. **A real defect in my
   code.** The CLI passed `scale_guard=None, near_constant_rel_spread=None` explicitly, so the kwargs at the boundary
   differed from base. **Fixed**: the keywords are now passed only when their flags are given (`train_single_trial.py:1151`).
7. Same suite after the fix, `--out .../ch14_land2`: `86/86 gates pass; mutants killed 9/9; wall 451.3 s; child peak RSS 625.7 MB`.
8. `pytest tests/test_ch14_diag_wave1.py`: `37 passed, 14 warnings in 36.11s`.
9. `pytest tests/test_ch14_diag_wave2.py`: `37 passed, 4 warnings in 10.97s`.
10. `pytest tests/test_flag_model_binding.py` (after the fix): `60 passed in 49.13s`.
11. `test_1b_step6_nn_refusal.py --out .../1b_after_fix` (after the fix): `[1b] gates 8/8   mutants killed 9/9` / `COMPLETION SENTINEL: PASS`.

`test_ll6_inference_bundle.py` was not rerun after the fix in run 6. The fix only changes which keywords the
`train_single_trial` CLI passes when the flags are omitted, which makes the call equal to base. It is still a rerun that
was not done.

## 7. D2 identity proof

`data/s3e_build/d2/d2_identity.py` imports the `33f21ea` file (`git show 33f21ea:train_single_trial.py` →
`data/s3e_build/d2/tst_base_33f21ea.py`) and the new file. Both train on the same CPU fixture with the same seeds and no
guard. Output after the fix, `data/s3e_build/d2/d2_identity_output_after_fix.txt`:

```
return keys equal: True []
return values differing (excl checkpoint_path basename): {}
checkpoint key set equal: True ['best_epoch', 'dropout', 'feature_count', 'hidden_layers', 'normalize_features', 'scaler_mean', 'scaler_scale', 'state_dict', 'use_leaky_relu', 'y_mean', 'y_std']
checkpoint contents identical: True
value_constant adds return keys: ['near_constant_rel_spread', 'scale_guard', 'scaler_record', 'train_input_sha256', 'train_preds_original_scale', 'val_input_sha256', 'val_preds_original_scale']
value_constant adds checkpoint keys: ['scale_guard', 'scaler_record']
```

The CLI with no guard flag, base against new (`d2_cli_output_after_fix.txt`):
`CLI stdout key sets equal: True []` / `CLI checkpoint key sets equal: True`. The CLI does not seed, so only key sets
are compared there. Values are compared in the seeded Python run above, and in ch14_land2's seeded worker boundary gate.

## 8. Other checks (scratch, `data/s3e_build/`)

- `smoke1.py`: lightgbm plus neural_net, 3 folds, mask `""`.
  - NN fold record: `device_requested cuda:0`, `device_used cpu_fallback`, `device_actual cpu`, `device_fallback_reason no_card_in_caller_mask`, `torch_threads 2`.
  - NN-VERIFY: pass, with row parity max abs diff 0.0 on train and val, and clamp count 0.
  - `nn_arm`: complete. `torch in parent: False`.
- Orchestrator with the tracked config: `n_jobs 22 cap False profile selfplay`. Root resolves to `data/selfplay_runs`.
  `details wanted False`, so no lane-1 fields appear on the default. `torch imported: False`.
- `survivors_to_xy_step5` on a 2-row fixture, with conflicting top-level and nested `holdout_quality` and one missing
  feature: names `['a','b']`, float32 X and y, nested target preferred, missing value zero-filled. The `selfplay` profile
  output is unchanged (float64, `holdout_hits` target).

## 9. UNVERIFIED or not done

- **The card path is UNVERIFIED** (the GPU was not allowed): selection, the no-silent-fallback rule on a card failure,
  `cuda:N` within a nonzero or UUID mask, and the opt-in GPU trees.
- `tests/test_selfplay_nn.py` (the test agent's file) was not written or run here. Nothing outside section 8 exercises
  NN-VERIFY failure paths, scaler or target-statistic mutations, the small-fold rule, constant-target folds, D6 retry and
  reused `--run-id`, the write-boundary checks, or Beta Q6's pinned default comparisons.
- A selfplay run with `scale_guard='legacy_zero_std'` should fail NN-VERIFY on the input hash (float64 training arithmetic
  against Step 6's float32 arithmetic). This is by reading only. It is the intended fail-closed result, not run.
- The `inner_episode_trainer.py --output` JSON now holds the new `TrainerConfig` keys. Whether any reader depends on that
  file is UNVERIFIED.
- After a successful run, the fold folders are removed, but `<root>/<id>/folds/` stays (empty).
- The orchestrator has not run a full episode with `neural_net` named. No attack agent has reviewed the code. There was
  no Beta round. The ll6 suite was not rerun after the run-6 fix.
- Scratch left in `data/s3e_build/` (untracked, under `data/`). It includes `.py` files, which can trip the Phase-4
  untracked-`.py` gate (memory note `phase4-gate22-untracked-py-sensitivity`). Remove it before that gate runs.
