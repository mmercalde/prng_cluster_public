# READY: second code fix pass, item 3 lane 1 (G1, G2, G3)

Date 2026-11-27 (finished early 2026-11-28 UTC). Team Alpha code fix agent. Worktree
`/home/michael/.local/state/api-agents/worktrees/20261127-235224-s3j-fix2code`, base main `33f21ea`, with the
item 3 landing set copied in byte for byte. All 8 sha256 matched `/home/michael/tfm_worktrees/_proof/i3_A_logs/MANIFEST.txt`.
Nothing was committed, pushed or launched. No GPU, no rigs, no ssh, no relay. Every python run used `CUDA_VISIBLE_DEVICES=""`.
No taskset and no core limit (owner ruling 2026-11-27). `tests/` was not edited.

**Null result first.** This pass says nothing about hit rate. All fixtures are synthetic and CPU only. Of the 3 G items, 3 are
built, and all 7 of Beta's reproducer cases (plus 2 added cases) now hold. All 3 suites run are green: 29 of 29 gates and
36 of 36 mutants; 8 of 8 gates and 9 of 9 mutants; 60 of 60 tests. There is **one default-behaviour change**: no candidate is
emitted from an `error` result (section 2).

## Prior record

1. **Searches run.**
   `/bin/grep -rln "no_winner\|episode.record\|trainer_unavailable\|input_failure"` over `docs/PROJECT_FILE_CATALOG.md`,
   `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`,
   `docs/LEADS.md` and `docs/exchange/` in this worktree. I also ran
   `/bin/grep -rln "no_winner\|trainer_unavailable\|input_failure"` over `/home/michael/distributed_prng_analysis/docs/exchange/`.
   Neither search found anything. I also read the brief's reading list.
2. **Documents that decide this subject.** Beta R2 Q1 and Q4
   (`/home/michael/distributed_prng_analysis/docs/exchange/from_beta/X-SELFPLAY-NN_R2_BETA_REVIEW.md:40-42`, `:60-61`).
   The design's record path (`$L/docs/drafts/selfplay_nn_v2/DESIGN_SELFPLAY_NN_20261127.md:300-308`). The first fix report,
   F1 (`$L/docs/drafts/selfplay_nn_v2/READY_FIX_CODE_SELFPLAY_NN_20261127.md`, section 1). The lead rulings G1 to G4 in
   this pass's brief. Here `$L` is `/home/michael/tfm_worktrees/_land_item3`.
3. **Labels.** G1, G2 and G3 are ALREADY RECORDED as Beta R2 Q1 LIVE findings and lead rulings. The code that builds them
   is NEW. Two findings are also NEW: the default-path mock candidate (section 2) and the telemetry buffer exclusion
   (section 1, G1). G4 is a test edit for the suite agent and is not built here. CHANGES A RULING: none.
4. **Not searched.** The host, ser8 archives, the private repository, project files outside the repository, and other
   worktrees, except for copying the D2 script from the first fix pass.

## 1. G items

Lines are in this worktree's `selfplay_orchestrator.py` (sha256 `ab2d8a51`) unless marked otherwise. The reproducer is
`data/fix2/repro_q1.py.txt` (it ran as `.py`; it was renamed so the landing gate does not trip on it). Its outputs are
`data/fix2/repro_before.out` (the landing set as copied) and `data/fix2/repro_after.out`.

| Item | Built | Where | Before | After |
|---|---|---|---|---|
| **G1** No-winner episode keeps its NN evidence | Built. When lane-1 details are wanted and `train_best()` gives no winner, the episode returns a `no_winner` result. That result has `model_type 'none'`, fitness 0.0, the per-model `inner_run_record`, the `xy_record`, `nn_arm` from `nn_arm_status`, and `episode_failure {cause, cause_code 'no_winner'}`. `run()` appends it, writes the episode record, then skips the best-fitness update, `episodes_completed` and candidate emission. Telemetry gets the entry with `status 'no_winner'` plus the three link fields. `main()` exits 1 when no episode has a winner. The trees-only default still raises as at 33f21ea | `:1049-1083` (no-winner branch); `:1118-1150` (`_no_winner_result`); `:324-329`, `:339` (EpisodeResult `status`, `episode_failure`, dropped when None); `:353-357` (names); `:706-713` (`run()` skip); `:801-803` (telemetry status); `:1657-1659` (exit). `modules/learning_telemetry.py:157-160`, `:322`, `:364-373` (`status` field; a `no_winner` entry is logged but left out of the fitness and timing buffers and the snapshot counts) | A, NN-only with 4 survivors over 3 folds: `record_episodes: []`, no telemetry entry. This is Beta's fault | A: `record_episodes [{status no_winner, model_type none, nn_arm {status incomplete, cause_code fold_too_small, ...}}]`, `inner_run_record` present, telemetry entry has status, nn_arm, run_storage_id and episode_record_path, no candidate, no policy_history file. D (added), `lightgbm` alone with string features and `--episode-record rec.json`: `no_winner`, `nn_arm not_requested`, cause names the LightGBM error, no candidate |
| **G2** Input and trainer failures when opted in | Built. With lane-1 details wanted, three cases now return `_no_winner_result` with `model_type 'error'`: a survivors load failure (empty or unreadable) gives `cause_code 'input_failure'`; an X, y build failure gives `'input_failure'`; the trainer-unavailable fallback gives `'trainer_unavailable'`, with no mock. A named NN gets `nn_arm_failed` (`status incomplete`, same keys as `nn_arm_status`). An NN that is not named gets `not_requested`, and the cause is in `episode_failure`. `run()` never emits a candidate from `model_type 'error'` (`:735-737`). The import fallback now defines `generate_run_storage_id` (same format) and a split-only `parse_model_types`, so the run folder and the CLI `--model-types` exist without the trainer | `:141-152` (fallbacks); `:360-373` (`nn_arm_failed`); `:535` (storage id always made); `:901-908` (trainer unavailable); `:926-932` (load failure); `:986-1000` (X, y failure); `:735-737` (no emission from error) | B empty with NN named, and B unreadable: candidate emitted with `model_type error`, and candidate and telemetry `nn_arm` both `not_requested`. Trainer unavailable with NN named: a `mock` candidate was emitted, `nn_arm not_requested`, and no record was written (`run_storage_id` None) | B empty: `no_winner`, `incomplete`, `input_failure`, cause `ValueError: Empty survivors file`, no candidate. B unreadable: same, with `JSONDecodeError`. Trainer unavailable (flag toggled): `no_winner`, `incomplete`, `trainer_unavailable`, record written, no candidate. **Real import failure through the CLI** (`sys.modules['inner_episode_trainer']=None`, `--model-types neural_net`, `data/fix2/cli_noimport/console.log`): record at `data/selfplay_runs/<id>/episode_record.json` with `no_winner error incomplete trainer_unavailable`, `Candidates emitted: 0`, exit 1. X, y failure (`[1,2,3]`, NN named, `data/fix2/xy_fail.out`): `no_winner incomplete input_failure`, no candidate |
| **G3** Record path boundary | Built. `resolve_episode_record_path`: an absolute path is used as given. A relative path resolves under the run folder, and after `resolve()` the run folder must be one of its parents. Otherwise it raises ValueError, naming the given path, where it resolved to, and the run folder. The check runs in `__init__` through a new trailing `episode_record=` argument, before telemetry makes any folder. `main()` passes the argument. `set_episode_record_path` uses the same check | `:376-392`; `:518`, `:549-551`; `set_episode_record_path` `:1287-1292`; `main()` `:1650` | C `../episode_record.json`: written to `.../selfplay_runs/episode_record.json`, one level above the run folder (`record_inside_run_dir false`, `sibling_record_written true`) | C: `ValueError: --episode-record '../episode_record.json' resolves to .../selfplay_runs/episode_record.json, outside the run folder .../selfplay_runs/<id>`, and **no file is written in the case folder** (`files_written_in_case_dir: []`). Through the CLI (`data/fix2/cli_dotdot/`): the same ValueError, exit 1, and the folder holds only `console.log`. Nested `sub/rec.json`: written to `<run folder>/sub/rec.json`, inside the run folder |
| G4 | Not mine. It is a `tests/` edit for the suite agent. `tests/test_ch14_diag_land_defaults.py` is unchanged from the landing set (cmp) | n/a | n/a | n/a |

**Behaviour choices the lead should confirm.**

- A no-winner telemetry entry is logged but left out of `_fitness_buffer`, `_timing_buffer`, `models_trained_total` and the
  best-fitness track, and it triggers no snapshot update (`modules/learning_telemetry.py:364-373`). Without this, a
  placeholder fitness of 0.0 would count as a trained model in the learning-health snapshot. The default `error` entry is
  not changed: it still enters the buffers, as at 33f21ea (after-run `B_empty_trees_default`: `snapshot_models_trained 1`).
- A no-winner episode does not count in `episodes_completed`, and `main()` exits 1 when every episode is a no-winner. This is
  the exit code the NN-only case already gave before the fix (the episode was dropped, `results` was empty).
- `model_type` is `'none'` for a train_best no-winner and `'error'` for input and trainer failures. Both have
  `status 'no_winner'`.
- Exceptions raised inside `train_best()` itself, and the `TrainerConfig` construction, still drop the episode as before. G2
  does not name these paths. UNVERIFIED whether any ordinary input reaches them.

## 2. G2 default-path answer

**Yes: 33f21ea emits a candidate from an `error` result under the tracked threshold.** `configs/selfplay_config.json:3` sets
`"min_fitness_threshold": -1.0`. The load-failure path returns `model_type="error"` and `fitness=0.0`
(`git show 33f21ea:selfplay_orchestrator.py`, line 711), and the emission check is `fitness >= min_fitness_threshold`
(same file, line 533). So 0.0 >= -1.0 emits.

Exact input: the CLI with the tracked config, an empty survivors list `[]`, the trees-only default, run from a scratch
folder:
`selfplay_orchestrator.py --config configs/selfplay_config.json --survivors <scratch>/empty.json --single-episode --project-root <scratch>`.

- 33f21ea's orchestrator, trainer and telemetry (`git show` copies; folder `data/fix2/cli_default_base33/`): `✅ Candidate
  written to: learned_policy_candidate.json`, with `model_type error`, `fitness 0.0` and `status candidate`, plus
  `policy_history/policy_selfplay_..._ep001.json`. Exit 0.
- This worktree (`data/fix2/cli_default_new/`): `⛔ No candidate: episode 1 has no trained model (error result)`. No
  candidate file and no policy_history. Exit 0. Console lines 1-37 match 33f21ea apart from run ids, pids and paths.

**The one default-behaviour change:** `selfplay_orchestrator.py:735-737`. An `error` result is never emitted. On the default
path, nothing else changes: the result's key set, its telemetry entry and the exit code are the same.

**Not changed, reported for the lead.** On the trees-only default, the trainer-unavailable fallback still returns a
`model_type 'mock'` result with fitness 0.5 and emits it as a candidate (`selfplay_orchestrator.py:909-919`). Proof: CLI with a
real import failure, `data/fix2/cli_noimport_default/console.log`, which shows `using mock` and `Candidate written`, exit 0. This
is 33f21ea behaviour. The ruling covers `error` results only, so I left it alone.

## 3. sha256 of changed files (this pass)

```
ab2d8a51212ab362655c17914c3298553f43b500a1622417468458730935d8eb  selfplay_orchestrator.py        (landing set b5ec5531)
430dd19cdb3e0c823f84f10b8750756caa2ca437d60f6d1873d6fcc9753cb61f  modules/learning_telemetry.py   (landing set 72c04a90)
```

The other 6 files are unchanged from the landing set (cmp equal): `inner_episode_trainer.py df01c84b`,
`selfplay_fold_worker.py 773cd2e8`, `train_single_trial.py 37cb744c`, `utils/nn_feature_scaler.py e9d92cc3`,
`tests/test_selfplay_nn.py df5a57c8`, `tests/test_ch14_diag_land_defaults.py dd2d1200`.
The diffs against the landing set are in `data/fix2/selfplay_orchestrator.fix2.diff` and
`data/fix2/learning_telemetry.fix2.diff`.

## 4. Suite results (exact lines, one run each, run one at a time)

1. `tests/test_selfplay_nn.py all --parallel 2` (as copied; log `data/fix2/suites/selfplay_nn.log`):
   `RESULT gates 29 passed, 0 failed, 0 skipped of 29 (skipped: none); mutants 36 killed, 0 not killed, 0 skipped of 36; wall 500s; summary /home/michael/.local/state/api-agents/worktrees/20261127-235224-s3j-fix2code/data/selfplay_nn_v2_tests/run_20261127_235629/summary.json`
2. `tests/test_1b_step6_nn_refusal.py --out <abs>/data/fix2/suites/1b`: `[1b] gates 8/8   mutants killed 9/9   44.9s` /
   `COMPLETION SENTINEL: PASS (8/8 gates, 9/9 mutants killed)`
3. `pytest tests/test_flag_model_binding.py`: `60 passed in 48.70s`

## 5. D2 identity

`train_single_trial.py` is unchanged: sha256 `37cb744c7a03590f199bfed49d5805d93343ab09e99496a1da90007667195670`, the same as
the manifest. The first fix pass's D2 script was re-run here with only its output folder changed
(`data/fix2/d2/d2_identity.py.txt`). It compares against `git show 33f21ea:train_single_trial.py` with no guard. The output
is in `data/fix2/d2/d2_identity_output.txt`:

```
return keys equal: True []
return values differing (excl checkpoint_path basename): {}
checkpoint key set equal: True ['best_epoch', 'dropout', 'feature_count', 'hidden_layers', 'normalize_features', 'scaler_mean', 'scaler_scale', 'state_dict', 'use_leaky_relu', 'y_mean', 'y_std']
checkpoint contents identical: True
value_constant adds return keys: ['near_constant_rel_spread', 'scale_guard', 'scaler_record', 'train_input_sha256', 'train_preds_original_scale', 'val_input_sha256', 'val_preds_original_scale']
value_constant adds checkpoint keys: ['scale_guard', 'scaler_record']
```

D2 identity holds. Step 5 and Step 6 defaults are not touched by this pass: neither file is changed, and the 1b suite is green.

## 6. UNVERIFIED

- Card behaviour of every kind; the runs were CPU only.
- External readers of the new `status` and `episode_failure` keys, which appear only on opted-in runs. Readers in the
  repository were not re-searched in this pass. The first pass's reader table (its section 2) covers the candidate, and a
  no-winner episode never produces a candidate.
- `agents/watcher_dispatch.py` and others that read the CLI exit code: with the NN opted in and every episode a no-winner,
  the exit code is 1. That is the same as before the fix for the NN-only case, but no caller was run.
- Whether any ordinary input reaches the paths inside `train_best()` that raise (section 1).
- The suite agent's G1 to G4 tests have not run against this code. The suite as copied passed 29 of 29, but it was written
  before G1 to G3.

## 7. Scratch left

`data/fix2/` holds the reproducer outputs, the CLI case folders, `suites/`, `d2/`, the diffs, and `.py.txt` copies of the
two scripts. Other suite output is in `data/selfplay_nn_v2_tests/run_20261127_235629/` and `data/w3_runner_test/` (written by
a suite). **No `.py` files are left under `data/`** (`find data -name '*.py' | wc -l` gives 0). That includes the 1b suite's
`mutant_*/prediction_generator.py` copies and the `git show` copies of 33f21ea, which were all deleted after use.
