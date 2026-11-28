# READY: third code fix pass, item 3 lane 1 (H1, H2)

Date 2026-11-28. Team Alpha code fix agent. Worktree
`/home/michael/.local/state/api-agents/worktrees/20261128-051638-s3o-fix3code`, base main `33f21ea`. Landing set v2
was copied in byte for byte from `/home/michael/tfm_worktrees/_land_item3_v2`, then the newer suite was copied in
(`tests/test_selfplay_nn.py`, sha256 `ec406f6a`, from worktree `20261128-004944-s3n-mockgate`). Every other .py
sha256 prefix matched the lead's list. Nothing was committed, pushed or launched. No WATCHER, no relay, no GPU
(`CUDA_VISIBLE_DEVICES=""` on every python command), no rigs, no ssh. `tests/` was not edited (cmp equal to the
landing set; `test_selfplay_nn.py` equal to the mockgate copy). `inner_episode_trainer.py` was not edited.

**Null result first.** This pass says nothing about hit rate. All inputs are synthetic and every run was on the CPU.
Both rulings are built in `selfplay_orchestrator.py` only. All 4 attack2 cases A1 to A4 showed the fault before
and hold after. So do 8 more cases I added (E1 to E8). Both suites are green: 34 of 34 gates and 44 of 44 mutants; 8 of 8 gates and 9 of 9 mutants (section 4).
There are **default-behaviour changes from H2 only, and only for a config that names a bad model**. No tracked config
changes behaviour: `configs/selfplay_config.json` still loads to `['lightgbm', 'xgboost', 'catboost']` (section 3).

## Prior record

1. **Searches run.** No new repository search. This pass builds two lead rulings (H1, H2) on findings already in
   attack2. Its sources are the ones the brief names: `CLAUDE.md`; `docs/exchange/from_beta/X-SELFPLAY-NN_R1_BETA_REVIEW.md`
   and `X-SELFPLAY-NN_R2_BETA_REVIEW.md` (Q1); `docs/drafts/selfplay_nn_v2/READY_FIX2_CODE_SELFPLAY_NN_20261127.md`
   (section 1, "Behaviour choices"); the attack2 report
   `/home/michael/.local/state/api-agents/worktrees/20261128-004943-s3m-attack2/docs/drafts/selfplay_nn_v2/ATTACK2_SELFPLAY_NN_20261128.md`
   (B-1, A3, A4) and its reproducer `data/attack2/repro_g1g3.py.txt` in that worktree. I also ran
   `git grep -n '"model_types"'` (every tracked file) and `git grep -n "SelfplayConfig("` (tracked .py) to judge
   H2's reach.
2. **Documents that decide this subject.** Beta R2 Q1 F1 (the named arm's status must survive a failed episode).
   Lead rulings G1/G2 (fix2) and H1/H2 (this brief). Fix2 code report section 1 listed the TrainerConfig path as an
   UNVERIFIED residual. Attack2 B-1 proved ordinary config input reaches it.
3. **Labels.** H1: ALREADY RECORDED (attack2 B-1, fix2 residual); the code is NEW. H2: ALREADY RECORDED (attack2 A3, A4);
   the code is NEW. The duplicate-name and non-string refusals at config load (section 3) are NEW behaviour that
   follows from "the same rule as the CLI". H3 is a `tests/` edit for the suite agent and is not built here.
   CHANGES A RULING: none.
4. **Not searched.** The host, ser8 archives, the private repository, project files outside the repository, and
   other worktrees except the landing set, the mockgate suite and attack2's report and reproducer.

## 1. H1: a refused trainer config value is a no-winner episode

Lines are in this worktree's `selfplay_orchestrator.py` (sha256 `66c3c708`). Diff against the landing set:
`data/fix3/selfplay_orchestrator.fix3.diff`.

| | Where | Before (landing set v2) | After |
|---|---|---|---|
| Code | `:1035-1069` wraps `TrainerConfig(...)` and `InnerEpisodeTrainer(...)` in one `try`. On an exception, when `_lane1_details_wanted()` (NN named or a lane-1 option set), it returns `_no_winner_result(model_type 'error', cause 'trainer config failed: <Type>: <msg>', cause_code 'config_failure')` with survivor counts, feature count, policy fields and `xy_record`. Trees-only default: `raise` (`:1059`), exactly as before. `CAUSE_CONFIG_FAILURE = 'config_failure'` at `:362` | n/a | n/a |
| Record and telemetry | Same path as G1/G2: `run()` appends the result, writes the record, skips best and emission (`:731-738`, unchanged). `_no_winner_result` gives `nn_arm_failed(cause, 'config_failure')` (status `incomplete`) when `neural_net` is named, else `not_requested` with the cause in `episode_failure` | | |
| A1 `top_features_n: 0`, `[lightgbm, neural_net]` | | `Episode 1 failed: top_features_n must be >= 1, got 0`; record `run_finished true`, `episodes: []`; no nn_arm in record or telemetry; exit 1 (`data/fix3/repro_before.out`) | record `episodes: [{status no_winner, model_type error, episode_failure {cause 'trainer config failed: ValueError: top_features_n must be >= 1, got 0', cause_code config_failure}, nn_arm {status incomplete, cause_code config_failure}}]`, `xy_record` present; telemetry nn_arm `incomplete`; no candidate; exit 1 (`data/fix3/repro_after.out`, `data/fix3/after/A1_nn_top_features_0/`) |
| A2 `catboost_gpu_ram_part: 1.0`, NN named | | same shape as A1, episode lost | same as A1 after, cause names `catboost_gpu_ram_part must be in (0, 0.95], got 1.0` |
| E1 (added) `top_features_n: 0`, NN not named (opted in because `top_features_n` is a lane-1 field, `:344-347`) | | episode lost, `episodes: []`, exit 1 | `no_winner`, nn_arm `not_requested`, cause in `episode_failure`, no candidate, exit 1 |

`main()`'s early `TrainerConfig` check (`:1679-1681`) still passes only the device fields. I did not add
`top_features_n` or `catboost_gpu_ram_part` to it: the ruling asks for the episode-level no_winner, and adding them
there would stop the CLI before the episode, so H1 would never be reached from the CLI. Lead's call if both are wanted.

## 2. H2: config-file model names get the CLI's rule at load

| | Where |
|---|---|
| Rule | `check_config_model_types` `:365-381`. Each entry must be a `str`; the list is passed through the trainer's `parse_model_types` (`inner_episode_trainer.py:1638-1650`: unknown, forbidden, duplicate, empty), and the parsed list must equal the given list, so `'neural_net '`, `''` and `'a,b'` are refused instead of trimmed or split. A duplicate check is repeated for the trainer-unavailable fallback |
| Config load | `SelfplayConfig.__post_init__` `:265-267`. `from_file` builds through `cls(**data)` (`:277-281`), so this is config load, before any orchestrator, folder or episode. Also covers any in-process `SelfplayConfig(...)` |
| CLI exit | `main()` `:1645-1650` catches the `ValueError` from `from_file`, prints `❌ Config error in <path>: <msg>` to stderr and exits 1 |
| Orchestrator start | `_validate_config` `:616-617` applies the same rule again, for a config whose `model_types` was changed in process after load. A failure here raises `ValueError` from `SelfplayOrchestrator(...)`, like the existing `input_profile` check. Note: `_validate_config` runs after telemetry is set up in `__init__`, so on this in-process path a telemetry folder may already exist; the CLI path stops at load first |
| `--model-types` | Unchanged: `parse_model_types` at `:1667-1668`. A bad file value is refused at load even when `--model-types` would override it (E5) |

| Case | Before | After (each case folder holds only `cfg.json`, `survivors.json`, `console.log`) |
|---|---|---|
| A3 `[random_forest, neural_net]` | episode lost at `InnerEpisodeTrainer` (`Forbidden model types`), `episodes: []`, exit 1 | `❌ Config error in cfg.json: Unknown model types ['random_forest']; known ['catboost', 'lightgbm', 'neural_net', 'xgboost']`, exit 1. (`random_forest` is not in `MODEL_BUILDERS`, so the unknown check fires before the forbidden one, the same message the CLI gives) |
| A4 `[lightgbm, "neural_net "]` | ran; nn_arm `not_requested`; lightgbm candidate written; exit 0 | `❌ Config error ... ['lightgbm', 'neural_net '] reads as ['lightgbm', 'neural_net']: every name must be exact (no spaces, no empty names, no commas)`, exit 1, no candidate |
| E2 true default, `[random_forest, lightgbm]` | episode failed, exit 1 | Config error, exit 1 |
| E3 true default, `["lightgbm "]` | `AttributeError: 'NoneType' object has no attribute 'error'`, exit 1 | Config error, exit 1 |
| E4 `["neural_net "]`, trainer import blocked | ran; `no_winner`, nn_arm `not_requested`, exit 1 | Config error, exit 1 (the form check works without the trainer) |
| E5 file `[random_forest]`, CLI `--model-types lightgbm` | ran with lightgbm, candidate, exit 0 | Config error, exit 1 |
| E6 true default, `[lightgbm, lightgbm]` | ran, lightgbm candidate, exit 0 | `Duplicate model types in ['lightgbm', 'lightgbm']`, exit 1 |
| E7 true default, `[lightgbm, 5]` | `TypeError: sequence item 1 ...`, exit 1 | `must be a list of model names`, exit 1 |
| E8 `[random_forest]`, `--dry-run` | exit 0, nothing checked | Config error, exit 1 |

In-process checks (`data/fix3/inproc_checks.out`): `SelfplayConfig(model_types=['xgboost','neural_net '])`, `[]`,
`'lightgbm'` (a string) and `['a,b']` all raise `ValueError`; a default config changed to `['random_forest']` after
construction is refused by `SelfplayOrchestrator(..., dry_run=True)`.

**Residual.** Without the trainer, the fallback `parse_model_types` (`:147-151`) has no model list, so a
well-formed unknown name (e.g. `random_forest`) is not refused at load. That run then takes the trainer-unavailable
path: opted in gives `no_winner trainer_unavailable`, and the trees-only default gives the `mock` result, which is
never emitted (`:763-766`). No candidate either way.

## 3. Default behaviour

- H1: none. The trees-only default re-raises at `:1059`, and `run()` reports `Episode N failed` as at 33f21ea.
- H2: only configs that name a bad model change. Before, they failed inside the episode (E2, E3, E7), or ran (E6
  duplicates, E5 CLI override, E8 dry run). Now they stop at load with exit 1. **A good config is unchanged.**
  The default list and `configs/selfplay_config.json` both load to `['lightgbm', 'xgboost', 'catboost']`
  (`data/fix3/inproc_checks.out`). `git grep -n '"model_types"'` finds no other tracked config (only
  `configs/selfplay_config.json:4` and a comment at `selfplay_orchestrator.py:207`). D1 (true default, trainer
  blocked: no candidate, exit 0) and D4 (true default, lightgbm winner, candidate, exit 0) are the same before and
  after.
- E6 and E5 are changes the lead should confirm: a duplicate list used to run, and a CLI `--model-types` used to
  hide a bad file value.

## 4. Suite results (one run each, one after the other)

1. `tests/test_selfplay_nn.py all --parallel 2`, as copied (sha256 `ec406f6a`; log `data/fix3/suites/selfplay_nn.log`):
   `RESULT gates 34 passed, 0 failed, 0 skipped of 34 (skipped: none); mutants 44 killed, 0 not killed, 0 skipped of 44; wall 547s; summary /home/michael/.local/state/api-agents/worktrees/20261128-051638-s3o-fix3code/data/selfplay_nn_v2_tests/run_20261128_052038/summary.json`
2. `tests/test_1b_step6_nn_refusal.py --out <abs>/data/fix3/suites/1b` (log `data/fix3/suites/1b.log`):
   `[1b] gates 8/8   mutants killed 9/9   44.7s` / `COMPLETION SENTINEL: PASS (8/8 gates, 9/9 mutants killed)`

This suite predates H1 to H3, so a green run shows nothing broke. It does not test the new behaviour.

## 5. D2 identity

`train_single_trial.py` sha256 `37cb744c7a03590f199bfed49d5805d93343ab09e99496a1da90007667195670`, unchanged.

## 6. sha256 of changed files (this pass)

```
66c3c708d356f0448b2bdbaa476a11b086b46cc2c7945d99e8b5ef6105d31587  selfplay_orchestrator.py   (landing set v2 92e0067f)
```

Unchanged: `inner_episode_trainer.py df01c84b`, `train_single_trial.py 37cb744c`, and every other landing-set file.

## 7. UNVERIFIED and limits

- Card behaviour of every kind; CPU only.
- Callers that pass a bad model list to `SelfplayConfig` and catch nothing would now fail at construction. I found no
  tracked caller outside `selfplay_orchestrator.py` and the tests (`git grep -n "SelfplayConfig("`).
  `agents/watcher_dispatch.py:147,171` starts the CLI with the default config file. Not run.
- The suite agent's H1, H2 and H3 tests have not run against this code. The suite as copied predates them.
- Hit rate is not touched or measured.

## 8. Scratch

`data/fix3/`: `repro_fix3.py.txt` (ran as `.py`, then renamed), `repro_before.out`, `repro_after.out`, case folders
`before/` and `after/`, `inproc_checks.out`, `selfplay_orchestrator.fix3.diff`, `suites/`. No `.py` files are left
under `data/`: the 1b suite's nine `mutant_*/prediction_generator.py` copies were deleted after the run (list in `data/fix3/leftover_py.txt`).
