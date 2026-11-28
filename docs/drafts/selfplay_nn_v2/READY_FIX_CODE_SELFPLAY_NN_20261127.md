# READY: code fix pass, item 3 lane 1 (F1 to F7)

Date 2026-11-27. Team Alpha code fix agent. Worktree
`/home/michael/.local/state/api-agents/worktrees/20261127-213445-s3h-fixcode`, base main `33f21ea`, with the build and
the suite copied in byte for byte (sha256 checked: `inner_episode_trainer.py e9fd7fd3`, `selfplay_orchestrator.py 5e5636c6`,
`selfplay_fold_worker.py 72611320`, `train_single_trial.py 37cb744c`, `utils/nn_feature_scaler.py e9d92cc3`,
`tests/test_selfplay_nn.py abb680e1`; all six matched). Nothing was committed, pushed or launched. No GPU, no rigs, no
relay. Every python run used `CUDA_VISIBLE_DEVICES=""` and `taskset -c 0,1,7 nice -n 10`.

**Null result first.** This pass says nothing about hit rate. All fixtures are synthetic. Of 7 F items, 7 are built
and their reproducers now fail closed or hold. Of the 7 suites, 1 was red on all 3 runs:
`test_ch14_diag_land_defaults.py`. The red gates changed between runs, and on run 3 the **base** revision showed
the same symptom. That points to the environment, not this diff (section 4).
`tests/test_selfplay_nn.py` gives the same line as the attack run: 5 red gates, all suite faults already recorded.

## Prior record

1. **Searches run.** None of my own beyond the lead's reading list: `CLAUDE.md`; the design
   `docs/drafts/selfplay_nn_v2/DESIGN_SELFPLAY_NN_20261127.md`; Beta's `X-SELFPLAY-NN_R1_BETA_REVIEW.md`; the build report
   (`...195143-s3e-build/.../READY_BUILD_SELFPLAY_NN_20261127.md`); the test report; the attack report
   (`...205617-s3g-attack/.../ATTACK_SELFPLAY_NN_20261127.md`). Reader search for F1:
   `grep -rn learned_policy_candidate --include=*.py`, plus greps for `policy_history`, `learning_health`, `LearningTelemetry`.
2. **Documents that decide this subject:** the lead rulings F1 to F7 in the task brief; D1 to D7 (build report section 1);
   Beta R1 Q3, Q4, Q5; attack rows 2b, 2e, 3b, 3f, 4b, 4e, 5b.
3. **Labels.** F1 to F7 are ALREADY RECORDED (attack report rows above, lead rulings). NEW here: the code that builds them,
   and the ch14 land environment finding (section 4). CHANGES A RULING: none.
4. **Not searched:** `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/LEADS.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`,
   `docs/exchange/` beyond Beta's R1, the host, ser8 archives, the private repo, project files outside the repository.

## 1. F items

| Item | Built | Where | Reproducer (copy under this worktree's `data/`) |
|---|---|---|---|
| F1 record of an incomplete NN arm | Built. Off the trees-only default (NN named, any of `LANE1_CONFIG_FIELDS` off its default, or `--episode-record`), `run()` writes `<root>/<run_storage_id>/episode_record.json` after each episode and at the end (atomic). `--episode-record` overrides; a relative path goes under the run folder. The candidate JSON, its policy_history copy and the telemetry `inner_episode` entry gain `nn_arm` (`status` complete/incomplete/not_requested, `cause`, `cause_code`, `device_fallback`, plus the earlier keys), `run_storage_id`, `episode_record_path` (absolute). The default writes none of it | `selfplay_orchestrator.py:325-345` (fields, `lane1_options_off_default`), `:486` (path), `:644`, `:674` (writes), `:729` (telemetry), `:971` (not_requested), `:1126-1170` (wanted, override, link, writer), `:1272-1292` (candidate, policy_history), `:1501-1505` (CLI); `modules/learning_telemetry.py:155-157`, `:316-318`, `:358-360`; `inner_episode_trainer.py:1185-1187` (`status`, `cause_code`, `device_fallback`) | `data/attack/a5_nn_fail_record.py` -> `a5_nn_fail_record_fix.out`: exit 0; candidate, policy_history, telemetry jsonl and `data/selfplay_runs/<id>/episode_record.json` all carry the mark; candidate `nn_arm.status incomplete`, `cause_code fold_too_small`; record under the run folder True; telemetry link keys all 3. **Was BROKEN, now holds** |
| F2 scaler and input hash against the training fold | Built. The worker reports the scaler as stored in the checkpoint (`torch.load`, float32) in `preds.npz` as `scaler_mean`/`scaler_scale`. The parent refits with the fold's guard (`fit_feature_scaler` with `near_constant_rel_spread` for `value_constant`; the trainer's own legacy lines for `legacy_zero_std`; no scaler when normalisation is off), requires exact equality after a float32 cast (`scaler_mismatch`), then requires the trainer's train and val input hashes to equal `array_sha256` of its own transform of its own fold arrays (`input_hash_mismatch`). `train_single_trial.py` unchanged | `selfplay_fold_worker.py:226-244`; `inner_episode_trainer.py:862`, `:910-967`, `:1114` | `data/attack/a3_verify.py` (one case added: X transform skipped, scaler kept right) -> `a3_verify_fix.out`: baseline complete r2 0.6550 (attack baseline 0.655); `scaler_fit_on_train_plus_val`, `scaler_wrong_fit_time`, `no_x_normalisation` -> incomplete, `scaler_mismatch`; `no_x_transform_scaler_kept` -> incomplete, `input_hash_mismatch`. **Was BROKEN, now fails closed** |
| F3 mask parsing as CUDA does | Built. `cuda_mask_allowed_entries` (worker, stdlib only): strip spaces, cut at the first entry that is not `[0-9]+`, `GPU-.+` or `MIG-.+`; unset -> None (all cards). The parent loads the same function from the sibling file by `compile`+`exec` (no `__pycache__` written) | `selfplay_fold_worker.py:68-110`; `inner_episode_trainer.py:740-790` | `data/attack/a2_mask.py` -> `a2_mask_fix.out`: `'-1,0'` with `cuda:0`/`cuda:1` -> child `'-1,0'` (no card); `'0,-1,1'` with `cuda:1` -> ValueError (allowed `['0']`); `'2 ,3'` with `cuda:1` -> `'3'`; `'GPU-'` -> kept (no card); unset -> `'N'`; real spawns unchanged; torch in parent False. **Was BROKEN, now holds** |
| F4 safe ids | Built. `check_safe_path_part`: `^[A-Za-z0-9._-]+$`, not `.`/`..`, no `..`, no `/`/`os.sep`; called in `TrainerConfig.__post_init__` for `run_storage_id` (when set) and `episode_tag`. Same character class as `training_diagnostics.w3_safe_id` (`training_diagnostics.py:162`) without its 96-character cap | `inner_episode_trainer.py:219-221`, `:234-247` | `data/attack/a4_paths.py` (4c, 4d wrapped in try) -> `a4_paths_fix.out`: `../../escaped` ValueError at construction, escaped dir absent; `episode_tag 'x/../../../../tagesc'` ValueError; `a/b`, `..`, `.`, `''`, `x..y`, `sp ace` refused; `ok_id-1.2` accepted. **Was BROKEN, now fails closed** |
| F5 named card that cannot open | Built. The spec carries `caller_mask_set` and `caller_mask_allowed` (the caller's mask before narrowing). In the child, with `torch.cuda.is_available()` False: mask set with a non-empty allowed set -> RuntimeError `(cause named_card_unavailable)`, fold fails, no fallback; mask set with no card allowed -> processor, `no_card_in_caller_mask`; mask unset -> processor, `no_cuda_device_mask_unset`. `nn_arm['device_fallback']` is True when any NN fold record has `device_used == 'cpu_fallback'` (both fallback cases) | `inner_episode_trainer.py:1033-1038`, `:1149-1168`; `selfplay_fold_worker.py:131-147` | New `data/fix_s3h/f5_named_card.py` (child started through a wrapper that forces `''`, so no card is touched) -> `f5_named_card.out`: named `'1'` -> incomplete, `named_card_unavailable`, device_fallback False; unset -> complete, device_fallback True, reason `no_cuda_device_mask_unset`; set `''` -> complete, device_fallback True, `no_card_in_caller_mask`; torch in parent False. **Holds** |
| F6 CUDA_CACHE_PATH | Built. Set to `<fold>/cuda_cache`, made like `tmp`, `cache`, `mpl` | `inner_episode_trainer.py:1012-1016` | New `data/fix_s3h/f6_cache_path.py` (fake child prints its env) -> `f6_cache_path.out`: all four inside the fold folder and present. **Holds** (no real card run) |
| F7 cleanup | Built. A failed NN fold drops `fold_data.npz` (any exception after the folder is made, including timeout and NN-VERIFY) unless `TrainerConfig.keep_failed_fold_data=True`; result.json, spec and logs stay. After a successful `train()` with subprocess folds, `<root>/<id>/folds/` is removed when empty (not when the caller named `subprocess_work_dir`) | `inner_episode_trainer.py:190`, `:993-1003`, `:1135-1143`, `:1428` | `data/fix_s3h/f7_keep.py` -> `f7_keep.out`: default npz False, logs True; keep True -> npz True. `a4_paths_fix.out` 4f: failed folds `_r1`, `_r2` hold spec and logs, no npz. `data/attack/a3_runs/`: no `fold_data.npz` in any failed fold, `a3_baseline/` has no `folds/`. **Holds** |

Cause names in use (`inner_episode_trainer.py:1145-1157`, `NN_CAUSE_CODES`): `fold_too_small`, `scaler_mismatch`,
`input_hash_mismatch`, `named_card_unavailable`, otherwise the stage (`nn_verify`, `training`). Each failure message
carries the tag `(cause <name>)`; `nn_failure.cause_code` and `nn_arm.cause_code` hold the name; `nn_arm.cause` keeps the
full message.

**Outside the listed files.** The F1 telemetry fields need the writer `modules/learning_telemetry.py`
(`InnerEpisodeRecord`, `record_inner_episode`). The change adds 3 optional fields, default None. `to_dict()` already drops
None (`modules/learning_telemetry.py:160`), so the default entry has exactly the keys it had. It is not owner-landed
and not in the Gate 12 list (`scripts/gate12_parity_gate.py:174-185`). The lead should confirm this file is in scope.

## 2. F1 reader check

| Reader | How it reads | Extra keys |
|---|---|---|
| `chapter_13_acceptance.py:240-255` `SelfplayCandidate.from_dict` (used by `from_file` `:258-263`, the `--validate-selfplay` and `--promote` paths `:968`, `:998`) | named `data.get(...)` per field | ignored. Run: `from_file('data/attack/a5/candidate.json')` loads, key set equal to the 12 dataclass fields |
| `agents/watcher_dispatch.py:211-218` (owner-landed, not changed) | `json.load`, dict passed whole to `build_llm_context` as `results` (`:236-243`) and `candidate is not None` | tolerated by reading; the LLM context grows by the three fields. UNVERIFIED by run |
| `parameter_advisor.py:254-260` | `policy.get("status")` on each policy_history file | ignored |
| `parameter_advisor.py:557-570` -> `agents/contexts/advisor_bundle.py:277-286` | `.get('status')`, `.get('reason')`, `.get('draw_number')` | ignored |
| telemetry: `modules/learning_telemetry.py` snapshot (`learning_health_latest.json`), read by `chapter_13_diagnostics.py:60` | aggregates only | a5 snapshot key set unchanged (16 keys, no link field) |

## 3. sha256 of changed files

```
df01c84bc3b2f54847414b53bdcbd5b9bcc7af5dc84e3793f998ba37804fecf1  inner_episode_trainer.py
b5ec5531ba3ad227762d56e08d05e84a3ce694c266afe9788637d3ae6c7c6790  selfplay_orchestrator.py
773cd2e8bb6800b2d802ca666aa23114a4c4853f83f903fc94572f8d4504c1a1  selfplay_fold_worker.py        (new vs 33f21ea)
72c04a90bba72ad9ba5075520e6a5cac04bfb5a19950e36d4612777a2bd00eca  modules/learning_telemetry.py  (outside the listed files, see section 1)
```
Unchanged from the build: `train_single_trial.py 37cb744c...`, `utils/nn_feature_scaler.py e9d92cc3...`,
`tests/test_selfplay_nn.py abb680e1...` (not edited).

## 4. Suite results (exact lines, in order, one at a time)

1. `tests/test_1b_step6_nn_refusal.py --out <abs>/data/fix_s3h/suites/1b`: `[1b] gates 8/8   mutants killed 9/9   38.2s` /
   `COMPLETION SENTINEL: PASS (8/8 gates, 9/9 mutants killed)`.
2. `tests/test_ll6_inference_bundle.py --out <abs>/data/fix_s3h/suites/ll6b` (harness log only): `14/14 gates pass; mutants killed 13/13; wall 193.7 s; RSS self 588 MB, largest child 611 MB`.
   (A first try with a pre-made `--out` stopped at once with `FileExistsError`; the harness makes the folder itself.)
3. `pytest tests/test_flag_model_binding.py`: `60 passed in 52.03s`.
4. `tests/test_ch14_diag_land_defaults.py`, three runs (the result changed between runs, so it was repeated, up to the limit of 3):
   - run 1 `--out .../ch14_land`: `80/86 gates pass; mutants killed 8/9; wall 759.3 s`. Red: `BOUNDARY.nothing_outside_out_changed`
     (**my invocation**: I wrote `data/fix_s3h/d2/*.py` during the run); `LAND.lightgbm.new_legacy_equals_base`,
     `new_legacy_child_call_count` (`1 child call(s), expected 0`), `new_legacy_child_argv_equals_base`,
     `full_keeps_training_outputs`, and mutant V3 (marked missed because the same LightGBM gate was already red).
   - run 2 `--out .../ch14_land2`, nothing else running: `passed 78 of 86`, mutants 8/9. Boundary green. Red: the LightGBM
     `new_default` and `new_legacy` equals/child_call_count/child_argv gates, `full_keeps_training_outputs`, mutant V3.
   - run 3 `--out .../ch14_land3`: `passed 83 of 87`, mutants **9/9**, wall 406.3 s. Red: `LAND.lightgbm.base_child_call_count`,
     `new_default_child_call_count`, `new_legacy_child_call_count`, `nonvacuity_full_changes_child_argv`.
   - **The symptom**: Step 5's LightGBM run makes one subprocess call, `lscpu --parse=core` (`runs/lightgbm/*/shim/calls.jsonl`),
     and the saved model says `[num_threads: 8]` instead of `3` (`models/reinforcement/best_model.txt:3193`). Runs 1 and 2:
     base 0 calls and 3 threads, new 1 call and 8 threads. Run 3: **base and base2 (revision 7f4505a, which holds none of this
     diff) also 1 call and 8 threads**, so base equals new and only the child-count gates are red.
   - **Why this is not the diff:** importing `meta_prediction_optimizer_anti_overfit` loads none of the changed modules (run:
     `changed modules loaded by Step 5 import: []`); no `.py` in the repo calls `lscpu` (`/bin/grep -rln lscpu --include=*.py`:
     none); `train_single_trial.py` is byte-identical to the build, whose run gave 86/86; under the same taskset
     `joblib.cpu_count()` = 3. The LightGBM wrapper sets `n_jobs = -1` (`models/wrappers/lightgbm_wrapper.py:216`).
     Which library calls `lscpu`, and why only on some runs, is **UNVERIFIED** (likely a physical-core count in joblib or
     loky, LightGBM 4.6.0, joblib 1.5.1). It needs its own look by the lead. Other agents were using the box at the same time.
5. `pytest tests/test_ch14_diag_wave1.py`: `37 passed, 14 warnings in 35.17s`.
6. `pytest tests/test_ch14_diag_wave2.py`: `37 passed, 4 warnings in 9.81s`.
7. `tests/test_selfplay_nn.py all --parallel 2` (as copied, log `data/fix_s3h/suites/selfplay_nn.log`):
   `RESULT gates 17 passed, 5 failed, 0 skipped of 22 (skipped: none); mutants 18 killed, 7 not killed, 0 skipped of 25; wall 331s; summary .../data/selfplay_nn_v2_tests/run_20261127_221458/summary.json`.
   Same line and the same 5 red gates as the attack run (NSW-OUTSIDE, VNEG-INCOMPLETE, G-ISOLATION, G-SELECTABLE, DEVN-HELPER),
   which the attack report traces to the suite. Not chased. Note for the suite agent: with F1 the record is now always at
   `<run folder>/episode_record.json`, and `--episode-record` still places a relative path under the run folder.

## 5. D2 identity

`data/fix_s3h/d2/d2_identity.py` is the build's script, with its output path changed. It imports `git show 33f21ea:train_single_trial.py`
(`data/fix_s3h/d2/tst_base_33f21ea.py`) and this tree's file, and trains both on the same seeded CPU fixture with no guard.
Output (`data/fix_s3h/d2/d2_identity_output.txt`):
```
return keys equal: True []
return values differing (excl checkpoint_path basename): {}
checkpoint key set equal: True ['best_epoch', 'dropout', 'feature_count', 'hidden_layers', 'normalize_features', 'scaler_mean', 'scaler_scale', 'state_dict', 'use_leaky_relu', 'y_mean', 'y_std']
checkpoint contents identical: True
value_constant adds return keys: ['near_constant_rel_spread', 'scale_guard', 'scaler_record', 'train_input_sha256', 'train_preds_original_scale', 'val_input_sha256', 'val_preds_original_scale']
value_constant adds checkpoint keys: ['scale_guard', 'scaler_record']
```
Identical to the build report section 7. `train_single_trial.py` was not changed in this pass (sha256 `37cb744c...`).

## 6. UNVERIFIED

- Everything on the card path: F3 and F5 on real hardware, a real `CUDA_CACHE_PATH` write (F6). F5 was proven with a child
  forced to see no card.
- The trees-only default byte identity after F1 was checked by the suite's G-DEFAULT and G-TREE-IDENTITY (both green in
  run 7, not among the 5 red) and by reading (`selfplay_orchestrator.py:1126-1131`; the tracked `configs/selfplay_config.json`
  sets no lane-1 field). I ran no separate pinned comparison.
- `agents/watcher_dispatch.py` with the extra candidate keys, by reading only.
- The ch14 land LightGBM `lscpu`/thread-count cause (section 4).
- `inner_episode_trainer.py --output` JSON now also holds `keep_failed_fold_data` (via `TrainerConfig.to_dict`). Readers outside `.py` not searched.
- F7 removes failed-fold data for the NN only (the ruling's scope). A failed tree fold in a subprocess (opt-in `gpu` profile) keeps its npz.

## 7. Scratch left

`data/attack/` (copied reproducers, their `_fix.out` outputs, `a2_spawn/`, `a3_roots/` with `.py` symlinks and edited copies,
`a3_runs/`, `a4/`, `a5/`), `data/fix_s3h/` (`f5`, `f6`, `f7` scripts and outputs, `d2/` with `.py` files, `suites/`),
`data/selfplay_nn_v2_tests/run_20261127_221458/`. The `.py` files under `data/` trip the Phase-4 untracked-`.py` gate.
Remove `data/attack/a3_roots/`, `data/attack/*.py`, `data/fix_s3h/*.py`, `data/fix_s3h/d2/*.py` before that gate runs.
