# READY: Step 5 old vmap path guard, tests (2026-11-28)

Team Alpha test agent. Worktree `20261128-053441-s3r-guardtest`, base main `33f21ea`. Not committed (hard rule 1).

## Prior record

- Searches: this task read only the governing documents it was given: the design
  `docs/drafts/step5_vmap_guard_v1/DESIGN_STEP5_OLD_VMAP_GUARD_20261127_REV2.md` (point 6 governs),
  `docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R1_BETA_REVIEW.md` (Q4) and `..._R2_BETA_REVIEW.md` (Q3), and the
  existing suites `tests/test_flag_model_binding.py` (its WATCHER driver `DRIVER5`, :1186, and the compare child stub
  `STUB`, :655, were adapted here). `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/LEADS.md`,
  `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md` and `docs/exchange/` were **not searched** by this agent. The design's own
  prior record (REV2 :8-12) and Beta R2's prior record cover the subject.
- Items: the test file is NEW (design point 6 schedules it). Nothing here changes a ruling.
- Not searched: the host, ser8 archives, the private repo, project files outside the repository.

## What was built

One file: `tests/test_step5_old_vmap_guard.py` (770 lines), sha256
`812361552f47889ba679ede12fa8a0641b869128922bbc01305f654e92602edf`. No production file was edited. Owner-landed files are untouched.
The code under test is chosen by `STEP5_GUARD_CODE_DIR` (default: this tree), `tests/test_step5_old_vmap_guard.py:66`.
Everything else (training_diagnostics, `agents/watcher_agent.py`, manifests) comes from this tree. Scratch goes under
`data/step5_vmap_guard_tests/run_*`, which is removed at session end (:95-102). Every subprocess runs with `CUDA_VISIBLE_DEVICES=""`
and no bytecode (:70).

The guards are found by the reason text `REASON_KEY` (:68), not by constant names. This makes the file work against
any constant name the code agent picks.

### Gates (design point 6, Beta R1 Q4, Beta R2 Q3)

| Gate | file:line | What it proves |
|---|---|---|
| G.sites | :701 | each guard in design points 1-4 is present: mpo `main`, `run`, `_spawn_persistent_workers`; worker `__main__`, `_run_worker`, `_train_fold`, `_train_batch`, `_serial_fallback` |
| G.cli_single_nn | :426 | single-family NN argv with `--persistent-workers`: exit 1, the reason on stderr, no sentinel, zero files written |
| G.cli_single_xgb | :430 | the same with xgboost argv, which would otherwise reach `initialize_cuda_early` (Beta R2 Q3) |
| G.cli_compare | :434 | `--compare-models` argv: exit 1, the compare child is never launched |
| G.cli_watcher | :440 | WATCHER's own emitted argv from `run_step`'s formatter (driver :260) with `persistent_workers` on |
| G.cli_order | :449 | `--no-persistent-workers --persistent-workers` (last flag wins, so on) is refused (Beta R2 Q3) |
| G.run_entry | :457 | `run()` with the attribute set, degenerate and trainable input, compare on and off: RuntimeError(reason), no sidecar, no training (Beta R2 Q3) |
| G.spawn | :469 | `_spawn_persistent_workers([0])` called directly: RuntimeError(reason), no process |
| G.spawn_sites | :474 | static: only `_spawn_persistent_workers` names the worker script, and the first launch plus both restarts (`_s96b_dispatch`, `_s96b_dispatch_batch`) call it |
| G.worker_script | :489 | `python nn_gpu_worker.py`: exit 1, the reason on stderr, no "ready" line |
| G.worker_main_spy | :497 | the `__main__` block with `_run_worker` and `_init_cuda` spied: exit 1, neither is called (Beta R2 Q3) |
| G.worker_run_worker | :509 | `_run_worker()` directly: RuntimeError(reason), `_init_cuda` and torch.cuda are never called |
| G.worker_train_fold / _train_batch | :513, :517 | RuntimeError(reason), the first NPZ read is never reached (Beta R2 Q3) |
| G.worker_serial | :521 | `_serial_fallback([job])` with a non-empty list: RuntimeError(reason), no fold call and no cleanup (Beta R2 Q3) |
| G.default_controls | :525 | the default is not blocked: `--enable-vmap` alone, the pair `--persistent-workers --no-persistent-workers`, and WATCHER's default argv (which has `--enable-vmap` and no `--persistent-workers`) each reach their next sentinel with no reason on stderr; `run()` with the attribute off trains |
| G.default_vs_base | :585 | `33f21ea` against the code under test, WATCHER's default argv through `main()`, with real compare dispatch to a child stub. Both exit 0, give the same 4 child argvs and the same 33 output files. Fields that differ between two `33f21ea` runs are reported and left out: `published_at`, `recorded_at`, `stage_dir` (absolute) in identity.json, `run_id` and `timestamp_utc` in the summary, and the archive dir stamp (Beta R2 Q3) |
| I.private_optuna | :708 | INFO only, not in the design (Beta R2 Q2, THEORETICAL): what a direct `_run_optuna_optimization` call with the attribute set reaches |

### Sentinels (file:line in the test file)

These are input read (`open` on the fixtures and the optimizer constructor, :140, :143), study creation (`optuna.create_study`,
:131), child launch (`_s88_run_compare_models`, :144), process spawn (`subprocess.run/Popen/call`, :132), optimizer device
init (`initialize_cuda_early`, :145), degenerate sidecar and training (:168-170), worker `_run_worker` (:233), `_init_cuda`
(:224), torch.cuda calls (:216-217), NPZ read (:222), and fold call and cleanup in the serial path (:248-249). Each
sentinel raises a `BaseException` subclass, so the code's `except Exception` cannot swallow it.

### Mutants (one per guard)

`guard_sites` (:618) finds each guard by its reason text. It takes the closest enclosing `if` (ignoring `__main__`), or the
refusal statement plus the exit or raise after it. `remove_sites` (:693) replaces those lines with `pass`. `test_mutant`
(:755) copies both production files, removes one guard, and requires every listed gate to go red, without crashing and
with a sentinel reached. The mutant list is at :727-728.

## Results (each run once; none varied)

1. **This worktree, `33f21ea`, no guard.** Command:
   `CUDA_VISIBLE_DEVICES="" python -B -m pytest -p no:cacheprovider -q -rA tests/test_step5_old_vmap_guard.py`
   Result: `22 failed, 4 passed in 40.77s`. This is what we expect. G.sites and all 13 refusal gates are red, and each one
   reached a sentinel: cli_nn `input_read`, cli_xgb `device_init`, cli_compare and cli_watcher `child_launch`, cli_order
   `input_read`, run_entry `sidecar_write`/`training`, spawn `process_spawn`, worker_script exit 0 with "ready",
   main_spy `run_worker`, run_worker `cuda_init`, train_fold and train_batch `npz_read`, serial `fold_call`+`cleanup`.
   The 8 mutant tests fail with "guard not found" (nothing to mutate). G.spawn_sites, G.default_controls,
   G.default_vs_base and I.private_optuna pass.
2. **Code agent's guarded copy** (`20261128-053441-s3q-guardcode`, READY file present). Its two files were copied to
   `data/step5_vmap_guard_scratch/guarded_copy/` (mpo sha256 `61c20da718f87fb992efa712f4f445f572041588ead6fa2ddca11850c470deda`,
   worker sha256 `f7a729fa32c306b8eca46d9ab06401a5bbfe648435631465e49c1ec026c273a6`). The run used the same command with
   `STEP5_GUARD_CODE_DIR` pointing at that copy. Result: **`26 passed in 62.17s (0:01:02)`**. All gates are green, and all
   8 mutants were killed. Mutant line ranges in that copy: mpo main 3395-3397, run 1673-1674, spawn 2273; worker
   `__main__` 1087-1088, `_run_worker` 957, `_train_fold` 234, `_train_batch` 662, `_serial_fallback` 930. The sentinels
   each mutant reached are listed below.
   - main: cli_nn `input_read`, cli_xgb `device_init`, cli_compare and cli_watcher `child_launch`, cli_order `input_read`
   - run: run_entry `sidecar_write` and `training`
   - spawn: `process_spawn`
   - `__main__`: `run_worker`
   - `_run_worker`: `cuda_init`
   - `_train_fold` and `_train_batch`: `npz_read`
   - `_serial_fallback`: `fold_call` and `cleanup`

   The full log is `data/step5_vmap_guard_scratch/run_guarded.log`, sha256
   `d247238f69162c52bc3ce93f0214bccfedca25dc5617faa259b6ad570780c9a6`. The copied .py files were deleted after the run.
   No .py file is left under data/.
3. Before the code agent finished, a throwaway guard built from the design text alone (under data/, deleted) gave
   `26 passed in 60.13s`. This shows the mutant search does not depend on how the code agent wrote its guard.

## Notes for the lead

- **The code agent also guarded `_run_optuna_optimization`**, which Beta R2 Q2 suggested; it is not in the design.
  I.private_optuna shows that, on the guarded copy, a direct call raises the reason before any directory, device probe
  or study (`reached: []`). On `33f21ea` it reaches `device_probe` and `study_create`, and it makes `optuna_studies/`.
  This file has no mutant for that guard, because it is not a design point. If the lead keeps that guard, adding it to
  `MUTANTS` is one line.
- Design point 6 lists two regression suites, `test_flag_model_binding.py` and `test_ch14_diag_land_defaults.py`. They
  were not run here; they belong to the lead's fresh-copy proof (CLAUDE.md, "API-credit agents").
- After the runs, `git status --porcelain` shows only the new test file and this report. [UNVERIFIED] whether the code
  in this file leaves anything in the live `optuna_studies/`. It never calls the real `create_study`, so it should not.
