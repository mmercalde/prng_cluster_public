# DESIGN REV2: guard Step 5's old persistent-worker and vmap path (2026-11-28)

Team Alpha (lead). Design only; no code written. Base `33f21ea`. Revises
`DESIGN_STEP5_OLD_VMAP_GUARD_20261127.md` after Beta's R1 (`docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R1_BETA_REVIEW.md`).
Why, and status today: as in REV1 (owner direction `logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt`).
Owner yes to this round: `logs/e2e_session/OWNER_RULING_beta_rounds_item3_r3_guard_r2_20261128.txt`.

## Added prior record (Beta R1 Finding 1)

The old procedures ran the worker on its own: `docs/PROPOSAL_S96B_PERSISTENT_GPU_WORKERS_v1_0.md:114-125,201-221`;
`docs/SESSION_CHANGELOG_20260219_S98.md:189-238`; `docs/PROPOSAL_PHASE3_CONCURRENT_TRIAL_BATCHING_v1_0.md:159-164,313-325`.
The owner's direction of 2026-11-27 supersedes their plan to extend or use that worker.

## Design (changes from REV1 in bold)

One reason text, one constant per file: "Step 5's old persistent-worker/vmap path is disabled by owner direction
2026-11-27 (logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt): it trains differently from
train_single_trial.py (Beta X-NN-CARD-PACK R1 Q3). Phase 3A replaces it."

1. **CLI refusal, exit 1** (Beta R1 Q1: the step executor reads exit 2 as SUCCESS, `agents/step_runner/step_executor.py:112-146`).
   Right after `args = parser.parse_args()` (`meta_prediction_optimizer_anti_overfit.py:3375`): if `args.persistent_workers`,
   write the reason to stderr and exit 1, before any input is read or any file is written. Same for single-family and
   compare argv, since the parser check runs before the compare parent builds child commands.
2. **Spawn boundary, not :1902.** First statement of `_spawn_persistent_workers` (`:2249`): raise `RuntimeError(reason)`.
   This covers the first launch, both restart sites (`:2418`, `:2517`) and a direct method call.
3. **`run()` entry** (`:1653`): if `_s96b_use_persistent_workers` is true, raise `RuntimeError(reason)` before the
   degenerate and train branches, so an attribute set without the CLI is refused the same way on every branch.
4. **The standalone worker** (`nn_gpu_worker.py`): the `__main__` block (`:1070`) writes the reason to stderr and exits 1
   before `_run_worker` (`:942`) and before `_init_cuda` (`:189`). `_run_worker`, `_train_fold` (`:221`), `_train_batch`
   (`:635`) and `_serial_fallback` (`:916`) each raise `RuntimeError(reason)` as their first statement, so an import cannot
   train through them either. No CUDA is touched before any refusal.
5. **Kept, not removed:** the code, flags, `--no-persistent-workers`, `--enable-vmap` alone, last-flag-wins parsing and the
   manifest keys stay. No owner-landed file changes. `apply_s96b_patch.py` aborts on today's file already (Beta R1 Q2).
6. **Tests** (new `tests/test_step5_old_vmap_guard.py`), per Beta R1 Q4:
   - CLI refusal through single-family argv, compare argv, and WATCHER's emitted argv (from its formatter): exit 1, the
     reason on stderr, zero Step 5 artifacts, and sentinels at input read, study creation and child launch never reached.
   - Spawn boundary, `run()` entry, the worker `__main__` and each worker training function: sentinels for process spawn,
     CUDA init and training; removing each guard (one mutant per guard) reaches its sentinel and turns its test red.
   - Default control: WATCHER's default argv (includes `--enable-vmap`, workers off) passes the guard; and a direct
     `33f21ea` versus guarded-copy default comparison on the same fixture and child argv, isolated outputs.
   - Regression: `test_flag_model_binding.py` and `test_ch14_diag_land_defaults.py` in the fresh-copy proof.
7. **Retire later:** when Phase 3A's new path lands, the owner decides whether the old path is deleted.
