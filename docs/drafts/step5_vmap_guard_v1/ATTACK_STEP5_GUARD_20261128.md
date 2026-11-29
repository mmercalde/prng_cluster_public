# ATTACK: Step 5 old persistent-worker/vmap path guard (2026-11-28)

Team Alpha attack agent. I wrote none of this code. Worktree `20261128-113915-s5b_guardattack`, main `5c0e8d2`,
with the landing set `/home/michael/tfm_worktrees/_land_step5guard_v1` copied in byte for byte. Not committed (hard rule 1).
No GPU (`CUDA_VISIBLE_DEVICES=""` on every python command), no rigs, no ssh, no relay, no WATCHER, no pipeline.

## Prior record

1. **Searches run** (pattern `STEP5-VMAP-GUARD|step5_vmap_guard|old_vmap_path|old persistent-worker|S96B`, `/bin/grep -l`):
   `docs/PROJECT_FILE_CATALOG.md` (hit), `docs/TB_RULING_*` (none), `docs/TB_RULING_REQUEST_*` (none), `docs/PROPOSAL_*`
   (hits: `PROPOSAL_S96B_PERSISTENT_GPU_WORKERS_v1_0.md`, `PROPOSAL_PHASE3_CONCURRENT_TRIAL_BATCHING_v1_0.md`),
   `docs/CHAPTER_*` (none), `docs/*_AUDIT.md` (none), `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` (none
   for the pattern; `vmap` hits at `TODO_CONSOLIDATED.md:119,171`), `docs/exchange/` (hits: the two X-STEP5-VMAP-GUARD
   requests and Beta R1/R2, X-PWC-SHUTDOWN R1 pair (Step 1 PWC, not this path), X-SELFPLAY-NN R3, `LEDGER.md`).
   Also `git grep` over tracked code, manifests and shell for `_spawn_persistent_workers`, `nn_gpu_worker`, `persistent-workers`,
   `persistent_workers`, `enable_vmap`.
2. **Documents that decide or record the subject:** owner direction
   `~/distributed_prng_analysis/logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt` ("refuse to start (kept,
   not removed)"); design `DESIGN_STEP5_OLD_VMAP_GUARD_20261127_REV2.md` points 1-7; Beta
   `X-STEP5-VMAP-GUARD_R1_BETA_REVIEW.md`, `_R2_BETA_REVIEW.md` (Q1 no objection; Q2 THEORETICAL private Optuna route;
   Q3 test suggestions); `READY_GUARD_CODE_20261128.md`, `READY_GUARD_TESTS_20261128.md`; to-do `TODO_CONSOLIDATED.md:171`
   (Phase 3A benchmark still listed).
3. **Labels for each item below:** A1 ALREADY RECORDED (Beta R2 Q1, `X-STEP5-VMAP-GUARD_R2_BETA_REVIEW.md` "retained IPC
   helpers"); T1 ALREADY RECORDED (`READY_GUARD_TESTS_20261128.md` "Notes for the lead", no mutant for the private Optuna
   guard), my mutant run is NEW evidence for it; T2 NEW; B1 NEW; A2 NEW; N1 NEW; N2 NEW. Nothing here CHANGES A RULING.
4. **Not searched:** the host, ser8 archives, the private repository, project files outside the repository, live state.

## Setup check

- `git rev-parse --short HEAD` = `5c0e8d2`. Copied the FILES.txt list. sha256 prefixes: `nn_gpu_worker.py` `f7a729fa32c3`,
  `tests/test_step5_old_vmap_guard.py` `812361552f47` (both match the brief); `meta_prediction_optimizer_anti_overfit.py`
  `61c20da718f87fb9` (matches the test report's guarded copy).
- `git diff --stat`: mpo +22, worker +18, no deletions.
- `git show 33f21ea:` and `5c0e8d2:` of mpo give the same sha256 `95f79bff6ca90e94`; between them only
  `train_single_trial.py` changed (`git diff --stat 33f21ea 5c0e8d2`). So the test's `BASE_REV = "33f21ea"`
  (`tests/test_step5_old_vmap_guard.py:64`) is still the right base for mpo and the worker.

## Breaks

**NONE.** I found no route that runs the old Step 5 persistent-worker or vmap training from the guarded tree.

## Findings (none reopens the old path)

**T1 (test binding, nit). The private Optuna guard is not bound by any gate.** Mutant m1: the guard at
`meta_prediction_optimizer_anti_overfit.py:1847-1848` removed, everything else as landed. Command:
`STEP5_GUARD_CODE_DIR=<m1> CUDA_VISIBLE_DEVICES="" python -B -m pytest -p no:cacheprovider -q -rA tests/test_step5_old_vmap_guard.py -k "not mutant"`
→ `18 passed, 8 deselected`; `I.private_optuna` showed `"exc": "STOP:study_create"` (it reached study creation and passed,
since it is INFO only, `tests/test_step5_old_vmap_guard.py:708-711`). The spawn guard (`:2273`) still stops the old path after
that, so this is a gap in proof, not a route. Fix if the lead keeps the guard: make `I.private_optuna` a gate (refused, no
sentinel) and add `(MPO, "_run_optuna_optimization", [...])` to `MUTANTS` (`:727-728`). Log `data/step5_guard_attack/mutant_m1.log`
(sha256 prefix `fe74e4a13157aa6e`).

**T2 (test binding, nit). `G.run_entry` only tries `model_type = "neural_net"`** (`tests/test_step5_old_vmap_guard.py` DRV_MPO,
`o.model_type = "neural_net"`). Mutant m2: the `run()` guard at `:1673` weakened to
`... and self.model_type == 'neural_net'` → `18 passed, 8 deselected` (log `mutant_m2.log`, `02d1068a02fd6887`). A weaker guard
passes. No route follows: the spawn branch needs `model_type == "neural_net"` (`:1916`), and the compare helper
`_s88_run_compare_models` (`:141`) forwards neither `persistent_workers` nor `enable_vmap` (zero matches for
`persistent|vmap` in `:141-430`). Fix: run `G.run_entry` once more with a tree family.

**B1 (exit code, pre-existing, not the guard's).** A non-bool value reaches argparse, not the guard:
`--persistent-workers true` and `--persistent-workers 1` → `rc=2`, `error: unrecognized arguments` (run below). The old path does
not run. What gets recorded: WATCHER `run_step` marks any non-zero code as failed (`agents/watcher_agent.py:2495-2501`); WATCHER
emits a bool `True` as the bare flag (`:2441-2446`), so only a non-bool override (e.g. `--params '{"persistent_workers": 1}'`)
gets here. The step executor maps exit 2 to SUCCESS (`agents/step_runner/step_executor.py:119-122`), but `git grep` finds no
importer of `agents/step_runner` outside that package (UNVERIFIED that nothing loads it dynamically). Same for any bad argument
today, so this is an argparse fact, not a guard defect.

**A1 (residual, ALREADY RECORDED by Beta R2 Q1).** The IPC helpers have no flag check. With `_s96b_use_persistent_workers = False`
and a live handle the caller supplies, `_s96b_dispatch` (`:2380`) wrote a job and returned the reply
(`{'status': 'ok', 'r2': 0.5, 'seen': 7}` from an echo process). Same for `_s96b_dispatch_batch` (`:2459`), reached from
`_optuna_objective` (`:2172-2213`) if `_s96b_workers` is set by hand. No old trainer can be behind that handle from this tree:
the worker script and all four training functions refuse. New fact: on a dead handle the restart call
(`:2434`, `:2533`) now raises `RuntimeError(reason)` out of the dispatch (seen in my run), where `5c0e8d2` would have tried a
respawn and then the `train_single_trial.py` fallback. Off the default path only.

**A2 (residual pieces, nit).** `import nn_gpu_worker` still gives working vmap-path pieces with no guard:
`_test_functional_adam_vs_torch(cpu)` ran 5 Adam steps and returned `True`; `_functional_adam_step` moved a parameter;
`_make_adam_state`, `_build_layer_specs`, `_bucket_epochs`, `_forward_with_dropout` (`nn_gpu_worker.py:387-645`), `_init_cuda`
(`:196`) and `SurvivorQualityNet` (`:139`) are callable. No tracked caller (`git grep`: only `nn_gpu_worker.py`,
`meta_prediction_optimizer_anti_overfit.py`, `apply_s96b_patch.py` name the worker). Design point 4 names only the four
functions, so this is within design. A caller would have to write their own training loop to use them.

**N1 (nit).** The reason text cites `logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt`, but `logs/` is
git-ignored (`.gitignore:85`, `git check-ignore -v`). A public clone, `.127` or a rig cannot open the cited file.

**N2 (nit, draft only).** `docs/drafts/loop_v1/REGISTRY_REPAIR_OPTION_CLASSES_20261124.json:1547,1557,1567` class
`--persistent-workers`, `--enable-vmap`, `--no-persistent-workers` as category F, "result-neutral by design". That is now out
of date (Beta X-NN-CARD-PACK R1 Q3; the flag now refuses). If that draft feeds a selfplay option list, `--persistent-workers`
would be a dead option that exits 1.

## What held, with what I ran

**(a) Routes.** All refuse; none runs old training.

| Route | Result | Where |
|---|---|---|
| `--persistent-workers`, abbreviations `--persistent`, `--pers` | rc 1, reason on stderr | `:3395-3397` |
| `--no-persistent-workers --persistent-workers` (last wins) | rc 1 | `:3395` |
| `--persistent-workers --no-persistent-workers --help` | rc 0, help only | argparse |
| compare argv, WATCHER argv with `persistent_workers: true` | rc 1, no child launched | suite `G.cli_compare`, `G.cli_watcher` |
| `S88_COMPARE_MODELS_CHILD` set | guard runs before the compare branch | `:3395` before `:3415` |
| env vars | none reads a worker/vmap switch (only `S88_FORCE_LGBM_CPU`, `CUDA_VISIBLE_DEVICES`, `S88_COMPARE_MODELS_CHILD`) | `/bin/grep os.environ` |
| attribute set, `run()` | RuntimeError(reason) | `:1673-1674`, suite `G.run_entry` |
| `_run_optuna_optimization` direct | RuntimeError(reason) before storage | `:1847-1848`, suite `I.private_optuna` |
| `_spawn_persistent_workers` direct and its 3 callers | RuntimeError(reason) | `:2273`; callers `:1923,2434,2533` (`G.spawn_sites`) |
| `python nn_gpu_worker.py`, `python -m nn_gpu_worker`, `runpy.run_path(..., "__main__")` | rc 1, reason on stderr, no stdout | `nn_gpu_worker.py:1085-1089` |
| import, then `_run_worker`, `_train_fold`, `_train_batch`, `_serial_fallback` | each RuntimeError(reason) | `:957,234,662,930` |
| manifest `agent_manifests/reinforcement.json` | `persistent_workers: false`, `enable_vmap: true` by default (`:181-182`); `--enable-vmap` alone cannot reach the batch path, which needs live workers | mpo `:2176-2181` |
| other tracked launchers, `chapter_13_triggers.py`, `agents/registry/parameter_registry.py`, `inner_episode_trainer.py`, selfplay | no Step 5 `persistent`/`vmap` use (`git grep`, empty) | — |
| `apply_s96b_patch.py` | aborts on markers already present | `apply_s96b_patch.py:512-514` |

The `--use-persistent-workers` hits in `.sh` files and `window_optimizer.json` are Step 1 PWC, a different system.

**(b) Exit codes.** The guard's refusal is exit 1 on the CLI (`:3397`) and on the worker script (`:1088`). An in-process
RuntimeError that escapes `main()` is exit 1 (`sys.exit(main() or 0)`, last line of mpo). WATCHER `run_step` records
`success: False, return_code: 1` (`agents/watcher_agent.py:2495-2501`); the step executor records FAILED
(`step_executor.py:123-125`). Exit 2 only from argparse on a non-bool value (B1).

**(c) Default path unchanged.** Mechanical proof: I parsed both files at `5c0e8d2` and as landed, dropped every statement that
names `S96B_OLD_PATH_DISABLED_REASON` (plus the `sys.exit(1)` that follows the `print` of it), and compared `ast.dump`:
**equal for both files.** So the only changes are the guard statements. Each is inert on the default path:
`:3395` and `:1673`/`:1847` read `persistent_workers`, which is False by default (`:3365-3373`, `:3513`); `:2273` is reached
only from `:1923` (needs the flag) or `:2434`/`:2533` (need a non-empty `_s96b_workers`, which only `:1923` fills). The worker is
not imported or spawned on the default path. The suite's `G.default_vs_base` (base `33f21ea` = `5c0e8d2` for mpo) passed: exit 0,
same 4 child argvs, same 33 output files, with WATCHER's default argv. Limit: that gate uses a child stub, so the real
`train_single_trial.py` child was not run; this diff does not touch it. I did not run a real CPU training.

**(d) Test binding.** Full suite on the landed code, once:
`CUDA_VISIBLE_DEVICES="" python -B -m pytest -p no:cacheprovider -q -rA tests/test_step5_old_vmap_guard.py` →
**`26 passed in 79.66s`**, all 8 mutants killed (log `data/step5_guard_attack/suite_run.log`, `7f72147d85b280ca`). Checked by
reading: CLI gates require rc 1, reason on stderr, no sentinel and no file written (`cli_refused`); the worker main gate spies
`_run_worker`, so removing the outer guard (which would still give rc 1 from the inner raise) is caught; the serial gate spies
the fold call and cleanup; sentinels are `BaseException` so `except Exception` cannot hide them. Gaps: T1 and T2 above.

## Scratch

`data/step5_guard_attack/`: `suite_run.log`, `mutant_m1.log`, `mutant_m2.log`. Mutant copies were deleted after the runs.
`find data -name "*.py"` is empty. No tracked file was edited.
