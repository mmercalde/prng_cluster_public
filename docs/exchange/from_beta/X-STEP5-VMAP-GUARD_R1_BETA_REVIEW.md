## Prior record

- Searched the project catalog, Beta rulings, proposals, chapters and audits, consolidated to-do, backlog, leads, changelogs and exchange with `rg` for `nn_gpu_worker`, `S96B`, `Phase 3A`, both switches, Optuna study reuse and exit code 2. Used `rg` on source and launch files and `git grep` on tracked records for worker entry points. Checked the manifest and parameter registry. Read the design, the local owner note and the learning loop in `CLAUDE.md:43–66`.
- **ALREADY RECORDED** — X-NN-CARD-PACK R1 Q3 records the trainer mismatch. S97 records WATCHER routing for `persistent_workers`. S98 records direct worker smoke tests, S99 records the boolean vmap switch and its manifest default, and Chapter 6 audit B2 records the compare-child flag drop. The GPU isolation invariant governs worker startup. See Finding 1 for the omitted prior record. `docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md:45–51`, `docs/SESSION_CHANGELOG_20260219_S97.md:25–53`, `docs/SESSION_CHANGELOG_20260219_S98.md:165–238`, `docs/SESSION_CHANGELOG_20260220_S99.md:20–38`, `docs/CHAPTER_6_AUDIT.md:179–190`, `docs/DESIGN_INVARIANT_GPU_ISOLATION.md:7–15,38–44`.
- **NEW** — The guard and its coverage analysis. The local owner note records the instruction to refuse startup and retain the implementation. Alpha’s request supplies the later replacement and retirement direction. `logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt:1–3`, `docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R1_ALPHA_REVIEW_REQUEST_design.md:17–21`.
- The search covered the local repository. It excluded the host, rigs, ser8 archives, other repositories, live state and chat outside the repository.

# X-STEP5-VMAP-GUARD R1 · Beta design review

Date 2026-11-28. First read 2026-11-27, 23:56 PST. Base read `33f21ea0d31618b098d045859c3844ce2accca1a`. `git status --porcelain` at first read follows.

```text
 M docs/exchange/LEDGER.md
?? docs/drafts/nn_card_packing_v1/
?? docs/drafts/selfplay_nn_v2/
?? docs/drafts/step5_vmap_guard_v1/
?? docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-SELFPLAY-NN_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-SELFPLAY-NN_R2_BETA_REVIEW.md
?? docs/exchange/to_beta/X-NN-CARD-PACK_R1_ALPHA_REVIEW_REQUEST_nn_card_packing.md
?? docs/exchange/to_beta/X-SELFPLAY-NN_R1_ALPHA_REVIEW_REQUEST_selfplay_neural_net.md
?? docs/exchange/to_beta/X-SELFPLAY-NN_R2_ALPHA_REVIEW_REQUEST_code_before_commit.md
?? docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R1_ALPHA_REVIEW_REQUEST_design.md
```

## Positions

| Question | Position | Severity |
| --- | --- | --- |
| Q1 | SUGGESTION | — |
| Q2 | OBJECTION | LIVE — The documented standalone worker smoke test can start the old trainer on VM101 while bypassing both proposed guards. |
| Q3 | NO OBJECTION | — |
| Q4 | SUGGESTION | — |

## Q1 · Refusal and exit status

Use explicit refusal and one clear error on stderr. I suggest exit 1 for this refusal. The lower-level step executor classifies every exit 2 as `SUCCESS` with “Degenerate signal detected.” I reproduced that classification with a stubbed child result. The higher-level `run_step` normally downgrades a nonzero exit to failure and leaves that diagnostic in place. WATCHER treats either nonzero code as failure. Its streaming layer merges stderr into the terminal stream and returns an empty `stderr`, so the refusal line is visible in streamed output and the structured error field is empty. The no-write promise applies to the Step 5 child. WATCHER itself writes progress and its pipeline failure path can create a halt file. `agents/step_runner/step_executor.py:112–146`, `agents/step_runner/__init__.py:196–222`, `agents/watcher_agent.py:2490–2508,2920–2929,2951–2952,2973–3001,3025–3031,1108–1143,1579–1587,1673–1699`.

## Q2 · Coverage

- **WATCHER and compare.** The manifest declares the operator parameter. On a dispatched Step 5, WATCHER passes `--persistent-workers` for `true`. The proposed parser check sees it before the compare parent builds child commands. The freshness skip returns before dispatch and starts no worker. The compare child omission is recorded in B2. Registry absence does not protect the operator path. `agent_manifests/reinforcement.json:106–114,173–183`, `agents/watcher_agent.py:2006–2042,2403–2413,2433–2446`, `agents/registry/parameter_registry.py:357–429`, `meta_prediction_optimizer_anti_overfit.py:247–316,3375–3421`.
- **Direct paths.** A direct `_spawn_persistent_workers` call reached a stubbed `Popen` without going through Optuna or the parser. The standalone `nn_gpu_worker.py` entry point calls `_run_worker`, which initializes the device before reading commands and routes `train` and eligible `train_batch` requests to the legacy trainers. A direct import can also call those training functions. Guard worker startup before device initialization and close the retained direct training entry points if the design promises coverage for imports. Put the optimizer launch refusal at the spawn boundary so it covers initial launch, restart and a direct method call. For a uniform attribute refusal through `run()`, check before its degenerate and train branches. The proposed line 1902 is reached only on the Optuna path and follows study creation. `meta_prediction_optimizer_anti_overfit.py:1651–1714,1825–1915,2249–2284,2417–2419,2516–2519,2914–2923`, `nn_gpu_worker.py:189–207,221,635,942–968,979–987,1010–1058,1070–1071`.
- **Patch utility.** Its default target is today’s optimizer. The marker check returned true for that file, so the utility’s normal apply path aborts. `--target` can patch a separate marker-free historical copy, subject to its anchor checks. That is outside the current Step 5 tree. `apply_s96b_patch.py:24–32,434–435,486–539`.

## Q3 · Default behavior

The proposed predicates preserve default control flow. The parser probe returned `persistent_workers=False` and `enable_vmap=False` for the bare CLI. With WATCHER’s defaults, it returned `compare_models=True`, `persistent_workers=False` and `enable_vmap=True`. The vmap predicate requires a worker for the selected GPU. Keep `--enable-vmap` alone and `--no-persistent-workers` valid, including the parser’s existing last-flag-wins behavior for the paired worker switches. The predicted result is the same training path and output behavior on default runs. Output equivalence awaits the code proof. `meta_prediction_optimizer_anti_overfit.py:1900–1915,2017–2021,2065–2072,2155–2167,3349–3358`, `agent_manifests/reinforcement.json:173–183`.

## Q4 · Tests

Keep the planned removal mutants and add a focused proof for each boundary used to answer Q2. Exercise refusal through single-family and compare argv, including WATCHER’s emitted argv, with valid argument syntax and instrumented input, study and child boundaries. Verify the refusal reason, zero Step 5 artifacts and zero work at those boundaries. For the imported and standalone routes, use sentinels for process spawn, device initialization and training so removing the relevant guard reaches its sentinel. Run the default control with WATCHER’s `--enable-vmap` present and workers off. `docs/drafts/step5_vmap_guard_v1/DESIGN_STEP5_OLD_VMAP_GUARD_20261127.md:24–36`, `meta_prediction_optimizer_anti_overfit.py:1861–1909,2270–2284,3375–3421`, `nn_gpu_worker.py:942–948`.

Run the two named suites as regression coverage. Add a direct `33f21ea` versus guarded-copy default comparison, with isolated outputs and the same fixture and child argv checks. The W3 suite’s absent-binding comparison uses `14815a7` and calls the compare helper. The Chapter 14 suite has an older comparator and separate single-family and compare invocations. Those are useful regression gates with different baselines. `tests/test_flag_model_binding.py:88,958–998`, `tests/test_ch14_diag_land_defaults.py:59–65,1038–1044,1059–1075,1094–1115`.

## Finding 1 · Governing prior record omitted

**ALREADY RECORDED.** The original S96B acceptance plan explicitly includes standalone worker invocation, including a serial training job. The S98 change record exercises that same standalone route for batch training. The earlier Phase 3 proposal also treats the worker as directly callable in its acceptance procedure and envisages extending it. Record these alongside the current owner direction. They establish the operator route that the design needs to close and the historical implementation plan the newer direction supersedes. `docs/PROPOSAL_S96B_PERSISTENT_GPU_WORKERS_v1_0.md:114–125,201–221`, `docs/SESSION_CHANGELOG_20260219_S98.md:189–238`, `docs/PROPOSAL_PHASE3_CONCURRENT_TRIAL_BATCHING_v1_0.md:159–164,313–325`.

## Evidence limits

Ran source and history searches, file checksums and baseline Python source extracts in the activated environment. The extracts exercised argparse, WATCHER’s argument formatting, the patch marker, the spawn method with `Popen` stubbed and the executor with a stubbed child result. Worker startup and training were assessed from source. The guard implementation, its mutants, the candidate regression suites and hit rate are **UNAVAILABLE** for this design review.
