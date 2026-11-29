## Prior record

- Checked the R2 request and its incorporated R1 record. Used `rg -n` and `rg -li` for `nn_gpu_worker`, `S96B`, `Phase 3A`, both CLI flags, the private Optuna entry point and the relevant refusal terms across the project catalog, Beta rulings and requests, proposals, chapters and audits, consolidated to-do, backlog, leads, changelogs, exchange and local owner records. Used `git grep -n` on tracked Python and launch files for the optimizer and worker call sites. Read the relevant matches and the learning loop in `CLAUDE.md:43–66`.
- **ALREADY RECORDED** — The owner directed Alpha to disable the old path and authorized this round. NN Card Packing R1 Q3 records the trainer mismatch. S97 and S99 record the manifest switch defaults. Chapter 6 audit B2 records the compare-child flag drop. The GPU isolation invariant governs startup. REV2 incorporates the S96B, S98 and Phase 3A sources from R1 Finding 1. The still-listed Phase 3A benchmark is addressed in Finding 1 below. `logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt:1–3`, `logs/e2e_session/OWNER_RULING_beta_rounds_item3_r3_guard_r2_20261128.txt:1–3`, `docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md:45–51`, `docs/SESSION_CHANGELOG_20260219_S97.md:25–53`, `docs/SESSION_CHANGELOG_20260220_S99.md:20–38`, `docs/CHAPTER_6_AUDIT.md:179–190`, `docs/DESIGN_INVARIANT_GPU_ISOLATION.md:7–15,38–61`, `docs/drafts/step5_vmap_guard_v1/DESIGN_STEP5_OLD_VMAP_GUARD_20261127_REV2.md:8–12`.
- **NEW** — The REV2 coverage judgment, the effect of a direct private call reaching the later spawn refusal, and the independent test assertions for overlapping guards. R1 already recorded that the old Optuna spawn branch follows study creation. `docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R1_BETA_REVIEW.md:39–43,49–53`.
- The search excluded the host, rigs, ser8 archives, other repositories, live state and chat outside the repository.

# X-STEP5-VMAP-GUARD R2 · Beta design review

Date 2026-11-28. Base read `33f21ea0d31618b098d045859c3844ce2accca1a`. Initial `git status --porcelain` follows.

```text
 M docs/exchange/LEDGER.md
?? docs/drafts/nn_card_packing_v1/
?? docs/drafts/selfplay_nn_v2/
?? docs/drafts/step5_vmap_guard_v1/
?? docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-SELFPLAY-NN_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-SELFPLAY-NN_R2_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R1_BETA_REVIEW.md
?? docs/exchange/to_beta/X-NN-CARD-PACK_R1_ALPHA_REVIEW_REQUEST_nn_card_packing.md
?? docs/exchange/to_beta/X-SELFPLAY-NN_R1_ALPHA_REVIEW_REQUEST_selfplay_neural_net.md
?? docs/exchange/to_beta/X-SELFPLAY-NN_R2_ALPHA_REVIEW_REQUEST_code_before_commit.md
?? docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R1_ALPHA_REVIEW_REQUEST_design.md
?? docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R2_ALPHA_REVIEW_REQUEST_design_rev2.md
```

| Question | Position | Severity |
| --- | --- | --- |
| Q1 · Coverage | NO OBJECTION | — |
| Q2 · Ordering | OBJECTION | THEORETICAL — The late study and device operations require a caller to bypass both the CLI and `run()` and invoke a private training method with the legacy switch set. |
| Q3 · Tests | SUGGESTION | — |

## Finding 1 · Governing prior record omitted

**ALREADY RECORDED.** The consolidated to-do still lists real-data benchmarking and fold-count scaling for the historical Phase 3A vmap work. S99 identifies the fold-count experiment, and the older Phase 3A proposal names an acceptance run against S96B. Link the to-do entry to the newer owner direction so the outstanding measurement is read in the context of the replacement path. This is a status of prior work. `docs/TODO_CONSOLIDATED.md:169`, `docs/TODO_MASTER_S145.md:130`, `docs/SESSION_CHANGELOG_20260220_S99.md:40–44`, `docs/PROPOSAL_PHASE3_CONCURRENT_TRIAL_BATCHING_v1_0.md:291–299,315–325`, `logs/e2e_session/OWNER_DIRECTION_step5_old_vmap_path_20261127.txt:1–3`.

## Q1 · Coverage

REV2 closes the R1 LIVE objection for fresh starts from the guarded tree. WATCHER emits the true flag, and the post-parse check catches it in both single-family and compare mode before dispatch to the compare helper. Exit 1 maps to the executor's failure path. Setting the optimizer attribute directly reaches the `run()` guard before degeneracy and model selection. Initial launch, both restarts and direct calls share the spawn boundary. The standalone script and all four imported worker entry points are covered. The patch utility's marker check still aborts on today's optimizer. `agents/watcher_agent.py:2033–2042,2433–2446`, `agent_manifests/reinforcement.json:173–183`, `agents/step_runner/step_executor.py:112–125`, `meta_prediction_optimizer_anti_overfit.py:1651–1714,1900–1913,2249–2284,2417–2419,2516–2519,3375–3421`, `nn_gpu_worker.py:221,635,916,942–948,1070–1071`, `apply_s96b_patch.py:32,434–435,512–514`.

The retained IPC helpers can still send commands to a live worker handle supplied directly. That requires a process started outside the guarded tree or before deployment. I found no fresh-start bypass through the current callers. `meta_prediction_optimizer_anti_overfit.py:2378–2395,2462–2490`.

## Q2 · Ordering

The proposed guards precede Step 5 output and explicit device operations on the normal refusal routes. The CLI check precedes diagnostics setup, compare dispatch, CUDA initialization and input loading. The `run()` check precedes the degenerate sidecar. The standalone worker has its explicit CUDA work inside functions, and the first-statement checks precede those calls. The direct optimizer constructor reads input before the caller can set the attribute and call `run()`. Its trainer constructor only stores settings. `meta_prediction_optimizer_anti_overfit.py:927–929,1540–1558,1665–1685,3375–3449`, `nn_gpu_worker.py:93–108,189–214,221–233,635–664,916–948,1070–1071`.

A direct call to `_run_optuna_optimization()` with the flag set reaches the spawn refusal after preparing study storage and detecting GPUs. The stubbed call observed directory creation requested, a device probe, study creation requested, a second probe, then refusal. A real call can create a SQLite study or a parallel journal there. GPU detection can invoke `nvidia-smi -L` when visibility is unset. This is a device query. A tracked test bypasses `run()` by calling `_run_single_model()` with one trial. I found no existing caller using that bypass with the legacy flag set and multiple trials. Add a flag check at private Optuna entry if the no-study and no-device guarantee extends to direct private calls. `meta_prediction_optimizer_anti_overfit.py:1779–1813,1854–1909,2914–2923`, `tests/test_flag_model_binding.py:1044–1055`.

Use “no Step 5 artifacts” for the CLI claim. A cold temporary copy produced the Python bytecode cache for the local subprocess coordinator during module loading, before `main()`. The planned check at argument parsing follows that import. `meta_prediction_optimizer_anti_overfit.py:400–407,3375,3551–3552`.

## Q3 · Tests

- Give each removal mutant a sentinel before the next guard. In the standalone case, observe whether `__main__` calls `_run_worker`. Removing the outer guard can still give exit 1 and the same reason from the inner `RuntimeError`, with zero CUDA calls. In the separate direct `_run_worker` test, spy on `_init_cuda`. For direct `_serial_fallback`, use a nonempty job list and spy on its fold call and cleanup. The inner fold refusal is caught and cleanup runs in `finally`, where it can touch CUDA. For `_train_fold` and `_train_batch`, also spy on the first NPZ read. `nn_gpu_worker.py:208–214,221–233,635–663,916–948,1070–1071`.
- Exercise `run()` with both degenerate and trainable input, watching the sidecar and training branches. Include the optimizer's device-init function among the CLI sentinels, using single-family argv that would otherwise reach it. If the guarantee includes the private Optuna route, call it directly with directory, device and study sentinels. `meta_prediction_optimizer_anti_overfit.py:1665–1714,1861–1909,3422–3436`.
- The proposed `33f21ea` comparison covers the right baseline. Require an actual successful default dispatch, matching child argv, and matching output contents after accounting for run-dependent fields. Check both orders of the worker switch pair. The baseline parser probe confirmed last-flag-wins and that `--enable-vmap` alone leaves workers off. Keep both named suites as regression checks. Their comparisons use older base revisions. `meta_prediction_optimizer_anti_overfit.py:3349–3358`, `agent_manifests/reinforcement.json:173–183`, `tests/test_flag_model_binding.py:88,958–998`, `tests/test_ch14_diag_land_defaults.py:59–65,1094–1115`.

## Evidence limits

Ran source and record searches, checked the input hashes before filing, and ran parser and call-order extracts in the activated torch environment. The Optuna probe replaced directory creation, device detection, the study API and spawn with stubs. The standalone entry was checked as an extracted call with a stub, and the optimizer cache observation used an import-only temporary copy. Coverage and exact guard placement are source-based judgments about the design. The candidate, mutation and regression results, actual device tracing and any hit-rate evidence are **UNAVAILABLE** in this round.
