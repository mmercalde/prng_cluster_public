## Prior record

- Searched the project catalog, Beta rulings, proposals, chapter audits, consolidated to-do, backlog, leads, drafts and exchange with `rg` for selfplay NN, NN-Q, episode records, fold numbering, CUDA masks and the `lscpu` probe. Read R1 and the referenced owner rulings, the learning loop, the selfplay authority amendment, the GPU isolation invariant and Alpha’s design, attack, build and fix reports. Used `git diff`, `git log` and `git grep` over `14815a7`, `2b03fe8` and `33f21ea` to trace the three red suites. Checked the landing sources and tests against proof A and its SHA-256 manifest.
- **ALREADY RECORDED** — Item 3 is lane 1. Walk-forward on reserved back draws governs promotion. F1–F7, the serial fold-ID dependency and the three current baseline failures are recorded. The W3 closing note is part of the prior proof record. `logs/e2e_session/OWNER_RULING_item3_scope_20261127.txt:6–8`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–26`, `docs/DESIGN_INVARIANT_GPU_ISOLATION.md:7–15,38–44`, `item3/docs/drafts/selfplay_nn_v2/READY_FIX_CODE_SELFPLAY_NN_20261127.md:30–40`, `docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md:68`, `docs/exchange/to_beta/X-W3-BINDING_R2_ALPHA_CLOSING_NOTE.md:44–57`.
- **NEW** — The F1 no-winner and unreadable-input paths lose the named arm’s status. A relative record override can leave the invocation directory. F3 handles the earlier syntax cases and still has a hardware-dependent limit. See Q1. Finding 1 corrects the earlier proof coverage and the count of shared green suites.
- **CHANGES A RULING** — None proposed. Search covered local files, history and proof copies. It excluded live run state, rigs, the host, ser8 archives and other remote repositories.

# X-SELFPLAY-NN R2 · Beta code review before commit

Date 2026-11-27. Base read `33f21ea0d31618b098d045859c3844ce2accca1a`. `item3/` denotes `/home/michael/tfm_worktrees/_land_item3/`. `proof/` denotes `/home/michael/tfm_worktrees/_proof/`. Unqualified source anchors are on the base. All eight landing source and test files matched proof A and its manifest.

`git status --porcelain` at first read

```text
 M docs/exchange/LEDGER.md
?? docs/drafts/nn_card_packing_v1/
?? docs/drafts/selfplay_nn_v2/
?? docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-SELFPLAY-NN_R1_BETA_REVIEW.md
?? docs/exchange/to_beta/X-NN-CARD-PACK_R1_ALPHA_REVIEW_REQUEST_nn_card_packing.md
?? docs/exchange/to_beta/X-SELFPLAY-NN_R1_ALPHA_REVIEW_REQUEST_selfplay_neural_net.md
?? docs/exchange/to_beta/X-SELFPLAY-NN_R2_ALPHA_REVIEW_REQUEST_code_before_commit.md
```

## Positions

| Question | Position | Severity |
| --- | --- | --- |
| Q1 | OBJECTION | LIVE — Ordinary NN-only input failures can omit or mislabel the failed arm, and relative record paths can write outside the invocation directory. |
| Q2 | NO OBJECTION | — |
| Q3 | NO OBJECTION | — |
| Q4 | SUGGESTION | — |
| Q5 | NO OBJECTION | — |
| Q6 | NO OBJECTION | — |

## Findings

1. **Prior proof record.** Add the W3 closing note and its fresh-copy chain to the prior record for Q2 and Q5. The W3 chain ran `registry` in both phases. Its Wave 2 entry was `ch14_diag_wave2`, a different suite from `ch14_wave2_mutants`. There is no `ll8_attribution_cycle` entry. The Item 3 chain has 15 suites green on both copies, with 17 green on A including the new NN suite and the edited Chapter 14 land-defaults suite. `docs/exchange/to_beta/X-W3-BINDING_R2_ALPHA_CLOSING_NOTE.md:44–57`, `proof/w3_14815a7_logs/CHAIN.txt:1–60`, `proof/i3_A_logs/CHAIN.txt:1–41`, `proof/i3_B_logs/CHAIN.txt:1–41`.

## Q1 · F1 through F7

- **F1 · LIVE.** With a working tree arm, the NN failure flows into the episode record, candidate, history and telemetry. The proof’s `G-NN-ARM-RECORD` exercises that case. With `neural_net` alone and four survivors over three folds, I reproduced `fold_too_small` before any worker launch. `train_best()` returns `None` for the winner. `_run_inner_episode()` computes the incomplete arm, then dereferences `best_result.error` and discards the arm. The final JSON has `run_finished: true` and `episodes: []`. Here `run_finished` means the outer loop ended. The persisted result contains no NN status or cause. Preserve the failed episode’s NN evidence even when zero models return metrics, keep the no-winner episode ineligible for candidate emission, and exercise the NN-only and all-arms-failed cases. `item3/inner_episode_trainer.py:979–983,1443–1467,1502–1521`, `item3/selfplay_orchestrator.py:640–674,939–948,1157–1165`, `item3/tests/test_selfplay_nn.py:2067–2113`.
- **F1 · LIVE.** An empty survivors file takes the old `model_type="error"` path before NN status is computed. Under the tracked fitness threshold of `-1.0`, the zero-fitness result can emit a candidate. In scratch it did, and both the candidate and telemetry labelled the explicitly selected NN `not_requested`. Give opted-in failure paths an `incomplete` status and the input failure cause. The fallback used when the trainer cannot import also bypasses the NN record and needs a check. `configs/selfplay_config.json:2–10`, `item3/selfplay_orchestrator.py:128–137,664–666,716–730,825–852,1142–1146,1269–1292`.
- **F1 / F4 path boundary · LIVE.** The design allows a caller-supplied absolute episode-record destination. Relative overrides are documented as resolving under the run folder. In scratch, `../episode_record.json` wrote under the shared work root, one level above the generated invocation directory. Two invocations using that relative destination target the same file. Check the resolved relative destination against the resolved invocation directory before any write. Add a test for a sibling destination and a valid nested relative path. F4’s ID validation works for the two named components, and fold directories are allocated exclusively. `item3/docs/drafts/selfplay_nn_v2/DESIGN_SELFPLAY_NN_20261127.md:300–308`, `item3/docs/drafts/selfplay_nn_v2/READY_BUILD_SELFPLAY_NN_20261127.md:84–86`, `item3/selfplay_orchestrator.py:474–487,1133–1165,1500–1503`, `item3/inner_episode_trainer.py:218–245,702–734`.
- **F2 · Holds on the reviewed path.** The parent refits from its training rows, compares the checkpoint scaler after a float32 cast and hashes independently rebuilt train and validation transforms. It then checks the checkpoint-reader hashes, original-scale predictions and metrics before the fold enters the collector. A failed child, missing evidence or failed verification cannot reach successful NN aggregation through this path. `item3/selfplay_fold_worker.py:201–245`, `item3/inner_episode_trainer.py:825–893,910–964,1053–1080,1101–1132,1175–1195`.
- **F3 · THEORETICAL residual.** The helper now preserves the empty mask and handles a lexical cutoff such as `0,-1,1`. It treats every unsigned ordinal and every prefixed ID as present and cannot see whether CUDA would resolve them. I verified the helper narrows `99,0` with requested `cuda:1` to `0`. On a host where `99` is invalid, CUDA’s documented cutoff hides the following `0` in the original mask. This could widen a stale mask with a nondefault device override. Current use of that configuration and runtime CUDA behavior on this landing are **UNAVAILABLE**. A card check can compare visibility under the original and narrowed masks, with device discovery confined to a child under the isolation invariant. `item3/selfplay_fold_worker.py:66–87`, `item3/inner_episode_trainer.py:755–792`, `item3/tests/test_selfplay_nn.py:2124–2143`. [NVIDIA CUDA environment variables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html)
- **F5 · Holds for the ruling’s caller-mask cases in the CPU proof.** A nonempty parsed caller mask with CUDA unavailable fails the fold. An unset mask or an intentionally empty mask permits a recorded CPU fallback. An exception after CUDA selection takes the worker failure path. Opening a named card and running on it are **UNAVAILABLE**. `item3/selfplay_fold_worker.py:114–153,192–199,295–318`, `item3/inner_episode_trainer.py:1033–1038,1058–1063,1159–1187`, `item3/tests/test_selfplay_nn.py:2165–2204`.
- **F6 and F7 · Hold in source and CPU proof.** The child receives a fold-local `CUDA_CACHE_PATH` with its other cache and temp paths. Actual CUDA cache writes are **UNAVAILABLE**. Failed NN work removes `fold_data.npz` unless `TrainerConfig.keep_failed_fold_data` is set. Existing failure logs remain, and successful runs remove the generated `folds/` directory if empty. `item3/inner_episode_trainer.py:988–1016,1128–1142,1426–1433`, `item3/tests/test_selfplay_nn.py:2219–2276`.

## Q2 · Defaults

Enough for the default CPU compatibility claim. `G-DEFAULT` uses the pinned tracked config, tests `n_jobs=22` under a restricted CPU set and compares candidate and telemetry values with volatile fields removed. It checks raw key paths, the absence of fold children and the absence of new run records. `G-TREE-IDENTITY` checks each default family. `G-TST-DEFAULT` compares direct calls and real CLI calls, including staged and public W3 checkpoint hashes and Chapter 14 report fields. `G-STEP6-SAME` compares fixture pools and scores and preserves the tiny-scale refusal. D2’s omitted guard reaches the original scale calculation and leaves the extra fields out of the return and checkpoint. The Step 5 caller continues to use the no-guard CLI. The setting of a reduced CPU set is local to `G-DEFAULT` and its children. The outer proof launcher ran without a CPU cap. `item3/tests/test_selfplay_nn.py:740–865,875–897,1045–1125,1146–1204`, `item3/train_single_trial.py:539–574,807–818,889–921,1149–1165`, `meta_prediction_optimizer_anti_overfit.py:1987–2006,2686–2721`, `proof/i3_proof_run.sh:1–21`, `proof/i3_A_logs/CHAIN.txt:1–6,35–36`.

## Q3 · Telemetry readers

The new arguments are trailing and optional. `to_dict()` drops their `None` values, while opt-in data goes under the existing `inner_episode` event’s `data` object. The snapshot still comes from metric and timing buffers. The Chapter 13 reader loads that snapshot. I found no repository reader of the event payload that requires the old key set. The tree CLI fixture compares that key set to the pin. The bad status in Q1 originates in the orchestrator before telemetry serialization. External consumers are **UNAVAILABLE**. `item3/modules/learning_telemetry.py:140–160,304–318,346–383,591–606,614–683`, `chapter_13_diagnostics.py:59–60,82–97`, `item3/tests/test_selfplay_nn.py:773–788,843–865`.

## Q4 · Test edits

- The two direct equality checks still require exact results, scalers and weights. One thread narrows their coverage of thread-dependent numerical differences. The pinned CLI comparison still uses `N_JOBS`, and it checks both ordinary and W3 output. I found no relaxed assertion in either direct gate. The earlier under-load metric difference remains an observation from Alpha’s run. Its cause has **UNAVAILABLE** independent evidence here. `item3/tests/test_selfplay_nn.py:1026–1039,1045–1125,1665–1687`.
- Narrow `child_calls()` to the observed `lscpu --parse=core` argv. The installed loky code issues that exact probe and the raw LightGBM traces show it for base, default, legacy and full. The current basename filter also hides any other `lscpu` invocation. The four B failures are three LightGBM child counts and an argv-change gate activated by the probe. The full-mode report check still ran and passed, and A retained the NN count and argv checks and killed all nine mutants. Removing the fixed-affinity launcher example follows the owner’s correction. `item3/tests/test_ch14_diag_land_defaults.py:39–42,445–464,1111–1130`, `/home/michael/venvs/torch/lib/python3.10/site-packages/joblib/externals/loky/backend/context.py:114–124,267–274`, `proof/i3_B_33f21ea/data/i3_proof_B/land_defaults/runs/lightgbm/base/shim/calls.jsonl:1`, `proof/i3_B_33f21ea/data/i3_proof_B/land_defaults/console.log:23–34`, `proof/i3_A_logs/CHAIN.txt:35–36`, `logs/e2e_session/OWNER_CORRECTION_core_limit_PSU_20261127.txt:1–3`.

## Q5 · Shared failures

All three are baseline failures and give no Item 3 hold. For LL-8, the gate rejects any tracked source naming `attribution_cycle.py`, and both A and B name the runner and its test while the Step 6 import probe is empty. The same strings existed at `14815a7`. For Wave 2 mutants, W3 inserted the strict-stale branch between the two lines W03 requires to be adjacent. For registry, the test compares the entire manifest to output from the older owner commands. `2b03fe8` added two binding defaults to that manifest. Repair the three tests under the separate item and preserve their behavioral assertions. `tests/test_ll8_attribution_cycle.py:945–959`, `scripts/diagnostics/why_report_runner.py:33–35,92`, `tests/test_why_report_runner.py:366,530`, `tests/ch14_wave2_mutants.py:37–40`, `training_health_check.py:1004–1015`, `tests/test_registry_ll_register.py:354–380`, `agent_manifests/reinforcement.json:184–189`, `proof/i3_A_logs/CHAIN.txt:7–8,33–40`, `proof/i3_B_logs/CHAIN.txt:7–8,33–40`.

## Q6 · Fold numbering

In the current serial path, the collector is cleared per model, each split waits for verification and collection, and the first failed fold ends that arm. The completion count therefore matches the split index for each attempted fold. Keep the recorded Phase 3A prerequisite. Assign the split ID before dispatch, scope collection to the episode and test reverse completion with a failure before enabling overlap. `item3/inner_episode_trainer.py:988–994,1044–1048,1128–1132,1217–1244,1443–1467`, `docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md:68`.

## Checks and limits

I ran the two synthetic orchestrator checks and the mask helper with `~/venvs/torch` activated, CUDA hidden, bytecode disabled and all scratch under `/tmp`. The audit hook blocked child processes, network connections, SQLite opens and writes beyond scratch. I read Alpha’s full-suite proof, its gate logs, and the matching landing sources. Independent suite reruns, card behavior, real-data results, WATCHER execution and hit rate are **UNAVAILABLE**. The CPU evidence covers training and reporting behavior. The owner’s walk-forward gate uses draws reserved from selfplay. `CLAUDE.md:43–66`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–26`.
