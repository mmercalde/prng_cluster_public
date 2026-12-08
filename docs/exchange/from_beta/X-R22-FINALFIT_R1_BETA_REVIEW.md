# X-R22-FINALFIT R1 — Team Beta code review

2026-12-07 · Base read `d97d26a23754d5b0fed3e68d856f4407c641c097` · Landing set s127a

`git status --porcelain` at first read

```text
 M meta_prediction_optimizer_anti_overfit.py
 M scripts/diagnostics/e2e_step5_shim.py
 M scripts/diagnostics/e2e_walk_forward_selftest.py
 M tests/test_ch14_diag_land_defaults.py
 M tests/test_selfplay_nn.py
 M train_single_trial.py
?? docs/drafts/r22_v1/
?? docs/exchange/to_beta/X-R22-FINALFIT_R1_ALPHA_REVIEW_REQUEST_code_before_commit.md
?? tests/s115_step5_tree.py
?? tests/test_r22_catboost_final_fit_settings.py
?? tests/test_r22_lightgbm_final_fit_settings.py
?? tests/test_r22_nn_final_fit_settings.py
?? tests/test_s115_step5_split_seed.py
?? tests/test_s115_study_reuse.py
```

## Prior record

I checked Alpha’s search record and searched the Beta rulings, proposals, chapter audits, master to-do, exchange, and focused drafts for R-22/R-23, FixedTrial replay, dropout clamping, split and study identity, study reuse, G01, and LightGBM sampling. I searched tracked code for Step 5 study names and sidecar readers. I read the four named owner rulings in the local canonical checkout, including the build-order ruling Alpha had not re-read. I checked the supplied logs and hashes. Searches excluded fleet hosts, run06r2c data, live ledgers, and other branches.

| Label | Prior record |
| --- | --- |
| ALREADY RECORDED | R-22 and R-23 diagnoses, the replay repair, and priority for Beta review. `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:176–186`, `docs/CHAPTER_6_AUDIT.md:195–207`, `docs/TODO_CONSOLIDATED.md:95`, `OWNER_RULING_R22_up_20261206.txt:1–4`. |
| ALREADY RECORDED | LightGBM frequency 1, effective dropout record, seeded split, incompatible-study warning and fresh continuation, and the LL-15/LL-16 landing note. `OWNER_RULING_lgbm_subsample_freq_20261206.txt:1`, `OWNER_RULING_r22_r1_no_halt_20261207.txt:1`, `OWNER_RULING_r22_package_finish_20261207.txt:1`, `docs/TODO_CONSOLIDATED.md:117`. |
| ALREADY RECORDED | The old worker refusal, source-file identity rule, and held-out walk-forward yardstick govern this review. See Finding 1. The older name-based data identity gap remains recorded in `docs/drafts/hash_policy_v1/SURVEY_FILE_HASH_20261202.md:199–209` and `docs/exchange/from_beta/X-E2E-GRADE_R1_BETA_REVIEW.md:55`. |
| NEW | The package’s new CLI seed is absent from study identity. The clamp mismatch, compare-mode shim exit, refused journal write, and the G01 split-digest comparison gap are new observations on the reviewed package. |

No item changes an owner ruling.

## Positions

| Question | Position | Severity |
| --- | --- | --- |
| Q1 · Final fit replay | OBJECTION | LIVE — A supported dropout value above 0.9 produces a false final-fit mismatch after both subprocess fits apply the same clamp. |
| Q2 · Study reuse | OBJECTION | LIVE — A split change can carry the earlier CV winner into the current fit, and a refused NN journal changes on disk. |
| Q3 · Old studies and the marker | NO OBJECTION | — |
| Q4 · Diagnostic set-asides | OBJECTION | LIVE — G01 accepts a changed split digest, and Chapter 14’s historical comparisons still require artifact identity across intentional R-22 changes. |
| Q5 · Reruns and split reach | OBJECTION | LIVE — The shim returns failure for the existing compare-mode diagnostic even when every child successfully uses the requested split. |
| Q6 · TFM yardstick | NO OBJECTION | — |
| Q7 · LightGBM mismatch binding | NO OBJECTION | — |
| Q8 · Sidecar readers | NO OBJECTION | — |

## Finding 1 · Governing prior record omitted

**ALREADY RECORDED.** Carry the landed worker refusal into the review record. It controls which NN routes can execute, and the CLI and optimizer guards apply before study setup. `docs/TODO_CONSOLIDATED.md:77`, `docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R3_BETA_REVIEW.md:37–45`, `meta_prediction_optimizer_anti_overfit.py:1989–1992,3834–3840`. Carry the owner’s file-hash policy into any study identity repair and the November 24 Chapter 13 authority amendment into the stated yardstick. `docs/TODO_CONSOLIDATED.md:100`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–26`, `docs/PITFALL_STATE_RECOVERY_YARDSTICK.md:9–16`.

## Q1 · Final fit replay

The objective and refit use the same sampler. FixedTrial rebuilds NN widths in order, including their dependent upper bounds, and maps `patience` to `early_stopping_patience`. Inline NN reads all six sampled settings. The subprocess receives the reconstructed names, and its automatic full-batch path records that mode when the sampled batch size is inactive. CatBoost gives native `iterations` and `depth` precedence with generic aliases as fallbacks. LightGBM and XGBoost consume all five of their sampled settings. The raw NN scalar names carried alongside the replayed keys are inert in these trainers. `meta_prediction_optimizer_anti_overfit.py:1069–1073,1098–1108,1167–1177,1211–1223,1282–1293,2079–2111,2393–2397,2478–2498,2843–2885,2951–2966`, `train_single_trial.py:605–616,635–646,651–684,897–902`.

**LIVE.** Trial and final subprocesses both forward the float override. The worker clamps it to [0, 0.9]. The new recorder instead stores the raw request as `chosen.dropout` and `overrides.dropout.in_force`. I exercised the real CPU trainer and recorder with 0.95. The model used 0.90 and the recorder emitted `match: false` with `mismatched_keys: ["dropout"]`. Record the worker’s effective clamp on the chosen side, preserve the raw request and sampled value as provenance, and test the boundary alongside the existing real-mismatch case. `meta_prediction_optimizer_anti_overfit.py:2254–2270,2964–2974,3141–3174,3781–3782`, `train_single_trial.py:607–616`, `tests/test_r22_nn_final_fit_settings.py:188–226`.

## Q2 · Study reuse

The two named fixes work for their motivating cases. The any-state scan includes persisted FAIL and PRUNED parameters. A RUNNING trial can already expose stored parameters. I observed that in both SQLite and journal storage, and the current loop checked it. An empty WAITING trial has no persisted distribution to compare. I forced the first fresh-name collision at a fixed timestamp. The refusal logged the collision, selected `_a1Z`, and completed a trial. `meta_prediction_optimizer_anti_overfit.py:2134–2179,2210–2238`, `tests/test_s115_study_reuse.py:137–194,342–364`.

**LIVE.** Study identity includes family, feature fingerprint, data-context fingerprint, and package marker. The seed and permutation determine `X_train_val` and therefore the actual CV rows. Compatibility replay checks the parameter space only. In a scratch fixture using the real split, study open/replay, Optuna selection, and refit dispatch with synthetic objective scores, seeds 42 and 1125 produced different permutations and reused the same study. The second run recorded `reused: true` and selected the seed-42 trial at 0.8 over the new seed-1125 result at 0.1. Bind reusable trials to their effective split and input identity, and exercise a same-directory seed change plus a same-seed reuse control. A split digest and test-row count identify the selection and the existing training-input SHA-256 can identify the data bytes. `meta_prediction_optimizer_anti_overfit.py:642–653,1764–1792,2012–2047,2065–2085,2159–2179,2415,2478–2502,3697–3701,3986–3990`.

**LIVE on the multi-GPU NN storage route.** A refused journal study retains its trial records, but its file changes. The opener calls `create_study(load_if_exists=True)` before replay. Optuna 4.4.0 appends a `CREATE_STUDY` operation to the old journal before detecting the duplicate name. In a scratch NN journal with an incompatible batch-size distribution, refusal changed the old file from 3,178 to 3,332 bytes while the fresh study completed and the old trial records were equal. The SQLite byte-identity evidence does not cover this backend. Load an existing journal study directly, then validate it before training, and assert the old journal hash across a refusal. `meta_prediction_optimizer_anti_overfit.py:2024–2036,2134–2143,2191–2203,2232–2238`, installed `optuna/study/study.py:1295–1308` and `optuna/storages/journal/_storage.py:143–158,466–478`.

Two remaining halt paths reproduced with injected conditions. Treat them as **THEORETICAL** on the stock route I reviewed.

- If the name-list lookup fails and the subsequent open succeeds, `existed=False` skips replay. An injected lookup error loaded a stored incompatible study and its next Optuna suggestion raised `ValueError`. Use create-or-detect-collision followed by explicit load and validation, or validate the returned study before optimization. `meta_prediction_optimizer_anti_overfit.py:2191–2209,2065`.
- A manually queued NN trial with `batch_size=128` has empty `params` and retains that value in `system_attrs.fixed_params`. The guard recorded zero checked trials and reuse, then Optuna rejected the queued categorical value. The stock Step 5 sampler does not enqueue. Its tests do enqueue pinned candidates. The guard comment should distinguish an empty persisted distribution from a compatible queued request. `meta_prediction_optimizer_anti_overfit.py:2159–2166,2845–2859`, `tests/test_r22_lightgbm_final_fit_settings.py:77–86`.

## Q3 · Old studies and the marker

The normal lookup name ends in `_r22` for each family, including the NN subprocess suffix. Refusal names carry the marker before the timestamp. Existing pre-package studies remain addressable under their original names. The dashboard discovers database filenames and loads the selected stem. The diagnostic check discovers databases and reads their recorded study names. Both remain able to address old study names, and the marker test preserves the old study rows. `meta_prediction_optimizer_anti_overfit.py:513–517,2012–2047,2211–2224`, `web_dashboard.py:1451–1476,1483–1504`, `scripts/diagnostics/e2e_step5_check.py:116–135`, `tests/test_s115_study_reuse.py:296–306`.

## Q4 · Diagnostic set-asides

`g01_s115_setaside` retains the numeric split seed and the split digest key. It drops `first_permutation` for the summary and embedded `shim` shapes, strips every argv occurrence of the matching seed pair, and removes the named recursive fields. The embedded shape check needs only a dict at `shim` with list-valued argv. **G01’s combined comparison loses the split digest value** because `g_norm` first replaces every 64-hex string. The exact G01 comparator accepted two sidecars with different split digests and reported a difference when I changed only the seed. The normalization rule predates this change. The claim that the new digest remains compared by value fails. Preserve this stable digest in the comparison or assert it separately. Both G01 arms use the current optimizer while substituting the three diagnostic scripts, so its passing historical control does not compare the pre-R-22 and current fit implementations. `scripts/diagnostics/e2e_walk_forward_selftest.py:805–821,842–868,871–925,966–979,1047–1076`.

The Chapter 14 comparator removes the full split and reuse blocks and their values, and its argv filter strips any `--split-seed VALUE` pair. The split and reuse suites check those records on their own fixtures. The same Chapter 14 comparator leaves the new marker key and marked study filenames in the historical equality check, which asserts exact path equality against the pinned base. The existing runner produced exit 0 for both XGBoost fixtures. Its snapshot and structure helpers still found the unmarked and marked database paths different and the sidecar key structures unequal. Update that test to compare default, legacy, and full under the same training implementation, or explicitly account for the intentional differences in its historical baseline. The Selfplay helper removes one top-level key on the current side, `effective_params`, as the owner directed. The two pinned result comparisons use that filter on the current output. `tests/test_ch14_diag_land_defaults.py:59–60,476–496,548–563,846–874,1279–1292`, `tests/test_s115_step5_split_seed.py:184–213`, `tests/test_s115_study_reuse.py:281–325`, `tests/test_selfplay_nn.py:259–268,1466,1499`.

## Q5 · Reruns and split reach

The split uses a local RNG and reproduces the legacy globally seeded permutation given the same seed and input order. CV and TPE keep seed 42. Same-split reuse still adds trials and can choose a different winner as the study accumulates results. For a changed split, the additional unintended result change is stale CV selection under Q2. `meta_prediction_optimizer_anti_overfit.py:1764–1792,2065–2085,2191–2193,2415`, `tests/test_s115_step5_split_seed.py:184–211`, `tests/test_s115_study_reuse.py:286–294`.

**LIVE.** The compare parent forwards the seed and returns before constructing the optimizer. Its children are fresh Python processes, so the shim’s in-process permutation hook cannot see their splits. The shim then rewrites a successful exit to 1 for lack of a parent permutation. This is an actual entry point of `test_ch14_diag_land_defaults.py --part compare`. See the scratch result below. Verify the seed and permutation digest against the sidecar for a single fit and each successful compare child, then run the default and compare diagnostics against that behavior. `meta_prediction_optimizer_anti_overfit.py:277–297,329–334,360–388,464,3877–3889,3907,4067–4068`, `scripts/diagnostics/e2e_step5_shim.py:284–292,327–366`, `tests/test_ch14_diag_land_defaults.py:350–378,981–990`.

## Q6 · TFM yardstick

The added gates exercise split reproducibility, search-space compatibility, fit settings, saved models, and diagnostic parity. They do not gate on a generating candidate’s survival. G01 exercises an existing synthetic walk-forward fixture. Its output comparison contributes no R-22 held-out hit-rate measurement. The effect on prediction-pool hits remains unmeasured pending item 7 on back draws against `k/1000`. `tests/test_s115_step5_split_seed.py:184–213`, `tests/test_s115_study_reuse.py:281–325`, `tests/test_r22_lightgbm_final_fit_settings.py:142–175`, `scripts/diagnostics/e2e_walk_forward_selftest.py:966–979,1011–1022`, `docs/PITFALL_STATE_RECOVERY_YARDSTICK.md:9–16`.

## Q7 · LightGBM mismatch binding

The fault lands before the mutant. Both use the same pinned 0.6 job and both require proof that the frequency-0 line executed. With the branch present L7 requires `subsample_freq` in `mismatched_keys`. With the branch removed the suite credits the mutant only if that same assertion fails. L7 is vacuous when frequency is at least 1 or chosen subsample is 1. The positive fault gate could also assert the saved booster frequency and pinned trial subsample directly. For negative coverage at frequency 0, assert that the pinned 1.0 arm has no frequency mismatch. Normal-fit L1/L2 already verify the saved booster and readback. `meta_prediction_optimizer_anti_overfit.py:1215–1218,1241–1248,3158–3162`, `tests/test_r22_nn_final_fit_settings.py:59–67`, `tests/test_r22_lightgbm_final_fit_settings.py:133–158,180–210,231–241,259–280`.

## Q8 · Sidecar readers

WATCHER checks named training-input fields and file hashes. Chapter 13 attribution and the why-report runner select existing named keys. Step 6 reads the existing model metadata and hashes the sidecar bytes it received. The walk-forward check projects named shim and sidecar fields, and LL-3 reads feature-selection metadata. The driver checks permutation equality between eligible families and its fresh-study check dynamically reads database names in fresh directories. These code paths tolerate the added keys. A refusal run leaves the previous study present alongside the new one. The standalone diagnostic’s one-database assertion and the armed walk-forward check still require their documented fresh output directories. The compare shim’s false exit in Q5 arises in the producer. `agents/watcher_loop.py:849–885`, `chapter_13_orchestrator.py:672–681`, `scripts/diagnostics/why_report_runner.py:184–203`, `prediction_generator.py:370–389`, `scripts/diagnostics/e2e_step5_check.py:81–139`, `scripts/diagnostics/e2e_pipeline_caps.py:194–204`, `scripts/diagnostics/e2e_walk_forward.py:1352–1375,2191–2223,2243,2564–2571`.

## Verification

- Verified all 12 landing hashes and the Q2 probe hash from Alpha’s request. The hashes matched at first verification and at the end of the review. `git diff --check` passed.
- Independently ran the five CPU pytest suites with `~/venvs/torch` activated, GPU visibility cleared, and scratch outputs. Split-seed, CatBoost and NN passed **18/18**. LightGBM and study reuse passed **22/22**, including the strict mutants. The initial combined invocation completed the first 18 tests before I stopped it and reran the suites with bounded CPU affinity and thread counts.
- Ran scratch probes for cross-split selection, forced study-name collision, journal preservation, injected lookup failure, a queued categorical value, NN clamp readback and G01’s comparator. Used Chapter 14’s actual fixture runner for the historical XGBoost comparison and compare-mode shim. On the unchanged package three children succeeded and agreed on the split. CatBoost used its default CUDA device because compare children did not receive the parent device flag. I changed only the child device default in a disposable copy to exercise all four on CPU. All four exited 0 and recorded seed 1125 and the same permutation digest. The shim still exited 1 with `first_permutation: {}` and `split_seed_reached_module: false`. Probe logs and source are under `/tmp/tfm-beta-r22.HHSt47D7/`. `meta_prediction_optimizer_anti_overfit.py:283–297,3717–3718`, `scripts/diagnostics/e2e_step5_shim.py:339–366`.
- Read Alpha’s s127a LightGBM and reuse logs and s125a G evidence. The s125a G log reports **85/85**, including 109 files in the G01 control. Independent full G and pinned Selfplay reruns, live fleet behavior, and R-22 held-out hit rate are **UNAVAILABLE** in this review. The Chapter 14 findings use focused fixture runs and the actual comparator logic. `/mnt/scratch/tfm_worktrees/s127a/suites_lgb.log:2`, `/mnt/scratch/tfm_worktrees/s127a/suites_reuse3.log:2`, `/mnt/scratch/tfm_worktrees/s125a/g.log:30–33,93`.
