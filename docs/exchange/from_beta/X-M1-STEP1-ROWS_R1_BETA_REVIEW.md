# X-M1-STEP1-ROWS · R1 · Beta pre-commit review · 2026-12-28

## Prior record

I repeated the lead's ordinal, session and replay searches and searched the rulings, proposals, chapter audits, master list, exchange, wider docs and supplied pages for B123, D6.2, mixed studies, session offers, completion markers, label recovery and partition merges. I checked the owner's local record and read `CLAUDE.md:68-103`. I did not search remote repositories, rigs, live studies or run folders.

- **ALREADY RECORDED** — Owner Option A and the independent review order in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:8571-8575,8592-8594`. Alignment scope, publication, checkpoint ownership and parallelism are in `docs/TODO_CONSOLIDATED.md:524,561,567,640,995,1084`. See finding 1 for governing omissions.
- **ALREADY RECORDED** — Request lines 39–45, `ATTACK_s940a.md:99-118` and `ATTACK_s948a.md:93-110` cover shared ordinals, the display, untagged studies, the extra FAIL on refusal and remaining limits.
- **NEW** — A refused resume changes checkpoint eligibility and can disqualify a study from automatic selection. Existing partition studies bypass the offer check. I also found a pre-existing partition merge defect. **CHANGES A RULING** — none proposed.

## Material reviewed

Main `7c2942360e0505506646c60f057dd9d1f93979f3` differs from the review base only under `docs/`. Review clone `/mnt/scratch/beta_copies/rows-r1-20261228` at `9691f25ce190afaf4a60a8361cef4758ec5ded0d`. I verified index tree `62eb1f296c69f598d5c8b22e7cf054394777bb0b`. The supplied diff, staged diff and working diff against HEAD all hash to `3c20556ebda9c1493ee17956b3ac455c27f2e00a4a75cd27d8a87f05e69e2058`. Request SHA-256 `21307903cac34e6f4f945d1608d47e53760fe4917de08620d1c75c39c2ad683d`.

`git status --porcelain` at read, main then review clone

```text
?? docs/exchange/to_beta/X-M1-STEP1-ROWS_R1_ALPHA_REVIEW_REQUEST_numbers_identity_sessions.md

A  tests/test_s935a_row_number_sessions.py
A  tests/test_s947a_row_identity.py
M  tests/test_sequence_alignment_s909a.py
M  tests/test_step1_b123_published_trial_config.py
M  utils/sequence_alignment.py
M  window_optimizer.py
M  window_optimizer_bayesian.py
M  window_optimizer_integration_final.py
```

Below, I = `window_optimizer_integration_final.py`, B = `window_optimizer_bayesian.py`, W = `window_optimizer.py`, A = `utils/sequence_alignment.py`. Code lines refer to the package unless marked main.

| Question | Position | Severity |
|---|---|---|
| Q1 · Placement and recovery | OBJECTION | LIVE — A refused serial resume turned a finished checkpoint into the unfinished run selected by its label. |
| Q2 · Validation | SUGGESTION | — |
| Q3 · Ordinal readers | NO OBJECTION | — |
| Q4 · Session offers and study reuse | OBJECTION | LIVE — A rejected named serial resume marked the original study mixed and made it ineligible for automatic reuse. |
| Q5 · Reverse threshold | NO OBJECTION | — |
| Q6 · Scope and cost | SUGGESTION | — |

**Hold for the serial refusal order in Q1 and Q4.** Both have the same small correction. Check an existing study's offer when selecting it, before committing the resume or asking Optuna for a trial. Keep the existing offer rule and fresh-study tagging. The partition observations below do not hold the serial package.

## Findings and answers

1. **Prior record omissions.** The request's governing list misses `docs/CLAUDE_CODE_INSTRUCTIONS_S172_D6_2_BOUNDED_REPAIR.md:74-91,128-142` and `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:255-264`. Recovery requires the existing study, separates record ordinals from Optuna numbers and is certified for one Optuna process, which can distribute trials across the fleet. `docs/BACKLOG.md:296-301` and `docs/TODO_CONSOLIDATED.md:1084` explain why partition issues are theoretical here. The earlier mixed-study decision is in `docs/exchange/to_beta/X-STEP1-RESUME_R2_ALPHA_REPLY.md:78-87`.

2. **Q1 · A refused resume reopens a finished checkpoint.** In a temporary directory I used main's B123 harness with its 24 midday rows, session index 1, a modern checkpoint and label `oldoffer` (main `tests/test_step1_b123_published_trial_config.py:110-117,185-203`). I then used the package in a second process with the identical dataset, exact run ID and same study. Before the attempt, `step1_complete` existed, `resume_provenance.json` was absent and the label selected nothing. The package raised `Step1SearchPreflightError` for all versus `[1,1]`. Zero new stub sieve calls. Afterward the marker was gone, provenance existed and the label selected that exact run.

   The deferred callback runs at B:2439-2443, from I:4489-4492. It removes the marker and writes provenance at I:1272-1283. The offer check comes later at I:2442-2454. Label selection excludes completed runs by that marker alone at I:1100-1128. A normal finish restores it at I:4916-4924. I also reproduced the refusal on an interrupted checkpoint with a simulated pre-package offer. Limit 4 describes the study incompatibility. Starting fresh cannot resume those rows under D6.2 (B:2420-2437). The “old checkpoint” test simulates the old numbering by resetting the floor and creates the study under the new package (`tests/test_s947a_row_identity.py:61-71`).

   **B1 placement.** I found no wrong place on the tested valid serial paths. Chaining gave 1, 2, 3, 4. Recovery after another publication gave 1, 2, 2, 3. The shared-floor test simulates simultaneity. It checks the actual publication list, then copies the numbers into a separate alignment fixture and compares places and votes (`tests/test_s935a_row_number_sessions.py:82-99`, `tests/test_s947a_row_identity.py:39-58,80-124`). This establishes neither concurrent publication nor a full handoff of the same rows.

3. **Q4 · A refused serial offer can spoil automatic recovery.** With the package alone I completed one midday trial, then named that study on a two-session dataset. The rejection left COMPLETE 0, FAIL 1 and `step1_study_identity_mixed` set. Calling the actual automatic-selection check with the original identity returned a mixed-study conflict. The FAIL is recorded by s940a. Loss of automatic eligibility is the additional effect. B:2496-2508 writes the marker before B:2630-2632 enters the objective. B:201-211,2360-2369 exclude it thereafter.

   Reuse the selection pattern at B:2320-2333. Compare the candidate's session tag there, before B:2439, and ensure the legacy write at I:1267-1268 also follows compatibility checks. On a mismatch leave the trial list, mixed marker, checkpoint and label selection unchanged. Test those observations and a matching resume. For two-session data I found the same ordered options and sampler bounds as main, including the anchor and GP paths (W:170-197,244-251,1050-1054, B:2071-2086,2852-2855,2920-2925). The two-session control passed (`tests/test_s935a_row_number_sessions.py:224-233`).

4. **Q4 · Existing partition studies can mix offers. THEORETICAL.** Both named and automatic selection accepted my temporary study tagged `[1,1]` (I:3812-3837, `utils/step1_sampler.py:291-300,319-339`). I:3862 puts I:3880-3881 inside the missing-database branch. The existing study is loaded for counting at I:3916-3933 and optimized at I:3733-3746,3773-3784. Using the extracted objective and a stand-in as in `tests/test_s947a_row_identity.py:251-283`, I obtained two COMPLETE trials, midday 5 and evening 1, under the unchanged midday tag. The guard called directly refused evening. The whole-study best remained midday, which I:4092-4109 would return for the evening run. Check the selected store outside the creation branch and outside the count exception handler. No worker ran.

5. **Q2 · What the validation proves.** A:112-150 still checks the row's own geometry, seed, split and session. With complete geometry the new dictionary key cannot independently catch two different windows under one ordinal. This is deliberate. Rows with neither geometry field retain the old comparison if numbered. I also tried two rows with the same number at offsets 5 and 20, removing only the second offset. They passed in separate buckets. The scored form I read carries the place without top-level geometry or ordinal (`full_scoring_worker.py:456-468,508-510`).

   A:375-392 checks provenance only with multiple candidates. In a synthetic inconsistent singleton I supplied a constant-only entry for seeds `[0,10)`. Variable survivor 555000111 still passed. This is an inherited gap, not evidence of a wrong intact publication. Consider applying the existing provenance test to singleton entries with contradictory fields too. B:1592-1603 already supplies those fields. No new identity is needed.

6. **Q3 · Reader effects.** I:1254-1258,4260-4267,4294-4317 take the larger floor and bind the incremented ordinal. Replay uses seed, ordinal and mode (`utils/checkpoint_d6_2.py:814-840`). Within-run tie order is preserved, and prior rows win equal scores across generations (`utils/run_finalizer.py:708-711,732-745,756-764`). B:674-709,938-951,1523-1530 retain publication ancestry, window fields and count checks. Allocation increments its own boundary sequence and carries the ordinal as data (`miner/allocation.py:1077-1083`, `miner/range_miner_worker.py:3071-3086`).

   Step 2 **can change**. With the request's old `[1,1,1,2]` versus new `[1,2,3,4]`, selecting only the first row gives coverage 1/2 versus 1/4, a weighted change of −0.05 before clipping. Residual collisions still count once (`scorer_trial_worker.py:488-505`). The progress badge uses the row ordinal (I:2994-2996, `progress_display.py:700-707`, `web_dashboard.py:737-741`). The terminal prints Optuna number plus one and the observation console reads Optuna's number (B:2164-2168, `observation_console/ingest/import_practice.py:970-978`).

7. **Q5 · Threshold.** A:298-312 selects the forward walk independently of the reverse threshold. A:402-422 requires both saved counts and writes no threshold or run attribution. The threshold-only case passed with one matching candidate and failed with none (`tests/test_s947a_row_identity.py:154-163`). This proves a compatible count for placement. It cannot identify which run produced the row. Differing unresolved sessions still stop placement. Remove “or reverse threshold” from the ambiguity message at A:385-389.

8. **Q6 · Reuse and cost.** The package reuses the current generation, existing counter and session list. No experiment-specific pin or extra numbering system found. The recovery limitation is real as detailed in Q1. Two avoidable costs are visible by inspection. B:636-655,727-730 materializes multiple NPZ arrays for one maximum. A:407-412 reruns the full forward and reverse calculation for each distinct threshold even after all counts match. Consider selecting only the ordinal array through the same hash-checked loader and stopping once every count matches. No production timing or memory claim.

9. **Separate pre-existing partition issue · THEORETICAL.** I ran only the parent initialization and merge statements at I:3909,4072-4073 with one synthetic bidirectional row. The first lookup raised `KeyError('forward')` and the destination remained empty. The parent has count keys, while the loop expects lists. I:4076-4077 catches the error and continues. This precedes any argument about partition row numbers (I:3689-3699,3722). Keep it with the existing partition work. I did not verify a live partition result.

## Verification limits

I activated `~/venvs/torch`, started tests with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`, disabled bytecode and pytest caching, and used temporary synthetic data. The two new modules together gave **38 passed, 28 warnings**. I ran the focused probes above and `git diff --check HEAD`. All 15 supplied log hashes matched. Other suites are Alpha's evidence. A stand-in run logged a missing `schemas/field_mappings.json` during results export (`integration/sieve_integration.py:313-318`, `core/results_manager.py:112-115,140-144`). The checks above read checkpoint files and Optuna state directly. Real dispatch, simultaneous writers, persistent workers, devices and hit rate were **UNAVAILABLE** in this review.
