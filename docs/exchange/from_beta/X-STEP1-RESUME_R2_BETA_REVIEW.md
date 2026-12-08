# X-STEP1-RESUME · R2 · Team Beta review

2026-12-07. Code review before commit. Base read `d97d26a23754d5b0fed3e68d856f4407c641c097`. The R2 reply's SHA-256 is `5c3a8d867d583bf23d1a57bb387cd3eab2806f0f60dfadd35f34be5b067d397f`. All 16 package hashes match the reply.

`git status --porcelain` at first read

```text
 M convert_survivors_to_binary.py
 M docs/exchange/DEFERRED.md
 M docs/exchange/LEDGER.md
 M tests/test_discovery_boundary.py
 M tests/test_miner_skip_switch.py
 M tests/test_pwc_backup_stage3.py
 M tests/test_s172_d6_1_flush_durability.py
 M tests/test_s172_d6_2_checkpoint_reconciliation.py
 M tests/test_s172_phase5_d3_25_candidate_ingress.py
 M tests/test_s172_phase5_d6_production_adapter.py
 M tests/test_step1_random_screen.py
 M tests/test_step1_search_record_stage1.py
 M utils/step1_search_ledger.py
 M window_optimizer.py
 M window_optimizer_bayesian.py
 M window_optimizer_integration_final.py
?? docs/exchange/from_beta/X-STEP1-RESUME_R1_BETA_REVIEW.md
?? docs/exchange/to_beta/X-STEP1-RESUME_R1_ALPHA_REVIEW_REQUEST_code_before_commit.md
?? docs/exchange/to_beta/X-STEP1-RESUME_R2_ALPHA_REPLY.md
?? tests/test_b106_finalizer_alias_guard.py
?? tests/test_b107_trial_end_flush.py
```

## Prior record

- Searched the catalog, Beta rulings, proposals, chapter audits, consolidated list, backlog, leads and exchange for this thread, B106/B107, per-run progress, mixed identity, pending checkpoint records, pruning, and the affected test gates. Checked the R1 request and review against their recorded hashes. Read the learning-loop section in `CLAUDE.md:43-66` and the relevant source and test sections.
- **ALREADY RECORDED** · R1 Q1, Q3 and Q5, the R1 suggestions, and the Q4 deferral are recorded in `docs/exchange/from_beta/X-STEP1-RESUME_R1_BETA_REVIEW.md:40-51`, `docs/exchange/LEDGER.md:125` and `docs/exchange/DEFERRED.md:36`. The progress and non-fatal D6 contracts cited by Alpha apply. B106/B107 are on the consolidated list at `docs/TODO_CONSOLIDATED.md:272-273`. The production-adapter fixture failure is recorded at `docs/TODO_CONSOLIDATED.md:466`.
- **CHANGES A RULING** · The additive budget was already authorized at R1. See the hash-checked ruling reference in `docs/exchange/from_beta/X-STEP1-RESUME_R1_BETA_REVIEW.md:28-29`. Chunk-open and credit still follow `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:177-185`. R2 changes no ruling.
- **NEW** · The per-trial durability record can misattribute an earlier trial's tail. A validated retry can also leave an old warning if the process dies before updating Optuna. The random-screen file comparison rejects the intended R2 progress fields. The existing PWC allowance omits the new helper.
- Unsearched · rigs and hosts, private remotes, external archives, live ledgers and owner logs. The main checkout supplied one static schema fixture and local Git objects for the temporary test copies.

### Finding 1 · Governing records omitted from Alpha's R2 prior record

1. `docs/BACKLOG.md:296-301` and `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_7_SOAK.md:20-32` limit D6.2 certification to serial operation. `docs/CLAUDE_CODE_REPORT_STEP1_SEARCH_RECORD_STAGE1.md:306-308` separately limits S7 credit. These were cited in R1 Finding 1 and still govern Q3's NP2 disposition.
2. `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE5_D3_5.md:276-315` specifies the aliases that B106 protects. This R1 citation still applies to Q4 alongside the deferred cases.
3. `docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md:421-434` records the exact comparison of default output and its extra-field mutant. `docs/exchange/from_beta/X-RANDOM-SCREEN_R2_BETA_REVIEW.md:44-46` records the comparison's prior result. These govern the Q6 recheck.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Trial accounting | NO OBJECTION | — |
| Q2 · S8 | NO OBJECTION | — |
| Q3 · Automatic study identity | NO OBJECTION | — |
| Q4 · B106 guard completeness | OBJECTION | THEORETICAL — the recorded cases require an alternate metadata destination, a sidecar symlink or an additional hard link outside the standard finalizer layout. |
| Q5 · B107 ordering and durability | OBJECTION | LIVE — after an ordinary checkpoint write failure, the new recovery record can tell an operator that completed trials lost records they never appended or that are already in a validated checkpoint. |
| Q6 · Suite edits | OBJECTION | LIVE — R2's intended progress fields make the existing random-screen gate fail on the unmodified R2 package. |
| Q7 · WATCHER and manifest | SUGGESTION | — |
| Q8 · Yardstick | NO OBJECTION | — |

## Q1 · Trial accounting

The serial callback counts new finished trials against the new-attempt budget. It reports cumulative counts under separate keys. The CPU gate reproduced a fresh `1/1`, a named continuation at `1/1` with two COMPLETE study trials, and a pruned attempt at zero completed and one attempted. All three mutants failed at the asserted counts. I read the standard-path CLI merge and both projected-count messages. The NP2 edit is to the message, and worker execution counts are **UNAVAILABLE**. `window_optimizer_bayesian.py:335-350,1013-1018,1207-1233`, `window_optimizer.py:1225-1245`, `window_optimizer_integration_final.py:3380-3391`, `tests/test_step1_search_record_stage1.py:668-696,1889-1898`.

## Q2 · S8

The Stage 1 suite verified rejection of zero in fresh and resumed runs, negative counts in fresh runs, and non-integer values at the fresh-run preflight and direct Optuna entry point. The manual route has its own positive `--iterations` check, which I read. `tests/test_step1_search_record_stage1.py:699-718,738-754`, `window_optimizer_integration_final.py:1707-1729`, `window_optimizer.py:1443-1460`.

## Q3 · Automatic study identity

The serial gate verified that fresh `[0,1000)` followed by named `[1000,2000)` kept the creation identity, marked the study, and refused a later unnamed `[0,1000)` resume by study name with zero new objective calls. The explicit named continuation and same-identity controls passed. The type gate rejected booleans, floats and missing values. All four new identity mutants failed at their intended checks. The random-screen plumbing gate also passed. The skip-mode and anchor-tag questions remain R1 statuses. NP2's sampler-only automatic selection is stated in the CLI help. Its execution was **UNAVAILABLE**. `window_optimizer_bayesian.py:169-213,998-1006,1102-1123`, `window_optimizer.py:1836-1846`, `tests/test_step1_search_record_stage1.py:799-865,1899-1912`, `tests/test_step1_random_screen.py:2677-2749`.

## Q4 · B106 guard completeness

The 20 B106 tests passed. The standard alias protection holds for the tested paths. The R1 sidecar, explicit metadata destination and hard-link cases remain as recorded in the deferral. This row carries the existing theoretical status and holds nothing. `convert_survivors_to_binary.py:91-130,188-215,307-334`, `utils/run_finalizer.py:1397-1412`, `tests/test_b106_finalizer_alias_guard.py:84-173,266-395`.

## Q5 · B107 ordering and durability

The 21 B107 tests passed, including recording an injected checkpoint write failure, the success control, and eventual clearance after a same-accumulator retry. The production flush is a pre-COMPLETE **attempt** under the established non-fatal D6 contract. It installs and validates both members before clearing memory. `window_optimizer_integration_final.py:695-724,837-858,870-892`, `window_optimizer_bayesian.py:790-797`, `tests/test_b107_trial_end_flush.py:482-549`.

- **Wrong trial attribution.** In a temporary Optuna study with the real serial study body and flush path, I injected ENOSPC at the checkpoint writer. Trial 0 added three records and completed. Trial 1 added zero records and completed. Trial 2 pruned before adding records. Trial 1 nevertheless recorded `step1_checkpoint_durable=false` and `step1_checkpoint_pending_records=3`. The study listed `[0,1,2]`, and a named resume with a fresh accumulator called all three COMPLETE trials with lost checkpoint records. The pending count is for the entire accumulator. The callback assigns it to the current trial whenever the study has a best trial, even if the current trial pruned. The legacy route can prune before appending, and a zero-survivor COMPLETE sweep is a valid production outcome. `window_optimizer_integration_final.py:900-909,2499-2508,4091-4097`, `window_optimizer_bayesian.py:117-140,355-361,404-410,790-797,1143-1155`.
- **Recovery warning can outlive the failure.** In a second temporary study, a child exited immediately after trial 1's successful forced flush returned, before the objective could update Optuna. Trial 0 remained COMPLETE and listed as undurable, while the installed checkpoint contained all six seeds from both trials. I read the saved binary member and the study after the child exited. By inspection, the resume message interprets that stale entry as proof that trial 0's records never reached a checkpoint. `window_optimizer_integration_final.py:837-858`, `window_optimizer_bayesian.py:137-140,790-797,1143-1155`.

Keep the non-fatal D6 behavior. Attribute the pending records to the trials that supplied them, and cover a zero-record completion and a prune after a failed flush. Describe old entries as pending at the last recorded check unless recovery evidence establishes that their records are missing from the recovered checkpoint. The owner decision about refusing a resume over confirmed loss remains open.

## Q6 · Suite edits

**New red.** The random-screen suite's `G-DEFAULT-RESUME` fails at `DRES-files-identical` on the unmodified R2 package. The fresh config adds `trial_count_scope`, `attempted_trials`, `study_completed_trials` and `study_finished_trials_before_run` relative to the frozen comparator. This early failure masks `M7`'s unseeded check, and the suite reports the mutant as surviving. The unseeded file-shape comparison also expects the old key set. Assert the intended progress values explicitly and normalize only those declared differences in both comparisons. Re-run the extra-field and unseeded mutants with a clean positive control. `window_optimizer_bayesian.py:335-350`, `tests/test_step1_random_screen.py:2017-2039,2052-2065,2477-2479,2515-2518,2636-2650`.

PWC reproduced its existing failures on base and R2. In an isolated comparison, its prover rejected the new top-level `_flush_pending_count` definition and accepted the same change with only that helper allowed. The full gate hits its existing skip-switch anchor failure before that comparison. Carry the helper into the allowance when the gate is repaired. The outer-function allowance and the unnamed TPE coverage suggestion remain R1 statuses. The production-adapter suite reproduced its existing missing-metadata failures on base and R2. Its source comparisons cover selected builders and the cadence block, so the new helper and message are outside those comparisons by inspection. The full adapter runtime proof is **UNAVAILABLE** behind the fixture failure. `tests/test_pwc_backup_stage3.py:145-157,193-219`, `scripts/prove_unchanged_outside.py:433-469`, `window_optimizer_integration_final.py:900-909,3380-3384`, `tests/test_s172_phase5_d6_production_adapter.py:763-799,939-970,1476-1496`.

## Q7 · WATCHER and manifest

The WATCHER and manifest diff against base is empty. The registered route requests a fresh study with an empty name and requests a resume with an explicit name. The revised `--trials` description is accurate. Before copying `--study-name` into the manifest, qualify “A named study is resumed as given.” The explicit name bypasses the four-field automatic identity check, while the sampler and screen restrictions still apply. A missing or ineligible named store can leave the plain serial route starting fresh. A checkpoint resume requires an existing loaded study. The manifest's displayed minimum of 10 remains an owner hand-land item. `agents/watcher_agent.py:2613-2622`, `agent_manifests/window_optimizer.json:24-36,137-144,309-313`, `window_optimizer.py:1797-1799,1836-1846`, `window_optimizer_bayesian.py:914-969,989-1006,1020-1078`.

## Q8 · Yardstick

The changes and checks deal with attempts, study provenance, publication aliases and checkpoint evidence. I found no state-recovery acceptance criterion or hit-rate claim in the package. A checkpoint loss can change the survivor inputs to later steps. Its effect on prediction-pool hit rate is unmeasured. The applicable measurement is held-out walk-forward hit rate against the current settings and `k/1000`. `tests/test_step1_search_record_stage1.py:668-696,799-865`, `tests/test_b107_trial_end_flush.py:471-549`, `CLAUDE.md:43-61`.

## Verification

- Ran in `~/venvs/torch` with CUDA hidden, using isolated temporary copies. Stage 1 passed 46/46 gates and detected 45/45 mutants. The first scratch attempt lacked the ignored `schemas/field_mappings.json`; the complete rerun used the static fixture from the local checkout. B106 passed 20 tests and B107 passed 21.
- Random-screen finished with 23/24 gates and 66/67 mutants detected. The identity-plumbing gate passed. The completion sentinel failed. PWC had 9/14 gates and 12/28 mutants on both base and R2. The adapter had 0/9 on both. I also ran both checkpoint reproductions and the isolated PWC source comparison.
- No full fleet, NP2 worker, or live checkpoint-resume run was performed. No hit-rate or production performance measurements were made. The remaining landing suites are **UNAVAILABLE** in this review.

