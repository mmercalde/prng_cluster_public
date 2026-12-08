# X-STEP1-RESUME · R3 · Team Beta review

2026-12-07 · Code before commit · Base read `af036127a15e540eacd37badaeebc89d86e416fe`. All 16 package files match the SHA-256 values in Alpha's R3 request.

`git status --porcelain` at first read

```text
 M convert_survivors_to_binary.py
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
?? _s134b/
?? docs/exchange/from_beta/X-STEP1-RESUME_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP1-RESUME_R2_BETA_REVIEW.md
?? docs/exchange/to_beta/X-STEP1-RESUME_R1_ALPHA_REVIEW_REQUEST_code_before_commit.md
?? docs/exchange/to_beta/X-STEP1-RESUME_R2_ALPHA_REPLY.md
?? docs/exchange/to_beta/X-STEP1-RESUME_R3_ALPHA_REPLY.md
?? tests/test_b106_finalizer_alias_guard.py
?? tests/test_b107_trial_end_flush.py
```

## Prior record

- Searched the catalog, rulings, proposals, chapter audits, consolidated list, backlog, leads and exchange for B106/B107, pending checkpoint records, serial certification, recovered record ordinals, and the affected random-screen comparisons. Checked the R1 and R2 review positions and read the learning-loop section at `CLAUDE.md:43-66`.
- **ALREADY RECORDED** · B106/B107 and the NP2 checkpoint design remain on the consolidated list at `docs/TODO_CONSOLIDATED.md:272-273,569`. R2 Q5 records the incorrect per-trial attribution and the stale warning after a successful write. R2 Q6 records the random-screen comparison failure and the separate PWC allowance. R3 records the unseeded status self-comparison at request lines 130–131.
- **NEW** · The study summary loses an entry when two same-study updates overlap. An objective that appends and prunes before the study has a best trial can also leave those records uncharged. The random-screen gate passes an injected extra nested key whose name and value match a progress field.
- **CHANGES A RULING** · None.
- Unsearched · rigs, hosts, private remotes, external archives and ignored owner rulings. Live ledgers were untouched. The local main checkout supplied only the static schema fixture and Git objects for the frozen test comparator.

### Finding 1 · Governing records omitted from Alpha's R3 prior record

1. `docs/BACKLOG.md:296-301` and `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_7_SOAK.md:20-32` limit D6.2 certification to serial operation. The separate S7 boundary is at `docs/CLAUDE_CODE_REPORT_STEP1_SEARCH_RECORD_STAGE1.md:306-308`.
2. `docs/TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:73-79` records the nonfatal write-failure contract. `docs/CLAUDE_CODE_INSTRUCTIONS_S172_D6_2_BOUNDED_REPAIR.md:72-91` distinguishes Optuna trial numbers from persisted record ordinals and requires a loaded study for checkpoint resume. `docs/CLAUDE_CODE_INSTRUCTIONS_S172_D6_2_CHECKPOINT_RECONCILIATION.md:280-295` specifies canonical winner selection, which limits what record absence can establish.
3. `docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md:421-434` and `docs/exchange/from_beta/X-RANDOM-SCREEN_R2_BETA_REVIEW.md:44-46` record the output comparator and extra-field check. `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE5_D3_5.md:276-315` still governs the B106 aliases carried forward from R1.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Two accumulators against one study | OBJECTION | THEORETICAL — the lost update requires overlapping writers in a setup outside the current serial Step 1 path. |
| Q2 · Resume warning or checkpoint reconciliation | NO OBJECTION | — |

## Q1 · Per-trial attribution

With serialized updates and two live accumulators, `pid:id(accumulator)` separates the charges. In a temporary Optuna study, the real helper attributed three records to trial 0 on A and two to trial 1 on B. When A's pending count subsequently reached zero, the helper removed only A's entry. In the supported single-accumulator route, the successful transaction resets the entire pending count. When the forced write fails, the earlier charges remain applicable. The new ENOSPC sequence covers a zero-record completion and a prune before append. It also covers a synthetic append-then-prune. The legacy prune I found occurs before the bidirectional appends. `window_optimizer_bayesian.py:117-153,810-818`, `window_optimizer_integration_final.py:837-858,870-909,2499-2508,2601-2610,2701-2726`, `tests/test_b107_trial_end_flush.py:427-453,621-665`.

The append-then-prune result assumes a prior COMPLETE trial. In a scratch run I moved the synthetic append-then-prune to trial 0 with two records, then gave trial 1 zero records and injected ENOSPC. The callback skipped durability bookkeeping before the first best trial existed, so the summary listed trial 1 with both records. This limits Alpha's general claim about append-then-prune. The reachable legacy prune above occurs before append. `window_optimizer_bayesian.py:376-383,425-431,442-449,810-818`, `window_optimizer_integration_final.py:2499-2508,2601-2610`, `tests/test_b107_trial_end_flush.py:443-453,618-635`.

The token scopes subtraction and removal. Both writers still replace the entire study attribute using an earlier snapshot. I forced two clients of a temporary Optuna study to read the empty list before either wrote. Both helper calls returned the correct own counts. The final study attribute contained only trial 1, so a later resume would omit trial 0. The supported route builds one accumulator and runs Optuna with `n_jobs=1`. The D6 checkpoint context and flush position are also process-wide, so separate tokens cannot isolate overlapping checkpoint writes. Two overlapping accumulators would need isolated checkpoint state and an atomic update for the study entries. `window_optimizer_bayesian.py:128-153,1166-1180,1256-1258`, `window_optimizer_integration_final.py:305-311,575-587,776-806,3657-3687,3752-3765`.

## Q2 · Resume wording

Keep the warning and continue through the existing resume checks. In a temporary child with the real serial Optuna body and D6 transaction, I forced both trial 0 writes to fail with ENOSPC, let trial 1's forced write complete, and exited before its Optuna update. D6 recovery read all six fixture records from the installed pair. The study still listed trial 0 with three pending records, and a plain named resume reported it as pending at the last check. That is the claim the evidence supports. `window_optimizer_bayesian.py:425-431,810-818,1151-1180`, `window_optimizer_integration_final.py:837-858`, `utils/checkpoint_d6_2.py:1050-1089`.

Reading the recovered payload alone cannot settle these entries. The study list carries an Optuna number, a process token, a raw count and state. The checkpoint stores a run's canonical winners under process-local record ordinals. A record may be absent because it lost canonical selection, even after a validated flush accepted the input. Automatic settlement would need evidence binding the listed study trial and its contribution to an identified checkpoint transaction, with a defined treatment of canonical selection. Michael's decision on refusal after confirmed loss remains open. No hit-rate effect was measured. `window_optimizer_bayesian.py:143-151`, `window_optimizer_integration_final.py:1087-1108,3695-3710,3740-3765`, `utils/checkpoint_d6_2.py:818-841`, `CLAUDE.md:43-61`.

## R2 follow-up

- **Q5** · The original serial misattribution and overstatement on resume are resolved in the exercised scenarios. The two-writer limitation is Q1 above.
- **Q6** · `G-DEFAULT-RESUME` passes on the unchanged R3 package, including the fresh and unseeded named progress assertions. In my full rerun, Q3e and M7 failed at their intended file and unseeded comparisons, and Q6a and Q6b failed at their respective progress-value checks. Finding 2 records a narrower gap in the comparison. The prior PWC allowance and the production-adapter fixture failure retain their R2 status. Alpha already recorded the status self-comparison. `tests/test_step1_random_screen.py:2056-2067,2082-2101,2551-2564`, `docs/exchange/from_beta/X-STEP1-RESUME_R2_BETA_REVIEW.md:83-87`, `docs/exchange/to_beta/X-STEP1-RESUME_R3_ALPHA_REPLY.md:130-135`.
- **Q4 and Q7** · The B106 guard deferral and the WATCHER/manifest suggestion remain as recorded. `docs/exchange/from_beta/X-STEP1-RESUME_R2_BETA_REVIEW.md:70-72,89-91`.

### Finding 2 · The progress normalization also removes nested keys

The regex matches the four names at any indentation, and the dictionary built from those matches keeps the last value for a repeated name. I injected `best_params.attempted_trials` with the same value as the top-level field just before the default JSON write. The named output contained the extra key with value 5. The full `G-DEFAULT-RESUME` gate still passed, including the seeded fresh byte comparison. In a scratch recheck limited to top-level indentation, the same injection failed at `DRES-files-identical`. Scope the normalization to the four immediate keys in `optimal_window_config.json` and keep a nested-key mutant. `tests/test_step1_random_screen.py:1906-1926,2056-2067,2082-2101`, `window_optimizer_bayesian.py:496-507`.

## Verification

- Used `~/venvs/torch` with CUDA hidden and a temporary copy. Checked all 16 package digests and ran `git diff --check`. `pytest -q tests/test_b107_trial_end_flush.py` passed 26/26. `python tests/test_step1_random_screen.py` passed 24/24 gates, detected 69/69 mutants and passed the completion sentinel. The concurrency, first-prune, crash and extra nested-key checks used only synthetic studies and files.
- Read Alpha's Stage 1 log, which reports 46/46 gates, 45/45 mutants and a passing sentinel. The Stage 1 suite, the landing proof for PWC, the production adapter, D6 and B106, and a full production checkpoint resume were **UNAVAILABLE** as independent R3 results. No rigs or fleet runs were used.
