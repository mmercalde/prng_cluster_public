# X-B94-COMPARE R2 — Team Beta review before commit

2026-12-10 PST. Read at 23:31. The base in the staged tree `/home/michael/tfm_worktrees/b94r2-20261210` and in main was `345da3d6278cbbb4b9974336d21dc0e61bccff34`. At read time main's only porcelain entry was `?? docs/exchange/to_beta/X-B94-COMPARE_R2_ALPHA_REPLY_step5_failed_family_package.md`. The staged tree's `git status --porcelain` was

```text
 M meta_prediction_optimizer_anti_overfit.py
 M tests/test_ch14_diag_land_defaults.py
 M tests/test_flag_model_binding.py
 M tests/test_r19_score_carryover.py
 M tests/test_step5_old_vmap_guard.py
?? docs/drafts/step5_b94_20261210/
?? docs/exchange/to_beta/X-B94-COMPARE_R2_ALPHA_REPLY_step5_failed_family_package.md
?? tests/test_b94_compare_failure_paths.py
?? tests/test_b94_pair_restore.py
```

## Prior record

**Finding 1 · ALREADY RECORDED.** The request refers to the sidecar digest but its governing record omits the owner’s file-hash rule and the survey that applies it to this path. The survey lists Step 5 winner restoration by existence as B15 and WATCHER's output and freshness checks as C1/C2. Keep those references with B94. The current winner loop still copies by existence, and the resume decision still checks timestamps. [Hash policy](../../../CLAUDE.md#L158), [hash survey](../../drafts/hash_policy_v1/SURVEY_FILE_HASH_20261202.md#L324), `meta_prediction_optimizer_anti_overfit.py:88–93,553–562`, `agents/watcher_agent.py:1061–1092`.

I checked Alpha's prior record and searched the master list, exchange and sync records, `docs/TB_RULING_*`, `docs/PROPOSAL_*` and chapter audits for B94, failed-family restoration, stopped compare summaries, `--regrade`, freshness and restart. I searched staged Python and shell sources for per-run summary consumers. The relevant records were B23, B94, B109 and B129 in `docs/TODO_CONSOLIDATED.md:232,304,319,339`, the R1 review and deferral in `docs/exchange/DEFERRED.md:37`, and WATCHER's explicit-failure repair in `docs/CLAUDE_CODE_REPORT_WATCHER_SAFETY_REPAIRS.md:94–117`. I read the named owner rulings, the two build records and the independent attack.

| Item | Label |
|---|---|
| R1 Q4 and Q6/N1, the winner-copy defect, the seven test gaps, and `--regrade` | ALREADY RECORDED |
| Open items 1, 2 and 4, R1 Q8/A3, N2/N3, child error tails and the all-failed return code | ALREADY RECORDED |
| The failed child's pair passes WATCHER's documented resume route. An added summary write provides another interruption point | NEW consequence of open item 2 |
| The archived-winner lookup fault can remove a usable canonical sidecar that R1 retains | NEW comparison within open item 4 |
| The archived Step 5 rerun comparison prints a proposed winner from an incomplete summary | NEW |

No item changes a ruling. The owner placed the child error tails after B94 and directed Alpha to finish the two R1 fixes first. I did not search other hosts, archive systems, or unrelated agent work folders. `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:100–102,167–171`.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Per-child rollback | NO OBJECTION | — |
| Q2 · Failure record and its readers | SUGGESTION | — |
| Q3 · Winner copy | NO OBJECTION | — |
| Q4 · States after faults | OBJECTION | LIVE — After a stop before rollback, WATCHER's documented resume can pass the failed child's matching pair to Step 6 without rerunning the comparison. |
| Q5 · Seven test gaps | SUGGESTION | — |
| Q6 · Other changes since R1 | OBJECTION | THEORETICAL — The new winner copy can lose a usable canonical sidecar on a single transient metadata I/O error on its archive, for which I found no current operational occurrence. |

## Reasoning

**Q1.** The original R1 Q4 objection is resolved. For regular files the clear verifies the archived sidecar by SHA-256 and unlinks the canonical sidecar before restoring or removing any checkpoint. A hash or unlink error stops before checkpoint mutation. Once the clear succeeds, an interruption, kill or write error during the rollback leaves the canonical sidecar absent. The tests cover the R1 interruption and partial-write cases with the switch on and off, and a real SIGKILL in rollback. A stop before the clear is covered under Q4 below. `meta_prediction_optimizer_anti_overfit.py:147–157,478–491`, `tests/test_b94_pair_restore.py:198–277,320–342`.

**Q2.** The original R1 Q6/N1 objection is resolved. The test that injects ENOSPC in the final baseline restore retains all four outcomes and identifies the failed restoration. The replace preserves the last readable summary across a failed write. A stop during a child's first record write can leave that outcome absent, and a full disk can prevent the error update. The in-run health check and diagnostics analyzer use fixed-name pointers. The compare runner publishes its latest pointer after the final summary. `meta_prediction_optimizer_anti_overfit.py:171–200,415–418,507–521,550–581`, `tests/test_b94_pair_restore.py:281–296`, `training_health_check.py:89,349–367,805–830`, `diagnostics_llm_analyzer.py:120,183–196`.

The `--regrade` test found one compare summary where it expected zero. The report can associate a later grade with the proposed winner of the stopped run. A second offline reader is `compare_step5.py` from the archived December 8 rerun. Its wrapper goes on to reporting after capturing a nonzero exit, and the reader prints `winner_best_effort` and family scores without the incomplete state. Given the stopped-winner fixture, it printed LightGBM and 0.9 with no indication the copy stopped. Exclude incomplete records from completed-run counts and time matching in `--regrade`, and render the incomplete state in the rerun reader when it is next used. B23 already calls for `--regrade`, so that distinction matters when reading its evidence. `training_health_check.py:1848–1858,1888–1896`, `docs/drafts/step5_rerun_20261208/run_step5_rerun.sh:92–109`, `docs/drafts/step5_rerun_20261208/compare_step5.py:104–118`, `docs/TODO_CONSOLIDATED.md:232`.

**Q3.** The order is correct when the filesystem operations succeed or raise: clear the outgoing sidecar, copy the winning model files, then copy the winning sidecar. I agree that a difference between the outgoing sidecar and its archived copy alone should not refuse winner publication. The winner is selected from the child records and sourced from its own archive. The outgoing file supplies neither the score nor the winning sidecar. B15 is the place to verify what is being published. R2 also handles a dangling outgoing sidecar link. Q6 covers the distinction between a missing archived file and a failed lookup. `meta_prediction_optimizer_anti_overfit.py:448–458,523–562`, `docs/drafts/step5_b94_20261210/test_s231a_attack3.py:84–101,220–251`.

**Q4.** Open item 2 is live on the resume path. The first invocation escalates when Step 5 reports an error. WATCHER's escalation text then gives a resume at the failed step without forcing a rerun. Step 5's declared primary output is the canonical sidecar. If the inputs are unchanged, a sidecar written by a failed child can satisfy the timestamp check and the file-based verdict. A freshness skip bypasses the Step 5 health check. Step 6's checkpoint hash can agree with that sidecar because the files came from the same failed child. `agent_manifests/reinforcement.json:6–11,175–188`, `agents/watcher_agent.py:1061–1092,1335–1370,1378–1390,1430–1445,1836–1841,1931–1939,2251–2286,3683–3696`, `prediction_generator.py:463–482,570–610`.

I exercised the real compare runner with stub children, WATCHER's freshness and verdict functions, and Step 6's model-selection and hash checks with a stub model loader. LightGBM wrote a matching pair and returned 1. An ENOSPC at the failed child's sidecar archive stranded that pair on both R1 and R2. An interruption at the new early summary write did so on R2, while the R1 control reached the xgboost winner. Both fault-free controls also reached xgboost. In the stopped cases, explicit failure yielded escalation, while the resumed freshness skip evaluated to proceed and Step 6 reached the LightGBM loader. The new open window is at `meta_prediction_optimizer_anti_overfit.py:412–418,431–443,471–491`. The test establishes selection, with pool generation and hit rate unmeasured.

On normal resume with the same inputs, require evidence that the canonical pair came from a successfully completed Step 5 before returning a freshness skip, or rerun compare. Exercise the interruption before the first summary is recorded and after a prior child's record exists, plus a completed compare control. An `incomplete` field alone cannot cover a stop before that field is written. `meta_prediction_optimizer_anti_overfit.py:171–189,412–418,520–521,572–584`, `agents/watcher_agent.py:2251–2286`.

Items 1 and 4 require an erroneous metadata lookup or read in the supplied cases. I confirmed the attack log counts of 38 missing-model pairs and 195 changed canonical file sets, with 48 of the latter at archived score extraction. I found no occurrence under current operating conditions. Both mechanisms are present in R1. Preserve them as recorded fault cases. `meta_prediction_optimizer_anti_overfit.py:88–106,297,410,450,489–491,514–519`.

**Q5.** All seven covering cases failed their corresponding previously surviving mutants in my rerun. The draft tests are sufficient evidence for this packet when explicitly run. Put the last-child first-copy and negative-return-code rollback cases and the atomic summary replacement case in the regular B94 suite so those guarantees are checked on future changes. The remaining three are useful coverage for less typical artifact shapes. The seven promotions need not hold this landing. The resume case in Q4 should accompany its fix. `docs/drafts/step5_b94_20261210/mutate_s231a.py:36–69`, `docs/drafts/step5_b94_20261210/test_s231a_attack3.py:41–101,220–225`.

**Q6.** I reproduced a round-specific consequence of open item 4. CatBoost ran last and won with 0.9. I injected one `EIO` from `stat` on its archived sidecar at final copy. Both rounds returned 0 and recorded CatBoost at 0.9. R1 retained CatBoost's matching canonical pair, while R2 had already unlinked the sidecar and returned 0 with it missing. Step 6 refuses a missing sidecar, and the WATCHER Step 5 manifest requires that output. Treat a lookup failure on the known archived winner sidecar as a restore failure. The trace requires a transient metadata fault, so this is theoretical. I found no additional wrong selection or score on the regular-file, fault-free path. `meta_prediction_optimizer_anti_overfit.py:88–93,546–563,572–584`, R1 `meta_prediction_optimizer_anti_overfit.py:504–512`, `prediction_generator.py:463–467`, `agent_manifests/reinforcement.json:175–178`.

## Evidence

- All seven review-file hashes and six named record hashes matched. The R1 optimizer and staged R2 optimizer hashes also matched the attack log inputs. I checked the staged optimizer and pair-test hashes again after the probes.
- With `~/venvs/torch` active, the two package B94 suites and the R19 score suite passed **110/110**. The selected independent attack cases had **18 passes and one expected failure** for `--regrade`. Each of the seven matching mutants failed its selected test. Logs and disposable probes are under `/tmp/beta-b94-r2.iJLPXHCZ/`.
- I read the independent fault logs and checked their digests and counts. I did not rerun the exhaustive sweep or the final Chapter 14 landing proof. Real fits, GPUs, the pipeline, and held-out pool hit rates were unavailable to this review.
