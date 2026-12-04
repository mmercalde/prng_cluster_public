## Prior record

**Finding 1 · ALREADY RECORDED · Item 4c precedents missing from the request.** R3 Q4 carries N-2, a scoring-error row after the first row could survive Phase 6, and N-4, an early failed `off` run could leave a prior scored file and binding record available to a separately invoked Step 5. The owner's 12:04 and 12:07 directions bring the N-2 error-row fix into this patch. Phase 5 cleanup addresses one part of N-4 and the early-exit case remains. `docs/exchange/from_beta/X-ITEM4C_R3_BETA_REVIEW.md:45`, `docs/drafts/item4_v1/ATTACK_ITEM4C_FIX3_20261130.md:97–99`, `logs/e2e_session/OWNER_RULING_step06_three_runs_20261203.txt:14–16`.

I checked Alpha's searches against the design and both earlier reports. I used `rg` for stale chunks, failed copies, chunk SHA-256, localhost retries, error rows, seedless results, old aggregates and test parity across the cataloged chapter and audit docs, Beta rulings, proposals, TODO, backlog, leads and exchange. I read the named owner ruling, the learning-loop section of `CLAUDE.md`, and the relevant parts of the runbook and readiness report.

- **ALREADY RECORDED.** The off-arm stale-chunk fault, the item 4b on-arm protection, the hash policy, the verified-ramdisk allow-list, the one localhost retry, and the owner’s fix-before-run-1 and strict-error decisions. The prior R2 off-parity position was scoped to item 4b. `docs/TODO_CONSOLIDATED.md:67,74`, `docs/exchange/from_beta/X-ITEM4-STEP2_R2_BETA_REVIEW.md:28–30`, `docs/exchange/from_beta/X-STEP23-BATCH_R1_BETA_REVIEW.md:63–65`, `docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:431–439`, `logs/e2e_session/OWNER_RULING_step06_three_runs_20261203.txt:10–22`.
- **NEW.** The v5 implementation, the local checks below and the exact deploy-list gap in Finding 2. **CHANGES A RULING.** None.
- **Not searched.** CTs, Proxmox hosts, remotes, the private repository, off-box archives and live run state.

# X-STEP3-STALE-CHUNK R1 · Team Beta pre-commit code review

2026-12-03 PST. Base read in both the main tree and Alpha’s read-only candidate tree `/mnt/scratch/s85_combined/final` was `e67ea98eece37acbfa05da02fa96178adcb40240`. Code anchors below refer to the v5 candidate unless marked base.

`git status --porcelain` at first read in the main tree

```text
?? docs/exchange/to_beta/X-STEP3-STALE-CHUNK_R1_ALPHA_REVIEW_REQUEST_code.md
```

`git status --porcelain` at first read in the candidate tree

```text
 M AGENTS.md
 M CLAUDE.md
 M docs/TODO_CONSOLIDATED.md
 A docs/drafts/item7_v1/DESIGN_STEP3_STALE_CHUNK_FIX_20261203.md
 M full_scoring_worker.py
 M generate_step3_scoring_jobs.py
 M run_step3_full_scoring.sh
 M scripts/diagnostics/e2e_step3_selftest.py
 M tests/test_item4_step2_reach.py
 M tests/test_item4b_input_binding.py
 M tests/test_item4c_history_binding.py
 M tests/test_s50c_c5_c1.py
 A tests/test_s81b_stale_chunk_off.py
 A tests/test_step3_stale_chunk_repro.py
 M utils/step2_config.py
```

## Positions

| Question | Position | Severity |
| --- | --- | --- |
| Q1 · Failed copy and healthy dispatch | NO OBJECTION | — |
| Q2 · Off-arm chunk binding | NO OBJECTION | — |
| Q3 · Merge checks | SUGGESTION | — |
| Q4 · Worker failure and localhost retry | NO OBJECTION | — |
| Q5 · Earlier aggregate | NO OBJECTION | — |
| Q6 · On-arm behavior | SUGGESTION | — |
| Q7 · Five older suites | NO OBJECTION | — |
| Q8 · Deferrals | SUGGESTION | — |
| Q9 · CT deploy | NO OBJECTION | — |

## Reasoning

**Q1.** A failed off-arm copy is recorded and bypasses the success path. The generated config keeps localhost and the successful remote nodes, and the pull excludes the copy failures. The coordinator resolves the frozen profile against the full fleet file before it loads the filtered dispatch config. I exercised that combination with the committed Proxmox map, one copy failure and one separate ramdisk exclusion. Only localhost and the healthy remote remained. The clean dispatch used `distributed_config.json` and kept the ramdisk allow-list. Alpha's G11 exercised pull exclusion with the stubbed fleet. `run_step3_full_scoring.sh:415–417,453–529,552–570`, `scripts_coordinator.py:488–512,555–574,1415–1417,1460–1465`, `s81b_suite.log:30`.

**Q2.** On the reviewed launcher path, the generator hashes each chunk it wrote and puts the digest in the job. The worker verifies a single byte buffer and parses that buffer. Alpha's G4b changed the pathname contents after the check and recovered the checked seeds. A legacy job that supplies neither binding argument still takes the old loader path. `generate_step3_scoring_jobs.py:230–239,450–464`, `utils/step2_config.py:526–556`, `full_scoring_worker.py:652–667,718–727`, `s81b_suite.log:11–12`.

**Q3.** The off comparison enforces seed multiplicity as well as membership. Both arms refuse scored rows with non-integer seeds or an `error` key, including an empty error value. My extracted off merge accepted the valid NPZ and JSON controls, rejected a replacement duplicate and rejected bool, float and string seeds. An extra seedless error dict was ignored and the two correct rows were written, as recorded in Alpha's attack pass. The normal worker always supplies a seed for a scoring-error row. A valid result can also be refused if the survivor pathname is rebound to a different seed multiset before Phase 5, the recorded reread in Q8. Say “any scored row with an `error` key” in the current contract or move error detection before the seed filter if the literal broader rule is intended. `run_step3_full_scoring.sh:718–790`, `full_scoring_worker.py:525–528`, `docs/TODO_CONSOLIDATED.md:75`, `s81b_suite.log:18–23`.

**Q4.** The absent result file is what triggers retry. The coordinator checks the expected file even if the remote wrapper returns zero. The worker therefore needs to exit before saving the error rows and clear any old file at that job's output path. Alpha's G15/G16 cover worker exit and removal. In my coordinator check with subprocesses mocked, a missing remote result triggered one localhost retry. A valid local file cleared the failed-job list, and an absent local file left the job failed. The combined test from a worker scoring exception through real coordinator dispatch is **UNAVAILABLE**. `full_scoring_worker.py:836–866`, `scripts_coordinator.py:966–968,1073–1078,1145–1169,1274–1293,1300–1341,1495`, `s81b_suite.log:21–22,30`.

**Q5.** The file is the current Step 3 handoff to Step 5. Retiring it on entry to Phase 5 prevents a later invocation from using an earlier result after a refused merge. A successful merge replaces it, and a dry run exits before reaching the removal. The scope ends at Phase 5 entry. With an earlier aggregate and a stub coordinator returning 1, the Phase 3 shell exited 1 and left that aggregate in place. That is the early-exit class already recorded as N-4. The three planned passes each start in a fresh tree. `run_step3_full_scoring.sh:68,329–334,515–529,614–619,810–812`, `agent_manifests/reinforcement.json:12–17,183`, `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:197`.

**Q6.** The healthy on-arm job, input hashes, transfer exclusion and post-validation publication keep their existing behavior. Failure handling now rejects seeded error rows and non-integer seeds, aborts an error-producing chunk before writing it, and retires the earlier aggregate once Phase 5 starts. Qualify “On is unchanged” in the launcher header accordingly. `generate_step3_scoring_jobs.py:425–449`, `full_scoring_worker.py:641–651,669–692,836–858`, `run_step3_full_scoring.sh:56–64,430–451,614–619,740–765,916–943`.

**Q7.** The changed gates retain the checks that matter. The reach and item 4b parity gates verify the new digest before comparing the other job fields. The revised item 4b transfer gate checks exclusion from both dispatch and pull and compares with a healthy run. Item 4c still reaches a genuine Phase 6 refusal, and the history parity gate checks the exact added log lines. Its old-baseline comparison excludes the additive `training_input` field, which has its own exact digest and row-count assertion in the grading suite. The self-test hands the actual scored NPZ to the launcher heredoc and still compares output hashes. The C5 mutant still fails at the directory assertion, as confirmed in my 8/8 C5/C1 run. `tests/test_item4_step2_reach.py:555–584`, `tests/test_item4b_input_binding.py:1027–1075,1096–1114`, `tests/test_item4c_history_binding.py:811–833,1239–1267,1537–1550,1743–1758`, `tests/test_grading_link.py:3040–3053`, `scripts/diagnostics/e2e_step3_selftest.py:207–227`, `tests/test_s50c_c5_c1.py:89–120`.

**Q8.** The seed-only comparison, NPZ reread, loss of the first failed-job record after a successful retry, legacy producers and malformed-result reporting may wait for the three fresh, sequential runs. The normal launcher uses the new generator and worker, and the current runbook provides a seed cross-check and records failures and retries. Add the owed tracker entry for the seedless, extra-file and unreadable-result cases. Carry forward the early-exit limit in Q5 for any reuse of a run tree. `run_step3_full_scoring.sh:297–319,718–790`, `scripts_coordinator.py:1324–1339`, `docs/TODO_CONSOLIDATED.md:75–77`, `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:197,780–802,874–876`.

**Q9.** Among the files changed by v5, the CT needs `full_scoring_worker.py` and `utils/step2_config.py`. Job creation, dispatch and aggregation run on VM101. The CT wrapper invokes the worker with the supplied arguments, and the worker imports the new helper locally. The base worker already recognizes `--chunk-sha256`, then explicitly refuses it without `--scorer-config-json`. Confirm both landed hashes at deploy. Actual CT contents are **UNAVAILABLE**. `run_step3_full_scoring.sh:297–319,453–461,515–529,588–590`, `scripts_coordinator.py:1208–1228`, `distributed_worker.py:328–346`, `full_scoring_worker.py:652–667`, `utils/step2_config.py:539–556`, base `full_scoring_worker.py:603–607,635–651`.

## Additional findings

2. **NEW · The runbook hash list misses a changed CT dependency.** P02b names `full_scoring_worker.py` and omits `utils/step2_config.py`. A matching worker plus the base helper fails the off-arm import before scoring and can send the jobs back to VM101. Add the helper to the P02b comparison and use both hashes for the already-directed deploy verification. `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:413–424`, `full_scoring_worker.py:656–662`, `utils/step2_config.py:539–547`, `logs/e2e_session/OWNER_RULING_step06_three_runs_20261203.txt:18–19`.

## Evidence and limits

Patch SHA-256 `36a1fbc6dae7f0f60eea5b31eeced58cfc0095f1bd364927079f3a13c1deb94f` and all 15 file digests matched. `git diff --check HEAD`, `bash -n` and in-memory compilation of the ten changed Python files passed. With the torch environment active, I ran `tests/test_s50c_c5_c1.py` and the scratch checks in Q1, Q3, Q4 and Q5 using extracted shell blocks, the coordinator's config and retry methods, and local subprocess substitutes. The seven v5 logs in `/mnt/scratch/s85_combined/logs_v5/` and both earlier reports were read as Alpha’s evidence. No LIVE objection on this review. Real CT transfer, GPU scoring, and hit rate against `k/1000` on draws the sieve never saw are **UNAVAILABLE**.
