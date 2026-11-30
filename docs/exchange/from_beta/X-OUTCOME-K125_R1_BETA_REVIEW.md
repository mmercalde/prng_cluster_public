# X-OUTCOME-K125 R1 · Team Beta review

2026-11-30 PST. Pre-commit review of the counted-grade verifier. Base read `d1dfa3fac9b670df1b976cb0667efebbb6c8e1ae`. `LAND/` denotes `/home/michael/tfm_worktrees/_land_outcomeK_v1/`. The three LAND SHA-256 hashes match the request. `POK`, `READY` and `ATK` refer to the plan, build report and attack report named in the request.

`git status --porcelain` in the main checkout at first read

```text
 M docs/exchange/LEDGER.md
?? docs/drafts/item6_v1/
?? docs/exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-ITEM6-PLAN_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-ITEM6-PLAN_R2_BETA_REVIEW.md
?? docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md
?? docs/exchange/to_beta/X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md
?? docs/exchange/to_beta/X-ITEM6-PLAN_R1_ALPHA_REVIEW_REQUEST_plan.md
?? docs/exchange/to_beta/X-ITEM6-PLAN_R2_ALPHA_REVIEW_REQUEST_plan.md
?? docs/exchange/to_beta/X-LOOP-OVERVIEW_R1_ALPHA_REVIEW_REQUEST_reference_doc.md
?? docs/exchange/to_beta/X-NN-CARD-PACK_R1_ALPHA_REVIEW_REQUEST_nn_card_packing.md
?? docs/exchange/to_beta/X-OUTCOME-K125_R1_ALPHA_REVIEW_REQUEST_code.md
```

## Prior record

- **Searches run.** Used `rg -ni` across the project catalog, Beta rulings and requests, proposals, chapter audits, consolidated TODO, backlog, leads, grading drafts and exchange for outcome-known, write-ahead, intake order, publication errors, fsync and retries, practice isolation and grade-before-release. Read both November 30 owner rulings, the November 26 release ruling, the learning-loop section of `CLAUDE.md`, the owner-amended Selfplay contract, the architecture reference and the relevant plan, implementation and earlier review sections. Checked the three files against `git show` at the base and searched the tracked code and LAND files for callers.
- **ALREADY RECORDED.** Build order and landing conditions are in the two November 30 owner rulings. Grading R2 records the missing live intake and release integration and the same-version retry limit. Item 6 R1 records cwd-relative diagnostics and the need to bind the candidate through grading and release. N1–N8 are retained as submitted statuses, including the newly measured N1/N2 cases in ATK. Finding 1 adds governing records to the inventory. `logs/e2e_session/OWNER_RULING_outcome_log_before_item6_20261130.txt:1–4`, `logs/e2e_session/OWNER_RULING_land_auth_4c_outcomeK_20261130.txt:1–3`, `docs/exchange/from_beta/X-GRADING-LINK_R2_BETA_REVIEW.md:42–44,56–60`, `docs/exchange/from_beta/X-ITEM6-PLAN_R1_BETA_REVIEW.md:53,57–59`, `ATK:135–168`.
- **NEW.** Findings 2 and 3 cover a failed-fsync retry and the expanded publication scan's handling of malformed keys. Finding 4 qualifies the crash evidence against the intake sequence in POK. **CHANGES A RULING** None.
- **Scope.** Read the local checkout and named candidate and evidence files. Rigs, other hosts, live state, SER8 archives, private repositories and external project notes were outside scope.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · K1 writer | OBJECTION | THEORETICAL — The failed-sync and restart paths can break durable intake once a caller uses K1, and the submitted code has no runtime caller. |
| Q2 · K5 order check | OBJECTION | THEORETICAL — A malformed, digest-matching version can abort the expanded scan once the sealed route has a populated known log. |
| Q3 · K2 flags | OBJECTION | THEORETICAL — Cross-stream counting requires opt-in sealed paths and populated logs, and item 6 has yet to wire that route. |
| Q4 · Defaults | NO OBJECTION | — |
| Q5 · Small notes | SUGGESTION | — |
| Q6 · Commit | NEEDS EVIDENCE | — |

## Finding 1 · Governing records omitted

**ALREADY RECORDED.** The prior record should cite Michael's November 26 grade-before-release ruling directly. It governs activation, keeps the backlog in development and leaves the counted start date with Michael. WP-2 and WP-3 govern grade eligibility, the predeclared primary pool and one membership observation per target. The publication schema governs the filename clock and preservation of old lineages K5 reads. The owner-amended Selfplay authority contract and the practice separation provision apply to the Q3 activation boundary. POK and earlier reviews cite several of these. `logs/e2e_session/OWNER_RULING_next_work_20261126.txt:9–12`, `docs/PROPOSAL_FINDINGS_20261113_RESOLUTION_v1_1.md:65–85`, `docs/CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:375–407`, `docs/DATASET_PUBLICATION_SCHEMA_v1.md:74–82,93–109`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:15–26`, `docs/TFM_RESEARCH_PHILOSOPHY_AND_MINDSET.md:149–153`.

## Answers

### Q1 · K1 writer

KA2–KA5 and ATK A9/A10/B5 support deduplication, serialization through the same lock path and refusal of incomplete lines. A complete surviving prefix preserves its own timestamp. An open tail is ignored and closed with an invalidating suffix. Missing evidence leaves an otherwise eligible seal unproven. The crash cases leave a durability gap when a complete line is visible after a failed sync. Finding 2 gives the measured result and the activation check. `LAND/pool_contract.py:313–362,416–426,474–491,541–563,978–995`, `LAND/tests/test_outcome_known_k125.py:370–425,430–551`, `ATK:77–87`.

Keep first-write-wins for v1 if the fetch or vault-open through durable append is serialized on one clock and recovery preserves an earlier cutoff whenever an earlier attempt may have exposed the target. The writer's lock serializes append calls. Two overlapping requests on one clock can still reach it in reverse request order. In that case the earlier supplied time should remain available to the reader, which already takes the minimum across valid lines. Use the same canonical log path for all writers so they share the same sidecar lock. Findings 2 and 4 are due before intake relies on K1's return. `POK:116–131`, `LAND/pool_contract.py:313–327,487–491,543–550,987–1003`, `ATK:79–87`.

### Q2 · K5 order check

Use `max(generated_at, durable_receipt) < known_t <= first target publication` across retained versions in the stream's publication directory, including other retained lineages. Equality at publication is in order. Equality at the seal is ineligible. Failing closed for an unreadable earlier version is correct because it could hold the target. KC1–KC3 cover publication equality and order, earlier versions and the diagnostics path. K5 is a timestamp consistency check. Durable first acquisition and the release boundary still need end-to-end evidence. Finding 3 covers a malformed case that currently aborts the scan. A retryable disposition still needs a new grading version under the recorded idempotence rule. `LAND/pool_contract.py:698–735,746–796,946–1003,1291–1341`, `LAND/tests/test_outcome_known_k125.py:662–743`, `chapter_13_diagnostics.py:214–227`, `POK:133–150,214–219`, `ATK:106–111`, `docs/exchange/from_beta/X-GRADING-LINK_R2_BETA_REVIEW.md:44`.

### Q3 · K2 flags

The guard can land with item 6 before its first practice or counted cycle. ATK C2 shows a practice hit entering the real grade file. C3 shows a foreign log making an ineligible seal count and reach the approval path. Independent defaults permit the first case. Four arguments supplied together still permit the second. Bind the dataset pointer and its resolved version, known log, ledger and receipts, and grade output to the declared stream. Enforce this at the entry point before grading or writes. Run the practice cycle with diagnostics, prior-cycle state and approval output confined to its workspace. KB3 demonstrates forwarding and checks the named evidence files. Its tree comparison excludes three diagnostics paths. Exercise both partial and fully specified crossed configurations in the actual item 6 entry point, and verify refusal before any real-stream file or approval state changes. `LAND/chapter_13_orchestrator.py:135–156,323–340,416–427,509–520,1141–1156,1178–1183`, `chapter_13_diagnostics.py:63–74,214–227,1096–1128`, `LAND/pool_contract.py:365–368,1275–1279`, `LAND/tests/test_outcome_known_k125.py:624–651`, `ATK:125–131`, `docs/exchange/from_beta/X-ITEM6-PLAN_R2_BETA_REVIEW.md:57–61`.

### Q4 · Defaults

KB2 passed locally against `d1dfa3f`. Legacy still forwards empty kwargs. An explicit sealed call with the existing full option names and none of the new overrides passes the same kwargs as the base. The caller search in tracked code and LAND found only test use of K1. My grading-link rerun matched Alpha's 62/62. I counted 85 distinct killed mutant IDs across the four Alpha build logs. The parity evidence covers those fixtures. Explicit sealed use with a usable known entry that postdates an earlier publication changes as intended under K5. ATK C1 confirmed the CLI compatibility exception for the `--sealed` and `--pool` abbreviations. The tracked launcher search found no use of those abbreviations for Chapter 13. `LAND/chapter_13_orchestrator.py:128–156,1137–1160,1171–1183`, `LAND/pool_contract.py:510,987–1003`, `LAND/tests/test_outcome_known_k125.py:174–177,574–594`, `READY §4` (`glgates.txt`, `glmutA.txt` through `glmutD.txt`), `ATK:125–128`.

### Q5 · Small notes

N4, N5 and N7 can stay on the backlog for this commit. Before wiring intake, derive `known_utc` at the controlled pre-request boundary and exercise timestamp ordering there. K5 refuses a stamp after the first publication. A later-than-actual stamp can still pass when it falls before publication. Set `source` and `run_id` from controlled identifiers and check that log contents and errors carry no values. Canonical ASCII keys belong in intake validation. N7's accepted non-ASCII key remains distinct from its ASCII counterpart, leaving a missing known record for the ASCII target. `LAND/pool_contract.py:123,219–226,474–494,510–555,987–1001`, `POK:116–131,176–181`, `ATK:80–87`.

### Q6 · Commit and activation

**No LIVE code objection to the inactive set. Lead fresh-copy completion is UNAVAILABLE.** I read the A/B manifests and lane chains. The isolated 4B reruns finished at 34/34 gates and 30/30 mutants on both sides. The walk-forward logs show W1's 54 table rows on each side. I found no completed 108/108 result or full binding-suite comparison in the lead evidence at review time. Michael's ruling requires the completed proof, an A/B failure comparison, green binding suites and retained result files before landing. Use the actual landing base if 4c moves it, and include the tracked order line Michael requested. `~/tfm_worktrees/_proof/k125_{A,B}_logs/{L0,L1,L2,4B,WF2}/CHAIN.txt`, `~/tfm_worktrees/_proof/k125_{A,B}_logs/WF2/*_e2e_walk_forward_selftest.log`, `logs/e2e_session/OWNER_RULING_land_auth_4c_outcomeK_20261130.txt:3`, `logs/e2e_session/OWNER_RULING_outcome_log_before_item6_20261130.txt:2–4`, `docs/exchange/to_beta/X-OUTCOME-K125_R1_ALPHA_REVIEW_REQUEST_code.md:198–203`.

Before activation, establish durable intake through recovery, K5's malformed-publication disposition and the Q3 stream boundary. Before first live counted use, demonstrate grade-before-release against the pinned candidate and seal, keep unreleased outcomes within the authorized grading boundary, and retain audit-only behavior for uncalibrated triggers. An otherwise eligible live sealed target with no known record remains `ERROR_SEAL_UNPROVEN`. The counted-run report should reconcile the declared targets and primary arm with every disposition and compare membership hits against `Σ(k_distinct/1000)` over the same eligible unseen draws. Hit-rate evidence is unavailable in this review. `LAND/pool_contract.py:978–1003`, `chapter_13_diagnostics.py:955–972`, `LAND/chapter_13_orchestrator.py:416–427,509–515`, `docs/exchange/from_beta/X-GRADING-LINK_R2_BETA_REVIEW.md:60`, `docs/TODO_CONSOLIDATED.md:41,44–47`, `POK:142–150,167–170`.

## Additional findings

### Finding 2 · A successful K1 retry can bypass durability

**NEW.** In a scratch clone I injected `EIO` at the first file fsync after flush. The first call raised. The complete line remained readable, and an identical-key retry returned `[]` and made zero fsync calls. With `EIO` injected at the directory fsync for a new log, the first call returned the key as success. Its retry also made zero fsync calls. The former follows from the early return on deduplication. The latter follows from the shared directory helper swallowing the error. I observed the syscall behavior with fault injection. Loss of evidence on host restart is an inferred consequence. A disappeared entry can leave an eligible target unproven, or a later replacement can admit a seal made after actual intake while still satisfying K5. The denominator and eligible hit count can change in either case. Before K1 is relied on, require a successful sync of the log and required directory entry on the retry path and propagate sync failures. Exercise failure after a complete flush, failure at directory sync and retry with no new keys. `LAND/pool_contract.py:335–345,348–362,474–491,541–563,987–1003`, `LAND/tests/test_outcome_known_k125.py:404–427`, `POK:116–131,178–180`.

### Finding 3 · Malformed publication can stop the K5 scan

**NEW in the expanded scan.** In a synthetic KC2-style case I put a correctly named, digest-matching version between the seal and known time, separate from the valid grading version and its predecessor. It held a row with an array-valued date. The base returned `GRADED_HIT`. LAND raised `TypeError` while building the set of keys because the reader checks field presence and its error handler misses that exception. The orchestrator's outer handler would report a cycle error in place of a per-target unproven grade. Validate the key shape in `Publications.info` before hashing the key, route malformed rows through the existing error return and cover this case before the sealed known-log route is used. KC2's digest-mismatch fixture covers a different error path. `LAND/pool_contract.py:717–735,763–775,780–795,996–1001`, `LAND/chapter_13_orchestrator.py:323–327,517–522`, `LAND/tests/test_outcome_known_k125.py:683–711`.

### Finding 4 · B5 covers retries after publication

**NEW evidence qualification.** B5 shows that a retry timestamp after an already-published target cannot make it count. ATK's claim that a torn log implies no request had been sent conflicts with POK. POK takes `t_req`, sends the request or opens the vault, parses the keys, then appends and syncs the line before any value-bearing disk write. In a synthetic test I held the seal and publication fixed. With the 08:30 cutoff preserved, the 09:00:01 seal returned `ERROR_NOT_FROZEN`. With that first line cut before its newline and retried at 20:00, the same seal returned `GRADED_HIT` at the 21:00 publication. This exercises the writer and grader on a supplied timeline. The intake integration still needs to prove that recovery after a first read preserves its cutoff or leaves the target unproven. Check an intervening seal as well as one made before intake. `ATK:77–78`, `POK:116–131,176–182`, `LAND/pool_contract.py:348–362,416–426,514–515,548–562,987–1003`.

## Verification

- Ran `tests/test_outcome_known_k125.py` and `tests/test_grading_link.py` in a temporary candidate clone after activating `~/venvs/torch`. All 11 K125 gates and all 62 grading-link gates passed. Ran the synthetic file and directory fsync checks, malformed-publication A/B check and first-cutoff recovery comparison in the same scratch area.
- Read the build and attack logs, K125 and grading-link mutant results, and partial lead proof. Beta did not rerun the mutant suites or the lead lanes. The attack report records 0 BREAK under its stated rule.
