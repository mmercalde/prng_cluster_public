# X-B161-SEALED-WRITE-BACK · R2 · Beta pre-commit review · 2026-12-23

## Prior record

1. **ALREADY RECORDED — governing records omitted from the search summary.** The R2 introduction acknowledges R1. The thread check at request line 9 predates it. See exchange `docs/exchange/LEDGER.md:183` and `docs/exchange/from_beta/X-B161-SEALED-WRITE-BACK_R1_BETA_REVIEW.md:5–8,55–57,63–65,75–77`. I checked the K2 stream boundary and the proof rerun rule first. See item 1 below.
2. **ALREADY RECORDED.** I searched the rulings, proposals, chapter audits, TODO, exchange and drafts for B161, B203/B204, the downstream reader and writer, the generation field, table, flag and study reason. I checked `CLAUDE.md:43–74,370–378`, base `docs/TODO_CONSOLIDATED.md:173–174,428–429,434,448,454`, `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:259–269`, `X-STEP1-SEARCH_R1_BETA_REVIEW.md:121` and `X-GRADING-LINK_R1_BETA_REVIEW.md:43`. Shared evaluation stays separate from immutable trial evidence.
3. **ALREADY RECORDED.** I compared `OWNER_POINTS.md:10–21` with `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF) at 1871–1873, 1881–1884, 1953, 2519, 4572–4576, 4686, 4983, 5004, 5085, 5098 and 5328–5329. B166 landed first. Register the off switch and its prerequisites on landing day. B203/B204 govern activation. B35 affects whether the default route has a binding. **CHANGES A RULING** — none.
4. **NEW.** I searched the same records and the supplied brief and attacks for missing contributor keys, malformed generation identities, oversized trial numbers and SQLite overflow. Item 2 distinguishes these probes from the recorded self-consistent seal, archive failure, crossed paths and late credit. I did not search remote machines, private repositories, external readers or live run data.

## Trees and checks

Base read in `~/tfm_worktrees/b161-beta-r1-20261223` was `aafa0c09e7b9eacc56762ff55225ef9f1540bbb7`. Code anchors refer to that clone with the refit applied unless marked BASE. Record names refer to `docs/drafts/b161_landing_prep_20261223/records/`. Initial `git status --porcelain` in the review clone was

```text
 M chapter_13_diagnostics.py
 M chapter_13_orchestrator.py
 M database_system.py
 M prediction_generator.py
 M tests/test_discovery_boundary.py
 M window_optimizer_bayesian.py
?? docs/drafts/b161_landing_prep_20261223/
?? tests/test_b161_sealed_write_back.py
```

The exchange checkout was `a544355376cd3c27e29ac7f2b8eb70598d163be5`. Initial `git status --porcelain` was

```text
?? docs/exchange/to_beta/X-B161-SEALED-WRITE-BACK_R2_ALPHA_REVIEW_REQUEST_sealed_write_back.md
```

**Verified.** All seven file hashes and 21 record hashes matched request lines 65–71 and 79–99. The refit applied cleanly to a temporary index with a temporary object directory. The resulting tree was `e2d07d5921a57a596a4dd09ff298cf606cb2e880` and matched the seven review files.

**Ran** under the activated torch environment with CPU-only synthetic fixtures and temporary databases outside both trees. All 52 B161 cases passed with four Optuna range warnings in g26. All 36 B161 mutants were detected. I ran 59 selected cases from `tests_s582a.py` and `tests_s589a.py` with the comparison base set in memory to `aafa0c0`. All passed. I also ran G-NONSCREEN, five discovery mutants, a registration comparison and the cycle probes below. No hit-rate measurement was made.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Study-name match | NO OBJECTION | — |
| Q2 · Disagreeing digests | NO OBJECTION | — |
| Q3 · Logging and partial writes | SUGGESTION | — |
| Q4 · Default off | NO OBJECTION | — |
| Q5 · Sealed route | NO OBJECTION | — |
| Q6 · Append-only storage and replay | SUGGESTION | — |
| Q7 · Existing readers | NO OBJECTION | — |
| Q8 · Sidecar decoding and B150 | NO OBJECTION | — |
| Q9 · Registration and refit | NO OBJECTION | — |

## Reasons

**Q1.** I found no credit to another study. Each verified run and trial has one history row. A nonempty name must match before duplicate handling. With both entry orders, five rows went to the matching study and eight were skipped. Different comparable names, empty strings and explicit nulls on a verified pair got `study_name_mismatch`. That reason is not universal for malformed data. A lone surrogate caused a logged encoding failure and an omitted key behaved differently from null in item 2. See `database_system.py:125–129,151–152,591–617,668–671`, `chapter_13_orchestrator.py:142–146` and `tests_s589a.py:51–69,81–92`.

**Q2.** Unequal parsed values produce `none`, empty contributors and a warning. A resealed record carrying unequal values as `bound` was refused too. The graded record is selected by line number and line digest. Limit 4 holds. A synthetic field with two matching invented digests and a valid receipt got three credits. Agreement cannot establish the external origin of those values. Later reads of the sidecar remain the separate swap limit in base TODO:173. See `prediction_generator.py:246–255,1571–1581,1613,1663–1701,1745–1749,1757`, `chapter_13_diagnostics.py:333–350`, `chapter_13_orchestrator.py:133–138,361–384` and `tests_s582a.py:303–317`.

**Q3.** Completed attempts logged success or a skip reason. G16 wrote three credits, logged five individual skips and recorded 31 skipped rows out of 71 on each credit. Conflicts are reported separately. A cycle can fail before the attempt. With a file blocking creation of the archive directory, I got one durable grade, `counted_due_new=True`, a cycle error and no B161 line or `s140b` result. After clearing the obstruction, retrying the same grade file wrote no credit. Add a warning naming the record when saving diagnostics fails after grading, or limit L9's logging claim to attempts reached. See `chapter_13_diagnostics.py:257–261,1268–1279`, `chapter_13_orchestrator.py:385–394,433–460,620–625`, `database_system.py:582–586,613–620,646–671` and `tests/test_b161_sealed_write_back.py:686–712`.

**Q4.** I found no fourth always-on production change. For identical inputs, default and explicit off matched BASE's hit and near-miss cycle files after normalizing paths and time. This is narrower than unconditional byte equality. Help includes the flag, explicit off changes the recorded argv and its digest, and a newly generated W1 seal has a different record digest. W1 leaves settings identity alone, W5 changes Route B's ordering and W6 adds the run id. See `tests_s582a.py:255–283`, `chapter_13_orchestrator.py:198–209,1228,1245,1354–1357,1406,1435`, `chapter_13_diagnostics.py:345–350,378–382,402`, `prediction_generator.py:1774–1794`, `pool_contract.py:339,358–363`, `database_system.py:673–689`, `window_optimizer_integration_final.py:3534–3542` and `window_optimizer_bayesian.py:1571–1576`.

**Q5.** The only production call requires a sealed cycle and a newly counted, settled due grade of the primary arm. Legacy with the switch on is refused. Abstentions, errors, other arms and non-due back-fill did not reach the writer. A near-only result reaches it **as a miss** with membership zero. See `chapter_13_orchestrator.py:191–195,361–384,448–461`, `chapter_13_diagnostics.py:251–288,295–305,320–324,396–397`, `pool_contract.py:128,1305–1308`, `tests/test_b161_sealed_write_back.py:582–619` and `tests_s582a.py:430–439`.

**Q6.** Only the writer creates the table, under `BEGIN IMMEDIATE`. It inserts without overwriting existing credit or trial values. The shared helper can migrate an old history schema. Once a credit exists, a changed grading version, dataset, state or membership cannot extend it. See `database_system.py:489–501,588–589,621–662` and `tests/test_b161_sealed_write_back.py:565–579,648–683`.

Document the scope of replay protection in L9. I wrote two credits, added the third history row and retried. The original grade file gave zero new credits. Selecting a fresh grade file for the identical grade added one credit and logged two conflicts. Another fresh file added zero. The stored skipped counts were 13, 13 and 0. Newness depends on the grade file, uniqueness is per contributor and skipped counts describe each attempt. The first result stands. See `chapter_13_orchestrator.py:199–209,1351–1353`, `chapter_13_diagnostics.py:257–261,320,397`, `database_system.py:633–665` and `tests_s582a.py:465–473`.

**Q7.** I found no incompatible reader in the base search. The grader validates required fields and hashes the whole record. WATCHER, back-fill, metrics and window reuse read selected fields. An old config lacking a run id yields an unbound field as specified in `BRIEF_b161.md:78–84`. See `pool_contract.py:221–224,1134–1171`, `agents/watcher_loop.py:791–806`, `scripts/outcome_known_backfill.py:132–145`, `agents/step_runner/metrics_extractor.py:207–218`, `window_optimizer.py:1240–1245,1698–1706`, `window_optimizer_bayesian.py:1592–1599,1611–1615` and `prediction_generator.py:1634–1639,1688–1701`.

**Q8.** For the same regular-file bytes and interpreter settings, both paths use default text decoding, strict errors and universal newlines. All 15 comparisons agreed, including refusals. B150 changed NN scaling and the streaming iterator. The identity check uses the supplied rows and `check_row_stamps`. See BASE `prediction_generator.py:1563–1566`, refit `prediction_generator.py:727–732,1177–1184,1554–1559,1570–1576,2043–2049`, `utils/step2_config.py:436–451,934–949` and `tests_s582a.py:346–380`.

**Q9.** Removing the one exact line between its required neighbours reproduced the entire Bayesian file at `aafa0c0`. All twelve B166 offsets matched BASE and now use the landed commit. I compared all 83 older mutant definitions with BASE. They were identical and none selects mutated text via `NS-text`. The clean gate passed. L1–L3 failed at `NS-text`, W4 at `NS-not-called` and Q2e at `NS-cli-not-called`. Existing screen exemptions and the other two live markers remain. See `tests/test_discovery_boundary.py:1225–1244,1861–1883,1996–2011,2121–2139,2330,2355–2365,2455–2457,2487–2496`.

## Findings and evidence status

1. **ALREADY RECORDED — K2 and proof scope.** The omitted stream rule is in base `docs/TODO_CONSOLIDATED.md:174`, `docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md:157,161` and `docs/exchange/from_beta/X-OUTCOME-K125_R1_BETA_REVIEW.md:59`. I reproduced R1's crossed-workspace result. With matching synthetic histories and all four grading paths in A, a direct cycle started in B gave A one grade and B three credits. The database follows the working directory. WATCHER binds stream paths and omits this flag. Include the database in the check when wiring the switch. See `chapter_13_orchestrator.py:81,177–186,198–209,368–384`, `database_system.py:591–611` and `agents/watcher_loop.py:487–501,912–921`.

   RF:5328 and `docs/PROOF_CORE_LIST.md:3–6` govern the refit proof. I read Alpha's full discovery result at request line 112. The three VM101 reruns and four B166-related suites listed at request line 114 remain **UNAVAILABLE** as refit results in this package. See `READY_b161_refit.md:78,147` and `BRIEF_b161.md:242–246`. This review does not establish complete landing coverage.

2. **NEW — incomplete contributor metadata can pass the whole-field check.** In separate synthetic seals with valid receipts, I removed or nulled one contributor's `generation_id` or `generation_artifact_sha256`. All four cases wrote all three credits. The top-level digest pair agreed throughout. Step 6 requires both contributor fields, while Chapter 13 checks only the contributor's run, rows, trial number and study name. This requires a record outside the current producer's output. It is a theoretical gap in the “whole” claim at request line 144. See `BRIEF_b161.md:60–73,109–112`, `prediction_generator.py:1639–1654`, `chapter_13_orchestrator.py:133–149` and `database_system.py:591–617,653–662`.

   Omitting `study_name` or `trial_number` passed validation but caused a logged `KeyError` and zero credits. Explicit null instead skipped that contributor with its own reason and wrote the other two. A trial number of `2**63` caused a logged SQLite binding overflow and zero credits. Extend g18 to check required keys, distinguish null from absence and reject out-of-range integers before binding. Retain the top-level digest comparison. Contributors can come from different generations. See `chapter_13_orchestrator.py:122–123,139–149`, `database_system.py:591–606,668–671` and `tests/test_b161_sealed_write_back.py:392–400,795–807`.

No LIVE objection to the default-off package.
