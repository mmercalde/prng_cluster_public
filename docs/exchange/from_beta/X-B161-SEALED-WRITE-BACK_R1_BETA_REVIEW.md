# X-B161-SEALED-WRITE-BACK · R1 · Beta pre-commit review · 2026-12-23

## Prior record

1. **NEW — omitted governing record.** I searched for K2, stream boundaries, practice grades, grade paths and `--pool-grades`. The request misses `docs/TODO_CONSOLIDATED.md:174`, `docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md:157,161` and `docs/exchange/from_beta/X-OUTCOME-K125_R1_BETA_REVIEW.md:59`. The direct command's independent paths are **ALREADY RECORDED**. Finding 1 measures the consequence for the new table.
2. **ALREADY RECORDED.** I checked B161, B160, B180, B186, B203/B204, the downstream writer and reader names, the new field, table, switch and study reason across the rulings, proposals, chapter audits, TODO, exchange and relevant drafts. I read `CLAUDE.md:43–74,370–378`, `docs/PROOF_CORE_LIST.md:3–6`, `docs/TODO_CONSOLIDATED.md:169,171,173–174,428–429,434,448,454`, `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:259–269` and the two reviews cited in the request at line 7. Separate evaluation, immutable trial evidence, shared credit and trial-score ranking stand.
3. **ALREADY RECORDED.** I checked `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF) at 1871–1873, 1881–1884, 1953, 2519, 4572–4576, 4686, 4983, 5004, 5085, 5098 and 5328–5329 against `OWNER_POINTS.md:10–21`. B166 landed first. B203/B204 constrain activation. Record the switch and conditions on landing day. B35 affects availability of the binding. **CHANGES A RULING** — none.
4. **NEW.** I searched for archive failures, missing write-back logs, repeated grades, late ties and `rows_skipped`. The direct writer example is **ALREADY RECORDED** in `tests_s582a.py:465–473`. Q3 and Q6 cover additional cycle-level cases. I did not search remote machines, private repositories, live data or external consumers.

## Tree and evidence

Reviewed `~/tfm_worktrees/b161-beta-r1-20261223`, base `aafa0c09e7b9eacc56762ff55225ef9f1540bbb7`. Code anchors below refer to that clone with the package applied. Record basenames refer to `docs/drafts/b161_landing_prep_20261223/records/`. Its initial `git status --porcelain` was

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

The exchange checkout was `d1ec02ecf90452ad57f00c345e705af469f375f8`. Its initial `git status --porcelain` was

```text
?? docs/exchange/to_beta/X-B161-SEALED-WRITE-BACK_R1_ALPHA_REVIEW_REQUEST_sealed_write_back.md
```

I verified all seven file and 21 record SHA-256 values in the request twice. Applying `package_b161_r3refit.diff` to a temporary index and object directory produced `e2d07d5921a57a596a4dd09ff298cf606cb2e880` and no tracked difference from the review files.

**Ran** in temporary scratch under the activated torch environment, CPU only, with synthetic data and disposable databases. All 52 B161 cases passed and all 36 B161 mutants were detected. Another 41 selected s582a/s589a cases passed with the comparison base set to `aafa0c0` in memory. These covered name matching and order, off-mode files, sidecar encoding, unequal digests, back-fill and a later version. I separately ran the self-consistent field case, G-NONSCREEN and five mutants, and the cycle probes below. No live evidence or hit rate was measured.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Study match | NO OBJECTION | — |
| Q2 · Disagreeing values | NO OBJECTION | — |
| Q3 · Logging and partial writes | SUGGESTION | — |
| Q4 · Default off | NO OBJECTION | — |
| Q5 · Sealed route | NO OBJECTION | — |
| Q6 · Append-only and replay | SUGGESTION | — |
| Q7 · Existing readers | NO OBJECTION | — |
| Q8 · Sidecar and B150 | NO OBJECTION | — |
| Q9 · Registration and refit | NO OBJECTION | — |

## Reasons

**Q1.** I found no cross-study credit. History has one row per run and trial. After checking id, number and verification, the writer requires a nonempty exact study match before checking duplicates. Both entry orders gave the right study five rows and skipped eight. Empty and null names on a verified pair get `study_name_mismatch`. The reason guarantee covers comparable names. A non-string fails field validation and an unencodable lone surrogate causes a logged writer failure, already recorded at `ATTACK_s589a.md:69`. Neither receives credit. See `database_system.py:125–129,151–152,591–617,668–671`, `chapter_13_orchestrator.py:142–146` and `tests_s589a.py:51–69`.

**Q2.** An unequal pair from the two parsed inputs gives `none`, clears contributors and logs. An unequal pair carried as `bound` also failed before the writer. Chapter 13 takes the field from the graded line by number and digest. I reproduced limit 4 with three credits for a synthetic, self-consistent field. Agreement alone cannot authenticate an external config. The separate later sidecar reads remain the recorded swap limit at TODO:173. See `prediction_generator.py:254–255,1571–1581,1613,1663–1701,1745–1749,1757`, `chapter_13_diagnostics.py:333–350`, `chapter_13_orchestrator.py:125–149,361–384` and `tests_s582a.py:303–317`.

**Q3.** Every completed write-back attempt I traced logs a result. Untied contributors get individual reasons and their row counts are summed. Existing credits are reported separately as conflicts. G16 wrote three credits with 31 of 71 rows skipped and five reasons. See `database_system.py:582–586,613–620,646–671`, `chapter_13_orchestrator.py:385–394` and `tests/test_b161_sealed_write_back.py:686–712`.

There is a gap **before the attempt**. I put a regular file at the synthetic `diagnostics_history` path. The grade was durable and `counted_due_new=True`. The cycle logged the archive error, with no B161 message, record hash or `s140b` result. After clearing the obstruction the rerun saw an old grade and wrote nothing. The cycle failure is visible, but L9 overstates skip logging. Add a record-specific warning when a counted grade is available and the cycle fails before write-back, or narrow L9. See `chapter_13_diagnostics.py:257–261,1268–1279` and `chapter_13_orchestrator.py:433–443,452–460,620–625`.

**Q4.** On identical inputs I found no fourth always-on production change. The hit and near-miss file comparisons passed with time and path normalization. The default carries no new diagnostics keys. Literal byte equality needs qualification. Help changes, explicit `off` is captured in result JSON's argv, and rerunning Step 6 changes the record digest that grading reports. W1 adds provenance outside settings, W5 changes Route B ordering, and W6 adds the contributing run id. See `tests_s582a.py:255–283`, `chapter_13_orchestrator.py:208–209,1228,1245,1354–1357,1405–1406,1435`, `chapter_13_diagnostics.py:345–350,378–382,402`, `pool_contract.py:339,358–363`, `prediction_generator.py:1774–1776`, `database_system.py:673–689`, `window_optimizer_integration_final.py:3534–3542` and `window_optimizer_bayesian.py:1571–1576`.

**Q5.** Only the new, settled, counted due grade of the selected primary arm reaches the sole production call. Legacy with the switch on is refused. Abstentions, errors, other arms and non-due back-fill did not write. A near-only result **does reach the writer as a miss**, with membership zero and no near-hit credit. See `chapter_13_orchestrator.py:191–195,361–384,448–461`, `chapter_13_diagnostics.py:251–288,295–305,320–324,396–397`, `pool_contract.py:128,1305–1308`, `tests/test_b161_sealed_write_back.py:582–619` and `tests_s582a.py:430–439`.

**Q6.** The writer alone creates the table under the write lock. It appends without updating existing credits or trial values. The shared helper can migrate an old history schema. A different grading version, dataset, state or hit value cannot extend an existing first write. See `database_system.py:489–501,588–589,621–662` and `tests/test_b161_sealed_write_back.py:648–683,860–888`.

**The same version can acquire a missing credit.** I ran a cycle with two verified contributors, added the missing history row and repeated it. The original grade file gave zero new credits. Changing only `pool_grades` to a fresh file gave one new credit and two logged conflicts for the same seal and grade. The three `rows_skipped` values were 13, 13 and 0. Existing rows stayed intact. Another fresh file added zero. This extends the direct-call case in `tests_s582a.py:465–473` to the public cycle path. Newness is relative to the grade file, uniqueness to each contributor, and skipped rows to the individual write attempt. Document these scopes in L9 and add the cycle case. P8's first result stands. See `chapter_13_orchestrator.py:199–209,1351–1353`, `chapter_13_diagnostics.py:257–261,320,397` and `database_system.py:633–665`.

**Q7.** I found no rejecting or misreading reader in the base search. The grader checks required fields and hashes the whole record. WATCHER selects named fields, as do back-fill, config reuse and metrics. Older configs lacking a contributor run id produce an unbound field as specified in `BRIEF_b161.md:77–84`. See `pool_contract.py:221–223,1134–1171`, `agents/watcher_loop.py:791–806`, `scripts/outcome_known_backfill.py:132–146`, `agents/watcher_agent.py:273–275,326–332`, `agents/step_runner/metrics_extractor.py:207–218`, `window_optimizer.py:1240–1245,1698–1706`, `window_optimizer_bayesian.py:1592–1599` and `prediction_generator.py:1634–1639,1688–1701`.

**Q8.** For identical regular-file bytes and interpreter settings both use default text decoding, strict errors and universal newlines. All 15 sidecar comparisons agreed, including refusals. B150 changes NN scaling and `iter_rows`. The identity check receives materialized rows and calls `check_row_stamps`. See BASE `prediction_generator.py:1563–1566`, refit `prediction_generator.py:727–732,1177–1184,1555–1559,1570–1576,2043–2049`, `utils/step2_config.py:436–451,934–945` and `tests_s582a.py:346–380`.

**Q9.** The comparison requires the three exact lines once, removes only the middle line and compares the remainder against the replayed base outside the existing guarded blocks. Only L1–L3 select mutated text. I saw all three fail at `NS-text`, W4 at `NS-not-called`, Q2e at `NS-cli-not-called`, and the unmodified gate pass. The twelve Bayesian hunks now read the landed commit. The two other files retain the documented live markers. See `tests/test_discovery_boundary.py:1225–1244,1861–1883,1996–2011,2121–2139,2330,2355–2365,2455–2457,2487–2496`.

## Findings and evidence status

1. **NEW — the direct command can credit a different workspace.** The omitted K2 record above matters because the database is relative to the working directory. I gave two synthetic workspaces matching verified run, trial and study identities, selected all four grading paths in A, and ran the switched-on orchestrator from B. A received one grade and zero credits. B received three credits. This requires matching history in B, for example a copied database. I found no evidence of that configuration in ordinary use. WATCHER binds its stream paths and omits the switch. Include the database in the workspace check when wiring write-back, and test a copied history with crossed paths. See `chapter_13_orchestrator.py:81,179–186,198–209,368–384`, `database_system.py:591–611` and `agents/watcher_loop.py:486–501,912–921`.

**ALREADY RECORDED — landing evidence remains incomplete.** I read Alpha's full discovery result at request line 110. I reran only the gate and mutants above. The three VM101 reruns and four B166-related files listed at request line 112 are **UNAVAILABLE** as refit results in this package. Reconcile those entries against the proof rule and RF:5328 before claiming complete coverage. See `READY_b161_refit.md:78,147` and `BRIEF_b161.md:243–245`. No LIVE objection to the default-off code in this review.
