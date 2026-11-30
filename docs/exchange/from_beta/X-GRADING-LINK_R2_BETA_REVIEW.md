# X-GRADING-LINK R2 · Team Beta pre-commit review

## Prior record

- I searched `CLAUDE.md`, `docs/` and the local owner records with `rg -ni` for grading link, sealed pool, durable seal, torn tail, primary arm, outcome-known, fresh-copy proof, 4c, training input, same-count replacements, and diagnostics concurrency. I read R1, the Fix 4–6 READY notes, the attack notes relevant to these questions, and the outcome-known plan. `candidate/` below refers to `/home/michael/tfm_worktrees/sub/20261129-210253-s17c_gradefix6/`.
- **ALREADY RECORDED** · WP-2 and WP-3, Stage A §8.2 and Option B, the owner’s release and first-seal rulings, the November 24 amendment, the Step 5 default-on ruling, and the 4c timing. See Finding 1 for governing references missing from the inventory. The receipt retry, artifact rereads, legacy skip output, and approval behavior below are recorded limits that I rechecked.
- **NEW** · Independent CPU gate results and scratch reproductions on the exact Fix 6 overlay. **CHANGES A RULING** · None.
- Search scope excluded the rigs, Proxmox, ser8 archives, private remotes, external project records, and live run state.

2026-11-30 PST · Main and candidate base read at `12751d0783cbaa8593805d7cd350666cace34c17`. All eleven code and test hashes and the READY hash matched at intake and recheck. The request hash also matched on recheck.

`git status --porcelain` at intake

```text
?? docs/exchange/from_beta/X-GRADING-LINK_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md
?? docs/exchange/to_beta/X-GRADING-LINK_R1_ALPHA_REVIEW_REQUEST_code.md
?? docs/exchange/to_beta/X-GRADING-LINK_R2_ALPHA_REVIEW_REQUEST_code.md
?? docs/exchange/to_beta/X-LOOP-OVERVIEW_R1_ALPHA_REVIEW_REQUEST_reference_doc.md
?? docs/exchange/to_beta/X-NN-CARD-PACK_R1_ALPHA_REVIEW_REQUEST_nn_card_packing.md
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 | NO OBJECTION | — |
| Q2 | SUGGESTION | — |
| Q3 | NO OBJECTION | — |
| Q4 | NEEDS EVIDENCE | — |
| Q5 | NO OBJECTION | — |

## Findings

1. **Governing references omitted from the prior record · ALREADY RECORDED.** Q1 uses the immutable publication filename and manifest timestamp, including versions retained across correction lineages. Add the schema sections that define them. Q3’s timing is backed by Michael’s November 29 ruling, which also fixes the placement of the first Step 2 off-versus-on acceptance case. Q4’s inventory names the proof as pending. Include the lead’s fresh-copy proof rule and the grading-specific sequence that places it before landing. `docs/DATASET_PUBLICATION_SCHEMA_v1.md:39–82,93–109`, `candidate/pool_contract.py:631–653,685–716`, `logs/e2e_session/OWNER_RULING_item4c_and_offon_20261129.txt:1–2`, `CLAUDE.md:348–355`, `docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md:172–178`, `docs/TODO_CONSOLIDATED.md:39–42`.

## Answers

### Q1 · Count eligibility and idempotence

The R1 LIVE objection is closed for the failure modes named in Q1. G47–G49 refused delayed and known-too-late seals and counted the valid earlier seal. The comparison uses the later of the generation timestamp and the post-fsync receipt timestamp, and requires it to precede the publication and first-known cutoffs. G50, G57 and G60 passed the torn ledger, receipt and grade cases. G51 yielded one persisted counted row and one new counted event across the two callers using the same paths. G52 counted only the selected arm in the primary summary, with zero primary observations when the two-arm fixture omitted that selection. A counted run still declares the primary arm in advance under WP-3. `candidate/pool_contract.py:381–412,882–928,1005–1046,1205–1256`, `candidate/chapter_13_diagnostics.py:228–251,293–302`, `candidate/tests/test_grading_link.py:2284–2375,2379–2451,2517–2609`, `docs/PROPOSAL_FINDINGS_20261113_RESOLUTION_v1_1.md:78–86`.

**Recorded retry limit, now measured.** In the G50C shape I ran diagnostics after the torn receipt and again after a valid retry on the same grading version. The primary summary showed one counted miss. The due grade still showed `ERROR_SEAL_UNPROVEN` from the earlier line and `counted_due_new=False`, so that cycle would skip triggers. The grade key suppresses the same-version update to the earlier line, and diagnostics selects the lowest remaining line. This affects the due report and trigger delivery. The measured counted numerator and denominator remained correct. G49 also needs a new grading version to retry a missing outcome-known entry. `ATTACK3_GRADING_20261129.md:121–133` in the s11j attack worktree, `candidate/pool_contract.py:1058–1065,1240–1247`, `candidate/chapter_13_diagnostics.py:237–251,299–302`, `candidate/chapter_13_orchestrator.py:409–420`, `candidate/tests/test_grading_link.py:2343–2365,2432–2448`.

### Q2 · Legacy parity

Record the additive change in the Step 6 **signal-gate skip payload** as well as in the Step 5 sidecar. G17–G19, G46 and G61 passed. G19 gives both Step 6 executions the same fixture sidecar. In a separate run, I generated degenerate sidecars with real Step 5, once with the new default and once with `off`. Both legacy Step 6 calls exited `3` with `PREDICTION_SKIPPED`. Only the default-on case carried `data_context.training_input` in the canonical skip payload. This confirms the recorded T-c observation and leaves the tested exit and skip behavior intact. State the exception in the parity record and carry the owner’s default-on ruling into a tracked record as planned. `candidate/tests/test_grading_link.py:1631–1652,3230–3279`, `candidate/meta_prediction_optimizer_anti_overfit.py:3195–3205,3596–3600`, `candidate/prediction_generator.py:346–369,665–673,1062–1069`, `ATTACK_GRADING_FIX6_20261130.md:220–222` in the s17d attack worktree, `CLAUDE.md:147`.

### Q3 · W2 input binding

The binding is sufficient for this commit’s scope with counted activation deferred. G54, G58, G59 and G62 passed. Stable inputs are checked for the Step 2 config digest, scored bytes and row count under the new default, and the declared label end. The older-sidecar and explicit-off fallback still permits a same-count file and labels the seal `survivor_count_only`. Counted W2 evidence needs the stronger binding and proof of the actual histories and cutoff. The grader’s shape check does not enforce the W2 binding field. Item 4c remains due before the first counted `--step2-apply on` run. `candidate/prediction_generator.py:1118–1171,1174–1238`, `candidate/pool_contract.py:121–122,760–808`, `candidate/tests/test_grading_link.py:3283–3335`, `docs/TODO_CONSOLIDATED.md:39`, `logs/e2e_session/OWNER_RULING_item4c_and_offon_20261129.txt:1`.

**Recorded reread limit, now measured.** With 41 rows and 3,731 changed feature values, the stable foreign file was refused. When my scratch fixture replaced it just after the real Step 6 loader returned, Step 6 exited zero and wrote one non-abstaining seal carrying the replacement file’s matching digest while voting with the earlier rows. Fix-5 T2/T4 and attack-3 N8 already cover the corresponding scored-file and sidecar rereads. Before counted W2 use, demonstrate that Step 5, Step 6 and the seal all use the same frozen artifacts, or enforce identity on the bytes actually loaded. The overlap needed for this probe was injected. Its effect on held-out hit rate is unknown. `candidate/prediction_generator.py:1093–1115,1131–1149,1199–1207,1284–1292,1491–1501,1547–1571`, `candidate/meta_prediction_optimizer_anti_overfit.py:1610–1614,3596–3600`, `ATTACK_GRADING_FIX5_20261129.md:188–192` in the s17b attack worktree, `ATTACK3_GRADING_20261129.md:139–140` in the s11j attack worktree.

### Q4 · Landing proof and counted activation

The completed **lead A/B fresh-copy proof is UNAVAILABLE**. Close that evidence before landing on the actual base, with the reviewed digests and comparable baseline results where the suites apply. Alpha’s per-suite clones and pristine controls provide candidate evidence. The recorded total is 45 of 46 green, with the same 12 root prediction-generator failures in candidate and pristine logs. Selfplay’s SIGINT-restored run is green. Carry both qualifications into the lead proof. If 4c changes the base first, use that base for the proof. I have no remaining LIVE code objection to committing this inactive verifier. `CLAUDE.md:348–355`, `docs/TODO_CONSOLIDATED.md:39–40`, `candidate/docs/drafts/grading_v1/READY_GRADING_FIX6_20261129.md:222–242,291–325`.

The outcome-known writer and grade-before-release integration are needed before live counted use. A due seal that otherwise qualifies remains `ERROR_SEAL_UNPROVEN` without a usable known-time entry. Demonstrate durable intake evidence and the same frozen seal set through grading and release on the staged target. Reconcile the owner-declared target list and primary arm with one grade disposition per target, count the unavailable states, and compare `Σ membership_hit` with `Σ(k_distinct/1000)` over the same eligible unseen draws. The recorded trigger restriction also matters if the counted route uses the orchestrator. My synthetic first miss reached `pending_approval` with one stubbed `hit_rate_collapse` approval request. Audit-only is the governing rule and the current code still reaches the approval call. Standalone diagnostics can grade independently of that path. S140b was skipped throughout the sealed consumer gate, and G56 passed the fresh miss and restart cases. `candidate/pool_contract.py:898–917,1268–1279`, `candidate/chapter_13_diagnostics.py:214–227,1271–1300`, `candidate/chapter_13_orchestrator.py:328–340,409–424,500–506`, `candidate/chapter_13_triggers.py:268–276`, `candidate/tests/test_grading_link.py:2612–2645,2731–2760`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:15–26`, `docs/CHAPTER_13_AUDIT.md:188–192`, `logs/e2e_session/OWNER_RULING_next_work_20261126.txt:9–12`, `docs/TODO_CONSOLIDATED.md:39–47`.

### Q5 · X1 recovery

Accept the trade-off within the tested append crash model. The reader warns and preserves the bad suffix bytes, and repair appends markers naming the line and its digest. Unmarked bad JSON followed by a grade still raises. A whole grade missing its newline follows the separate G57 recovery path and retains its pin. G60 recovered all 266 first-close and 530 re-close byte-prefix states and refused both interior-corruption controls. `candidate/pool_contract.py:1084–1123,1130–1174,1248–1256`, `candidate/tests/test_grading_link.py:2763–2819,3148–3198`.

## Evidence run and read

I activated `~/venvs/torch` and ran the full grading-link gate suite on CPU in a scratch clone at the stated base with the eleven-file overlay. **62 passed, 0 failed.** An initial archive-based setup lacked the Git history required by the baseline tests. The complete rerun used a Git clone. I also ran the scratch probes for the scored-file replacement, the real Step 5 → legacy Step 6 skip payload, the torn-receipt retry and the counted-miss approval path. The approval call was stubbed. Logs are in `/tmp/beta-grading-r2.83SxUJ/` as `link-exact.log`, `extra.log` and `grade-probe.log`.

I read Alpha’s mutant, code-gate and broader suite results and the independent Fix 6 attack report. G30’s in-process parity ran locally. Its pinned CLI leg was **UNAVAILABLE** under `/tmp` by R21, and the separate code-gate suite’s own `/tmp` restriction also made a local rerun **UNAVAILABLE**. Live intake, release, GPU, and counted hit-rate evidence are **UNAVAILABLE**. The synthetic checks measure verifier behavior. `candidate/tests/test_grading_link.py:1134–1154`, `candidate/tests/test_grading_code_gates.py:572–580`, `candidate/docs/drafts/grading_v1/READY_GRADING_FIX6_20261129.md:244–325`.
