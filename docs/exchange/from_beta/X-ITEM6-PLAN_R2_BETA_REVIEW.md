# X-ITEM6-PLAN · Round 2 · Team Beta plan review

- **Date** 2026-11-30 PST
- **Base read** `d1dfa3fac9b670df1b976cb0667efebbb6c8e1ae`
- **Plan reviewed** `docs/drafts/item6_v1/PLAN_ITEM6_v3_20261130.md` (PLAN3), SHA-256 `3cd7878223f7921813a46ca9ac193e8d297de6829b584917808c5e0e752957fc`, matching the request.

`git status --porcelain` at intake

```text
 M docs/exchange/LEDGER.md
?? docs/drafts/item6_v1/
?? docs/exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-ITEM6-PLAN_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md
?? docs/exchange/to_beta/X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md
?? docs/exchange/to_beta/X-ITEM6-PLAN_R1_ALPHA_REVIEW_REQUEST_plan.md
?? docs/exchange/to_beta/X-ITEM6-PLAN_R2_ALPHA_REVIEW_REQUEST_plan.md
?? docs/exchange/to_beta/X-LOOP-OVERVIEW_R1_ALPHA_REVIEW_REQUEST_reference_doc.md
?? docs/exchange/to_beta/X-NN-CARD-PACK_R1_ALPHA_REVIEW_REQUEST_nn_card_packing.md
```

## Prior record

- **Searches run.** Checked the R1 and R2 requests, R1 review and plan references. Searched `docs/` using `rg` across Beta positions, proposals, chapter audits, the consolidated TODO and exchanges for approval recovery, BOOTSTRAP request paths, seal receipts and multi-arm argv, Step 1 search and holdout rules, replay isolation and N1 retry and redaction. Read the matching governing sections, the owner notes on build order and N1, and `CLAUDE.md:43–73`.
- **ALREADY RECORDED.** R2 adds the publication schema and WP-2/WP-3 raised in R1. Lane 3 remains part of item 6 and has a separate plan. P2, P3 and P4 remain open statuses for counted use. The owner-amended Selfplay contract keeps promotion with historical walk-forward and human approval. `docs/DATASET_PUBLICATION_SCHEMA_v1.md:39–82,93–115`, `docs/PROPOSAL_FINDINGS_20261113_RESOLUTION_v1_1.md:65–85`, `docs/TODO_CONSOLIDATED.md:36,39–47,173`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:15–26`, `PLAN3:490–524`.
- **NEW.** The gaps below concern PLAN3’s recovery rules, argument routing, replay proof and use of existing WATCHER paths. **CHANGES A RULING** None. Michael decides the open owner questions.
- **Scope.** Read the local checkout and the named 4c and K1+K2+K5 landing-copy excerpts. Outside scope were live run state, rigs, other hosts, private repositories and SER8 archives.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Approval and restart | OBJECTION | LIVE — Restart can accept a partial seal or resume while a child of the interrupted approval is still running. |
| Q2 · Identity | OBJECTION | LIVE — The required two-arm replay fails at the real Step 6 parser with the planned manifest wiring. |
| Q3 · BOOTSTRAP | OBJECTION | LIVE — A counted miss still creates an actionable request that can survive an interruption before the move. |
| Q4 · Gates | OBJECTION | LIVE — The CPU replay can reach fleet preflight or stop before the WATCHER branch the gate claims to exercise. |
| Q5 · N1 | SUGGESTION | — |
| Q6 · Histories | NO OBJECTION | — |

## Finding 1 · Governing material omitted from the prior record

**ALREADY RECORDED.** PLAN3’s S12 found the Step 1 search proposal for a checkpoint reference. Its §2.4 also directly governs the regime route in L09 and L28. WATCHER continues the operator-opened search, and the pinned dataset and effective configuration must agree with that search. Make this a fixture precondition for the successful regime leg. Cover an open search on the wrong version alongside the missing-search case. The owner’s architecture ruling also names the current overview directly, including the routine Steps 3, 5 and 6 and regime-renewal paths that inform owner Q1 and Q2. `PLAN3:152,437,457,531–536`, `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:203–220`, `agents/watcher_agent.py:2401–2429,2446–2473`, `logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:1–3`, `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md:102–110`.

## Answers

### Q1 · Approval and restart

The separate approval route, digest binding and same-draw wait address the corresponding R1 concerns. Make the durable decision the reference for the approved step list and request digest. Define what a fresh process does after a successful `c13_result.json` and before `DECIDED`, after `pending.json` and before `WAITING_APPROVAL`, after `REJECTED` and before its `[6]` fallback, and after terminal `approval.json` and before the terminal cycle update. Preflight must reconcile stale `RUNNING` and terminal approval records before refusing a waiting cycle. Give loop, approve and reject one exclusive claim on the workspace so two invocations cannot both pass the check. A dead approval PID alone cannot establish that its child has stopped. WATCHER starts children in a separate session. Gate recovery with a child still alive after its parent is killed. `PLAN3:162–183,239–280,459–460,469`, `agents/watcher_agent.py:3080–3094,3123–3136`.

Classify recovery by **receipt-backed records** for this cycle’s producer version, target and each configured arm. The ledger is fsynced before the receipts are written. The scratch probe produced two complete ledger rows and only one receipt. L31 needs a cut before the receipts and a cut with only some receipts present. Stop and record the partial case unless a retry can preserve the first durable record per arm. Keep the abstention status and receipt refs when recovering a completed abstained seal. If Michael takes the proposed `APPROVAL_STALE` route, specify the next cycle’s expected missing seal and how it can advance without a seal reference. The current rule derives that reference from a completed prior cycle. `PLAN3:148,192–207,255–280,460,545–553`, `pool_contract.py:365–368,381–413,985–993,1005–1016`.

### Q2 · Identity

Deriving the arm, freezing the one-read snapshot and requiring a same-lineage successor address the R1 design concern. The normal WATCHER encoder still puts `str(value)` into one argument. The Step 6 parser expects one integer per token for `--seal-k`. The scratch probe used those exact source fragments. Both `[20, 50]` and `"20 50"` were rejected as one token. `--seal-k 20 50` parsed. Specify loop-scoped list encoding and validate effective `seal_k` for uniqueness and range as well as primary membership before grading. Run L17 through the actual launcher with a `pool_size` that supports both arms. `PLAN3:147,374–384,445,461`, `agents/watcher_agent.py:2192–2201,2601–2617`, `prediction_generator.py:1388–1390,1473–1478`.

Check the primary **due** grade against the recorded seal reference, including ledger line, record digest, due target and grading version. Chapter 13 chooses the earliest non-superseded due line for its decision. The existence of a matching newly appended line does not by itself identify that selection. L33 should include a matching line alongside a different selected line. Specify allowed `no_counted_grade` cases, including genesis and a correctly bound abstention, and retain the actual error state and reason for L24. Chapter 13 uses the same outcome string for errors, missing grades and abstentions. The replay successor rule is sufficient for v1 with Michael’s Q10 decision. The K3 release link remains an interface for its own review. `PLAN3:173–178,192–223,453,462–464`, `chapter_13_diagnostics.py:237–251,275–302`, `chapter_13_orchestrator.py:407–419`, `pool_contract.py:738–751`.

### Q3 · BOOTSTRAP

The bound replay fixture addresses the approval exercise. A post-return move of `pending_approval.json` leaves P2 reachable in this loop. The default trigger path writes a `pending` file while the child is still running, and bare `--approve` consumes it directly. An interruption before the move leaves it available and causes the next loop start to refuse it. The LLM escalation path can also write a request and return `escalated`, which §3.5 does not handle. Use a replay audit mode at request creation or route Chapter 13’s output to a location that approval readers cannot consume from the first write. Pin the replay’s LLM behavior so L36 exercises the named trigger path. Gate L36 at creation and after an interruption, with the audit evidence retained and the fixture as the sole approval source. That permits the general P2 fix to stay separate. `PLAN3:162–179,225–237,448–449,465–466,495–498`, `chapter_13_triggers.py:431–446`, `chapter_13_orchestrator.py:438–506,1105–1116,1153–1157`, `agents/watcher_agent.py:3794–3814,4312–4345`.

### Q4 · Gates

Yes to the BASE6 control plus reached-mutant rule. L25 covers the intended surface for L07, L12 and L22 if their fixtures reach the real dispatch and record the child’s argv or status. L25 lists L08 instead of L09. Put the L09 regime and L28 forced-refresh legs through the normal entry too. Use an offline execution set or replace the fleet transport in the replay harness. WATCHER runs P0.5 fleet verification before spawning a child, so replacing child scripts alone does not isolate that path. Show that L09 reaches Step 1’s actual search selection for both its successful and refusal legs. For L28, a stub shows forced dispatch and a handoff from its new context. Any claim that Step 0 itself recomputed requires the actual Step 0 path. Use the real Step 6 parser in L17 and a receipt-backed abstention in L27. `PLAN3:409–423,435–457`, `agents/watcher_agent.py:2157–2172,2263–2344,2401–2429,2601–2667`, `prediction_generator.py:1583–1608`.

### Q5 · N1

Yes. Building rows after the final filter and committing the launch disposition when the `Popen` driven by `run_step` returns fits the owner’s placement. Spell out that launch confirms only the effective changes, including a deliberately suppressed flag. Filtered offers remain unapplied after a successful spawn. Extend N04 to an outcome sentinel that fits an allowlisted numeric type and range, carried in an unapplied offer, and exercise `manifest_default` too. The distinction is the value’s provenance. A legitimate setting can have the same number as a draw. `PLAN3:320–348,476–485`, `agents/watcher_agent.py:2192–2201,2601–2617,2965–2999,3080–3094`, `logs/e2e_session/OWNER_RULING_watcher_applied_record_20261130.txt:1`.

The locked missing-ID append addresses the R1 duplicate mechanism. Carry the original batch IDs across retry, including loss of the acknowledgement, and distinguish that retry from a new child launch. For N05/N12 require identical references for already complete rows, usable records for every offer in the resubmitted batch and counted torn lines where applicable. The implementation and gates are still to be verified. `PLAN3:349–361,479–486`.

### Q6 · Histories

Yes. Reuse Step 1’s split on the pinned rows in publication order through D. Step 3 takes both files and Step 5 takes the training file. In L39, independently assert the expected split and cutoff from the fixture, then assert the paths and bytes the children receive, including expiry of the prior version and exclusion of D+1. `pinned` is the mode that exercises B2. `step1` can serve as the dispatch demonstration if Michael chooses it first. Record the survivor generation alongside the histories so the replay can show which sieve window those labels evaluate. The worker derives its holdout offset from the training length, so a shifted split or a reused sieve window needs that provenance. Any effect on unseen-draw hit rate is for item 7’s walk-forward comparison. `PLAN3:282–295,468,548–550`, `window_optimizer.py:710–718,1261–1278`, `agent_manifests/full_scoring.json:117–127`, `agent_manifests/reinforcement.json:173–179`, `full_scoring_worker.py:281–311`.

## Additional findings

2. **NEW · The workspace marker leaves the progress file shared.** WATCHER writes `/tmp/cluster_progress.json` during streaming, outside the checkout paths L29 hashes. Give the replay its own progress path and include the normal path in the isolation assertion. `PLAN3:363–370,458`, `agents/watcher_agent.py:3116–3117,3178–3197`.
3. **NEW · A fresh workspace needs an initial training checkpoint.** The first cycle expects `no_counted_grade` and selects `[6]`. The checkpoint is written only after Step 5, and §3.9 refuses scored Step 6 when it is absent. Define how the ordinary replay setup creates or imports a verified initial checkpoint together with its scored file, sidecar and model. Make the fixture use that same setup and cover a missing checkpoint explicitly. `PLAN3:176–183,192–197,297–305,363–370,438,450`.

## Evidence

Ran read-only searches, line-numbered source reads, Git status and plan hash checks. With `~/venvs/torch` active, ran two synthetic probes using the landed argument encoder and parser fragments and the landed receipt writer. The receipt probe used a temporary directory under `/tmp`. No WATCHER, Step 6, Chapter 13, worker or pipeline process was launched. Item 6 gates and end-to-end behavior are **UNAVAILABLE** at this plan round. BASE6 is unlanded. Hit rate against `k/1000` on draws the sieve never saw is **UNAVAILABLE** here.
