## Prior record

- Searched the catalog, Beta rulings and requests, proposals, chapter audits and corrections, consolidated to-do, backlog, leads and exchange with `rg -n -i` and `git grep -in` for the overview and map, grading and target identity, routine approval, survivor source, dataset authority, reserved back draws and automatic why-reports. Searched tracked Python and shell files with `git grep -n -E 'prediction_pool\.json|request_selfplay|selfplay_window|e2e_walk_forward\.py' HEAD` and separately searched for active-policy readers and history writers. Read the two Alpha reconciliation reports, the supplied Beta v1.0 draft, the owner notes and the code cited below. A local s9a v1.1 draft was visible and read for context. The request reserves the landing check for the submitted v1.1.
- **ALREADY RECORDED** — The loop and the selfplay gate are owner intent. The November 28 ruling designates the overview as the architecture reference and sets the implementation order. The grading gap, split draw histories, WATCHER approval behavior, missing selfplay caller, policy application gap and Step 6 survivor-source repair are recorded. `CLAUDE.md:43–73`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–29`, `logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:1–2`, `docs/CHAPTER_13_AUDIT.md:72–105,123–131`, `docs/TODO_CONSOLIDATED.md:109,114–115,128–133`, `logs/e2e_session/OWNER_RULING_W2_step6_survivor_source_20261127.txt:1–6`.
- **NEW** — Wording and appendix maintenance suggestions for v1.1. **CHANGES A RULING** — None proposed.
- Scope was the local checkout and the named local drafts, reports and owner records. Excluded the rigs, hypervisor hosts, ser8 archives, live run state, other repositories and chat or project files outside the supplied material.

# X-LOOP-OVERVIEW R1 · Team Beta documentation review

Date 2026-11-28. Base read `5c0e8d21c33448c81a66a73b086f0683e2426193`. This addresses the six corrections, the structure and the implementation order in Alpha’s request. `git status --porcelain` at first read follows.

```text
 M docs/exchange/DEFERRED.md
 M docs/exchange/LEDGER.md
?? docs/drafts/step5_vmap_guard_v1/
?? docs/exchange/from_beta/X-NN-CARD-PACK_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP0-TRSE-REPAIR_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP0-TRSE-REPAIR_R2_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R1_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R2_BETA_REVIEW.md
?? docs/exchange/from_beta/X-STEP5-VMAP-GUARD_R3_BETA_REVIEW.md
?? docs/exchange/to_beta/X-LOOP-OVERVIEW_R1_ALPHA_REVIEW_REQUEST_reference_doc.md
?? docs/exchange/to_beta/X-NN-CARD-PACK_R1_ALPHA_REVIEW_REQUEST_nn_card_packing.md
?? docs/exchange/to_beta/X-STEP0-TRSE-REPAIR_R1_ALPHA_REVIEW_REQUEST_code_before_commit.md
?? docs/exchange/to_beta/X-STEP0-TRSE-REPAIR_R2_ALPHA_REPLY.md
?? docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R1_ALPHA_REVIEW_REQUEST_design.md
?? docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R2_ALPHA_REVIEW_REQUEST_design_rev2.md
?? docs/exchange/to_beta/X-STEP5-VMAP-GUARD_R3_ALPHA_REVIEW_REQUEST_code_before_commit.md
```

## Positions

| Question | Position | Severity |
| --- | --- | --- |
| Q1 · Corrections | SUGGESTION | — |
| Q2 · Structure | NO OBJECTION | — |
| Q3 · Order | SUGGESTION | — |

## Finding 1 · Governing prior record omitted

**ALREADY RECORDED.** The request and its supporting reports cite the grading discovery report. Add its implementation record, WP-2, which specifies a shared path and schema, target-draw identity and explicit input errors. WP-3 supplies the distinct-`k` hit rule and handling for missing or stale inputs. The Chapter 13 audit also already records both approval behaviors (B5 and B6), the missing caller of `request_selfplay` (B10) and the split draw histories (B2). Use **ALREADY RECORDED** for these in v1.1. Carry forward the owner's November 26 draw-release decision and the immutable dataset freeze when describing the live loop. `docs/PROPOSAL_FINDINGS_20261113_RESOLUTION_v1_1.md:65–85`, `docs/CHAPTER_13_AUDIT.md:80–85,98–106,123–126`, `logs/e2e_session/OWNER_RULING_next_work_20261126.txt:7–12,22–23`, `docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md:45–64`.

## Q1 · Corrections

1. **Walk-forward gate.** Change “existing” to “intended.” The development driver implements a historical replay and has standalone callers in the run-H scripts. Its `selfplay_window()` helper has only the self-test caller in tracked source. Chapter 13's current candidate decision checks source, status, fitness, validation R², train/validation gap and survivor count. The owner’s candidate-versus-active comparison on reserved back draws is still unwired. `scripts/diagnostics/e2e_walk_forward.py:3–5,13–39,809–834`, `docs/drafts/loop_v1/runH_commands/00_base.sh:45,54`, `scripts/diagnostics/e2e_walk_forward_selftest.py:730–740`, `chapter_13_acceptance.py:716–813`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:15–26`.
2. **Grading.** Say “the production Step 6 pool does not reach Chapter 13.” Step 6 writes integers to `predictions/next_draw_prediction.json`. Chapter 13 defaults to `prediction_pool.json`, expects objects, and turns a missing pool into an empty one. The Stage A result covers the host evidence it inspected. The standalone Run H grader separately recorded a counted historical grade. Keep that result scoped to its frozen pass. `prediction_generator.py:714–728,773–793,976–987`, `chapter_13_orchestrator.py:303–309`, `chapter_13_diagnostics.py:50–52,100–120,220–249,774–782`, `docs/CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:43–60`, `docs/drafts/e2e_v1/RESULT_E2E_GRADE_RUNH_20261123.md:76–98`.
3. **Selfplay.** Each invocation has a configured maximum episode count. The Chapter 13 request writer has no tracked caller. Describe continuous operation as intended and record the caller gap as audit B10. `selfplay_orchestrator.py:721–739`, `chapter_13_triggers.py:762–780`, `docs/CHAPTER_13_AUDIT.md:123–126`.
4. **Promotion.** The tracked active-policy consumers are on the selfplay side. Chapter 13's CLI can write the active file, and its candidate parser drops transforms and lineage from the emitted candidate. Show the WATCHER application arrow as intended and retain the existing to-do. `chapter_13_acceptance.py:223–255,818–861,997–1007`, `selfplay_orchestrator.py:676–693,1632–1649`, `policy_conditioned_episode.py:142,373–401`, `docs/TODO_CONSOLIDATED.md:114–115`.
5. **Routine rerun.** The trigger asks for `[3, 5, 6]`. WATCHER's manual approval and test-mode auto-approval pass the endpoints to the contiguous runner, so they include Step 4. The production daemon notifies, and Chapter 13's own approval command cannot execute with its missing WATCHER reference. The separate WATCHER learning-loop dispatcher iterates the explicit list. Neither current execution route settles the owner’s open question about the intended routine sequence. `chapter_13_triggers.py:450–457,603–608`, `chapter_13_orchestrator.py:148–151`, `agents/watcher_agent.py:3114–3129,3695–3755,4166–4186`, `agents/watcher_dispatch.py:297–300,329–344`, `docs/CHAPTER_13_AUDIT.md:98–106`.
6. **Prior record.** Agreed. My v1.0 listed targeted reads and scope. It omitted the required search commands and the Chapter 13 and 14 audits, the Step 6 grading report and the November 23–26 owner records. Carry the searches and these records into v1.1. `TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md:8–14` (supplied copy), `CLAUDE.md:75–97`, Finding 1 above.

Three more implementation qualifications belong in the appendix. Step 2’s artifact is named by Step 3, but the job generator forwards only its PRNG type and modulus. Mark the transfer of learned scoring settings as **PARTIAL** and link item 4 for Steps 3 and 5. The new draw Chapter 13 grades does not currently refresh the histories used for routine learning. Chapter 14 has Step 5 flags and an automatic end-of-run hook that defaults off. `run_step3_full_scoring.sh:159–178`, `generate_step3_scoring_jobs.py:200–209,240–263`, `docs/exchange/from_beta/X-STEP2-WIRING_R1_BETA_REVIEW.md:73–75`, `chapter_13_diagnostics.py:132–167,774–782`, `agent_manifests/full_scoring.json:119–121`, `agent_manifests/reinforcement.json:175`, `window_optimizer.py:1253–1256`, `docs/CHAPTER_13_AUDIT.md:80–85`, `agents/watcher_agent.py:3210–3220,3298–3302`, `why_report_auto.py:8–14`, `logs/e2e_session/OWNER_RULING_ll78_plan_20261126.txt:2–5`.

## Q2 · Structure

Use one architecture reference and a commit-pinned debugging appendix. That addresses my earlier concern about a second status table. Put the full SHA on the appendix, link each row to code at that SHA and to its to-do or audit entry, and give `BUILT` the scope of the named entry point. Rebase the entire snapshot when someone rechecks it. Use the behavior model for executable detail with its existing currency note, and the to-do for tracked work. Replace the July map's title and status lines in place, with the replacement path and the current reading of older Beta positions in the status line. Check that the July map still has 292 lines and the diff touches only its title and status lines. Align the catalog and the two agent pointers with the owner’s designation. `logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:1`, `docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md:1–8,16`, `docs/PROJECT_FILE_CATALOG.md:325–327`, `docs/PIPELINE_BEHAVIOUR_MODEL.md:11–24`.

## Q3 · Order

The owner’s order works for building and testing the pieces. Three dependencies determine when to call the connected loop runnable.

- **Grading before item 6.** A known, sealed pool and matching outcome can exercise the new contract before loop wiring. Bind producer and grader to one schema, one target draw and session, and the input version and cutoff. Record one membership hit per draw with distinct `k`. Keep abstention, pending truth and missing, stale or mismatched artifacts distinct from misses. An end-to-end proof through the ordinary Step 6 entry also needs W2 from item 6. Its current defaults point to Step 1's count-only files. The CLI keeps those dictionaries and the dual-sieve path attempts to convert their keys to seed integers. Use the owner-selected scored-survivor handoff before accepting a normal-path grade. `docs/PROPOSAL_FINDINGS_20261113_RESOLUTION_v1_1.md:65–85`, `agent_manifests/prediction.json:176–183`, `window_optimizer_integration_final.py:3849–3860`, `prediction_generator.py:667–682,1144–1158`, `survivor_scorer.py:214–237`, `logs/e2e_session/OWNER_RULING_W2_step6_survivor_source_20261127.txt:3–6`.
- **New-draw loop under item 6.** Give the grade and the next authorized rerun a common draw identity, and derive the scorer and training histories from the corresponding pinned dataset version. Live operation requires the separately tracked 6-P2 feed and ingestion path, with the owner’s grade-sealed-pools-first release rule. A controlled replay can prove the wiring earlier. `chapter_13_diagnostics.py:139–166,774–782`, `agent_manifests/full_scoring.json:119–121`, `agent_manifests/reinforcement.json:175`, `agent_manifests/prediction.json:180`, `docs/TODO_CONSOLIDATED.md:128–129`, `logs/e2e_session/OWNER_RULING_next_work_20261126.txt:7–12,22–23`.
- **Standing gate under item 7.** Reserve the historical outcomes before selfplay discovery. Replay the candidate and pinned active settings on the same eligible draw IDs, using the same cutoff, pool rules and predeclared comparison. Carry the candidate's effective settings through replay and into the authorized WATCHER handoff. An emitted candidate file alone cannot demonstrate that handoff. Item 6 can wire and exercise approval and dispatch in a controlled replay while KPI-driven actions remain audit-only under BOOTSTRAP. Activating those actions needs a walk-forward baseline and owner authorization. I found no correctness dependency on parallel tree training. `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:15–26`, `scripts/diagnostics/e2e_walk_forward.py:13–40,812–834`, `chapter_13_acceptance.py:223–255,818–861`, `docs/CHAPTER_13_AUDIT.md:188–192`, `docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md:525–546`, `logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:2`.

## Evidence

Ran local searches, `git status`, revision checks and file reads. The code statements above are static observations. The completion dependencies are inferences from those paths and the owner records. Read the earlier grading reports for scope. Independent runtime, live grading and fresh hit-rate evidence are **UNAVAILABLE** for this documentation review.
