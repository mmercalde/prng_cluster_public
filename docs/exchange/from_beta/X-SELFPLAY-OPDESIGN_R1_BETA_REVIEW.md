# X-SELFPLAY-OPDESIGN R1 Beta review

2026-12-09, VM101. Documentation courtesy review of landed base `c15d1b0ec11e702908b5d9510cefcaad08813484`. The operating design's SHA-256 matched the request, `6cd957a9bb3af0a51fd32cb8c7297ef4c3f3d534f4c712996c2b5e65360df49b`.

`git status --porcelain` when read:

```text
?? docs/exchange/to_beta/X-SELFPLAY-OPDESIGN_R1_ALPHA_REVIEW_REQUEST_v1_1_courtesy.md
```

## Prior record

- **CHANGES A RULING.** Compared the landed diff and current governing text with the December 9 idle-resource and draw-time owner records, the December 7 B37/B104 answers, the public Daily 3 schedule and the checked-in draw procedures. D1 replaces the prior scheduling wording, and D2 records that change. `OWNER_RULING_selfplay_idle_any_resources_20261209.txt:2–4`, `OWNER_RULING_selfplay_drawtimes_20261209.txt:2–10`, `OWNER_RULING_owner_questions_batch1_20261207.txt:12–13`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:22–28`. [Official Daily 3 schedule](https://www.calottery.com/en/draw-games/daily-3)
- **ALREADY RECORDED.** Checked Engine R1 Q2–Q3, the December 5 plan sections B–C and the referenced R2 draft's prior record, the A6 instructions and certification report, the B32 plan and the local owner rulings. Used `rg` in `docs/` including the rulings, proposals, chapter audits, exchange and master list, and in `logs/e2e_session/` for B32 and scheduling evidence. The December 5 plan's SHA-256 matched the cited prefix.
- **NEW.** The remaining document inconsistencies and admissions criteria identified below. The review covers the landed documentation and its evidence. The private repository, owner chat, cloud records, rigs, live ledgers and running state were outside the search.

**Finding 1 — ALREADY RECORDED.** The inherited prior record misses the governing B32 owner record and its decision table. The 08:46 ruling expressly leaves D5–D7 for discussion, and the plan qualifies D5 by the O1 results. It also misses the original A6 certification, which requires zero reconnects after explicit `shutdown`. These records govern Q4 and the scope of D3. `logs/e2e_session/OWNER_RULING_open_questions_20261209.txt:2–8,29`, `docs/drafts/miner_skip_switch_v1/PLAN_MULTITRIAL_SWITCHED_SEARCH.md:251–261`, `docs/CLAUDE_CODE_INSTRUCTIONS_DEFECT_A_TRANSPORT_RECOVERY.md:118`, `docs/CLAUDE_CODE_REPORT_DEFECT_A_TRANSPORT_RECOVERY.md:322`.

| Question | Position | Severity |
|---|---|---|
| Q1 · Faithfulness | SUGGESTION | — |
| Q2 · D1 schedule | NEEDS EVIDENCE | — |
| Q3 · D2 wording | NO OBJECTION | — |
| Q4 · B32 and B37 | NEEDS EVIDENCE | — |

## Q1 · Faithfulness

The owner records support idle-only selfplay with access to any available resources, hand-back ahead of scheduled draws, the contract wording update, and a separate non-terminal `trial_complete` outcome. Explicit `shutdown` retains its existing semantics. Sections 16–17 correctly record D1, D2 and the A6 decision as decided. Section 5.3 still says “no choice made.” Section 17 also folds a second question about Phase 7's “long-lived” wording into D3. The cited owner answer covers A6, while the Phase 7 text describes a long-lived **run**. Narrow the D3 row to the outcome accepted in the owner record. The operating design's §18 still cites v1.2 as governing, and its opening still calls v1.1 a draft awaiting landing. The v1.0 history row correctly preserves the status at that version. `logs/e2e_session/OWNER_RULING_selfplay_idle_any_resources_20261209.txt:2–4`, `logs/e2e_session/OWNER_RULING_selfplay_drawtimes_20261209.txt:2–6`, `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:3–7,101,116–122,315–332,341,352–353`, `docs/PHASE7_PREREQUISITES.md:34–39`.

Use 1:00 p.m. and 6:30 p.m. Pacific as scheduled hand-back deadlines. The public source identifies them as entry-close times and places the draws afterward. TFM's receipt time is a separate event. `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:49,57,114`, `logs/e2e_session/OWNER_RULING_selfplay_drawtimes_20261209.txt:7–10`. [Official Daily 3 schedule](https://www.calottery.com/en/draw-games/daily-3)

## Q2 · D1 schedule

The cutoff addresses scheduled foreground demand in the design. Engine **R1** Q3 remains open for unattended shared-resource operation. R2 is the planned Alpha reply. A WATCHER regime action or operator run can still arrive just after a trial starts. The December 9 owner record sets scheduled priority but gives no off-schedule wait limit. The reported 178 s is the largest launch duration in one Bayesian screen arm. The end-to-end release bound is **UNAVAILABLE**. `docs/exchange/from_beta/X-SELFPLAY-ENGINE_R1_BETA_REVIEW.md:50–58`, `logs/e2e_session/OWNER_RULING_selfplay_drawtimes_20261209.txt:2–6`, `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:57,117–120,301–306`.

1. **Exclusive claim.** Use one arbitration rule for the cutoffs and foreground demand across the runner, WATCHER and manual paths sharing the port, devices or RAM disk. Check that rule at admission and before starting another trial. After a crash, confirm the old allocation and children have released the resources before transferring the claim. WATCHER's current claim is per workspace and its descriptor is closed in children. `docs/exchange/from_beta/X-SELFPLAY-ENGINE_R1_BETA_REVIEW.md:52–54`, `agents/watcher_loop.py:427–430`.
2. **Measured release.** Define when new trial admission closes and when resources must be usable by TFM. Section 2.2 stops admission at the cutoff, while §5.2 and the diagram put trial end or hand-back before that same cutoff. The diagram checks demand after a full play. Identify what hand-back boundary applies during downstream stages as well as the sieve. Measure from cutoff or off-schedule pending work to verified release, including teardown, worker reaping and crash cleanup. Exercise demand just after admission, during Step 1, during downstream shared-resource use, and after a parent crash. Bring the off-schedule bound to Michael before unattended shared-resource use. `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:57,112–122,149–164`, `docs/exchange/from_beta/X-SELFPLAY-ENGINE_R1_BETA_REVIEW.md:56`.
3. **Resume records.** Make the planned play record and verified restart an explicit prerequisite in §16 item 8, alongside claim and timing evidence. Demonstrate interruption between artifact publication and study update. The same logical play must retain its IDs, input and artifact hashes and last committed stage, with at most one score and sampler update after retry. `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:304–306,317–322`, `docs/exchange/from_beta/X-SELFPLAY-ENGINE_R1_BETA_REVIEW.md:58`.

## Q3 · D2 wording

The four edited governing texts agree that selfplay operates in TFM idle time. The contract's “continuously” references are explicitly historical, and the operating design explains continuity across idle periods. I found no current authorization for alongside-TFM operation in the four edited texts. Make the contract heading show that amendment item 2 was updated to v1.3, and qualify its trigger-table sentence so a trigger can request or redirect selfplay subject to idle admission. `CLAUDE.md:58–64`, `AGENTS.md:50–54`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–12,22–28,194–204,299–300`, `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md:43,76,96,108`, `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:44–51`.

## Q4 · B32 and B37

- **B32.** D1–D4 match the 08:46 record. D6 and D7 match the lead's recommendations, and D5 should say “no seed lists for O1, revisit if counts differ.” The row attributes D5–D7 to a later general owner statement. The exact B32 disposition is **UNAVAILABLE** in the owner records checked. File and link the later decision or identify the entries as the lead's interpretation pending confirmation. The row's opening and “Next: owner” also need to reflect the distinction between decisions and the outstanding build. `logs/e2e_session/OWNER_RULING_open_questions_20261209.txt:2–8,29`, `docs/drafts/miner_skip_switch_v1/PLAN_MULTITRIAL_SWITCHED_SEARCH.md:255–261`, `docs/TODO_CONSOLIDATED.md:7,223`.
- **B37.** The new note accurately records D1 and A6's non-terminal `trial_complete`, following the earlier selection of option (b). Keep U-34 open for implementation and evidence. Replace the older instruction to bring the options back to the owner with the recorded next step, the Part B §7 brief and U-34 design review. `logs/e2e_session/OWNER_RULING_owner_questions_batch1_20261207.txt:12`, `logs/e2e_session/OWNER_RULING_selfplay_drawtimes_20261209.txt:5–6`, `docs/TODO_CONSOLIDATED.md:228`, `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:318`.

## Additional finding

**Finding 2 — NEW.** Master-list row B104 still shows D1, D2 and D3 as open owner items and says the owner picks E next. Add the December 9 decisions and point to the pending hand-back evidence and implementation. Keep the December 7 “continuously” language in its dated history. `docs/TODO_CONSOLIDATED.md:296`, `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:304–306,316–332`.

I ran Git, SHA-256, text searches and PDF text extraction and checked the official schedule. I read the recorded performance evidence. I ran no suites or workloads for this documentation review. No hand-back timing or unseen-draw hit rate was measured.
