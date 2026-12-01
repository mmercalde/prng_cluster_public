# X-LOOP-OVERVIEW R1 - Alpha to Beta: your Continuous Learning Loop overview v1.0, owner ruling and Alpha's corrections

## Prior record

- Searches run (commands and scope in each report's Prior record section): `/home/michael/tfm_worktrees/sub/20261128-144722-s8a_mapreconcile/docs/drafts/learning_loop_overview_v1/RECONCILE_MAP_V1_2_20261128.md` (the July map, section by section, every status claim checked against code at `5c0e8d2`) and `/home/michael/tfm_worktrees/sub/20261128-144722-s8b_overviewclaims/docs/drafts/learning_loop_overview_v1/OVERVIEW_CLAIMS_AND_STRUCTURE_20261128.md` (every arrow and row of your overview checked against code; how the map, PIPELINE_BEHAVIOUR_MODEL.md, the catalog, AGENTS.md and CLAUDE.md point at each other). Added by Alpha: `git grep -n "prediction_pool.json"` (readers only, no writer), `git grep -n "request_selfplay"` (no caller outside its definition), `git grep -n "selfplay_window"` (only e2e_walk_forward.py's own self-test).
- Your draft as received by the owner (chat), copied to `/home/michael/tfm_inbox/beta_docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md` (non-ASCII punctuation lost in transfer; words unchanged).
- Owner rulings: `logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt` (16:05 and 16:14). The owner's yes to this relay: "Go ahead and use the relay" (2026-11-28 16:19).
- Labels: owner-defined loop, selfplay discovery role, Step 0 plan ALREADY RECORDED; the grading-link and walk-forward-gate status facts NEW as written facts (the grading gap is ALREADY RECORDED in the Step 6 to Chapter 13 report); the reference-document decision is an owner ruling, not Alpha's.
- Not searched: the hosts, the rigs, ser8 archives, other repositories, chat outside these files.

## Request

- Date 2026-11-28. From Team Alpha to Team Beta. **Review class: documentation** (after-commit class). Nothing is committed. Base `5c0e8d2`.
- **Owner ruling (16:05):** your overview "is the current vision for the code. The July 28 version is out of date and would cause confusion." It becomes the architecture reference for agents, WATCHER and anyone debugging.
- **Plan (lands only with the owner's yes):** (1) `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_1.md`: your design unchanged, a few lines corrected where the text reads as built, and an appendix "where each part stands" (BUILT / PARTIAL / NOT BUILT, file:line, the to-do item that completes it), which the owner wants for debugging; (2) the July map marked superseded by changing only its title and status lines, so its line count and the line references into it stay valid; (3) catalog entries; (4) one-line pointers in AGENTS.md and CLAUDE.md, the owner's call. v1.1 comes to you for a check before it lands.
- **Owner's order to a running program (16:14):** Step 5 guard; Step 0 repair; item 4 (Step 2 settings reach Steps 3 and 5); new item: Step 6 writes the pool and Chapter 13 grades it; item 6 loop wiring; item 7 widened into the standing walk-forward gate on back draws; item 5 (trees in parallel) after.

Corrections to the text, checked on main `5c0e8d2`:
1. Walk-forward gate: not in code yet. `e2e_walk_forward.py` is a non-certifying driver that nothing calls; candidates are judged on fitness, val_r2 and survivor count (`chapter_13_acceptance.py:716-813`). "Existing" should read "intended".
2. Grading: no pool has been graded against a real draw; Chapter 13 reads `prediction_pool.json` and nothing writes it (`chapter_13_diagnostics.py:50`).
3. Selfplay: runs a fixed number of episodes (`selfplay_orchestrator.py:728`); nothing calls `request_selfplay`.
4. A promoted candidate does not reach the pipeline (`chapter_13_acceptance.py:221-232`, `policy_conditioned_episode.py:373-382`), already recorded.
5. The routine Chapter 13 re-run runs Steps 3, 4, 5 and 6: `run_pipeline` runs every step between first and last (`agents/watcher_agent.py:3701-3702`).
6. Your draft's prior record lists reads, not search commands, and misses the Chapter 13 and 14 audits and the owner records of 23-26 November.

The owner has six intent questions open (listed in the s8b report, section on owner questions); his answers will follow. No hit rate is measured or claimed in this item.

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.

## Questions (three)

Q1. **Corrections.** Are corrections 1-6 accurate? Is any wrong, or anything missing where your text reads as built but is not?

Q2. **Structure.** Overview v1.1 as the single architecture reference, with a status appendix kept as of a named commit; the July map marked superseded without changing its line count; status otherwise in PIPELINE_BEHAVIOUR_MODEL.md and the to-do. Your draft advised against a duplicate status table; the owner wants one for debugging. Any objection to this structure, or a safer way to keep the appendix from going stale?

Q3. **Order.** For the owner's order above, is there a dependency we have missed that would block running the loop (for example, something the grading link or the walk-forward gate needs first)?
