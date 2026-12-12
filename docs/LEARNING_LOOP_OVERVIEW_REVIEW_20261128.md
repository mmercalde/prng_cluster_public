# Alpha review of Beta's "TFM Continuous Learning Loop overview v1.0" (2026-11-28)

Team Alpha to the owner. Review only: nothing tracked was edited. Full reports on VM101 (untracked drafts):
- `~/tfm_worktrees/sub/*s8a_mapreconcile/docs/drafts/learning_loop_overview_v1/RECONCILE_MAP_V1_2_20261128.md`
- `~/tfm_worktrees/sub/*s8b_overviewclaims/docs/drafts/learning_loop_overview_v1/OVERVIEW_CLAIMS_AND_STRUCTURE_20261128.md`
All code checks were made by reading main at `5c0e8d2`; nothing was run.

## Owner ruling (2026-11-28 16:05)

"This is the current vision for the code. The July 28 version is out of date and would cause confusion."
Recorded on VM101: `logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt`.

## Structure, following the ruling

1. Beta's overview, with its status wording corrected, becomes **the** current architecture reference.
2. The July map (`docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md`) gets a "superseded, historical" note at the top that points to the overview. Its body is left as it is, because eight records and one owner ruling cite it by line number; its evidence sections (§4–§13) stay available as history. The catalog entry says the same.
3. Built-versus-intended status lives in one place only: `docs/PIPELINE_BEHAVIOUR_MODEL.md` and the to-do list. The overview states the design and links there for status.
4. One-line pointers to the overview go into `AGENTS.md` and `CLAUDE.md` (owner's files; drafts are in the s8b report).

## Wording the overview needs (it reads as if these already work)

- **The walk-forward gate does not exist in code.** `e2e_walk_forward.py` is a development driver that labels itself non-certifying, and nothing calls it. Selfplay candidates are judged on fitness, `val_r2` and survivor count, not hit rate (`chapter_13_acceptance.py:716-813`). "Existing" should read "intended".
- **No prediction pool has been graded against a real draw.** Chapter 13 reads `prediction_pool.json`, and no code writes it (`chapter_13_diagnostics.py:50`). This was already recorded.
- **Selfplay is not continuous.** It runs a fixed number of episodes, and nothing starts it on its own.
- **A promoted candidate never reaches the main pipeline.** This was already recorded.
- **The routine Chapter 13 path runs Steps 3, 4, 5 and 6, not 3, 5, 6.** `run_pipeline` runs every step between the first and the last (`agents/watcher_agent.py:3701-3702`).
- `chapter_13_orchestrator.py --approve` cannot run anything: it is built with `watcher_agent=None`.
- The draft's prior-record section lists reads but no search commands, so under `CLAUDE.md` it can't be accepted as written. It also missed the Chapter 13 and 14 audits and the owner records of 23–26 November.

## Questions for the owner (from the two reports)

1. Is the routine 3→5→6 path your design? Today it also runs Step 4.
2. Does Chapter 13 still decide promotion, given the 24 November contract amendment and your 23 November "not binding unless you say"?
3. Is Step 0 context meant to be "optional", as Beta's draft says?
4. Should the draft's "not a second learning system" close the open "alpha one" question?
5. Is the qualifier Beta added to "any window" yours?
6. Should the ML/NN → WATCHER proposal route be drawn, and is "adjust" part of Chapters 13–14?
