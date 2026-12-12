# TFM session handoff 2026-12-10, addendum 3 (LIVE; last updated 10:45 PST)

Adds to `claude/TFM_SESSION_HANDOFF_20261210_ADDENDUM_2.md`. Where they differ, this governs.

## 1. State at 10:45

- Main = `9d17f3a`, clean. Nothing GPU, no rig, no relay sent today.
- **Running (all Opus 5.5, `--route subscription`, worktrees under `~/.local/state/api-agents/worktrees/`; briefs and launch scripts in `~/tfm_worktrees/_briefs/20261210/`):**

| Agent | Worktree | Lane | Job | Report |
|---|---|---|---|---|
| s193b build | `20261210-100344-s193b` | Step 1 | B123 fix round 3 | `docs/drafts/step1_b123_20261210/READY_s193b.md` |
| s196a build | `20261210-103908-s196a` | Documents | Master list: track tag per open row, count table redrawn, B125 against B77, lead notes on B129, B130, item 7. No re-audit | `docs/drafts/todo_tags_20261210/READY_s196a.md` |
| s196b attack kind | `20261210-103910-s196b` | Console | O2 acceptance O2-A..O2-I on CPU; fixes nothing | `docs/drafts/console_o2_acceptance_20261210/ACCEPTANCE_s196b.md` |
| s197a attack | `20261210-104033-s197a` | WATCHER | Fourth attack on B109 (after fix round 3, s193a) | `docs/drafts/watcher_b109_20261210/ATTACK4_s197a.md` |

- **Also running:** the lead's B94 land-defaults proof (`/tmp/b94_proof_compare`, log `~/tfm_worktrees/_briefs/20261210/b94_land_defaults_compare.log`; 29 pass, 0 fail of 36 expected; its Step 5 children are slow, it is progressing).
- Check-in every 10 minutes in this chat (next 10:47).
- **Queued, not to be started:** the 300-draw gate retrain test and its card timing run (owner 10:18, 10:23).

## 2. Finished and read (board state `read`)

- **s193a, B109 fix round 3** (`20261210-100342-s193a`, `READY_s193a.md`, owner diff `watcher_agent_s193a.diff`, 498 lines added, sha256 `555b14a9...`). A pass counts only if Step 5 changed the sha256 of both the sidecar and the model it names. A hashed `window_started` note before Step 1; the next start judges an unjudged window or halts with a text. Low disk at a failing window halts with the CRITICAL text. Build file 119 of 119; switch off equals main in 40 cases; attack 3 down from 18 red to 10 (nine are breaks the brief left out). Still depends on B94's exit code 3. **Lead decision open:** after an ordinary stop between Steps 2 and 5, WATCHER halts once on the next start from Step 1; it could continue at Step 2 by itself (more code). Being attacked by s197a.
- **s194a, per-swap check design** (`20261210-102358-s194a`, `docs/drafts/per_swap_check_20261210/DESIGN_s194a.md`). Confirms no code compares a new model's hits with the live model's. Recommends: a file check needing no draws, then form A, then form B.
  - Form A needs two "twins" (new and current recipe, each trained without the last 300 draws), because the current model was trained on nearly all of those draws. The split point stays fixed, or labels would reach into gate slice B.
  - Form B keeps one "anchor" model, not one per swap, because swaps may come every 4-10 draws and a verdict takes hundreds.
  - At 300 draws: k = 20 and k = 100 are only a floor against a broken model (k = 20 a weak one); k = 300 also tells a 1.5x model from an equal one. A literal "no worse" rule refuses 30-50% of equal models, so it needs a margin.
  - Adds an estimated 20-55 minutes per retrain (arithmetic on recorded runs).
  - **Three things are missing on the live path first:** sealed pools with 300 votes (`agent_manifests/prediction.json:185` is null; `pool_size` 20), training histories that include the new draws, training in a side folder. The lead checked those two lines and two others on main.
  - Four owner questions (Q1 put to Michael at 10:45).
- **s195a, U-34 (b) design note** (`20261210-102803-s195a`, `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_s195a.md` and the Beta request draft `X-U34B-DESIGN_R1_ALPHA_DESIGN_REQUEST_persistent_workers.DRAFT.md`). One allocation per Step 1 study; workers started once; `trial_complete` only after a commit; a stale same-ID worker refused by allocation ID and start number. Fleet risk: lead L-7. The s180d investigation files must land with it. Three owner questions (recovery budget restart CHANGES a certified rule; rigs recompile kernels per trial; an aborted trial ends the study in the first build). Not yet read in full by the lead; not sent.
- **s195b, scraper R2** (`20261210-102805-s195b`, `docs/drafts/scraper_6p2/READY_s195b_R2_20261210.md`). REV5 limits recovered from `~/tfm_state_backup` (1 request at a time per host, 5 s gap, at most 2 retries; no number for request cap or timeout). REV7 sha256 `f8a588e9...`, R2 request `3a02d976...`, 12 questions, base `9d17f3a`. Three owner questions before it goes: midday-only first form (CHANGES A RULING; owner's 2026-11-23 17:42 words on evening draws not cited in REV7); seal-before-draw switch on or off; 1992-1999 rebuild beside the main dataset (CHANGES A RULING). The lead deleted the leftover REV5 copy in its worktree.
- s191a, s192a, s192b, s193c: addendum 2 section 3.

## 3. Owner rulings since addendum 2 (verbatim in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, 74 lines)

- 10:23: design the per-swap check; queue the 300-draw test. **Restated answer to s191a plan Q2:** "retrain moves to watcher after the per-swap check has landed, on sealed grading, with the cooldown and the cap." Hard limit: the check finishes as part of the retrain, never delays a swap by days.
- 10:26: "Go on those two" (s195a, s195b).
- 10:37: "Go on those two. also post the reply to beta" (s196a, s196b). The reply text was given to Michael in chat to paste; the lead has no channel to Beta except the review relay.
- Beta's progress review of 10:32 and the lead's reading: project doc `claude/BETA_PROGRESS_REVIEW_20261210.md`.

## 4. Waiting on Michael (bring one at a time)

1. Per-swap check design: four questions (k = 100 decides "worse" and k = 300 "broken"; retrain again on all draws after the check; 300 held-back draws and a 300-draw watch to start; refused retrains and second roll-backs count toward N = 3).
2. Scraper: three questions (section 2), plus the request cap and timeout numbers.
3. U-34 (b): three questions (section 2).
4. B109: halt once or continue at Step 2 after a mid-run stop.
5. B94: is "rc N, no output captured" enough (lead recommends no, as a separate small change).

## 5. Next

1. Checks every 10 minutes. s193b finished: read, tell Michael, launch its attack (covered by the 10:01 proceed). s196a finished: check the diff, stage for his land. s196b, s197a: read and report.
2. B94: when the proof is done, fill `PROOF_LINE` in the request draft and send the relay (Michael told 10:09; addendum 2 section 4 has the steps).
3. Relays owed after Michael's answers: scraper R2, U-34 (b) design. Tell him before each.
4. The per-swap check build order from the design: (1) live sealing, current histories, side-folder training; (2) the check in record mode; (3) attack, Beta, landing; (4) enforce; (5) retrain to `watcher` on the owner's go. All of it touches WATCHER files and waits for B109 to land.

Lead's error to remember: the lead passed on s191a's wording without reading the 12-01 rulings it cites. Read the rulings a plan cites before bringing its questions.
