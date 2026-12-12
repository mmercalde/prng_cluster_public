# TFM session handoff — addendum, 2026-11-23 20:45 PST

Read `claude/TFM_SESSION_HANDOFF_20261123.md` first. This covers 20:10 to 20:45 and starts with a plain
one-page picture of the whole day, written for Michael.

## The day in plain words

1. **Morning: the first full pass on real survivors.** Steps 3, 4, 5 and 6 ran on run H's 12,156 survivors and
   the pools were graded on draws nothing had seen. Result: 22 hits where luck gives about 18. That is within
   luck. It is not a failure and not a success; it is the first honest measurement.
2. **Afternoon: Michael redirected the work.** His point: the ranking has to be trained where pools meet hits,
   and looking back at what scored poorly and adjusting is the whole purpose of Chapters 13 and 14.
3. **A team of agents built the learning loop** (all on test data so far, nothing committed):
   - a **walk-forward loop** over 20 years of draws: learn from the past, test on the next block, feed the
     result into the next round;
   - a **grader** that scores every draw by rank as well as hit or miss;
   - **selfplay** that tries different things each episode and keeps a winner's changes;
   - a **"why did it miss" report**;
   - **repaired training health checks**;
   - the model can now be **shown each seed's sieve match quality**.
4. **What the miss report found on run H:** the winning number was in the vote on every draw, but ranked far too
   low (around position 650 to 700 of 12,156). The survivors carry the answer; the ranking is not finding it.
5. **Michael caught three things the lead had wrong or missed:** only 5 of 20+ years were being used; a new
   "switch list" was being built when the repo already has a registry and manifests for that; and autonomy is
   the goal, so the code must know and control the switches.
6. **PIECE-MATCHER was brought back in.** Its purpose is uncovering masking. Agreed plan: a trained model
   scouts for masks, PIECE-MATCHER's exact search judges them, and a confirmed mask becomes a sieve switch.
7. **Autonomy reading finished.** The design is complete on paper. In practice WATCHER judges every step by
   "does the output file exist"; the LLM made 1 of 714 logged decisions.
8. **Michael asked why the learner can't try thousands of windows.** It can: the sieve took 131 seconds for one
   window. The bottleneck is the scoring and training after it. So a **cheap screen** is being built: grade
   the raw survivors in minutes, and give only the best windows the full treatment. This is AlphaGo's "quick
   judgment" piece.
9. **Zeus went down twice** (19:25 while gaming on VM100; 20:25 switched off by accident). Nothing was lost
   either time.
10. **Nothing is committed.** Everything built today is on VM101's disk only, with one backup copy on the same
    disk.

## Prior record

- **Read since the main handoff:** `docs/CHAPTER_10_AUTONOMOUS_AGENT_FRAMEWORK_v3.md` in full;
  `docs/CHAPTER_12_WATCHER_AGENT.md` in full; `docs/PROPOSAL_EPISTEMIC_AUTONOMY_UNIFIED_v1_3.md` in full;
  `docs/TB_RULING_S176_WATCHER_KPI.md:692-727`; `docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md:540-548`;
  on VM101 `READY_LOOP_WF_20261123.md` (walk-forward) and `READY_LOOP_DIAG_20261123.md` (diagnostics wave 1).
  The autonomy reading is written up in `claude/NOTE_AUTONOMY_READ_THROUGH_20261123.md`.
- **Still unread by the lead:** on VM101 `WF_FIRST_TABLE_GUIDE_20261123.md` (e2e-map),
  `READY_LOOP_SELFPLAY_20261123.md` as updated 19:50, `READY_LOOP_DIAG_2_20261123.md`,
  `READY_SWITCH_CHECK_20261123.md` (e2e-grader), `READY_LOOP_LEARN_W2_20261123.md`,
  `DESIGN_PRACTICE_STREAMS_20261123.md`, the miss note's new section 0; in the repo the selfplay contract
  itself and the Step 2 repair drafts.
- **Labels:** the cheap screen is NEW as a build; its idea is ALREADY RECORDED as item LL-17(b) of
  `PLAN_CH14_LEARNING_LOOP.md` and pruning has existed since S115 (`NOTE_ALPHAGO_LOOP_FOR_SELFPLAY_20261121.md`).

## What changed since 20:10

| Time | Event | Record on VM101 (`logs/e2e_session/`) |
|---|---|---|
| 20:07–20:13 | Owner: "Ok Proceed", "Read the body of Chapters 10 and 12", "Finish reading". Done; note in the project | — |
| 20:13 | Owner asked whether Steps 1–6 still function. Answer given: yes, each step ran on real data in the last two days (Step 1 through WATCHER on 2026-11-22; Steps 3–6 today through harnesses; Step 2 not run, existing settings used); not yet one automatic chain through WATCHER | — |
| 20:14–20:16 | Owner asked where selfplay sits and whether "selfplay and ML adjust windows" is right. Lead: yes; "adjust" should mean "propose", WATCHER applies. Lead asked whether he means windows only or all sieve settings: **not answered yet** | — |
| 20:17–20:20 | Owner: "Why cant the learner try thousands? We have a lot of compute"; "Sure" to moving the cheap screen up | `OWNER_GO_cheap_screen_20261123.txt`, `TASK_CHEAP_SCREEN.txt` |
| 20:21 | Cheap-screen agent started (window `anc`, worktree `anchor-brief2`, cores 4,5) | — |
| 20:25 | Zeus switched off by accident; VM101 back 20:28:53 | `NOTE_zeus_reboot_20261123.txt` (addendum line) |
| 20:32 | Lead check: main `41ad509` clean; `git fsck` 0 errors; 63 session records; no zero-size files written after 20:15; no disk errors in dmesg; backup intact. Cheap-screen agent resumed | same |

## The cheap screen, as tasked

- A per-trial score in Step 1: the trial's own survivors, with no training, voted by Step 6's rule on a
  **selection block** after that trial's sieve window, scored by rank and by hits against k/1000.
- The selection block is never a block later used to confirm the winner.
- Delivered as a flag beside today's objective (`--step1-objective bidirectional_count | screen_rank |
  screen_hits`), default unchanged, with tests; plus draft manifest and registry entries (hand-landed files
  stay the owner's).
- The design note must give: windows per day on the fleet with assumptions, how a long launch resumes after a
  rig fault or host reboot, and how large the confirmation block must be when the best of N windows is kept.
- **Numbers the lead gave the owner, and their status:** 131 s per window is run H's measured trial time for
  one-sixteenth of the seed space, 4 of 25 cards busy at a time. "About a day and a half for 1,000 windows"
  and "75–90 minutes per window for the full treatment" are estimates scaled from single runs. [UNVERIFIED]

## Agent state at 20:45

| Window | Worktree | State |
|---|---|---|
| `anc` | anchor-brief2 | working: cheap-screen design |
| not running since 20:25 | e2e-map, e2e-grader, selfplay-nn, ch14-diag, practice-streams | finished their last job before the power-off; reports unread by lead |
| not resumed since 19:25 | ch14-learn, e2e-vote, pm-record, step2-repair | finished; reports partly unread |

Limits in force: about 5 busy cores at most on VM101 while VM100 may be in use; no VM101 GPU job and no rig
run until Michael says he is off VM100.

## Waiting on Michael (one line each)

1. When he is off VM100: the go for VM101's card (walk-forward on run H; one full-diagnostics Step 5 run).
2. Run I: authorised 18:28; the cap one-off if the gate refuses is not answered.
3. Whether his 10:40 ruling covers `TB_RULING_S179` line 546 (launching the historical walk-forward).
4. Windows only, or all sieve settings, for "selfplay and ML adjust these".
5. Whether the learner may propose windows through the operator-only pin channel (Chapter 12 §13.4).
6. Whether the learner may ever apply a change by itself inside set limits, or always waits for his yes.
7. Whether the lead may commit today's work to branches (commit only; no landing on main, no push).

## Lead's own to-do

- Read the seven unread agent notes and answer their questions.
- Read the selfplay contract and the Step 2 repair drafts.
- Bring the registry repair (20 of 29 stale entries, Chapter 10 §13.1) into the switch work.
- Refresh the VM101 backup after each batch of agent work.
