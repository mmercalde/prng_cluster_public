# TFM session handoff, 2026-11-23, addendum 2 (close of day, 21:30 PST)

Written by the Alpha lead. Follows `claude/TFM_SESSION_HANDOFF_20261123.md` and `…_ADDENDUM.md`. Owner's words for the day are in `claude/OWNER_RECORDS_20261123.md`, word for word.

## The evening in plain words

- Nothing ran on real data tonight. Every agent result below was tested on made-up data only. No hit rate was measured.
- All of the day's work is saved on the private repository as work-in-progress branches. Nothing is landed. `main` is `41ad509` on local, private and public. Public was not touched.
- VM101 was powered off at about 21:27 at the owner's request (21:14: "Can you turn off vm101 when finished?"). The lead cannot start it; the owner starts it from Proxmox.

## State at close

| Item | State |
|---|---|
| main | `41ad509`, clean, identical on local, private (`origin`), public |
| VM101 | powered off by the lead with `systemctl poweroff`; its browser left the connected list (not otherwise confirmed) |
| Agents | none running; all sessions closed; each resumes with `claude --model opus --continue` in its worktree |
| Card (3080 Ti) | no compute job at close |
| Rigs | not used tonight; state not read |
| File server (port 7699) | stopped |
| Backup on VM101 | `~/tfm_backups/session_20261123_2130/` (72 files, SHA256SUMS): owner records and the cheap-screen drafts |

## Branches on the private repository (work in progress, not reviewed, not landed)

| branch | commit | note |
|---|---|---|
| e2e-map | 98a130c | walk-forward driver |
| e2e-vote | 66483d6 | miss report |
| e2e-grader | 0f5faa6 | grader development mode; switch check |
| selfplay-nn | 1338194 | selfplay proposer, promotion, hit validation |
| ch14-learn | 5a70207 | learning waves 1 and 2 |
| ch14-diag | 1ba3d6f | diagnostics waves 1 and 2 |
| practice-streams | f2c3b1e | practice-stream library and design |
| pm-record | 6a09251 | PIECE-MATCHER record index |
| anchor-brief2 | 6091e1c | Brief II, run I runbook, cheap screen (second snapshot; first was b78a15c) |
| step2-repair | 8b18486 | Step 2 repair drafts (not read by the lead) |
| pwc-offset | 9809d7e | new 21:07, owner "Yes". 69 files, base `ab2d330`. Not PWC work: mostly Step 2 plan and diagnostic harness, lead notes, skip-switch result addendum, two Beta reviews, parked phase-capture note. `data/` left out |

Correction recorded: the PWC backup is finished and landed (2026-11-21). `pwc-offset` is only a folder name.

The normal sync pushes `main` only (`CLAUDE.md:85-86`; `scripts/owner_land.py:571`), so these branches do not reach public unless someone pushes all branches or merges one whole.

Not saved off VM101: PIECE-MATCHER (`~/piece_matcher_project`, separate project, not under git).

## Agent reports read by the lead tonight (accepted as drafts; nothing sent back)

| Report | One-line result (fixtures only) |
|---|---|
| WF first-table guide | how to read the table; one block can only show a large effect (pool 20: about 10 hits needed against 5.9 expected) |
| Learning wave 2 | Chapter 13 can load the model as Step 6 does (setting, default legacy); signed attribution; observe-only attribution cycle. 28/28 gates, 10/10 mutants |
| Diagnostics wave 2 | run identity and stale guard, unused-feature percent, skip expiry, history cap, health log, dead-unit metric; all default off. 73/73 tests, 51/51 mutants |
| Selfplay (19:50 version) | validator runs on walk-forward origins; rank is the development default; `judge_test_separation` setting. 10/10 gates, 34/34 mutants |
| Practice streams design | library built (21/21 gates, 37/37 mutants); stages A, A-run, B, C, S; five owner questions |
| Autonomy switch map | 8 of 183 step-script switches registered and reachable; 20 of 29 registry specs stale; gaps G1–G19 |
| Cheap screen design | `--step1-objective bidirectional_count | screen_hits | screen_rank`, default unchanged. 15/15 gates, 13/13 mutants |

Facts from those reports, each measured on fixtures or read from code, none about hit rate:

1. Step 6 predicts without the neural net's training scaler if the model folder has been moved (fixture). Run H not affected: winner is CatBoost, folder not moved. NEW.
2. The tracked `synthetic_lottery.json` equals the enhanced pattern generator at seed 42 (70% Java LCG with switching skip, 30% uniform, plus biases), not the stream its metadata file describes. The S112 baseline was measured on it. NEW; provenance only, no verdict.
3. The kill-switch halt file is `/tmp/agent_halt`, so a halt does not survive a reboot. NEW as a consequence.
4. The LLM proposal grammars carry numeric values only, so an on/off or named-choice switch cannot be proposed. NEW.
5. Cheap screen cost at run H's shape (synthetic draws): `screen_hits` adds about 0.3 s to a 130.8 s trial; about 650 windows a day at run H's seed count. The best of 1,000 windows reaches about 3.2 (−log10 p) by chance, so a screen winner must be confirmed once on draws it never saw. Whether a screen score predicts later hits is not known; that is what it makes cheap to measure.
6. The screen needs the selection block to end before combined index 14454, so run I's anchor 6695 cannot be screened (midday maximum 6395 at window 12).

Not read by the lead: Step 2 repair drafts, miss report section 0, the switch-check body, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`.

## First thing next session

One block of the walk-forward on run H (block 0, 2006-08-20 to 2007-06-12, 594 draws never graded), as a cost and plumbing check. Estimated 75 to 123 minutes, about 47 on the VM101 card (estimate). Needs: VM101 started, owner off VM100, owner's go. With the go, confirm that the 10:40 ruling covers `TB_RULING_S179` line 546.

Agents come back one or two at a time (about five busy cores while VM100 may be in use): walk-forward and miss-report first; learning, selfplay and diagnostics after the smoke has output; practice streams and the switch agent after owner answers.

## Waiting on the owner

1. Off VM100 and go for the walk-forward smoke; confirm S179 line 546.
2. Run I: authorised 18:28, order "agents finish first"; the 50,000-cap one-off is unanswered; rigs must be in Proxmox.
3. Selfplay and ML adjusting windows only, or all sieve settings.
4. Whether the learner may propose windows through the operator-only pin channel, and whether it may ever apply a change itself.
5. Cheap screen Q1–Q3: may the Step 1 objective switch for screen runs; is choosing windows by pre-holdout hits allowed (a Beta system-map rule speaks against it in spirit); may agents propose the objective.
6. Practice streams Q1–Q5.
7. Diagnostics Q1–Q4 and learning Q1 (canonical Chapter 13 loader as default).
8. Switch questions: land the registry patch; fix or drop the 20 stale specs; a reach route for the loop drivers.

## Lead still owes

- The count of unregistered switches that change results.
- Reading the items listed as not read.
- Stage C of the mask plan declared before any real-data run.
