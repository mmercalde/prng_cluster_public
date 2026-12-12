# Owner records, 2026-11-23 — word for word

Copied unchanged from VM101 `~/distributed_prng_analysis/logs/e2e_session/` (bundle `~/tfm_worktrees/_records/OWNER_RECORDS_20261123.txt`, 29 files) at 20:58 PST. Each block is one file. Michael's words are in quotation marks; everything else is the lead's note of context.

```
===== OWNER_NOTE_beta_input_Q1_20261123.txt
2026-11-23 07:58 PST owner (verbatim), in reply to the lead bringing Q1 of the end-to-end map (label/grade split of the holdout, midday counted): "Lets get input from beta"

===== OWNER_RULING_e2e_Q1_20261123.txt
2026-11-23 08:08 PST owner ruling on end-to-end map Q1 (verbatim): "I agree with both of you."
Meaning (lead and Beta X-E2E-GRADE R1): holdout cut in two by date; label block holdout [0,1807) = 2021-03-17..2023-09-06 to Step 3; grade block holdout [1807,3614) = 2023-09-07..2026-02-26 sealed until grading; midday draws counted (904), evening reported not counted; one counted test = learned pool vs chance, one-sided 5 percent. The cut stays a run-record parameter.
Owner question same message, open: "My only question is about the length of the draws. Is it enough data to extract?"

===== OWNER_DIRECTION_selfplay_nn_20261123.txt
2026-11-23 08:14 PST owner (verbatim): "We should confirm that the data is correct for the nn. Previously the data was not normalized which proved poor for the nn. Also yes get an agent on the nn for self play. That needs to be done"

===== OWNER_DIRECTION_ml_device_20261123.txt
2026-11-23 08:19 PST owner (verbatim): "Yes -if there is no advantage to running the ml on CPU they must be run multi core/thread. If needed we can all locate more cores. The first choice is GPU."

===== OWNER_GO_gpu_fixture_checks_20261123.txt
2026-11-23 08:29 PST owner (verbatim): "Yes" - in answer to the lead question: may the agents run their small test-data checks on the VM101 RTX 3080 Ti this morning (seconds to a few minutes each, made-up data only, no run H, no rigs).

===== OWNER_GO_step3_smoke_runH_20261123.txt
2026-11-23 08:57 PST owner (verbatim): "Yes, but can you confirm the the earlier bug where we were only using a small section of the draw data has been resolved?" - the Yes answers the lead question: may I build the run copy with the 2023-09-07 cut and score one chunk of 1,000 run H survivors through Step 3 twice (RTX 3080 Ti, then processor) and compare, VM101 only.

===== OWNER_GO_step3_full_runH_20261123.txt
2026-11-23 10:30 PST owner (verbatim): "Proceed" - in answer to the lead question: may I run the other 12 chunks of Step 3 on run H (all 12,156 survivors), on the VM101 card with 4 workers, about 2 minutes, up to about 5.6 GB of card memory.

===== OWNER_DIRECTION_any_window_20261123.txt
2026-11-23 10:32 PST owner (verbatim): "Reading your report on the window sizes. The sieve and /or ml / watcher needs to be able to choose any window. This needs addressed."

===== OWNER_DIRECTION_ml_adjusts_window_20261123.txt
2026-11-23 10:35 PST owner (verbatim): "Ok. Good solid work. Remember that ultimately self play and ml need to be able to adjust these. Also read up on chapter 14"

===== OWNER_RULING_step5_go_ch14_beta_holds_20261123.txt
2026-11-23 10:40 PST owner (verbatim): "Please proceed with step 5. Also task an agent(s) with chapter 14. We need to know what needs to be done for implementation. Betas hold are no longer valid. My auth and your authorization are the only ones required"

===== OWNER_RULING_brief2_goes_ahead_20261123.txt
2026-11-23 11:25 PST owner ruling (verbatim): "Yes" - in answer to the lead question, explained at 11:16: does the 10:32 direction mean the any-window work (window-anchor Brief II) goes ahead now, without waiting for Brief I acceptance. Lead recommendation given with it: yes; default-off switch; the Brief I G-PROD-SHAPE check re-run when the rigs are next up, as paperwork not as a gate. This lifts the Brief II block of docs/TB_RULING_BRIEF_I_PRODUCTION_SHAPE_FAILURE.md:6-7.

===== OWNER_GO_vote_and_selfplay_20261123.txt
2026-11-23 13:26 PST owner (verbatim): "Go" - in answer to the lead question: may I run both (1) the vote: build the pools for each of the 904 grade draws for the learned ranking (CatBoost) and the unlearned one, and (2) the first selfplay episode on the Step 3 output, trees and neural network, on the card. VM101 only; neither looks at any outcome.

===== OWNER_GO_counted_grade_20261123.txt
2026-11-23 13:44 PST owner (verbatim): "Yes. I dont know what you are doing but you are lead and can explain later" - in answer to the lead question: once the pools are in and the grader loader accepts them, may I run the counted grade (the step that opens the sealed draws).

===== OWNER_GO_followups_20261123.txt
2026-11-23 14:40 PST owner (verbatim): "Yes" - in answer to the lead question after the first counted grade (A1 22 of 904, expected 17.9, bar 26, null): may I run two follow-ups on the VM101 processor, both labelled not counted: (1) the same vote with pools of 100 and 300; (2) the unlearned pool on the earlier 2021-2023 draws (label block), which it has never seen.

===== OWNER_NOTE_rigs_ready_20261123.txt
2026-11-23 17:06 PST owner (verbatim): "the rigs are ready to be booted into proxmox- lets delve into these" [the pool table: 20 / 100 / 300, learned, midday] - said after the lead asked whether to plan the second sieve run with the window placed just before March 2021 for the next time the rigs are up.

===== OWNER_DIRECTION_learning_loop_team_20261123.txt
OWNER DIRECTION 2026-11-23 17:16 (Michael, verbatim, by chat to the lead)
17:09 "ok- but here is where the ml or nn needs to be trained-"
17:13 "ok but how are we traiing these ml and nn if we arent able to go back- see WHAT made them score poorly and adjust- thats the whole point of chappter 13-14"
17:14 "also self-play - has this run?"
17:16 "yes- i think you have a good understanding of what self play is and chapter 13 are intended to do- please put togehter a team of agents and lets get this working-"
Basis he accepted (lead's proposal): a walk-forward loop over 2021-2026 that learns from each graded block and is tested on the next, with the ranking trained on hits; results go back in and change the next round (selfplay loop, Chapter 13 feedback, Chapter 14 diagnostics).

===== OWNER_DIRECTION_full_history_rank_evening_20261123.txt
OWNER DIRECTION 2026-11-23 17:42 (Michael, verbatim, by chat to the lead)
"WHY are we only using the last 5 years? you cant list reasons the model isnt learning and show me that we are only using 5 of the last 25 years."
"'Score every draw by rank, not hit-or-miss.' how can we incorportate this?"
"'Count evening draws too.' i dont recall a ruling about not using evening draws."
Earlier same thread (17:36): the AlphaGo method is not just for games any more; there IS a signal, the stream is a PRNG and deterministic; the possible obstacle is that the output may be masked.

===== OWNER_GO_piece_matcher_practice_streams_20261123.txt
OWNER GO 2026-11-23 (Michael, verbatim, by chat to the lead)
17:49 "while we are waiting maybe do some research on the latest methods of ml and nn- se if we can incorporate anything-we have quite a bit of compute available to us"
17:58 "yes, but before please clarify ..." (yes to: ranking objective into the walk-forward now; practice-stream work designed around transformer-on-generator research and simulation-based inference)
18:00 "do me a favor and search the repo or chat history for 'piece-matching' its something i came up with for TFM"
18:03 "YES- get some agents on it- make sure it doesnt crash into the current workers" (yes to: fold the PIECE-MATCHER read into the practice-stream design)

===== OWNER_GO_run_I_20261123.txt
OWNER GO 2026-11-23 18:28 PST (Michael, verbatim, by chat to the lead)
"You have authorization to run run I."
Context: lead's summary of RUNBOOK_RUN_I_20261123.md (run H unchanged except window anchor 6695 = midday 2021-03-05..2021-03-16, main 41ad509, rigs in Proxmox, VM101 3080 Ti as gate card and worker 25). Asked in the same exchange and NOT yet answered: the one-off past the 50,000 survivor cap if the volume gate refuses. Lead's stated plan: run when VM101 is quiet, VM100 idle, agents' heavy jobs paused.
18:29 owner: "Oh - I misunderstood. Lets wait for all the agents to finish -then run I" -> order: agents finish first, then run I.

===== OWNER_INTENT_piece_matcher_mask_ml_20261123.txt
OWNER INTENT 2026-11-23 18:38 PST (Michael, verbatim, by chat to the lead)
"The piece matcher was intended to uncover possible masking in the outputs. Your research showed some success with training a ml on generator outputs. That was my intention"
Lead's reading, to be confirmed by him: PIECE-MATCHER's purpose is to uncover masking between generator and published draw; the ML to build is one trained on generator outputs (practice streams with known masks) so it can recognise masking, then be pointed at the real draws.

===== OWNER_DIRECTION_mask_plan_and_switches_20261123.txt
OWNER 2026-11-23 (Michael, verbatim, by chat to the lead)
18:42 "That's an interesting approach. Not exactly what I meant. Originally the piece matcher was a separate code from TFM as I wasn't sure how we.cpuld utilize the info and more importantly we discovered anomalies"
18:43 "I'm not sure. You are the expert here. How do you see piece matcher identifying generator outputs that are possibly masked in our data? How can we use that information if we do find masked.data?"
18:46 "Sounds solid. During our conversation you mentioned a lot of switches for various functions. Who is going to keep track of all these switches and how will the code turn them on and off?"
What "sounds solid" answered (lead's proposal): ML as scout, PIECE-MATCHER exact search as judge; a found mask becomes a switch on the TFM sieve, tells the window chooser where to look, and sets per-session skip; proof stays pool hits above k/1000 on unseen draws. First: practice streams carrying the one candidate mask already on record (three outputs per draw, one digit each; tight consumption), confirm TFM sees through it with the switch on, then the switched sieve around the two anomaly dates (midday 2019-04-29..05-03, evening 2010-08-24..28) with pools graded on the draws that follow.

===== OWNER_DIRECTION_autonomy_switches_20261123.txt
OWNER DIRECTION 2026-11-23 18:50 PST (Michael, verbatim, by chat to the lead)
"Don't forget that autonomy is the goal and at some point the code will need to know and control those switches. Read up on the repo for our autonomy goal. We also have everything coded for pedantic vocabulary, agent manifest etc"
(pedantic = Pydantic.)

===== OWNER_RULING_selfplay_contract_not_binding_20261123.txt
OWNER RULING 2026-11-23 18:57 PST (Michael, verbatim, by chat to the lead)
"#3 is a beta rule - not binding unless you say"
(#3 = docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md, as listed by the lead at 18:55.)
LEAD'S POSITION: the contract is not a hold. One engineering rule is kept on its merits, as a leak control and a setting, not as Beta authority: a candidate is never judged on the draws it is later tested on.

===== LEAD_CORRECTION_mapping_prior_record_20261123.txt
LEAD CORRECTION 2026-11-23 19:05. The lead raised the one-output-mod-1000 against three-outputs-one-digit-each question from the PIECE-MATCHER index as unverified. The record already holds it. It is ALREADY RECORDED, not new:
- docs/CLAUDE_CODE_REPORT_ATTACK_PLAN_FROM_PROCEDURES.md (H-A and H-B, lines 373-374, 576) raised it on 2026-08-08.
- docs/CLAUDE_CODE_REPORT_ATTACK_PLAN_BLACKBOX_REEVAL.md Item 2 (line 168 on) VOIDED it as an objection: wrong under the mimicry frame, and the repo had already engaged it. survivor_scorer.py:426-436 (S119) scores each digit position directly (hundreds, tens, ones agreement, expected_digit_match_count), added beside the CRT lanes, which stay.
- This is one of the recorded instances of the state-recovery pitfall (docs/PITFALL_STATE_RECOVERY_YARDSTICK.md). Do not repeat it.
WHAT STANDS: the practice-stream rung that emits the same seeds both ways is a MEASUREMENT of pool hits and rank, nothing more. No wording that the sieve searches the wrong object, no proposal to change the kernel mapping as a fix. Any alternative stays a flag-selectable configuration with the current algorithm as baseline, and only if a measurement asks for it. Read both reports and the scorer lines before writing that section.
Also for the practice agent: the repo already has synthetic generators (create_synthetic_dataset.py, create_synthetic_first30.py, create_synthetic_full_state.py, generate_synthetic_lottery_CORRECT_FORMAT.py, synthetic_draw_injector.py, synthetic_pattern_generator.py, synthetic_pattern_generator_enhanced.py). Read them and their history first and build on them; say in your note what each does and why you extend or do not use it.

===== OWNER_RULING_defaults_20261123.txt
OWNER RULING 2026-11-23 19:23 PST (Michael, verbatim, by chat to the lead)
19:21 "I'm not sure on those questions"
19:23 "Yes"
The "Yes" answered the lead's recommendations of 19:22, in these words:
1. Use the fixed health-check rules: yes (watcher_policies.json training_diagnostics.grading_rules = fixed).
2. Count the best round from 1 (early_stop_round_base = 1).
3. Full diagnostics on by default (--diagnostics-level full) once the manifest entry exists.
4. Selfplay keeps a winner's changes when it is promoted (promote_lineage = keep as default).
5. Agreement tolerance between the two Step 3 code paths (F-PARITY): the lead sets and records it; no owner ruling needed.
CONDITION stated to the owner: nothing changes tonight; each default flips only when that piece of work is landed, which still needs his yes at the time. Until then agents leave defaults as they are.
LEAD, item 5: F-PARITY tolerance for computed features = 1e-3 absolute, as a declared setting; metadata-backed fields and labels must be exactly equal.

===== LEAD_ANSWERS_WF_20261123.txt
LEAD ANSWERS to READY_LOOP_WF_20261123.md (lead, 2026-11-23 20:00). Read in full by the lead. Driver accepted as a draft. NO RUN YET: the owner is using VM100 tonight and will say when he is off; no VM101 GPU job before that, and the owner's go is asked first.
Q1: fixed 1,807 label draws before each origin is the first-run default (keeps Step 5 the size run H used); expanding is a later variant.
Q2: order when the go comes: (a) a one-origin smoke, measured, on an early block that overlaps nothing graded before; (b) then --origin-stride 4 (6 origins); (c) then the rest. Report measured cost after (a) before starting (b).
Q3: goes to the owner with the go request. Lead's reading: his 10:40 ruling (Beta holds void) and his 17:16 direction cover it; he confirms.
Q4: yes, the ranker arms are what was meant by rank as a training target.
Q5: development default for the first run is prev_block_rank (the loop), with the cv choice also recorded per origin so the two can be compared.
Q6: no fixed cores while you are idle. The walk-forward will run when VM100 is free, and the lead gives the core and worker counts in the go.
W7: accepted as caused by the switch agent's write in the grader worktree; not your fault; lead tells that agent to keep generated files out of pinned folders.
MEANWHILE (CPU only, cores 6,7, nice 15, small): prepare the three variant command lines as files (per-seed sieve features on; holdout_hits target; ranker arms with negatives 200), each with its own out-dir, and a one-page plain summary of what the first table will show and how to read it. Then stop.

===== OWNER_GO_cheap_screen_20261123.txt
OWNER 2026-11-23 (Michael, verbatim, by chat to the lead)
20:17 "Why cant the learner try thousands? We have a lot of compute"
20:20 "Sure. Where does that fit in? Alpha go learner?"
"Sure" answered the lead's question: "I'd put the cheap screen first, since it's what makes a thousand windows worth running. Do you want that moved up?"

===== NOTE_zeus_reboot_20261123.txt
NOTE 2026-11-23 (lead). Zeus rebooted about 19:25 PST. VM101 journal for the previous boot ends 19:25:01 with ordinary cron lines; 0 OOM, panic, BUG, hardware-error or NVRM Xid lines; VM101 back 19:31:46. VM101 card idle before and after (264 MiB); no GPU job and no rig run was in progress. VM101 CPU load average had been about 9 to 11 on 8 cores for about two hours (ten agent sessions).
Owner 19:31: "zeus rebooted- let me get back into proxmoc and you cna check". Owner 19:34: "I was playing rdr2 on vm100. That's probably the reason".
Second occurrence: 2026-11-22 12:26 Zeus crashed when a run overlapped gaming on VM100. This time VM101's card was idle, so heavy VM101 CPU load plus gaming on VM100 was enough. Cause on the host not read (no access to Zeus logs from VM101).
LEAD RULE from now: agents resume a few at a time, each pinned to cores and niced; no more than about 5 busy cores on VM101 while VM100 may be in use; no VM101 GPU job and no rig run while VM100 is gaming.
Lost: in-flight work only (walk-forward self-test run 5; ten agent sessions stopped). Main tree clean at 41ad509; worktrees intact, newest saves 19:28.
ADDENDUM 20:31 PST: owner "sorry- i accidentaly switched zeus off- check the files and workers please". Second stop today: VM101 journal ends 20:25:01, back 20:28:53. Checked 20:32: main 41ad509 clean, git fsck 0 errors, 63 session records present, backup folder intact, no zero-size files written after 20:15 in any worktree, no disk errors in dmesg. All agent sessions stopped again. In flight at 20:25: the cheap-screen design (window anc, started 20:21); nothing else was running a job.

===== OWNER_GO_commit_to_repo_20261123.txt
OWNER GO 2026-11-23 20:42 PST (Michael, verbatim, by chat to the lead)
"If we can get it in the repo let's do it"
Context: the lead had said twice that none of today's work is committed and is on one disk, and had asked whether it may commit the day's work to branches (commit only; no landing on main, no push unless he says).
LEAD'S READING: commit each worktree's code, tests and notes to that worktree's own branch as a work-in-progress snapshot. Main is not touched. Nothing is landed. No push until he says which remote.
20:54 owner: "Do it" -> answered the lead: push the ten branches to the PRIVATE repository only (origin = prng_cluster_project); public untouched; and copy the rulings word for word into one project document.
```

## Where the code is (added by the lead, 20:58 PST)

Ten work-in-progress branches are on the private repository `prng_cluster_project` only; remote hash equals local for each. `main` is `41ad509` on local, private and public. Public was not touched. Nothing is landed.

| branch | commit |
|---|---|
| e2e-map | 98a130c |
| e2e-vote | 66483d6 |
| e2e-grader | 0f5faa6 |
| selfplay-nn | 1338194 |
| ch14-learn | 5a70207 |
| ch14-diag | 1ba3d6f |
| practice-streams | f2c3b1e |
| pm-record | 6a09251 |
| anchor-brief2 | b78a15c |
| step2-repair | 8b18486 |

Not on any branch: `pwc-offset` (detached, 16 changed and 53 new files) and PIECE-MATCHER (separate project, not under git).
