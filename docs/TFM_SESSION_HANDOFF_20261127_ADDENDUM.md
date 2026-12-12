# TFM session handoff, 2026-11-27 addendum (Friday afternoon)

Written by Claude (Team Alpha lead) at 15:55 PST at the owner's request, updated 16:15 PST. Start at section 0.
It covers the session of 27 Nov from 10:34 to 16:15 PST and adds to `claude/TFM_SESSION_HANDOFF_20261127.md`. Where the two differ, this file governs. That file's section 4 (working notes for VM101) and section 6 (mistakes) are still true.
This file is in the project documents only. It is NOT in the repo.

## 0. Start here next session

1. Clone `mmercalde/prng_cluster_public`. Main should be `33f21ea` on **both** remotes (`origin` = `prng_cluster_project`, `public` = `prng_cluster_public`). Michael's push output at 15:48 PST showed `33f21ea0d316` for both. The private remote cannot be read from the cloud session: check it on VM101 with `git ls-remote origin refs/heads/main`.
2. Before any procedural step, open the governing file and the last example (unchanged rule):
   - a landing: `CLAUDE.md` section 1 rule 2, then `~/tfm_worktrees/_proof/w3_land.sh` (the last landing script: checks both remotes, hashes against the proof, stages, does not commit);
   - a Beta request: `AGENTS.md` "Prior record" rule and the last accepted request, `docs/exchange/to_beta/X-W3-BINDING_R2_ALPHA_REVIEW_REQUEST_flag_model_binding.md` (questions numbered `Q1.` to `Q7.`);
   - an agent brief: the last ones in `~/tfm_inbox/prompts_20261126/` (`build_w3_binding.txt`, `fix_w3_pass1.txt`, `fix_w3_pass2.txt`);
   - a fresh-copy proof: `~/tfm_worktrees/_proof/w3_proof_run.sh`.
3. **New standing rules from today** (now in the project instructions and in `CLAUDE.md` "API-credit agents", commit `33f21ea`):
   - Use agents in parallel whenever the work splits. One worktree per agent. A single agent is the exception and needs a one-line reason.
   - Every build gets an attack agent that did not write the code, before any Beta round. Its job is to break the code: double reads, fallback paths, a file changing mid-run, a step failing halfway.
   - An agent runs only the suites it touched. The full list runs once, in the lead's fresh-copy proof, with the two phases side by side in two clones.
4. **First, the check run (section 2, item 0), if Michael gives the go.** Then item 3, selfplay with the neural net. Start item 3 with two read-only agents in parallel (prior record and selfplay code; what the selfplay trainer and Step 5's neural net path share), then bring Michael the smallest plan before anything is built. The read-only agents can run while the check run is being prepared.

## 1. What landed this session (main, both remotes)

| Commit | What |
|---|---|
| `2b03fe8` | **Unit W part 3 (W3):** the why-report flag names its model, with proof. 23 files. WATCHER makes a run id per Step 5 dispatch; Step 5 stages its report and model file under `diagnostics_outputs/<run id>/<model id>/` and records the pair; the health check binds a raised flag to that pair or says `unbound` with the reason; with WATCHER's id a report without that id is stale and is not graded. Owner patch applied by Michael (`agents/watcher_agent.py`, `agent_manifests/reinforcement.json`). |
| `33f21ea` | `CLAUDE.md`: agents in parallel, attack agent before Beta, touched suites only. |

**Unit W (to-do item 2) is finished**: runner `689bc2b`, WATCHER hook `14815a7` (switch `training_diagnostics.why_report_auto` still **off**), flag-to-model binding `2b03fe8`.

W3 as landed:
- No on/off switch. Once the manifest declares `binding_run_id`, every WATCHER Step 5 run gets an id. Removing the two manifest keys turns it off. Step 5 run by hand with no `--binding-run-id` behaves as on `14815a7`.
- At WATCHER's default diagnostics level only the neural net writes a report, so only neural net flags can be bound. Tree flags say `unbound` with that reason until full diagnostics is the default (owner yes of 23 Nov, not landed; see section 2 small items).
- Proof: fresh clone of `14815a7`, 14 landing files, hashes matching, 28 of 28 suite runs rc 0 (new suite 59 passed 1 skipped without the patch, 60 passed with it). Logs `~/tfm_worktrees/_proof/w3_14815a7_logs/`.
- Real runs: Step 5 with an id on the processor for all four families (bound flags, real health check); two card runs of compare-models on VM101's card with Michael's go (84 to 86 s each), all four children published, flag bound to the graded family's own staged model while another family was the restored winner. Files under `~/tfm_worktrees/w3_binding_design/data/w3_fix1/real*/`.
- Beta X-W3-BINDING: R1 design (exit 0), R2 code (exit 0): Q1, Q6, Q7 no objection; Q2 to Q5 objection THEORETICAL, all four right, all fixed with gates and mutants (new suite 32 gates, 28 mutants). Closing note landed. No second round.
- Known limits, recorded: the Q2 fix is proven with a stand-in for the failing neural net worker; **no real WATCHER pipeline dispatch was run**; cold-cache hash time not measured; the runner's append/attach race is recorded status (X-W2-HOOK R2), not changed; staging folders are never pruned.

## 2. To-do list, in the order Michael agreed

0. **Check run through the real WATCHER (lead's recommendation of 27 Nov 16:10; needs Michael's go because it uses the card).** Since the last real WATCHER run, five commits changed Step 5, Step 6, the health check and WATCHER itself (`8128dcb`, `689bc2b`, `14815a7`, `2b03fe8`, plus LL-7/LL-8), all proven by suites and by direct Step 5 runs but none through a real WATCHER dispatch. One WATCHER run of Steps 5 and 6 on run H's existing Step 3 output, on VM101's card, would show the installed code working end to end: the run id reaches Step 5, the staging folder and identity are written, the health check gets the id, Step 6 writes its pools. Not a full Steps 1 to 6 run: Step 1 needs the rigs and item 4 (Step 2's settings do not reach Steps 3 and 5) is a known open fault, so a full run waits for items 4 and 6. Time not measured: find run H's Step 5 time in its record before asking. One run, not repeated unless it varies.
1. ~~LL-7 and LL-8~~ done. 1b ~~Step 6 refuses a neural net without its scaler~~ done.
2. ~~Unit W~~ **done** (`689bc2b`, `14815a7`, `2b03fe8`).
3. **Selfplay with the neural net.** NEXT. Not started. Prior record already read: `claude/TFM_SELFPLAY_NN_STATUS_20261119.md`, `claude/NOTE_ALPHAGO_LOOP_FOR_SELFPLAY_20261121.md`. On main: the guard `inner_episode_trainer.py:71`, `:497-498`; to-do entry `docs/TODO_CONSOLIDATED.md:117` (remove the guard and port y-normalization; gates NN-Q and NN-A are Beta's condition, whether they still apply is Michael's ruling). Port normalization first or in the same change: lifting the guard alone reproduces the old bad result. Private branch `selfplay-nn` (`1338194`) holds earlier agent work: read it first.
4. **Step 2 repair:** Step 2's tuned settings must reach Steps 3 and 5. Private branch `step2-repair` (`930fa8b`).
5. **As many tree models at once as fit (Step 5).** Measure card against processor first. W3's identity records are keyed by model id and use run-local staging, so this item can rely on them; what it must still do is listed in `docs/drafts/unit_w/DESIGN_FLAG_MODEL_BINDING_20261127_REV2.md` section 5.
6. **Loop wiring:** Steps 1 to 6 as one loop under WATCHER (Michael, 27 Nov: "Steps 1-6 are almost a callable script that can run whenever required- watcher the inteligence"). Parts:
   - (a) Links found not connected on main (status, `docs/TODO_CONSOLIDATED.md:109-115`): WATCHER does not start selfplay or Chapter 13 after a run; selfplay's proposer returns the settings unchanged (`policy_conditioned_episode.py:373-382`); an accepted selfplay result does not change Step 1's settings (`chapter_13_acceptance.py:221-232`); selfplay scores itself on stand-ins, not back-draw results. Michael has not yet ruled whether the proposer and the acceptance link belong to item 3 or item 6: bring it to him with the item 3 plan.
   - (b) **One folder per lottery** (Michael's "test lottery" idea, 27 Nov 16:02): inputs and outputs of a lottery live inside its folder, every step takes the lottery as a setting, results carry its name and hash, loaders refuse a mismatch. This is what keeps practice streams and PIECE-MATCHER material apart from the real draws. Preliminary note: `claude/NOTE_TEST_LOTTERIES_AND_SEPARATION_20261127.md`. First step: one read-only agent lists every fixed path in Steps 1 to 6.
   - (c) The runner that takes a test lottery through Steps 1 to 6 and the grader, and the switch register (practice note PRAC-3, PRAC-4).
7. **Walk-forward comparison** `01_sieve_on` against `00_base` (about 9 h per variant on VM101's card; needs Michael's go).
8. **Practice streams and PIECE-MATCHER scout.** The library is built and parked on the private branch `practice-streams` (`f2c3b1e`), not landed. What stays here after item 6 takes the runner: landing the library, the measurement ladder on practice streams, the scout model, and the real-data run around the two anomaly windows (needs Michael's go). Waiting on Michael: Q2 to Q5 (lead's recommendations given 27 Nov, in the note, not yet answered) and Q1 asked again; and whether the scout plan is what he meant.

Separate track, **scraper (6-P2)**: unchanged. Design only; brief REV6 must be corrected before any build. The dataset ends 2026-02-26 midday.

Small items:
- **Full diagnostics as the default** (`--diagnostics-level full` manifest entry; owner yes 23 Nov). Small, and it lets tree flags name their model. Lead's recommendation: land it as its own small item.
- Owner question open: prune the `diagnostics_outputs/<run id>/` staging folders with the diagnostics history cap, or keep them (about 1 MB each)?
- Open, small: the ordered failed-flag summary prints at the next run's start, not the end of the same run (Beta X-W2-HOOK R2 Q8).
- Status found today, not changed: compare-models children get no `--device`, so on a processor-only run the catboost child fails (`meta_prediction_optimizer_anti_overfit.py:263-269`, `:1174`, `:3196` on `14815a7` numbering).
- Closing notes to Beta still owed: benching; LL-7/LL-8.
- The Beta relay should ignore the two rig console logs in `logs/` (it once reported BOUNDARY VIOLATION because they changed).
- Carried over: `cluster_notify.sh` always exits 0; lead L-11 to `docs/LEADS.md`; pointer-swap fix in `miner/dataset_authority.py`; the LL-7 test's fixed tolerance.
- Private branches still parked on origin (list of 24 Nov, `claude/TFM_SESSION_HANDOFF_20261124.md` section 5): `e2e-map`, `e2e-vote`, `ch14-learn`, `step2-repair`, `selfplay-nn`, `ch14-diag`, `practice-streams`, `pm-record`, `pwc-offset`. Check which have landed since before relying on that list.
- Clean-up of worktrees and proof clones: add `~/tfm_worktrees/w3_binding_design` (keep `data/w3_fix1/real*/` result files until Michael says), `_proof/w3_14815a7*`, `_review/w3_20261127/`, to the earlier list (`_proof/1b_a85adb1*`, `w1_8128dcb*`, `w2_5f6c192*`, worktrees `1b_step6_nn`, `w2_watcher_hook`).

**Lead's view of priority (27 Nov):** longest outstanding is item 3 (on the to-do lists since S145). Highest priority is item 6: TFM is a learning system and the loop is not closed. Keep the order, and scope item 3 so it feeds item 6.

## 3. Owner's words this session (verbatim; what they decide)

- 10:41: "lets make sure we are working from the todo list- the gpus on eus are available and when you need the rigs 6600-6600b-6600c they are ready to boot up at your discretion- the gpu psus are on". **Decides:** work from the list; the rigs may be booted at the lead's discretion (still tell him before a card run).
- 12:29 on the patch having no switch: "Would we ever need" it, then 12:35: "I was referring to testing". **Outcome:** no separate switch; the manifest keys are the off.
- 12:43 on feedback speed: "But self play allows unlimited plays throughout the past and future". **Decides:** do not describe TFM's feedback as limited to two live draws a day; selfplay on back draws is real feedback at volume.
- 12:45: "So, as implemented our self learning is pattered after alphago and is in the coding steps". Lead's answer, not disputed: the design is; the loop is not closed in code yet (section 2 item 6).
- 12:49: "Yes" (one short card run for the compare check). 15:13: "proceed" (the repeat on the final code).
- 13:49: "we seem to be failing in that beta loop". **Outcome:** the attack-agent rule (section 0 step 3).
- 15:19: "why so slow?" **Outcome:** touched suites only for agents; proof phases side by side; check at the expected finish time, not every 15 minutes.
- 15:24: "what do i need to update in the tfm instructions or skill.mb so that us use more than one agentic agent when possible vs. one". **Outcome:** the parallel-agents paragraph in the project instructions (he added it) and `CLAUDE.md` (`33f21ea`).
- Landing: he ran `w3_land.sh` and the commit and dual push himself at 15:46.
- 15:58: "your vision sounds very solid- Steps 1-6 are almost a callable script that can run whenever required- watcher the inteligence". 16:02: the "test lottery" idea (verbatim in the note). 16:05: "lest get a preliminary document written up and placed properly in the todo list- i think we stll have some other high priority things to do first." **Decides:** the note is written and placed (items 6 and 8); it is not next.
- 16:05: "do you think that we need to run the steps once more to verify everything is still working or do we need to wait?" Lead's answer: a short check run of Steps 5 and 6 through the real WATCHER now, the full run after items 4 and 6 (section 2 item 0). His go for the card run is not yet given.

## 4. Mistakes this session (so they are not repeated)

1. Ran one agent at a time all day, though Michael's rule of 25 Nov says to task agents in parallel. Cost about two hours.
2. Read the build agent's code before the Beta round and did not flag two double reads that were in the diff. Beta found them.
3. Had each agent run the full suite list both ways, then ran it again in the proof: the same suites six times.
4. Polled every 15 minutes instead of checking at the expected finish time.
5. Described TFM's feedback as "twice a day", which ignored selfplay on back draws. Michael corrected it.
6. Listed "Practice streams. Waiting on your answers to Q2 to Q5" without saying what practice streams are or what the questions were. Michael had to ask.

## 5. Rigs and cards

rig-6600 and rig-6600b: off since 26 Nov 21:17. rig-6600c: Michael's. Zeus on. No rig was used. Two card runs on VM101's card, with Michael's go, about 85 s each.

## 6. Credits

api-agent, all Opus. W3 build $21.47; fix pass 1 $3.05; fix pass 2 $10.17. Session total $34.69. Spent $134.54, available $80.46 at 15:06 PST.
