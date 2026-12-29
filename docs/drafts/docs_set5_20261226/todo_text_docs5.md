# Documents set 5 (l236a, corrected by l237a): the texts that todo_edit_docs5.py puts into docs/TODO_CONSOLIDATED.md

=== S0 ===
**The four tracks on 2026-12-27** (documents set 5, held against main at `72128a7`, correction 2's lines at `9691f25`; each statement with its proof in `docs/drafts/docs_set5_20261226/PAGE_l236a.md`). Nothing here measures hit rate.

- **A, production.** Works, in the practice workspace on made-up draws: TFM predicts, seals and grades by itself; it retrains by itself, checking a retrain against the live model first, only where WATCHER's approval is switched on in that workspace with the owner's yes for that run (on main `trigger_approver.retrain` ships at `person`). On main but off: the loop on real draws, waiting for the scraper's page readers (not written), the first real release and the owner's go. Next: reading the third practice run, stopped on the owner's order after 211 graded draws with correction 2 switched on (below); and the parts released for building (owner 2026-12-27, 2:16 PM), each off by default and none landed when this was written: the full rerun after a regime day with the write-back of grades, for practice; the seal's check against the draw time; the judged model kept beside the one trained again on all draws. Held: any further practice run, until the owner's own yes for it. (rows B234, B235, B238)
- **B, selfplay.** Works: nothing runs by itself yet; one command plays one round on made-up draws, not yet used for a real play. On main but off: several windows in one search; its open findings are closed first. Next: building the search with several windows, and WATCHER starting a round while TFM is idle. Held: every selfplay round, the first real one included. (rows B32, B41, B169)
- **C, machine learning.** Works, in practice: the four families train on made-up draws with their history kept, attribution runs after each cycle, and the walk-forward diagnostics count each vote against its own draw. On main but off: correction 2 (below; used in the third practice run only), and the walk-forward gate's apply switch, until its first real test and the owner's go (the four owner answers that the M1 table names are in no row). Next: what the third practice run shows; and parallel training, active priority (`docs/drafts/docs_set5_20261226/PARALLEL_TRAINING_SCOPE_20261227.md`): its steps P1 (the four families side by side) and P2 (the folds) are released for building (owner 2026-12-27, 2:16 PM), processor-only tests on made-up data; P1 is built, off by default, not landed; P2 is not begun; no measurement on a card without his separate yes. Held: Step 3's false zero (row B240), deferred on 2026-12-27; changes to models, inputs, settings search, acceptance limits, sieve. (rows B203, B240)
- **D, console.** Works: the page shows a practice run's story, its training history, and TFM's pools beside random pools and plain chance, on made-up draws; it only reads. On main but off: the receiver that would take records in; today they are copied by hand. Next: whether a pool-hit percentage can be calibrated; until then "Not yet calibrated" (the owner, 2026-12-25). Held: nothing; no real draw has been released. (rows B111, B118, B138)

Correction 2 of the training alignment: landed `9691f25` on 2026-12-27, on main but off. Team Beta, 2026-12-27: "NO MATERIAL OBJECTION TO LANDING CORRECTION 2", accepted "for controlled synthetic practice only". What turns it on: a practice workspace set up with it, and the owner's yes for that run. Its first use: the third practice run (M1 item 55), on the owner's word of 2026-12-27, 10:41 AM: started 10:42 AM on VM101 alone with 300 made-up draws planned, WATCHER approving its retrains in this run only; stopped on the owner's order of 5:20 PM after 211 graded draws; four retrains, the first refused, three accepted; every record kept (`~/practice_third`, its list of sums beside the advisor's handover). It is a finished record of 211 draws, not of 300. Real draws are as they were.
The execution board in the four-track plan v1.4a (its sections 3 to 5) is a snapshot of 2026-12-23; today's state is these four points, the M1 table (project page `claude/M1_TABLE.md`) and the sessions' boards. The text of v1.4a is not changed.
Held across the tracks, and in no row of this list: M1 item 47 (WATCHER switches rigs on), item 45's power side with every rig power setting, and no Claude or Codex API credits until the owner says so (from the M1 table of 2026-12-26; no tracked file holds his words for these three).
=== end S0 ===

=== S1 ===
**Count of 2026-12-27 at `9691f25`:** open 323 in all (204 with a column, 119 without); 45 not decided by their words; PARKED 8; closed 152 (DONE 145, of them 1 RECORDED by a dated note; SUPERSEDED 7); 528 rows. Made on the list as this edit leaves it (documents set 5, corrected), by `docs/drafts/docs_set5_20261226/count_rows_l236a.py`, which reads only and prints that sentence and the table. In the table the UNKNOWN column holds both kinds that name no column: the 119 open rows and the 45 not decided, 164 in all. Each row is counted once, by its own words: a dated note of 2026-12-26 that says RECORDED, SUPERSEDED or DONE decides first (RECORDED is counted in the DONE column, as the count of 2026-12-07 counts a record with nothing left to do); then the newest part of its status that gives a verdict (an explicit "counted X", "waits on X" or "OPEN (X)" first, then SUPERSEDED, PARKED, open words, closed words; a landing that is switched off or off by default counts as open). No column is guessed; the UNKNOWN rows are named in `docs/drafts/docs_set5_20261226/PAGE_l236a.md`. Section 3 takes its column from its "Waits on" cell; section 4 stays UNKNOWN unless a note settles it.

| Section | FLEET | QUESTION | LEAD-RECOMMENDS | HAND | CLEANUP | REVIEW | NONE | PARKED | DONE | SUPERSEDED | UNKNOWN | Rows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 Build order | 1 | 0 | 0 | 1 | 0 | 3 | 0 | 1 | 30 | 0 | 23 | 59 |
| 0b (A) built, not on main | 1 | 0 | 0 | 0 | 2 | 0 | 7 | 1 | 3 | 0 | 12 | 26 |
| 0b (B) open items and owner questions | 2 | 0 | 0 | 6 | 5 | 4 | 38 | 1 | 105 | 2 | 77 | 240 |
| 0b (C) evidence held only in scratch | 0 | 1 | 0 | 0 | 36 | 0 | 1 | 0 | 1 | 0 | 40 | 79 |
| 3 (a)-(c) | 10 | 0 | 0 | 3 | 0 | 23 | 12 | 2 | 1 | 1 | 1 | 53 |
| 3 (d)-(e) | 0 | 1 | 0 | 1 | 0 | 17 | 7 | 0 | 2 | 2 | 1 | 31 |
| 3 (f) | 1 | 0 | 0 | 2 | 0 | 17 | 2 | 3 | 2 | 0 | 2 | 29 |
| 4 Unknown | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 8 | 11 |
| **Total** | **15** | **2** | **0** | **13** | **43** | **64** | **67** | **8** | **145** | **7** | **164** | **528** |

**How the total moved:** the table of 2026-12-07 below (redrawn 2026-12-10 at 419 rows) was made by readers; the same script run on the list as it stood when that table was redrawn (`da96766`) finds 418 rows. Since then 111 rows were added (49 of them are closed now) and 12 rows that were there then are closed, 3 of them by the notes of this edit (B130, and in section 3 the TensorBoard row and the launcher notes); one row of then is not found again under the same words. The columns of the two tables are not comparable one by one: UNKNOWN is 11 there and 164 here, because the readers put a column on rows whose words name none.
=== end S1 ===

=== S2 ===
**Can start today, 2026-12-27 at `9691f25`** (documents set 5, corrected; the rows read at `72128a7`, since then only B235, B240 and B241 changed; by the rows' own words, M1 first, then M2, then the rest). "Start" means begin the work. After each M1 and M2 line: who has to say yes, nobody, the owner, or a named row it waits on. Nothing held by the owner's word stands here; it is under **Held** below. Rows taken off this list by a dated note of 2026-12-26 (B130, and in section 3 the TensorBoard row and the launcher notes of 2026-12-07) are named in `docs/drafts/docs_set5_20261226/CHANGES_l237a.md` with their proof. This list sets no order of work.

*M1*
- Correction 2 of the training alignment (M1 item 63): landed `9691f25` on 2026-12-27, off by default; not a start. Its first use, the third practice run, ended on 2026-12-27 after 211 graded draws — nobody; its records are read next
- B136: Step 5's exit when every family fails is on main (its note of 2026-12-26); left: check the row's own "Done when" — nobody, by its words
- B145: Step 3's job file of its own for each run, choice (a) made, nothing built — nobody, by its words
- B139: what the row still names (G1 with the first program that writes such lines; the Drive copy; the image rules) — nobody for G1's lines; the rest as the row says
- B8: make the canonical model loader Chapter 13's default, as the owner answered on 2026-12-07; not done — nobody, by its words
- B129: the limits stated for the owner — the owner
- B118 (c): the calibration of the pool-hit figures — nobody, by its words
- The road for real draws (M1 items 1, 4 to 7 and 19; rows B78, B230, B176, C25): the four page readers, not written — the owner (page addresses and limits)
- The loop on real draws (M1 items 16 and 18; row B238) — waits on the road above, then the owner's go
- The walk-forward gate's apply switch (M1 item 28; row B203) — the owner's go, after its first real test (the four answers that the M1 table names are in no row)
- WATCHER approving retrains on real draws (M1 items 25, 26 and 59; rows B225, B234, B235): the owner's ruling stays that the live model is trained again on all draws behind the check (2026-12-27, 2:16 PM), and the judged model is kept beside it as the reference (2:22 PM); released for building with made-up data — its use on real draws is held by the owner
- The full rerun after a regime day (M1 item 27; row B236): released for building, practice only (owner 2026-12-27, 2:16 PM) — nobody to build it; the owner to switch it on
- Grades back into the search history (M1 item 22; rows B161, B213, B214): released for building together with the rerun above — nobody to build it; the owner's call on the switch
- The seal's check against the draw time (M1 items 52 and 53, in no row): released for building, off by default (owner 2026-12-27, 2:16 PM) — nobody to build it
- The service that starts the loop again after a reboot (M1 item 58, in no row): a unit text with a guide, no program line — the owner installs it, when a real workspace exists
- One Telegram text when WATCHER has used up its retrains without a hit (`CAP_REACHED`; ruled 2026-12-24) — nobody
- Not a start, met: M1 item 42, a retrain must include the new draws. By reading on `9691f25`: practice and real mode always train on the version just graded (`pinned`); the road outside the loop by item 59 once `retrain_histories.mode` is on. No code

*Active priority beside M1 and M2 (the owner, 2026-12-27, 2:05 PM)*
- Parallel training, the four families side by side, then folds, then two cards (section 0, "Step 5 trees in parallel"; section 3, "vmap batching for selfplay" and "Phase 3B"): scope and order in `docs/drafts/docs_set5_20261226/PARALLEL_TRAINING_SCOPE_20261227.md`; P1 and P2 released for building (owner 2026-12-27, 2:16 PM), nothing landed — nobody to build them; the owner for each landing, for any measurement on a card, and for the steps behind them

*M2*
- B44 with B15: selfplay trains all four model families, by the owner's answers of 2026-12-07; released again 2026-12-27, 2:16 PM; built, not landed — nobody; every selfplay round stays held
- B32: build D2 to D4 and D6 to D7 of the search with several trials (D5 to D7 confirmed by the owner 2026-12-09) — nobody, by its words
- B169: the open U-34 findings, their own round with an attack and a Team Beta review; the switch stays off until the row is closed — nobody, by its words
- B148: U-34 recovery from the causes that end a study, not built — nobody, by its words
- B37: what is left is on row B169 — waits on B169
- B41 (2): WATCHER starts a play while TFM is idle and hands it back before the next draw, not built — nobody to build it, by its words; the plays it would start are held
- B104: the hand-back evidence and build; its answer to Team Beta on Q3 is parked by the owner until the scraper exists — nobody, by its words; the plays are held
- B40: fresh checkouts other than a selfplay play still need two files by hand — nobody, by its words

*The rest* (rows counted NONE in section 1). Nobody has to say yes to any of these, by their own words.
- A4: land the Step 2 diagnostic harness and its selftest as a tracked diagnostic
- A5: port the Step 2 feature contract onto item 4's path, with one real Optuna keying test and its own Team Beta request
- A9: retire the S173 first-fault hooks and the S171 throttle with a record; the branch stays on the private remote
- A12: land the loop overview v1.1 with its appendix brought to current main
- A17: send the LL-7/LL-8 closing note to Team Beta
- A24: no Phase B of the dashboard's miner page; fold the miner view into the Observation Console
- B1: delete the Step 2 launcher's code push (its targets come from the execution set; the three fixed addresses stay only with `TFM_RIG_PROFILE=config`, `run_scorer_meta_optimizer.sh:266`); fix or remove `--legacy-scoring`
- B2: Step 2 refuses a survivor generation with no rows and a study whose every trial is rejected
- B3: confirm or build that Step 3 uses the same label recipe with Step 2's applied settings on as off
- B4: take the unused `max_offset` out of Step 2's search
- B5: put the Step 2 settings digest into Step 5's WATCHER fingerprint
- B6: record a `--dropout` override, as R-22 does: on main already, read 2026-12-27 (`final_fit_settings.overrides`, `meta_prediction_optimizer_anti_overfit.py:4166-4181`, from `d6b2e54`); left: the row's closing line
- B7: carry the four answers into the learning-loop plan; count evening draws as a separate comparison stream
- B22: Chapter 14: prune moves files instead of deleting them; the dead-unit default; the training health log on
- B26: Brief II: build the answers of 2026-12-07; shortcut A12 was never asked
- B87: WATCHER skips `stop()` under `--no-llm`; reword one setting's description (the 500-character fix is the owner's hand)
- B93: refuse a short calibration run with another seed and a config that is not committed; give the vote child and the grader a dataset prefix
- B95: WATCHER halts and reports when its own preflight check fails
- B96: a connection time limit on both Step 2 ssh calls; an agent drafts the manifest fix, the owner lands it by hand
- B115: carry out the console's four answers of 2026-12-07 (light monitoring, `/training` on the console, a durable record of what WATCHER applied, aggregates only)
- B121: give XGBoost the same record of chosen and built final-fit settings as the other three families
- B122: Step 1's trial history records 0 survivors on the miner route; record the real counts
- B126: hold Team Beta's wider console vision against rows B110 to B115 before adding items
- B138: seven small edges of the console's copy scripts; two of them before the receiver is switched on
- B141: a Step 5 compare retry in the same second replaces the earlier run's evidence; normal priority
- B142: Step 5 compare: check the archived model's hash against the sidecar's, about five lines (with row B35)
- B146: the Step 1 warm-start pin check, built in an agent folder and not landed: its new ceiling, an attack, Team Beta, a proof
- B147: find why the land-defaults compare test once hung on a pipe; no hang in four later runs
- C15: land the landing check's work-folder rule with its wider form; eight questions of its guard fix
- §3 "Bundle Factory Track 2": three of the advisor's context functions return empty lists
- §3 "Feed `results/` trial history to the Strategy Advisor"
- §3 "`_record_training_incident()` is defined and never called"
- §3 "Skill revision owed": the fact file lacks EXEC-PIN-1, SR-3 and the stale-root fact; the owner installs the copies
- §3 "Step 0 (TRSE) has no chapter"
- §3 "Three binaries in `docs/` unread": the k-folds review may hold a ruling
- §3 "Chapter doc sync": Ch12, Ch13 and the operating guide (Ch12 to Ch14 and the README partly done)
- §3 "`THRESHOLD_GOVERNANCE.md` still gives a 1K–10K survivor target"
- §3 "Chapter 2 VIR-6 residual": the bodies of the 40 kernels other than java_lcg are unread
- §3 "P0-A": canonical feature manifests and the removal of the duplicated static feature lists (partly done)
- §3 "P0-B": Step 3's exact metadata guard, failing closed (partly done)
- §3 "Step-3 output validation floor is `< 46`" against a contract of 91 and 89 features
- §3 "`full_scoring.json` declares 26 GPUs"; the frozen set is 25
- §3 "Skip-output work": first settle whether a hit mask reaches the host (the schema change goes to Team Beta)
- §3 "DEP-ABI-V2-NPZ-SEMANTICS": read every user of `offset` before a nonzero generator phase is allowed
- §3 "sklearn feature-name warnings in Step 5"
- §3 "`run_with_config` writes `[]` and prints success"
- §3 "Threshold optimization heatmap" and the other plots after a run (Display 2.1, 2.2)

*The rest that waits on a named row, by its words*
- B131: grading evening draws, a design and then the build — waits on row C25 (the scraper's first form)
- B132: the walk-forward comparison of the two dataset versions — waits on rows C25 and B48; the owner says yes before the main dataset changes
- §3 "Attribution activation P0-C": on in practice; left: the canonical loader as the default (row B8) and a report on real draws — waits on row B238

*Wanted? not decided by its words* (read whole on 2026-12-26; none closed on a guess)
- B47: the owner's own reading of the Zeus crashes (a power supply too small); his yes of 2026-12-07 makes it a row for his own hand; whether an agent has anything to do is not said
- B94: its package landed `c832b4f` and the row has no landing line; whether that commit does exactly its Q2, Q3 and Q5, and the two checks Team Beta asked for, was not checked
- B99: what is left is that a retry value below 0 means "off"; by reading, WATCHER then retries nothing and only its message names 0 alone; whether more is wanted is not said
- B124: corrections to the Run 3 runbook; Run 3 and the run07 series have run since and part (2) is applied; whether that runbook is still used is not said
- A8: PIECE-MATCHER's own list, kept off TFM main by the owner; not work on TFM
- §3 "Chapter 14 Phase 4: dashboard charts": the console's `/training` shows the training history now; whether that covers charts 4.1 to 4.8 was not checked
- §3 three named documents that were never written (the feature contract to-do and two proposals); whether they are still wanted is not said

**Held** (by the owner's word; not startable)
- Any further practice run: the owner's own yes for each. The third one (M1 item 55), on his word of 2026-12-27, 10:41 AM: started 10:42 AM on VM101 alone with 300 made-up draws planned, WATCHER approving its retrains in this run only; stopped on the owner's order of 5:20 PM after 211 graded draws; four retrains, the first refused, three accepted; every record kept (`~/practice_third`, its list of sums beside the advisor's handover). It is a finished record of 211 draws, not of 300
- Row B240, Step 3's false zero: deferred on 2026-12-27 by Team Beta's text that the owner posted at 10:00 AM ("B240 remains recorded and may be reconsidered once the practice experiment is underway"); that run has ended since; nothing is built before the owner's word
- Every selfplay round, the first real play of row B41 included
- No change of the four model families, the 89 inputs, the neural net, the search of settings, the acceptance limits or the sieve's mathematics (section 0, 2026-12-26, 2:52 PM)
- M1 item 61, the learner's sandbox: set aside (row A26)
- M1 item 47 (WATCHER switches rigs on), item 45's power side and every rig power setting; no Claude or Codex API credits until the owner says so (section 0; from the M1 table of 2026-12-26; in no row)
- The 8 rows counted PARKED in section 1

**As of 2026-12-01, history.** The list below is the one of 2026-11-11 and 2026-12-01, kept whole.
=== end S2 ===

=== B136 ===
[2026-12-26 (documents set 5, held against `72128a7`): the package this row describes LANDED `f8bedee` (2026-12-15), and the row had no line for it. On main: `STEP5_ALL_FAMILIES_FAILED_EXIT = 3` (`meta_prediction_optimizer_anti_overfit.py:84`), and WATCHER's loop-back reads `step5_all_families_failed_exit_code` 3 (`watcher_policies.json:250`, `agents/watcher_agent.py:1330`). The row's own "Done when" (a run in which every family really failed exits 3 and WATCHER loops back) was not checked here, and nothing is closed by this note. It stays OPEN under NONE]
=== end B136 ===

=== BUILD ===
**Correction 2 of the training alignment** (documents set 5): landed `9691f25` on 2026-12-27, for practice only, off until a practice workspace is set up with it and the owner says yes to that run; so set up for the third practice run of 2026-12-27, which the owner stopped after 211 graded draws. Team Beta, 2026-12-27: "NO MATERIAL OBJECTION TO LANDING CORRECTION 2", accepted "for controlled synthetic practice only".
=== end BUILD ===

=== B130 ===
[2026-12-26 (documents set 5, corrected): SUPERSEDED. The plan v1.2 that this row takes as a guideline was replaced by the four-track plan v1.4a on the owner's authorization of 2026-12-23 (block 7:31 PM of `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`); tracked at `72128a7` in `docs/TODO_CONSOLIDATED.md:357` and `CLAUDE.md:122`, both of which call `docs/BETA_FOUR_TRACK_STRATEGY_v1_2_20261209.md` historical. The track tags it owed are on the rows (its note of 2026-12-10 10:40). Not a start; no old text removed]
=== end B130 ===

=== TENSORBOARD ===
[2026-12-26 (documents set 5, corrected): SUPERSEDED. On 2026-12-07 at 20:34 the owner said yes to the lead's answers, Q7 among them: no TensorBoard (`OWNER_RULING_lead_recommends_20261207.txt`), recorded on row B22, at `72128a7` `docs/TODO_CONSOLIDATED.md:420`. Not a start; no old text removed]
=== end TENSORBOARD ===

=== LAUNCHER ===
[2026-12-26 (documents set 5, corrected): RECORDED. Three lessons for whoever runs the API-agent launcher; by this row's own opening words not TFM code (`docs/TODO_CONSOLIDATED.md:980` at `72128a7`), and it names no TFM work to start. The lessons stay here as written; no old text removed]
=== end LAUNCHER ===

=== TREES ===
[2026-12-27 (documents set 5): ACTIVE PRIORITY (owner 2026-12-27, 2:05 PM), beside M1 and M2; its first step, the four model families side by side (P1), RELEASED FOR BUILDING (owner 2026-12-27, 2:16 PM); built, off by default, not landed. Then the folds side by side (P2). Scope and order: `docs/drafts/docs_set5_20261226/PARALLEL_TRAINING_SCOPE_20261227.md`. No measurement on a card without his separate yes. Counted FLEET]
=== end TREES ===

=== FOLDS ===
[2026-12-27 (documents set 5): ACTIVE PRIORITY (owner 2026-12-27, 2:05 PM), beside M1 and M2; step P2, the folds side by side, RELEASED FOR BUILDING (owner 2026-12-27, 2:16 PM), behind P1, with today's fold program and fold numbers from the split first; the page proposes no vmap; not begun. Scope and order: `docs/drafts/docs_set5_20261226/PARALLEL_TRAINING_SCOPE_20261227.md`. Counted FLEET]
=== end FOLDS ===

=== PHASE3B ===
[2026-12-27 (documents set 5): ACTIVE PRIORITY (owner 2026-12-27, 2:05 PM), beside M1 and M2, "prioritization and preparation": step P4 of the page, trees on many processor cores, to be measured before anything is built; the four families side by side are P1. Scope and order: `docs/drafts/docs_set5_20261226/PARALLEL_TRAINING_SCOPE_20261227.md`. Nothing is built or measured before the owner's yes. Counted QUESTION]
=== end PHASE3B ===

=== NJOBS ===
[2026-12-27 (documents set 5): ACTIVE PRIORITY (owner 2026-12-27, 2:05 PM), beside M1 and M2, "prioritization and preparation": this row's remaining question, Phase 3B, is step P4 of `docs/drafts/docs_set5_20261226/PARALLEL_TRAINING_SCOPE_20261227.md`; the row itself stays superseded]
=== end NJOBS ===
