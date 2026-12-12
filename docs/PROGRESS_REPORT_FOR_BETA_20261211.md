(Project-doc copy of `~/tfm_inbox/PROGRESS_REPORT_FOR_BETA_20261211_DRAFT.md` on VM101, 512 lines, sha256 starts `99c2e08cde11c65a`. Michael gave this text to Team Beta himself on 2026-12-11; Beta's disposition is `claude/BETA_PROGRESS_REVIEW_3_DISPOSITION_20261211.md`. Saved by the lead on his 08:20 instruction. One known error is left as Beta read it: the heading of the lead's additions says 08:25 PST; they were written at about 08:04 PST.)

# Progress report for Team Beta, 2026-12-11

From Team Alpha, answering sections 4 and 5 of Beta's Progress Review No. 2.
Written by documents agent s256a. State: main `6ccc4f3`, lane board of 2026-12-11 07:39 PST.
DRAFT: the owner reads it before it goes to Beta (RF:321-343).

Nothing here measures hit rate. This report gives no verdict on whether TFM works.

**How to read the sources**

| Short form | Means |
|---|---|
| TODO:n | `docs/TODO_CONSOLIDATED.md` line n, at `6ccc4f3` |
| RF:n | `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` line n (main tree; git-ignored, so not in the public clone) |
| BOARD / LOG:n | `logs/lane_board/LANE_BOARD.md` / `BOARD_LOG.txt` line n (git-ignored) |
| run s252a | `~/.local/state/api-agents/runs/<date>-s252a/report.md`, "Result" part |
| DESIGN:n | `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md` line n |
| LEDGER | `docs/exchange/LEDGER.md`, row named by thread and round |

"Not on record" means the records this agent was allowed to read do not hold the fact.

## Prior record

1. **Searches run:** `git log --since="2026-12-09 00:00"` with file names per commit; `git show` of the master list at `1b33964`, `dcbd478` and `6ccc4f3`; a row count by script over sections 0, 0b, 3 and 4 of the master list; `grep` for single rows; LEDGER, DEFERRED.md and the Beta reviews since 2026-12-09; the lane board; seven owner ruling files of 2026-12-09 and later; reports of agents s180a to s252a (cost line of every report, Result part of the ones cited). The full list is in `SOURCES_s256a.md`.
2. **Documents that decide the subject:** the owner's ruling of 2026-12-11 07:38 (RF:321-343); row B130 (TODO:340).
3. **Labels:** every item here is ALREADY RECORDED. No item is NEW except the counts. No item CHANGES A RULING. The persistent-workers answer changes a certified rule, and the owner has already made that change (RF:302-319).
4. **Not searched:** `docs/PROJECT_FILE_CATALOG.md`, TB rulings, proposals, chapters and other audits, `docs/BACKLOG.md`; the rigs, Zeus, SER8, Google Drive, the private repository, and the handoff addenda (project documents, not on this machine). The owner limited this report to existing records and ruled out a re-audit.

## Two things to tell Beta first

**Persistent workers (U-34 option b): all four questions are answered.** The owner's words, RF:302-312 (entry of 07:28; he refers to it as 07:27):

> Persistent workers: yes to all four.
> 1. The 180-second recovery budget restarts after each completed trial. Record that this changes the certified cumulative rule, and why.
> 2. Rig workers recompile kernels every trial; the 3080 Ti keeps its kernels. Record the 4-of-4 warm / 0-of-8 cold fault lead as the reason.
> 3. First build: a failed commit ends the study, and a worker that dies between trials is not replaced. Both name the cause.
> 4. Send the design note to Beta as its own exchange, after the current queue. Include the rig starter in the build order.

- Item 1 changes the certified rule "cumulative across all episodes" (`docs/TFM_PROJECT_FACTS_SKILL.md:1883`). The reason on record is a lead note, not the owner's words (RF:319): without the restart, a healthy worker in a long study leaves once its small losses add up to 180 s.
- Item 2 rests on lead L-7, which is OPEN (`docs/LEADS.md:507-509`, tally `:590-592`).
- The design note is being brought up to these answers now (run s257a, running). It is designed, not implemented.

**B109 has landed with its switch off.** Commit `6ccc4f3`, 2026-12-11 07:33, by the owner by hand. `watcher_policies.json:203` reads `"mode": "off"`. `tests/test_why_report_flags.py` is outside the bytes Beta reviewed, and the commit message says so.

---

# A. Master TODO

## A.1 Counts

Rows are counted by the class the list itself gives them. No row was re-judged. PARTLY rows count as open; that is the list's own rule (TODO, section 1, "Recount 2026-12-07").

| Count | Entering Dec 9 (`1b33964`, 12-08 17:22) | Baseline (`dcbd478`, 12-09 21:54), as printed | Baseline with B77 counted DONE | Now (`6ccc4f3`) |
|---|---:|---:|---:|---:|
| Total rows | 416 | 417 | 417 | 422 |
| Open | 295 | 292 | 291 | 296 |
| Completed (DONE) | 97 | 101 | 102 | 102 |
| Parked | 10 | 10 | 10 | 10 |
| Superseded | 3 | 3 | 3 | 3 |
| Unknown | 11 | 11 | 11 | 11 |

- **Script check:** 417 rows at `dcbd478` and 422 at `6ccc4f3`, the same as the list. The track tags on open rows also add up to 296.
- **B77:** the baseline table does not count B77 as done, although its own note of that evening says DONE. Agent s196a corrected this on 2026-12-10 (TODO, section 1, s196a note). Both figures are shown.
- **The printed table is behind.** It shows 419 rows and 293 open. Three later notes in section 1 add B131, B132 and B133, which gives 422 and 296.
- **History tables:** sections 5 and 6 of the list hold 38 superseded and 53 done rows from 2026-11-11. The list does not add them to the counts above.
- **Currency:** the list was last brought current on 2026-12-10 19:05 (landed `a1f7597`). Rows B94, B109, B123, B37, C25 and B133 do not show later events, including the landing of B109.

**Open rows by what they wait on**

| | FLEET | OWNER question | HAND (owner's hand) | CLEANUP | REVIEW | NONE | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Entering Dec 9 | 23 | 0 | 17 | 69 | 58 | 128 | 295 |
| Baseline as printed | 21 | 0 | 15 | 69 | 58 | 129 | 292 |
| Now | 21 | 0 | 14 | 69 | 58 | 134 | 296 |

**Open rows by track tag (now):** A 111, B 12, C 30, D 12, X 131.
**By lane tag (now):** Step 1 43, WATCHER 34, Step 5 24, Documents 24, Selfplay 13, Console 12, Scraper 9, no lane 137.

## A.2 Requirements added since December 9

| Row | Requirement | Reason on record | Source |
|---|---|---|---|
| B128 (on Dec 9, before the baseline commit) | Record per-epoch NN training history | The eleven Step 5 experiments recorded no per-layer gradient or activation history | TODO:338; `601aa61` |
| B129 | WATCHER as the autonomous operator | Owner 2026-12-10: "The goal is automony- A human wont always be there" | TODO:339; RF:18, RF:22 |
| B130 | How work is run: lanes, board, track tags | Owner approved the lane board and lanes, 2026-12-09 22:19 | TODO:340; RF:10 |
| B131 | Grade evening draws | Owner: "evening draws are meant to be counted" | TODO:341; RF:114-119 |
| B132 | Compare the dataset with and without the 1992-1999 draws | Owner: put it on the list "so 'beside' does not become permanent by default" | TODO:342; RF:125-128 |
| B133 (HIGH) | A damaged seal must never pass as "not sealed" | Owner, after s217a measured it: a draw with a valid pool could drop out of the hit count unnoticed | TODO:343; RF:212-215 |

Five rows were added after the baseline commit (B129 to B133). None was removed.

**Work recorded without a row of its own:**
- The one-dataset repair (audit B2) is recorded inside B129, B130 and C25.
- The per-swap check is recorded inside B129 (TODO:339).
- A left-over result file from a dead rig is merged in default mode, on main too. Agent s250a said it deserves its own row (run s250a, target 3). No row was found.

## A.3 Requirements closed, with evidence

| Row | Closed by | Evidence |
|---|---|---|
| Step 0-6 test pass | `601aa61`, 12-09 08:26 | Run 3 series of 12-08; owner 17:07 "#4 Yes" (TODO:136) |
| B127, stale boot text | `601aa61` | `CLAUDE.md` section 3 fixed in `6557cae` (TODO:337) |
| B67, questions on runs 1-3 | `601aa61` | Run 3 ran in the Run 3 series (TODO:277) |
| B100, `CLAUDE.md` boot text | `601aa61` | `6557cae` (TODO:310) |
| B77, Google Drive backup | `dcbd478`, 12-09 21:54 | Every cryptcheck rc=0 (TODO:287) |

All five landed on December 9. **No row has been closed since the baseline commit `dcbd478`.**

## A.4 Requirements expected to be satisfied by current implementations

"Expected" is this report's reading of the row against the work named. Each row stays OPEN until its work lands and the lead closes it.

| Row | Implementation | Left before the row can close |
|---|---|---|
| B109 | Landed `6ccc4f3`, switch off | Switch-on work (B.1) |
| B94 (Q2, Q3, Q5) | Package, round 3 build running (s253a) | Attack, Beta's last round, proof, land. The child's last error lines are a separate later change (RF:100-102) |
| B123 | Package, fix round 4 running (s254a) | Attack, Beta round 2, proof, land |
| B111 | Trust build landed `d01fa0c` | Replay view, comparison view, SER8 copy, two minor items |
| Audit B2 (inside B129) | Parts R1 and R3 built; s255a running | Beta, proof, land; R2, R4, R5 and R6 not built |
| B37 (U-34) | Designed, not implemented | Beta design exchange, then build |
| C25, B78 | Scraper REV9: designed, not implemented | Three owner answers, then build |
| B133 | Rule written into REV8 (TODO:343); not built | Build before the first real graded release |

---

# B. The seven lanes

Lane names are the board's. Agent states are from BOARD section 1 and the status files at 2026-12-11 07:42.
"Implementation" covers the lane's main current item.

| Lane | Current item | Implementation | Review | Proof | Landed | Activated |
|---|---|---|---|---|---|---|
| WATCHER | B109 | done | Beta R1, no LIVE objection with the switch off | done | yes, `6ccc4f3` | no |
| Step 1 | B123 | fix round 4 running | Beta R1: 4 LIVE | not done | no | no |
| Step 5 | B94 | option D build running | Beta R2: 1 LIVE | not done | no | no |
| Scraper | design REV9 | designed, not implemented | Beta R3: 7 LIVE; no further design round | none | no | no |
| Scraper | one-dataset R1 + R3 | last changes running | attacked; not yet at Beta | not done | no | no |
| Console | B111 (O2) | partly | Beta R6, no objection | acceptance run done | yes, `d01fa0c` | partly (see C) |
| Selfplay | B37 (U-34 b) | designed, not implemented | not yet at Beta | none | no | no |
| Documents | this report | draft | owner reads it first | none | no | none |

## B.1 WATCHER

- **Assignment:** none running. The board still names s252a, which is finished (BOARD section 1; run s252a).
- **Master-list rows:** 34 open rows carry the lane tag. In work or next: B109, B129, B97, item 7 (TODO:135).
- **Completed since December 9:**
- B109 landed, `6ccc4f3`: `agents/watcher_agent.py`, `utils/step1_search_ledger.py`, `watcher_policies.json`, two test files, documents.
- B109 took one build, five completed fix rounds and six attacks (`docs/drafts/watcher_b109_20261210/`).
- Plan for the Chapter 13 approval switch (run s191a). Run sheet for the gate retrain test (run s193c). Per-swap check design (run s194a). All read-only.
- **Evidence for B109:**
- Fresh-copy proof s234a: 135 suites on both sides, 130 the same, 5 different. One real break: an unregistered-lines test, seen in two suites. Fixed by s241a.
- Fresh-copy run s252a: 32 passed, 25 of 25, 219 passed.
- Beta R1: Q1, Q2, Q10 NO OBJECTION; Q4, Q7 SUGGESTION; Q3, Q5, Q6, Q8, Q9 THEORETICAL, all switch-on (LEDGER X-B109-LIMITS R1; DEFERRED.md).
- **Dependencies before switch-on:**
- 34 recorded red switch-on tests (`PACKAGE_B109_FINAL.md:127`).
- The five THEORETICAL objections and three switch-on findings of Beta R1.
- Step 5 must exit non-zero when every family fails (B94 Q4 on the master list). That is not in the B94 package (TODO:304, note of 12-10 10:10).
- **Next executable assignments:**
1. B129 approval switch, default `person` (plan s191a; LOG:150). The order "B109 first" is now met.
2. Per-swap check build (design s194a; the four answers are at RF:75-96).
3. The gate's older-model arm and "the four smaller items"; the owner allowed them "when a lane is free" (RF:314-317).
- **Outstanding owner decisions:** three run-sheet questions on the gate test (cadence, which survivors, 100 distinct numbers per pool). He wants them when the test is next up, not before (RF:339-341).

## B.2 Step 1

- **Assignment:** s254a, B123 fix round 4 and a draft of the round 2 reply to Beta (running).
- **Master-list rows:** 43 open rows carry the lane tag. Queue on the board: B123, then B122, B120, B32.
- **Completed since December 9:** nothing landed as code. The B123 package has been through several fix and attack rounds. Beta R1 landed as `345da3d`.
- **Status of B123:**
- Beta R1: LIVE on Q2, Q4, Q5, Q7; THEORETICAL on Q6, Q9 (LEDGER X-B123-SETTINGS R1).
- Fix round 3 (s248a): package mutants 117 of 117 caught. Some tests stay red as stated limits.
- Last attack (s251a): "Ready for Beta round 2: no." Wrong scores, trial numbers and start times are published with no warning. 20 of 20 healthy runs were accepted.
- **Dependencies:** a new attack after s254a, then Beta round 2, proof, owner landing.
- **Next executable assignments:**
1. Attack on the s254a build.
2. B122: miner-path survivor counts recorded as 0 (TODO:332).
3. B120: test scratch-folder race (TODO:330). B32 follows.
- **Outstanding owner decisions:** none on B123; he confirmed all three readings at 07:10 (RF:289-290).

## B.3 Step 5

- **Assignment:** s253a, B94 option D and the one-line regrade fix (running).
- **Master-list rows:** 24 open rows carry the lane tag. Queue on the board: B94, then B119, B121, B116, B94 Q4.
- **Completed since December 9:** nothing landed as code. Two Beta rounds landed, `a31807b` and `8e3ddf3`. Design note on Beta's Q4 (run s237a).
- **Status of B94:**
- Beta R2: LIVE on Q4; THEORETICAL on Q6; SUGGESTION on Q2, Q5; NO OBJECTION on Q1, Q3 (LEDGER X-B94-COMPARE R2).
- s237a confirmed Q4 and found the same fault on main.
- In the same fault tests, the round 2 code left the wrong family's pair in 19,394 of 59,944 cases. The option D prototype did so in 0 of 63,021.
- **Dependencies:** an attack, Beta's last round, proof, owner landing.
- **Next executable assignments:**
1. Attack on the s253a build.
2. B119: compare mode passes `--k-folds` to its children (TODO:329, decided 2026-12-09).
3. B121: XGBoost final-fit record (TODO:331). B94 Q4, the non-zero exit, is also queued; B109's switch-on needs it.
- **Outstanding owner decisions:** none on B94 (RF:287-288).

## B.4 Scraper, including the one-dataset repair

- **Assignment:** s255a, one-dataset: "what to do next" lines, default-mode failure, draft Beta request (running).
- **Master-list rows:** 9 open rows carry the lane tag, among them C25, B48, B78, B131, B132, B133.
- **Completed since December 9:** no code landed. Two Beta rounds landed, `9ff6ef1` and `176137a`. REV7, REV8 and REV9 of the design were written.
- **Status, scraper:** designed, not implemented.
- Beta R3: LIVE on 3, 4, 6, 7, 8, 9, 10 (LEDGER X-6P2-SCRAPER R3).
- s238a checked the seven LIVE claims: six confirmed, one (Q6) in part.
- REV9 carries Beta's text as build requirements (runs s239a, s244a). REV9 is in a work folder, not on main.
- Owner: "No further design relay; the build gets its own Beta exchange later." (RF:272-273)
- **Status, one-dataset:** R1 (shared history builder) and R3 (Step 3 guard) are built.
- s249a: package suites 60 and 79 passed.
- s250a: "Ready for Beta: yes". Real rigs were not tested; ssh, scp and workers were stand-ins.
- The owner approved the Beta relay (RF:293-295).
- **Dependencies:**
- Scraper build: three owner answers on REV9.
- The pointer-read fix must land before any real draw is staged (RF:202-203). Whether it has been built: not on record.
- B133 must be built before the first real graded release (TODO:343).
- R5, sending a new version to the rigs, waits for the scraper (run s199a, item 4).
- **Next executable assignments:**
1. Beta exchange on one-dataset R1 + R3, after s255a and a check of its changes.
2. R2 (retrain route) and R4 (the loop). Both are outside REV7 and can be built on synthetic draws (run s199a, item 4).
3. B133, seal damaged as its own outcome. It is code on main, not only scraper design (TODO:343).
- **Outstanding owner decisions:** REV9 items 4 (are the sources independent enough), 7 (one import from `miner/`) and 23 (does the release wait when the record cannot show what happened to the first seal). The lead owes these as one batch (RF:342-343; run s244a).

## B.5 Console

- **Assignment:** none running. The last agent was s196b.
- **Master-list rows:** 12 open rows carry the lane tag: B110 to B115, B126, A24 and four in section 3.
- **Completed since December 9:**
- O2 trust build landed `d01fa0c`, 12-09 21:50. Contract v1.3 landed `bfcc944`.
- Beta X-CONSOLE-O2-TRUST R1 to R6; R6 NO OBJECTION.
- Acceptance run s196b: 6 items met (O2-B, C, D, G, H, I), 2 not met (O2-E, O2-F), 1 not runnable on VM101 (O2-A needs SER8). Suites: 449 passed, 1 failed; that suite then passed 76 of 76 three times alone.
- **Dependencies:** the SER8 cache copy; its default source folder is out of date (run s196b, item 2). Console code gets its Beta review after the commit (run s196b, item 5).
- **Next executable assignments** (from run s196b and TODO:321; the owner asked the lead at 07:38 to name the lane's next one):
1. The two s178a minor items, 9 and 11, in `static/app.js`.
2. Rebuild the source folder and make the SER8 copy.
3. Replay view and side-by-side comparison.
- **Outstanding owner decisions:** the Console O2 batch, which the lead owes now (RF:334-335). The exact commands for the Proxmox telemetry are also still to be put to him (TODO:322).

## B.6 Selfplay

- **Assignment:** s257a, the U-34 design note v2 and its Beta design request (running).
- **Master-list rows:** 13 open rows carry the lane tag: A3, B11, B12, B15, B16, B37, B38, B41, B44 and four in section 3. B104 is parked.
- **Completed since December 9:**
- Current operating design v1.0, v1.1, v1.2 landed (`f3e4dd7`, `c15d1b0`, `87b643a`). Beta X-SELFPLAY-OPDESIGN R1 applied.
- Read-only worker investigation (s180d). Design note with two CPU probes (run s195a).
- **Status:** persistent workers are designed, not implemented. Q3, the hand-back question, stays parked until a live-draw scraper exists (`OWNER_RULING_q3_parked_no_scraper_20261209.txt:2-3`).
- **Dependencies:** the design goes to Beta "after the current queue" (RF:311-312). The s180d investigation and its probes must land with it (run s195a).
- **Next executable assignments** (DESIGN section 16; the owner asked the lead at 07:38 to name one that does not wait on Q3):
1. U-34 design request to Beta, then the build on CPU loopback.
2. LL-12 and LL-14 as a report-only tool on CPU; it "can run beside step 4" (DESIGN:319; rows A3, B11).
3. B44, four model families by default: update, attack, Beta, land (TODO:254).
- **Outstanding owner decisions:** none on U-34 (RF:302-312).

## B.7 Documents

- **Assignment:** s256a, this report (running).
- **Master-list rows:** 24 open rows carry the lane tag. B130 is the lane's own row.
- **Completed since December 9:** 14 documents-only commits. They include the autonomy rule text (`2ca1340`), the superseded stage rules (`6601982`, `1d6e2f1`), and the track tags and redrawn table (`da96766`).
- **Dependencies:** the owner reads this report before it goes to Beta.
- **Next executable assignments:** bring the master list current for events after 2026-12-10 19:05. A second and third assignment: not on record.
- **Outstanding owner decisions:** none on record.

---

# C. Autonomous learning architecture

**Meaning of the five words here**

- **Implemented:** the code exists, on main or in a work folder.
- **Tested:** its own tests have run and are recorded. Stand-ins and fixtures count and are named.
- **Landed:** it is on main.
- **Deployed:** it is in place where it has to run, and enabled there.
- **Operational:** it does its job on the real stream or the real fleet.

| # | Capability | Implemented | Tested | Landed | Deployed | Operational |
|---|---|---|---|---|---|---|
| 1a | WATCHER autonomous search (B109) | yes | partly | yes | no | no |
| 1b | WATCHER autonomous retraining (B129) | no | no | no | no | no |
| 2 | Live-draw ingestion (C25) | no | no | no | no | no |
| 3 | One-dataset repair (audit B2) | partly | partly | no | no | no |
| 4 | Chapter 13 sealed grading | yes | yes | yes | partly | no |
| 5 | Selfplay persistent workers (B37) | no | no | no | no | no |
| 6 | Independent Selfplay caller (B41) | no | no | no | no | no |
| 7 | Persistent experimental memory | partly | partly | partly | not on record | no |
| 8 | Idle-time scheduling and arbitration | no | no | no | no | no |
| 9 | Practice-stream integration | partly | partly | partly | no | no |
| 10 | Item 7 evaluation and application | partly | partly | partly | partly | no |
| 11 | Chapter 14 learning diagnostics | partly | partly | partly | partly | partly |
| 12a | Observation Console O2 (B111) | partly | partly | partly | no | no |
| 12b | Observation Console O3 (B112) | no | no | no | no | no |

**Source for each row**

- **1a Search.** Implemented and landed `6ccc4f3`. Tested: 219 of 219 (run s252a) and no change with the switch off (run s234a). "Partly" because 34 switch-on tests are recorded red (`PACKAGE_B109_FINAL.md:127`). Not deployed: the code is on main and the switch is off (`watcher_policies.json:203`). The limit is 3 per chain of searches, including across restarts (RF:236-239).
- **1b Retraining.** Plan s191a only; "Not built" (TODO:339). Today a retrain request outside the loop waits for a person at `--approve` (run s191a, item 1). Files in `watcher_requests/` already run with no person and no cooldown (same). The owner's order: retrain moves to WATCHER after the per-swap check has landed (RF:53-56). That check is designed, not implemented (run s194a).
- **2 Live draws.** Scraper REV9: designed, not implemented (run s244a). The dataset ends 2026-02-26 (TODO:288). On main, stage and release accept practice streams only (TODO:117). `draw_ingestion_daemon.py` is on main and its activation is parked until after the scraper (TODO, section 3(b), "Activate `draw_ingestion_daemon.py`").
- **3 One-dataset.** R1 and R3 built and tested with stand-ins (runs s249a, s250a). R2, R4, R5 and R6 not built (plan s199a, section 3). Not landed. On main, Steps 3, 4 and 5 do not see a newly released draw (run s199a, item 1).
- **4 Sealed grading.** Landed `d1dfa3f`; 62 of 62 gates, 85 of 85 mutants (TODO:116). "Partly" deployed: it works for practice and replay, and every live real-stream grade is `ERROR_SEAL_UNPROVEN`, not counted (TODO:116-117). The damaged-seal fault, B133, is open (TODO:343).
- **5 Persistent workers.** Designed, not implemented (run s195a; DESIGN:302). Two CPU loopback probes ran. They test the design idea, not a build.
- **6 Independent caller.** "approved (P1), not built" (DESIGN:303; TODO:250).
- **7 Experimental memory.** Landed `406c889`: trend record (5/5 gates, 19/19 mutants, TODO:161) and lineage fields (5/5 gates, 33/33 mutants, TODO:127). Optuna study resume is landed (DESIGN:190). The play record and the joined cross-session memory are outstanding (DESIGN:193-194).
- **8 Idle time.** "direction set, not built" and "claim and cutoff not built" (DESIGN:304-305). The hand-back rule is decided: plan around the draw times (`OWNER_RULING_selfplay_drawtimes_20261209.txt:2-5`).
- **9 Practice streams.** Library landed `406c889`; 33/33 gates, 62/62 mutants. "Nothing on main calls it." (TODO:157). The runner, the staged-release link and the switch register are not built (same).
- **10 Item 7.** Gate v1 on CPU landed `c265d3c`, `d97d26a`. The loop loads it (TODO:135). `configs/walk_forward_gate.json:6` is `"apply": "off"`. The first real test has not run (TODO:135; run s185a, item 2). The retrain case cannot run: its older-model arm is not built (run s193c).
- **11 Chapter 14.** Landed pieces include the why-report runner (Unit W `689bc2b`, DESIGN:204) and LL-1 to LL-4, LL-6 to LL-8 (TODO:159). A real Step 5 run used the full diagnostics level on 2026-12-06 (TODO:232). Not built: per-layer gradient history (TODO:338), items CD-14 to CD-16 and CD-18 to CD-20 (TODO:228), and the route from a why-report to an experiment proposal (DESIGN:204).
- **12a O2.** Landed `d01fa0c`. Suites 449 passed, 1 failed, then 76 of 76 alone (run s196b). Replay and comparison views not built. Not deployed on SER8, its required host (TODO:321). Whether the VM101 preview serves `d01fa0c` is not on record.
- **12b O3.** Row open; nothing built for the live observer (TODO:322). A metric receiver landed inside `d01fa0c`. Its installation on SER8 is not on record.

**Designed, not implemented:** the scraper (REV9), persistent workers (U-34 b), the WATCHER retrain switch (s191a plan), the per-swap check (s194a design).

---

# D. Development resources

## D.1 Active agents

At 2026-12-11 07:42 PST, five agents were running: s253a (Step 5), s254a (Step 1), s255a (Scraper), s256a (Documents), s257a (Selfplay). WATCHER and Console had none.

## D.2 Agents run today

All ran on the subscription route. The dollar figures are what the run **would have cost at API rates. They were not billed.** Source: the "line:" entry of each report.

| Agent | Lane | Job | Minutes | Would have cost |
|---|---|---|---:|---:|
| s240a | Step 1 | Attack B123 | 14.8 | $3.07 |
| s239a | Scraper | Write REV9 | 7.0 | $3.10 |
| s241a | WATCHER | Register B109 lines in a test | 4.6 | $1.18 |
| s242a | Scraper | Check REV9 | 4.2 | $2.25 |
| s243a | Step 1 | B123 fix round 2 after Beta R1 | 61.0 | $3.49 |
| s232a | Scraper | Attack one-dataset | 27.9 | $2.30 |
| s244a | Scraper | Correct REV9 | 3.4 | $2.35 |
| s245a | Scraper | Fix one-dataset | 19.2 | $3.13 |
| s246a | Step 1 | Attack B123 | 12.5 | $2.18 |
| s247a | Scraper | Attack one-dataset | 15.2 | $3.34 |
| s249a | Scraper | Fix one-dataset | 44.0 | $3.51 |
| s248a | Step 1 | B123 fix round 3 | 117.0 | $5.26 |
| s250a | Scraper | Last attack on one-dataset | 10.6 | $2.99 |
| s251a | Step 1 | Attack B123 | 12.1 | $2.58 |
| s252a | WATCHER | B109 fresh-copy run | 7.3 | $1.05 |
| **15 finished** | | | **360.8** | **$41.78** |
| s253a, s254a, s255a, s256a, s257a | | running at 07:42 | | not on record yet |

2026-12-10: 71 agents were launched. 66 left a cost line, $208.63 in total: 63 finished and 3 failed. Five ended without a report (s210a, s222a, s227a, s228a, s230a).

2026-12-09: 37 agents were launched. 12 ran on the subscription route and finished, $57.98 in total. 25 ran on the Gemini route, which records tokens and no dollar figure.

## D.3 Subscription and machine constraints

- **Spend limit.** On 2026-12-10 at about 11:52-11:58, s203a, s207a and s208a ended on the subscription monthly spend limit (LOG:217). The owner held the agents at 12:21 (RF:143). He named "the 18:00 reset" (RF:161-163) and released the work at 18:05 (RF:176). The size of the limit and what is left of it: not on record here (handoff addenda; the lead fills this).
- **Out of memory.** On 2026-12-10 at 20:03:13, VM101 (21 GB, no swap) ran out of memory. The desktop session, the lane watcher and three agents (s222a, s227a, s228a) ended. The lead recorded the cause: too many test-heavy agents at once (LOG:283).
- **Memory rule** (`MEMORY_RULE.txt`, revised 20:40). A test process holds about 0.5 GB. Each agent gets a stated process budget, 10 if none is stated, and waits if less than 6 GB is available. The total is about 24 test processes across all agents (RF:251). The owner: "I do not want us to handicap vm101" (RF:250).
- **Swap file.** 16 GB, active since 2026-12-10 20:49 and in `/etc/fstab` (RF:253-255). The owner rebooted VM101 that evening; swap was active at 22:28 (RF:261-263).
- **Process budgets were passed three times:** s234a peaked at 61 against 16; s249a reached about 9 against 6; s252a reached 6 against 4 (their reports). No second out-of-memory event is on record.

## D.4 Compute requirements

| Need | Status | Source |
|---|---|---|
| VM101 3080 Ti for the 300-draw gate retrain test, about 7 to 16 hours | Queued behind the per-swap check; cannot run until the older-model arm is built | run s193c; RF:314-316, RF:339 |
| Permission to use the GPU | Given: "whenever its required" | RF:299 |
| Rig code sync, 3 rigs | On the board's queue, "not requested"; needs the owner's yes | BOARD sections 3 and 4 |
| U-34 two-trial run on one VM101 card, then a fleet measurement | After the build | DESIGN:318 |

## D.5 Upcoming reassignments

| Lane | When the current agent ends |
|---|---|
| Step 1 | Attack agent on s254a, then Beta round 2 |
| Step 5 | Attack agent on s253a, then Beta's last round |
| Scraper | Beta exchange on one-dataset, then R2 and R4 |
| Selfplay | Lead reads the design note, owner is told, relay to Beta |
| WATCHER | Free now: B129 switch or the per-swap check |
| Console | Free now: the owner asked for the next assignment |
| Documents | Owner reads this report |

Their agent names and start times: not on record. Waiting for Beta are B94 (last round), B123 (round 2), one-dataset (first round), then U-34. The order of the first three is not on record.

## D.6 Opportunities for independent development

These are on record as able to start without waiting for another lane:

- B129 approval switch, default `person` (run s191a; LOG:150). It edits `agents/watcher_agent.py`.
- The gate's older-model arm and the four smaller items (RF:316-317).
- One-dataset R2 and R4, on synthetic draws (run s199a, item 4).
- LL-12 and LL-14 as a report-only tool on CPU (DESIGN:319).
- Console minor items 9 and 11 (run s196b, item 4).

## D.7 Blocked work

**By a technical dependency**

| Blocked | Needs first | Source |
|---|---|---|
| B109 switch-on | Switch-on repairs; Step 5 non-zero exit | B.1 above |
| WATCHER retrain by itself | Per-swap check landed, sealed grading, cooldown and cap | RF:53-56 |
| Per-swap check on the live path | Sealed pools with 300 votes, histories with the new draws, training in a side folder | TODO:339 |
| Any real staged draw | Scraper build; the pointer-read fix landed | RF:202-203 |
| B131, evening grading | The scraper's first form | TODO:341 |
| B132, dataset comparison | Catch-up, then the 1992-1999 rebuild | TODO:342 |
| Unattended selfplay on shared resources | Claim, measured release, resume, the runner | DESIGN section 16, item 8 |
| Unattended fleet start | Script that switches the rig GPU power supplies | TODO:339; RF:24 |

**By shared files**

| File | Work that meets in it | Source |
|---|---|---|
| `agents/watcher_agent.py` (the owner lands it by hand) | B109 repairs, B129, B97 | LOG:336; TODO:307, TODO:339 |
| `meta_prediction_optimizer_anti_overfit.py` | B94, B121 | BRIEF_s253a; TODO:331 |
| `window_optimizer_bayesian.py` | B123, B122, B120 | TODO:330, :332, :333 |
| `docs/TODO_CONSOLIDATED.md` | Every lane's notes | TODO:340 |
| The main tree during a Beta relay | All landings; no write is allowed until the relay ends | RF:236, RF:265 |

The lane queues already put the Step 1 and Step 5 items one after the other.

**By an owner decision**

| Decision | Holds | Status |
|---|---|---|
| REV9 questions 4, 7, 23 | Scraper build | Lead owes the batch (RF:342-343) |
| Console O2 batch | Console lane's next work | Lead owes the batch (RF:334-335) |
| Three gate-test questions | Gate retrain test | To be asked when it is next up (RF:339-341) |
| Rig code sync | Rig work | Open (BOARD section 3) |
| Clean-up of work folders s165 to s179 | Nothing named | Open (BOARD section 3) |
| B109 halt after an ordinary stop | Nothing now | Keep the halt; look again after B109 has run unattended (RF:98) |

BOARD section 3 also lists four entries the ruling file answers: the B94 failure cause (RF:100-102), the per-swap questions (RF:75-96), the scraper batch (RF:111-119) and the U-34 questions (RF:302-312).

---

# 5. Counts for the effectiveness of the parallel strategy

Two periods are shown. "Dec 9" runs from 2026-12-09 00:00 to the baseline commit `dcbd478`. "After" runs from there to `6ccc4f3` (2026-12-11 07:33).

| Measure | Dec 9 | After | Source |
|---|---:|---:|---|
| Commits on main | 9 | 15 | `git log` |
| of these: with production code | 1 (`d01fa0c`) | 1 (`6ccc4f3`) | `git log --name-only` |
| of these: documents only | 6 | 8 | same |
| of these: exchange files only | 0 | 6 | same |
| of these: documents and exchange files | 2 | 0 | same |
| TODO rows closed | 5 | 0 | A.3 |
| TODO rows added | 1 | 5 | A.2 |
| Open rows, start to end | 295 to 291 | 291 to 296 | A.1, with B77 counted DONE |
| Beta reviews received | 7 | 6 | LEDGER |
| Production-code landings with the switch on | not applicable (O2 has no switch) | 0 | `watcher_policies.json:203` |

**Completed architectural capabilities**, of the 14 rows in section C:

| | Yes | Partly | No | Not on record |
|---|---:|---:|---:|---:|
| Implemented | 2 | 6 | 6 | 0 |
| Tested | 1 | 7 | 6 | 0 |
| Landed | 2 | 5 | 7 | 0 |
| Deployed | 0 | 3 | 10 | 1 |
| Operational | 0 | 1 | 13 | 0 |

- Rows with "yes" in all five cells: 0.
- Rows that gained a landing since 2026-12-09 00:00: 2 (1a by `6ccc4f3`, 12a by `d01fa0c`).

**Reduction in outstanding dependencies**

| Measure | Entering Dec 9 | Baseline | Now |
|---|---:|---:|---:|
| Open rows waiting on something (FLEET, OWNER, HAND, CLEANUP, REVIEW) | 167 | 163 as printed, 162 with B77 | 162 |
| Open rows waiting on nothing | 128 | 129 | 134 |
| Parked rows | 10 | 10 | 10 |

- LIVE Beta objections without a later Beta round that clears them, in the threads reviewed since Dec 9: B94 1, B123 4, scraper 7, B109 0, Console O2 0. Total 12. The scraper's 7 will not get another design round (RF:272).
- Parked with Q3: 1 (X-SELFPLAY-ENGINE R1 Q3).
- THEORETICAL objections added to DEFERRED.md since Dec 9: 10.

**Progress toward autonomous continuous learning**

| Link | Count |
|---|---|
| New real draws ingested by the loop | 0 (scraper not built) |
| Counted real-stream grades | 0 (TODO:117) |
| Real tests run by the item 7 gate | 0 (TODO:135) |
| Searches opened by WATCHER under B109 | 0 (switch off) |
| Retrains started by WATCHER under B129 | 0 (not built) |
| Owner rulings on autonomy landed in the rule text | 2 commits (`2ca1340`, `6601982`) |

## Facts the lead may add from the handoff addenda

Not on record here (handoff addenda; the lead fills this): the size of the subscription limit and what is left, and any lane fact written only in an addendum. The full list is in `SOURCES_s256a.md`.


---

# Lead's additions (Team Alpha lead, 2026-12-11 08:25 PST)

The report above is the documents agent's text, unchanged. It reads the records as they stood at 07:42. These additions are the lead's, from the handoff addenda and from events after 07:42. Each owner decision named here is verbatim in the ruling file under its time.

## Events after 07:42 that change a line above

| Where above | Now |
|---|---|
| B.4 and D.7, "REV9 questions 4, 7, 23: lead owes the batch" | Answered by the owner at 07:43 and 07:55. Item 4: decide source independence after the dry-run reports, before the first release. Item 7: yes. Item 23: the release does not wait; the case gets its own outcome, a notice to the owner, the draw released as not counted, the backlog closed; Step 6's exit code is used first to tell the cases apart. This departs from Beta's round 3 text ("refuse the backlog and floor paths until reconciled"); both positions and the decision are recorded in REV9. At 07:55 he extended it to the older refusal for unreadable receipts or floor log. |
| B.4, the scraper's sources | Decided by the owner at 07:49 and 07:52. Once current, the official California Lottery site is the source of truth and is required for every new draw; one cross-check source must agree; a disagreement stops the release and notifies him; a draw the official site has not reported waits, with no fallback to unofficial sites, and a notice after a set time (a setting, starting at 24 hours). Catch-up since 2026-02-26 uses lotterycorner as the history source, and a second history site must agree on each draw; lotterycorner and lotteryextreme agreeing does not count as two sites until their independence is shown (07:55). This departs from the acceptance rule Beta reviewed over three rounds (three equal votes; accept when two agree and none disagrees). Both are recorded in REV9. The build's own Beta exchange will see it. |
| B.5 and D.7, "Console O2 batch: lead owes" | Answered at 07:43: replay and comparison stay in O2 and are added to row B111 as left, comparison first; one agent on the two leftover items and the copy script's default source (s258a, running); the SER8 cache is rebuilt and copied by the lead, touching only the console cache and its copy target. |
| B.6, s257a "running" | Finished. The persistent-workers design note v2 and its Beta design request are written. Three investigation files and the earlier plan the request relies on are not on main and must land with it. |
| D.1 | At 08:25 running: s253a (Step 5), s254a (Step 1), s255a (Scraper, one-dataset), s258a (Console), s260a (Scraper, REV9 source decisions). Finished since 07:42: s256a, s257a, s259a. |
| D.5, "the order of the first three is not on record" | It is in the handoff: one-dataset round 1, then B94 round 3 (the last), then B123 round 2, then the persistent-workers design; one exchange at a time, each landed by the owner before the next is sent. |

## Items the report marks "not on record" that the handoff addenda settle

- **The pointer-read fix** (must land before any real draw is staged): not built. It is queued, not started.
- **The left-over result file from a dead rig merged in default mode** (found by s250a on main): no master-list row yet. The lead owes the prior-record search and the row.
- **The size of the subscription spend limit and what is left of it:** not in the handoff addenda either. Not on record.
- **The master list and the lane board are behind**, as the report says. The lead owes the master-list notes for 2026-12-10 evening to now (B109 landed and its switch-on list on B129, B111, B123, B94, B130, B133, the one-dataset repair, the REV9 and persistent-workers decisions).

## Two lead errors today, for the record

- The lead told the owner the main tree was clear to land while two exchanges were unlanded at once; the landing script refuses that. Rule now: one unlanded exchange at a time.
- The lead staged B109 for the landing script although `agents/watcher_agent.py` is on the hand-landed list. The owner landed it by hand as one commit.
