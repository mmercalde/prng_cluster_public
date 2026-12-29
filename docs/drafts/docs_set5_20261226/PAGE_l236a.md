# l236a, corrected by l237a: documents set 5, the master to-do list and the parallel plan brought up to date

Base `72128a7` (first command of l237a, matched; full sha in `READY_docs5.md`). Inputs of l237a: `sha256sum -c --quiet SHA256SUMS_lead` in `~/l237a_inputs`, exit 0, no output. Documents only: no program that TFM runs was changed, no switch, no row added, no old text removed. Nothing here measures hit rate; TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

l237a corrected the set of l236a in place, on the advisor's four points of 2026-12-26, 8:49 PM: section 0 as four short points, the count's first sentence, section 2's "rest" read row by row, and the three holds in no row. What changed, and the rows taken off the start list with their proof: `CHANGES_l237a.md`.

## Prior record

**1. Searches run.** l236a: as listed below (unchanged). l237a, in the worktree at `72128a7`:
- `git grep -n -E '7:31 PM' -- docs/ | grep -i -E 'v1\.?4a|v1\.2'`: `docs/TODO_CONSOLIDATED.md:111`, `:357`; `docs/drafts/v14a_docs_landing_set_20261223/RULING_APPEND.txt:2-4`. `git grep -n -i historical -- CLAUDE.md`: `CLAUDE.md:122`.
- `git grep -n -i PSU -- docs/TODO_CONSOLIDATED.md CLAUDE.md`: rows A15, B47, B89, B98 and a section 5 line; no HAND row for the Zeus power supply.
- `grep -n retries agents/watcher_agent.py` (for row B99): `:5526`, `:5570`.
- `git ls-files scripts/diagnostics/`, `ls docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_*`, `ls docs/exchange/to_beta | grep LL7` (rows A4, A12, A17): harness not on main, v1_0 only, R1 request only.
- `grep -n -i -E 'c7|worktree|branch' scripts/todo_landing_check.py` (row C15): no hit.
- `git log --oneline --grep=B94`, `--grep=B130`, `--grep=B124`, `--grep=B99`; `git cat-file -t` and `git merge-base --is-ancestor` for every hash in the texts.
- `git grep -n _record_training_incident -- '*.py'`; `agent_manifests/full_scoring.json:100-110`; `docs/THRESHOLD_GOVERNANCE.md:69`, `:111`; `ls docs/*.pdf docs/*.docx`.
- Every row of section 2's M1, M2 and "rest" lists read once, whole, at `72128a7` (lines named in `CHANGES_l237a.md`).

l236a's searches (`git grep -l -i TERM 72128a7 -- docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`):
- `Can start today`: only `docs/TODO_CONSOLIDATED.md` (section 2, of 2026-12-01).
- `recount`: `docs/TODO_CONSOLIDATED.md` (section 1); the hits in `docs/exchange/from_beta/X-RIG-GPU-*` and `X-B94-COMPARE_R1` are about other counts.
- `four tracks`, `execution board`: none in those scopes; outside them, `git grep -l -i 'execution board' 72128a7 -- docs/` finds the two v1.4a files and `docs/drafts/v14a_docs_landing_set_20261223/`. Read: v1.4a handoff sections 1 (`:19-22`), 3 to 5 and 9; workflow layout `:224`.
- `correction 2`: the list (rows B203, B235, B240, top lines), `docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md`, `docs/exchange/to_beta/X-ALIGN-WF_R1_ALPHA_REVIEW_REQUEST_walk_forward_vote_own_draw.md`. No row of its own.
- The recount of 2026-12-07: `docs/drafts/todo_recount_20261207/`; its table was redrawn on 2026-12-10 (`da96766`).
- Code and config read by line: `configs/walk_forward_gate.json:6`, `watcher_policies.json:212-250`, `window_optimizer_integration_final.py:1478-1507`, `meta_prediction_optimizer_anti_overfit.py:82-92`, `agents/watcher_agent.py:1330`, `chapter_13_orchestrator.py:1565`, `full_scoring_worker.py:458-466`; `scripts/practice/` listed; `configs/real_stream.json` looked for (not there).

**2. Records found that decide or record the subject:** section 1 (count of 2026-12-07), section 2 (2026-12-01), section 0 (the priorities of 2026-12-26, 11:12 AM, and the ruling of 2:52 PM), the rows named here, the two v1.4a files, the M1 table in short (`~/l237a_inputs/m1/M1_STATE_20261226.md`, a guide). For row B130: `docs/TODO_CONSOLIDATED.md:357` and `CLAUDE.md:122` (v1.2 is historical). For the TensorBoard row: row B22's note of 2026-12-07 20:34, Q7 "no TensorBoard" (`docs/TODO_CONSOLIDATED.md:420`).

**3. Labels.** The four points of section 0: `NEW` as text; every fact in them `ALREADY RECORDED` (proofs below). The count's first sentence: `NEW`. The notes on B130 (SUPERSEDED), the TensorBoard row (SUPERSEDED) and the launcher notes (RECORDED): `ALREADY RECORDED` by the proofs they cite. The three holds in no row: `ALREADY RECORDED` in the M1 table only; one line in section 0, no row. The third fix round of correction 2 (9:06 PM, at most 541 program lines): from the l237a brief; `ALREADY RECORDED` there, not seen in a ruling file. `CHANGES A RULING`: none.

**4. Not searched:** the host, the rigs, SER8 and its archives, the private repository, project files outside the repository (`claude/M1_TABLE.md` itself was not read; only the launcher's short form), `logs/e2e_session/` (git-ignored, not in this worktree), the sessions' boards, agent folders and inboxes.

## What a reader can do now that was not possible before

- **Read where each track stands in about 70 words**, in four points at the top of section 0, each in the same order: Works / On main but off, and what turns it on / Next / Held, with the rows in one bracket at the end.
- **Read the true size of the open work**: the count's first sentence says open 320 in all (203 with a column, 117 without), 45 not decided by their words, PARKED 10, closed 152, 527 rows. The script prints the same sentence.
- **See which "rest" rows are still work**: 47 lines that nobody has to say yes to, 3 that wait on a named row, 7 whose wish is not decided by their words; three rows taken off by dated notes with their proof.
- **See the three holds that are in no row** in one line of section 0.

## Section 0: each statement and its proof (at `72128a7` unless said)

| Point | Statement | Proof |
|---|---|---|
| A | in the practice workspace, on made-up draws, TFM predicts, seals, grades and retrains by itself | M1 item 54 `e08f9ba` (M1 table: "used in two practice runs"); `scripts/practice/run_practice_loop.py`; row B234 (`docs/TODO_CONSOLIDATED.md:631`) |
| A | a retrain is checked against the live model first, in the practice workspace | M1 item 26 `80747a8`, the join `c380e5f`; row B235 (`:632`); on main both are off: `watcher_policies.json:230` (`retrain` `person`), turned on in the practice workspace by the owner's yes (row B129 note of 2026-12-26, `:528`) |
| A | on main but off: the loop on real draws | `watcher_policies.json:239` (`loop_real_mode` `off`); `configs/real_stream.json` not on main; row B238 (`:635`) |
| A | it waits for the page readers (not written), the first release, the owner's go | M1 table items 1, 4 to 7, 16, 18, 19, 57; rows B78 (`:477`), B230 (`:626`), C25 (`:669`) |
| A | next: correction 2 | section 0, priorities of 2026-12-26, 11:12 AM, item (1) (`:266`) |
| A | held: the third practice run | section 0, 11:12 AM, item (4) (`:266`); M1 item 55 |
| B | one command plays one round on made-up draws; not used for a real play; nothing starts it | `scripts/practice/play_once.py`, `315f5d7`; row B41 (`:439`); `grep -rln play_once agents/` finds nothing |
| B | on main but off: several windows in one search; its findings are closed first | U-34 `f7546c4`, reached only by `u34_allocation` with no command-line route (`window_optimizer_integration_final.py:1478`, `:1497`); row B169 (`:571`) |
| B | next: the search with several windows; WATCHER starting a round while TFM is idle | rows B32 (`:430`), B41 (2) (`:439`) |
| B | held: every selfplay round | section 0, 11:12 AM, item (5) (`:266`); M1 table "HELD BY THE OWNER'S WORD" |
| C | the four families train on made-up draws with their history kept | full training history `1238a39`; M1 table "ALSO ON MAIN TODAY" |
| C | attribution runs after each practice cycle | `f538d1a`; `watcher_policies.json:219-222` (`loop_attribution` `practice`); row P0-C (`:907`) |
| C | the walk-forward diagnostics count each vote against its own draw | correction 1 `c46c784` (diagnostic programs only); row B203 (`:602`) |
| C | on main but off: the gate's apply switch, until its first real test and four owner answers | `configs/walk_forward_gate.json:6`; M1 item 28; row B203 |
| C | next: correction 2, then Step 3's false zero, with the owner's authorization | M1 item 63; row B240 (`:637`; `full_scoring_worker.py:461-466`) |
| C | held: no change of models, inputs, settings search, acceptance limits, sieve | section 0, number 50, 2:52 PM (`:266`) |
| D | the page shows a run's story, training history, TFM's pools beside random pools and chance | `34547f1`, `1354f9e`, `8156bda`; `watcher_policies.json:225-227` (`random_control` `practice`); rows B111 (`:510`), B239 |
| D | it only reads | the commit subjects of `34547f1`, `1354f9e` ("it only reads") |
| D | on main but off: the receiver; records copied by hand | row B138 (`:537`, "before the receiver is switched on"); row P0-C (`:907`, "imported and copied by hand") |
| D | next: calibration; until then "Not yet calibrated" | row B118 (`:517`), the owner 2026-12-25 5:49 PM, quoted there |
| D | no real draw has been released | M1 items 6, 57 (M1 table); row B238 |
| line | correction 2: built, two rounds, a third authorized 9:06 PM (at most 541 lines); then a read, SER8 and VM101, Beta, his yes; not on main | M1 table item 63; the l237a brief (9:06 PM and 541); no commit for it on main (`git log --oneline --grep='orrection 2'` finds none) |
| line | v1.4a's board is a snapshot of 2026-12-23 | `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:6` ("snapshot, December 23"), `:179`; v1.4a handoff sections 3 to 5 |
| line | three holds in no row | M1 table "HELD BY THE OWNER'S WORD" and item 47 "SUSPENDED by the owner 12-25"; `git grep` finds no row for them |

## Section 1: the count, on the edited list

Printed by `python3 -I docs/drafts/docs_set5_20261226/count_rows_l236a.py docs/TODO_CONSOLIDATED.md` on the edited list (the first line is the sentence that section 1 now opens with):

Counted on docs/TODO_CONSOLIDATED.md: open 320 in all (203 with a column, 117 without); 45 not decided by their words; PARKED 10; closed 152 (DONE 145, of them 1 RECORDED by a dated note; SUPERSEDED 7); 527 rows.
| Section | FLEET | QUESTION | LEAD-RECOMMENDS | HAND | CLEANUP | REVIEW | NONE | PARKED | DONE | SUPERSEDED | UNKNOWN | Rows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 Build order | 0 | 0 | 0 | 1 | 0 | 3 | 0 | 2 | 30 | 0 | 23 | 59 |
| 0b (A) built, not on main | 1 | 0 | 0 | 0 | 2 | 0 | 7 | 1 | 3 | 0 | 12 | 26 |
| 0b (B) open items and owner questions | 2 | 1 | 0 | 6 | 5 | 4 | 38 | 1 | 105 | 2 | 75 | 239 |
| 0b (C) evidence held only in scratch | 0 | 1 | 0 | 0 | 36 | 0 | 1 | 0 | 1 | 0 | 40 | 79 |
| 3 (a)-(c) | 9 | 0 | 0 | 3 | 0 | 24 | 12 | 2 | 1 | 1 | 1 | 53 |
| 3 (d)-(e) | 0 | 0 | 0 | 1 | 0 | 17 | 7 | 1 | 2 | 2 | 1 | 31 |
| 3 (f) | 1 | 0 | 0 | 2 | 0 | 17 | 2 | 3 | 2 | 0 | 2 | 29 |
| 4 Unknown | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 8 | 11 |
| **Total** | **13** | **2** | **0** | **13** | **43** | **65** | **67** | **10** | **145** | **7** | **162** | **527** |

On the list at `72128a7`, before the notes, the same script prints: open 323 in all (206 with a column, 117 without); 45 not decided; PARKED 10; closed 149 (DONE 144, SUPERSEDED 5); 527 rows. The three notes move three rows from NONE: B130 and the TensorBoard row to SUPERSEDED, the launcher notes to DONE as RECORDED. On the list at `da96766` (where the 419-row table was redrawn): open 273 in all (195 with a column, 78 without); 46 not decided; PARKED 8; closed 91; 418 rows. **Moved since:** 110 rows added (49 closed now), 12 old rows closed (3 of them by this edit's notes), 1 old row not found again under the same words. The readers' table of 2026-12-07/10 has UNKNOWN 11 and DONE 102; the script has UNKNOWN 124 and DONE 87 on that same list: the readers put a column on rows whose words name none. The two tables are not comparable column by column; the row totals are.

How the script decides (its docstring has the same): a dated note of 2026-12-26 "(documents set 5, corrected): RECORDED, SUPERSEDED or DONE" decides first (RECORDED counted in the DONE column, named apart in the first line). Otherwise a status cell is cut into its dated notes and its plain text, ordered newest first; the first part that gives a verdict decides: a status that opens with DONE, CLOSED, LANDED, DECIDED, RULED, ANSWERED or RETIRED is closed unless the same part says it stays open, is off, has not run or is not started; then "counted X", "waits on X", "OPEN (X)"; then SUPERSEDED / DROPPED / WITHDRAWN; then PARKED / SET ASIDE / SUSPENDED / DEFERRED / HELD; then open words; then closed words. An open row takes its column from one column word in that part, else one kind of phrase, else an older "counted X", else it is UNKNOWN. Words in quotation marks are not read as a verdict.

**What I could not decide:** the 162 UNKNOWN rows named below (117 open with no column, 45 with no verdict). They are not guessed.

## Section 2: what can start today, on the edited list

- M1: 14 lines; M2: 7 lines (unchanged from l236a but for B8, now said as its own words ask: make the canonical loader Chapter 13's default; and B104, whose Q3 answer the owner parked until the scraper exists).
- The rest (rows counted NONE): 57 rows, read once each, whole. 47 lines that nobody has to say yes to, by their words, said once above the list; 3 that wait on a named row by their words (B131 and B132 on C25 and B48; the P0-C row on B238); 7 under "wanted? not decided by its words" (B47, B94, B99, B124, A8, the Chapter 14 Phase 4 charts, the three named documents). Each is one plain line, cut at a word.
- Taken off the list by a dated note, with proof: B130 (SUPERSEDED), the TensorBoard row (SUPERSEDED), the launcher notes of 2026-12-07 (RECORDED). Table in `CHANGES_l237a.md`. No row is DONE: none has a commit on main that does exactly what the row asks.
- Held: unchanged, and the three holds in no row now also stand in section 0.

## Rows held against main (l236a, at `72128a7`; the notes of l237a touch none of these 134 rows)

`check_rows_l236a.py` takes every row that is not counted DONE or SUPERSEDED, says OPEN, NOT BUILT, RUNNING or "being built", and names M1, M2 or a track: 134 rows at `72128a7`. For each it asks git about every hash in backticks and the tree about every path in backticks. Then I read the newest note of each and held the M1 and M2 rows against the M1 table and the switches on main.

**Switches on main at `72128a7`:** walk-forward gate `apply` `off` (`configs/walk_forward_gate.json:6`); loop-back `step1_loopback.mode` `on` (`watcher_policies.json:243`); random control `mode` `practice` (`:226`); `trigger_approver.retrain` `person` (`:230`); `loop_real_mode` `off` (`:239`); `configs/real_stream.json` not on main; U-34 `u34_allocation` an attribute only, no command-line route (`window_optimizer_integration_final.py:1478`, `:1497`); Chapter 13 `--c13-model-loader` default `legacy` (`chapter_13_orchestrator.py:1565`). The rows that name these say the same.

**Hashes:** every hash the M1 table cites (43 different ones, `72128a7` among them) is a commit and on main (`git cat-file -t`, `git merge-base --is-ancestor`). In the 134 rows, the backticked hex words that are not commits here are sha256 prefixes, or commits of branches this clone does not hold (`origin/selfplay-nn`, `step2-repair`, `pwc-offset`, `s173_pre_split_backup`); the rows say so themselves. Paths "not in the tree" are owner-ruling files under the git-ignored `logs/`, records in agent folders, or code that the rows say is only on a branch: consistent with the rows.

**Rows found wrong against main: one.**

| Row | What it says | What main says | Note given |
|---|---|---|---|
| B136 (Step 5, every model family fails) | built in rounds, "the lead lands them with the package"; counted NONE; no landing line | landed `f8bedee` (2026-12-15, subject "d2 (B136): Step 5 failed-family package"); `STEP5_ALL_FAMILIES_FAILED_EXIT = 3` at `meta_prediction_optimizer_anti_overfit.py:84`; WATCHER reads `step5_all_families_failed_exit_code` 3 (`watcher_policies.json:250`, `agents/watcher_agent.py:1330`) | yes; it stays OPEN under NONE: the row's "Done when" (a real all-fail run exits 3 and WATCHER loops back) was not checked |

**Read and found consistent with main (no note):** B203 (correction 1 on main, gate switch off), B235 and B234 (join `c380e5f` on main; approver at `person`), B236 (item 27 on main, off; rerun not built), B238 (real mode on main, off), B41 (`scripts/practice/play_once.py` on main; no program in `agents/` names it, so WATCHER does not start a play), B169 and B37 (U-34 off), B8 (loader default still `legacy`), B97 (item 45 on main; the row names what still waits: B173 and item 58's service), B240 (`full_scoring_worker.py:461-466` writes 0.0 as the row says), B176, B230, B78, C25 (set-up command and transport on main; page readers not written), B109 and B129 (loop-back on), B146 (its commit `88583d2` added text only; the code was never landed, as the row says), B135 and B137 (closed in their rows, `16b1e35`), B199 (B150 landed `eb11b1b`; B199 not built, as the row says). Not decidable from main: B10 ("still running" on 2026-12-08, a run's state) and B46 ("being built", 2026-12-08, a list): no commit decides them.

**Differences between the M1 table (guide) and main:** item 45 is DONE in the table; row B97 stays OPEN for B173 and item 58's service; the reboot of 2026-12-25 that the table names is in no row. Items 47 and the API-credit hold are in no row (see section 2). The table's other facts match the rows and main.

Every row of the check, with its counts:

| Line at `72128a7` | Row | Counted | Names | Hex words in backticks | Paths cited (not in the tree) | Note given |
|---|---|---|---|---|---|---|
| 294 | — / 3 | UNKNOWN | track C | 2 cited; all commits on main | 2; OWNER_RULING_item4c_compare_failure_20261130.txt | no |
| 302 | — / not placed | UNKNOWN | M1,track A | 1 cited; all commits on main | 4; all there | no |
| 308 | 6 / 5 | UNKNOWN | track A | 7 cited; 1 not a commit here | 21; OWNER_RULING_evening_diagnostics_frontier_20261130.txt OWNER_RULING_item3_scope_20261127.txt OWNER_RULING_item6_build_after_r3_20261130.txt OWNER_RULING_item6_no_beta_r2_20261201.txt OWNER_RULING_item6_questions_20261130.txt OWNER_RULING_no_manual_approval_20261130.txt | no |
| 316 | 7 / 6 | UNKNOWN | track A | 5 cited; all commits on main | 25; OWNER_GO_lane1_after_reboot_20261201.txt OWNER_RECORD_evening_20261201.txt OWNER_RULING_architecture_reference_20261128.txt OWNER_RULING_item4c_and_offon_20261129.txt OWNER_RULING_item7_finish_line_20261201.txt OWNER_RULING_item7_plan_v2_beta_20261201.txt | no |
| 320 | — / after the Step 0-6 run | UNKNOWN | track A | 0 cited; all commits on main | 0; all there | no |
| 331 | — / after the Step 0-6 run | UNKNOWN | track A | 0 cited; all commits on main | 6; scoring_chunks/chunk_NNNN.json | no |
| 332 | — / after the Step 0-6 run | UNKNOWN | track A | 0 cited; all commits on main | 3; all there | no |
| 333 | — / after the Step 0-6 run | UNKNOWN | track A | 0 cited; all commits on main | 8; all there | no |
| 334 | — / after the Step 0-6 run | UNKNOWN | track A | 0 cited; all commits on main | 4; survivors_with_scores.json | no |
| 340 | — / not placed | UNKNOWN | track C | 9 cited; all commits on main | 3; all there | no |
| 344 | — / not placed | UNKNOWN | track A | 0 cited; all commits on main | 2; all there | no |
| 370 | A3 / order (3), selfplay LL-12, LL-14 | UNKNOWN | track B | 2 cited; 1 not a commit here | 4; chapter_13_hit_validation.py tests/test_selfplay_loop.py | no |
| 371 | A4 / not placed (Step 2) | NONE | track A | 3 cited; 2 not a commit here | 3; scripts/diagnostics/step2_diagnostic_harness.py | no |
| 372 | A5 / not placed (Step 2; relates to P0-A, :270) | NONE | track A | 1 cited; 1 not a commit here | 11; OWNER_RULING_four_track_lanes_20261209.txt OWNER_RULING_owner_questions_batch1_20261207.txt scripts/diagnostics/step2_parity_compare.py tests/test_step2_wiring_stage2.py tests/test_step2_wiring_stage3.py utils/feature_contract.py | no |
| 376 | A9 / not placed (PWC, non-certifying) | NONE | track A | 1 cited; 1 not a commit here | 5; all there | no |
| 391 | A24 / not placed (dashboard; §3(e) "Web dashboar | NONE | track D | 0 cited; all commits on main | 7; all there | no |
| 399 | B1 / not placed (Step 2) | NONE | track A | 0 cited; all commits on main | 1; all there | no |
| 400 | B2 / not placed (Step 2) | NONE | track A | 0 cited; all commits on main | 1; all there | no |
| 401 | B3 / item 4 | NONE | track A | 0 cited; all commits on main | 2; OWNER_RULING_owner_questions_batch1_20261207.txt | no |
| 402 | B4 / item 4 | NONE | track A | 0 cited; all commits on main | 1; all there | no |
| 403 | B5 / item 4 | NONE | track A | 0 cited; all commits on main | 0; all there | no |
| 404 | B6 / item 4 piece C | NONE | track C | 1 cited; all commits on main | 1; OWNER_RULING_owner_questions_batch1_20261207.txt | no |
| 405 | B7 / order (3), learning loop | NONE | track C | 0 cited; all commits on main | 1; OWNER_RULING_owner_questions_batch2_20261207.txt | no |
| 406 | B8 / not placed (Chapter 13) | NONE | M1,track A | 2 cited; all commits on main | 5; OWNER_RULING_four_track_lanes_20261209.txt OWNER_RULING_owner_questions_batch1_20261207.txt | no |
| 408 | B10 / order (4), walk-forward | UNKNOWN | track C | 2 cited; all commits on main | 8; OWNER_RULING_open_questions_20261209.txt OWNER_RULING_r22_package_finish_20261207.txt logs/e2e_session/OWNER_RULING_run3_series_20261208.txt | no |
| 409 | B11 / order (3), selfplay lane 3 | UNKNOWN | track B | 1 cited; all commits on main | 4; OWNER_RULING_open_questions_20261209.txt | no |
| 411 | B13 / order (1), runs 1-3 (Step 5) | UNKNOWN | track C | 0 cited; all commits on main | 1; all there | no |
| 412 | B14 / not placed (attribution) | UNKNOWN | track C | 0 cited; all commits on main | 1; all there | no |
| 413 | B15 / order (3), selfplay | UNKNOWN | track B | 0 cited; all commits on main | 3; all there | no |
| 414 | B16 / item 8 (practice streams) | UNKNOWN | track B | 0 cited; all commits on main | 1; all there | no |
| 417 | B19 / not placed (Chapter 14) | UNKNOWN | track C | 0 cited; all commits on main | 1; all there | no |
| 418 | B20 / not placed (Chapter 14) | HAND | track C | 0 cited; all commits on main | 1; all there | no |
| 420 | B22 / not placed (Chapter 14) | NONE | track C | 0 cited; all commits on main | 1; OWNER_RULING_owner_questions_batch1_20261207.txt | no |
| 421 | B23 / order (1), runs 1-3 (Step 5) | CLEANUP | track C | 0 cited; all commits on main | 3; all there | no |
| 423 | B25 / order (3), first screen trial | UNKNOWN | track A | 0 cited; all commits on main | 2; all there | no |
| 424 | B26 / not placed (Brief II) | NONE | track A | 0 cited; all commits on main | 1; OWNER_RULING_owner_questions_batch2_20261207.txt | no |
| 426 | B28 / not placed (Brief II) | UNKNOWN | track A | 1 cited; all commits on main | 0; all there | no |
| 427 | B29 / not placed (registry) | UNKNOWN | track A | 0 cited; all commits on main | 1; OWNER_RULING_switch_registration_order_20261125.txt | no |
| 428 | B30 / order (2) or (3), WATCHER route | UNKNOWN | track A | 0 cited; all commits on main | 3; parameter_registry.json strategy_recommendation.json | no |
| 432 | B34 / item 4 (registry) | HAND | track A | 0 cited; all commits on main | 3; all there | no |
| 433 | B35 / not placed (hash policy) | UNKNOWN | track A | 1 cited; all commits on main | 1; PLAN_HASH_CHECKING_B8_C1_C5_20261202.md | no |
| 435 | B37 / order (3), selfplay; also Phase 7 and B32 | NONE | track A | 3 cited; all commits on main | 13; OWNER_RULING_owner_questions_batch1_20261207.txt OWNER_RULING_selfplay_drawtimes_20261209.txt TW/_briefs/ADDENDUM_16.md | no |
| 436 | B38 / order (3), first screen trial | REVIEW | track B | 1 cited; all commits on main | 6; OWNER_RULING_s90_landing_20261204.txt | no |
| 439 | B41 / order (3), selfplay; also B37 (U-34) | UNKNOWN | M2,track B | 2 cited; all commits on main | 9; OWNER_RULING_open_questions_20261209.txt OWNER_RULING_s90_landing_20261204.txt OWNER_RULING_selfplay_separate_20261209.txt | no |
| 447 | B48 / scraper track (6-P2) | UNKNOWN | track A | 0 cited; all commits on main | 5; OWNER_DIRECTION_full_history_rank_evening_20261123.txt OWNER_RULING_e2e_Q1_20261123.txt OWNER_RULING_next_work_20261126.txt logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt logs/e2e_session/OWNER_RULING_lead_list_20261208.txt | no |
| 448 | B49 / item 4 (with B4) | UNKNOWN | track A | 0 cited; all commits on main | 1; logs/skipsw_session/OWNER_NOTE_step2_v42_terms_20261122.txt | no |
| 450 | B51 / order (3), selfplay | UNKNOWN | track C | 0 cited; all commits on main | 2; TW/s99v/SIGNOFF_AUDIT_20261204.md | no |
| 477 | B78 / scraper track (6-P2) | UNKNOWN | M1,track A | 2 cited; all commits on main | 12; READY_s515a_corrected.md TW/_briefs/ADDENDUM_16.md logs/e2e_session/OWNER_RULING_lead_list_20261208.txt logs/e2e_session/OWNER_RULING_run1_window_20261205.txt | no |
| 478 | B79 / run 1 fix list R1-8 (Step 5 retry settings | UNKNOWN | track A | 1 cited; all commits on main | 10; OWNER_RULING_s109b_5q_20261205.txt TW/s109k/docs/drafts/item7_v1/READY_RETRIES_ZERO_R18_20261205.md TW/s109m/docs/drafts/item7_v1/READY_DEGRADED_WORDING_20261206.md logs/e2e_session/OWNER_RULING_step5_retries_0_20261205.txt logs/e2e_session/TODO_ROWS_PENDING_20261205.md | no |
| 486 | B87 / run 1 fix list (s109h findings and open qu | NONE | track A | 0 cited; all commits on main | 7; OWNER_RULING_b44_selfplay_questions_20261207.txt TW/_briefs/ADDENDUM_16.md TW/s109h/docs/drafts/item7_v1/READY_DISPATCH_NOLLM_NOTIFY_20261205.md | no |
| 492 | B93 / item 7 Lane 1 (owner questions, s109e) | NONE | track A | 0 cited; all commits on main | 2; TW/_briefs/ADDENDUM_16.md TW/s109e/docs/drafts/item7_v1/READY_ITEM7_FIXPASS_20261205.md | no |
| 493 | B94 / run 1 fix list R1-9 (owner questions, s109 | NONE | track C | 5 cited; all commits on main | 15; OWNER_RULING_gemini_coder_20261207.txt OWNER_RULING_open_questions_20261209.txt OWNER_RULING_owner_questions_batch2_20261207.txt TW/s109j/repo/docs/drafts/item7_v1/READY_STEP5_SCORE_CARRYOVER_20261205.md logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt unexpected_canonical_sidecar.json | no |
| 494 | B95 / run 1 fix list (attack s109x, run-blocking | NONE | track A | 0 cited; all commits on main | 4; TW/_briefs/ADDENDUM_16.md TW/s109x/docs/drafts/item7_v1/ATTACK_RUNBLOCK_FIXES_20261205.md tests/test_s109x_attack_runblock.py | no |
| 495 | B96 / run 1 fix list R1-2 / F-1 (owner questions | NONE | track A | 0 cited; all commits on main | 3; TW/s109f/docs/drafts/item7_v1/READY_STEP2_RECHECK_INPUTS_20261205.md | no |
| 496 | B97 / infrastructure (halt flag) | UNKNOWN | M1,track A | 2 cited; all commits on main | 13; OWNER_RULING_halt_flag_lead_20261206.txt OWNER_RULING_open_questions_20261209.txt logs/e2e_session/AGENT_HALT_RESTORED_20261206.txt | no |
| 498 | B99 / run 1 fix list R1-8 (s109k, s109m notes) | NONE | track A | 1 cited; all commits on main | 4; TW/s109k/docs/drafts/item7_v1/READY_RETRIES_ZERO_R18_20261205.md TW/s109m/docs/drafts/item7_v1/READY_DEGRADED_WORDING_20261206.md | no |
| 509 | B110 / Observation Console, phase O1 | UNKNOWN | track D | 1 cited; all commits on main | 8; logs/e2e_session/OWNER_RULING_observation_console_20261130.txt logs/e2e_session/OWNER_RULING_observation_console_20261208.txt | no |
| 510 | B111 / Observation Console, phase O2 | UNKNOWN | track D | 10 cited; 1 not a commit here | 26; ACCEPTANCE_s196b.md OWNER_RULING_console_nn_history_20261208.txt OWNER_RULING_console_plain_language_20261208.txt OWNER_RULING_four_track_lanes_20261209.txt OWNER_RULING_receiver_firewall_20261208.txt docs/drafts/console_o2_20261211/FRESH_COPY_s281a.md | no |
| 511 | B112 / Observation Console, phase O3 | UNKNOWN | track D | 2 cited; all commits on main | 5; OWNER_RULING_four_track_lanes_20261209.txt OWNER_RULING_open_questions_20261209.txt logs/e2e_session/OWNER_RULING_observation_console_20261130.txt logs/e2e_session/OWNER_RULING_observation_console_20261208.txt | no |
| 512 | B113 / Observation Console, phase O4 | FLEET | track D | 0 cited; all commits on main | 3; logs/e2e_session/OWNER_RULING_observation_console_20261130.txt logs/e2e_session/OWNER_RULING_observation_console_20261208.txt | no |
| 513 | B114 / Observation Console, phase O5 | UNKNOWN | track D | 0 cited; all commits on main | 2; logs/e2e_session/OWNER_RULING_observation_console_20261130.txt | no |
| 514 | B115 / Observation Console, owner questions | NONE | track D | 0 cited; all commits on main | 3; logs/e2e_session/OWNER_RULING_observation_console_20261130.txt logs/e2e_session/OWNER_RULING_observation_console_20261208.txt | no |
| 517 | B118 / Observation Console and Step 6 (pool-hit  | NONE | M1,M2,track A | 2 cited; all commits on main | 4; OWNER_RULING_four_track_lanes_20261209.txt logs/e2e_session/OWNER_RULING_observation_console_20261208.txt | no |
| 520 | B121 / Step 5 final fit (XGBoost, R-22) | NONE | track C | 0 cited; all commits on main | 2; all there | no |
| 521 | B122 / Step 1 record (trial history counts, mine | NONE | track A | 2 cited; all commits on main | 5; all there | no |
| 525 | B126 / Observation Console (Beta expanded vision | NONE | track D | 1 cited; all commits on main | 9; OWNER_RULING_console_nn_history_20261208.txt OWNER_RULING_console_plain_language_20261208.txt OWNER_RULING_receiver_firewall_20261208.txt OWNER_RULING_step5_experiments_preservation_20261208.txt | no |
| 528 | B129 / WATCHER, autonomy (owner 2026-12-10) | NONE | M1,track A | 8 cited; all commits on main | 35; DESIGN_s194a.md docs/drafts/autonomy_approvals_20261210/PLAN_s191a.md logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt pending_approval.json survivors_with_scores.json | no |
| 530 | B131 / scraper track (6-P2), evening grading (ow | NONE | track A | 0 cited; all commits on main | 2; logs/e2e_session/OWNER_DIRECTION_full_history_rank_evening_20261123.txt logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt | no |
| 531 | B132 / scraper track (6-P2), dataset comparison  | NONE | track A | 0 cited; all commits on main | 1; logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt | no |
| 535 | B136 / Step 5, every model family fails (owner 2 | NONE | track C | 0 cited; all commits on main | 11; ATTACK_s346a.md OWNER_RULING_four_track_lanes_20261209.txt OWNER_RULING_owner_questions_batch2_20261207.txt READY_s337a.md logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt | yes |
| 537 | B138 / Observation Console, small edges of the O | NONE | track D | 0 cited; all commits on main | 5; docs/drafts/console_o2_20261211/ATTACK_s279a.md | no |
| 538 | B139 / scraper track (6-P2), state backup, image | NONE | M1,track A | 2 cited; 2 not a commit here | 13; OWNER_RULING_state_backup_rules_20261202.txt READY_s270a.md READY_s274a.md READY_s276a.md READY_s286a.md READY_s288a.md | no |
| 540 | B141 / Step 5 compare, same-second retry (owner  | NONE | track C | 1 cited; all commits on main | 4; logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt | no |
| 541 | B142 / Step 5 compare, left-over child of a dead | NONE | track C | 0 cited; all commits on main | 4; all there | no |
| 544 | B145 / Step 3, run-specific job file (P-Q3, s287 | NONE | M1,track A | 0 cited; all commits on main | 7; READY_s287a.md | no |
| 547 | B148 / U-34, recovery from the study-ending caus | NONE | track A | 0 cited; all commits on main | 7; logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt | no |
| 551 | B152 / Step 1 and rigs, skip bound at the GPU ca | UNKNOWN | track A | 0 cited; all commits on main | 3; all there | no |
| 553 | B154 / d3 follow-on, not in d3 (owner 2026-12-14 | UNKNOWN | track A | 0 cited; all commits on main | 2; OWNER_RULING_four_track_lanes_20261209.txt docs/drafts/b123_round_20261213/REATTACK_s380a.md | no |
| 556 | B157 / Step 1 skip bounds, order between the fou | UNKNOWN | track A | 0 cited; all commits on main | 6; OWNER_RULING_four_track_lanes_20261209.txt | no |
| 557 | B158 / Step 1, a lost run record blanks the sett | UNKNOWN | track A | 0 cited; all commits on main | 4; OWNER_RULING_four_track_lanes_20261209.txt READY_s382a.md | no |
| 558 | B159 / Step 4 gets its designed Step 1 inputs (o | UNKNOWN | track C | 0 cited; all commits on main | 10; OWNER_RULING_four_track_lanes_20261209.txt | no |
| 570 | B168 / U-34, a retried kernel failure that stays | UNKNOWN | track A | 0 cited; all commits on main | 1; OWNER_RULING_four_track_lanes_20261209.txt | no |
| 571 | B169 / U-34, before U-34 is switched on (owner 2 | REVIEW | track A | 0 cited; all commits on main | 9; B169_TABLE_cx.md OWNER_RULING_four_track_lanes_20261209.txt | no |
| 575 | B176 / scraper K4 part 2, the one-time "create e | HAND | M1,track A | 5 cited; all commits on main | 15; OWNER_RULING_four_track_lanes_20261209.txt predictions/outcome_known_setup.json | no |
| 579 | B180 / Route B ranking, a separate flag-selectab | UNKNOWN | track C | 0 cited; all commits on main | 3; B161_OPTIONS_s423a.md OWNER_RULING_four_track_lanes_20261209.txt | no |
| 581 | B182 / dataset authority, resolve_pointer rais | UNKNOWN | M1,track A | 0 cited; all commits on main | 6; OWNER_RULING_four_track_lanes_20261209.txt | no |
| 584 | B185 / dataset authority, narrow the embedded-NU | UNKNOWN | track A | 0 cited; all commits on main | 2; OWNER_RULING_four_track_lanes_20261209.txt | no |
| 589 | B190 / Step 5, a long exponent splits the read p | UNKNOWN | track C | 0 cited; all commits on main | 3; ATTACK_s472a.md OWNER_RULING_four_track_lanes_20261209.txt s472a_20261220/b149_attack_20261220/ATTACK_s472a.md | no |
| 590 | B191 / dataset authority, the version-file name  | HAND | track A | 0 cited; all commits on main | 4; ATTACK_s489a.md OWNER_RULING_four_track_lanes_20261209.txt | no |
| 593 | B194 / Chapter 13 attribution, the bundle loader | UNKNOWN | track C | 0 cited; all commits on main | 5; OWNER_RULING_four_track_lanes_20261209.txt | no |
| 594 | B199 / Step 5, non-finite cells outside the trai | UNKNOWN | track C | 0 cited; all commits on main | 3; OWNER_RULING_four_track_lanes_20261209.txt | no |
| 595 | B195 / Chapter 13, "owner notice written" printe | UNKNOWN | track A | 0 cited; all commits on main | 2; OWNER_RULING_four_track_lanes_20261209.txt | no |
| 597 | B197 / grading intake, INTAKE_SOURCE_RE accept | UNKNOWN | track A | 0 cited; all commits on main | 5; ATTACK_s529a.md OWNER_RULING_four_track_lanes_20261209.txt | no |
| 602 | B203 / M1 path, the walk-forward gate's first ca | UNKNOWN | M1,track A | 2 cited; all commits on main | 16; OWNER_RULING_item4c_and_offon_20261129.txt OWNER_RULING_item7_q7_allowlist_20261201.txt RULING_1512.txt | no |
| 605 | B206 / scraper, move the grader and the release  | UNKNOWN | track A | 0 cited; all commits on main | 5; ATTACK_s572a.md OWNER_RULING_four_track_lanes_20261209.txt | no |
| 606 | B207 / the v1 owner-notice reader on main stops  | UNKNOWN | track A | 0 cited; all commits on main | 3; OWNER_RULING_four_track_lanes_20261209.txt | no |
| 613 | B213 / B161 follow-on, a counted grade whose cyc | UNKNOWN | track C | 0 cited; all commits on main | 5; all there | no |
| 614 | B214 / B161 follow-on, the contributor check tak | UNKNOWN | track C | 0 cited; all commits on main | 3; all there | no |
| 616 | B216 / fetch transport, tests: a short successfu | UNKNOWN | track A | 0 cited; all commits on main | 3; all there | no |
| 617 | B217 / fetch transport, tests: a time limit rais | UNKNOWN | track A | 0 cited; all commits on main | 3; all there | no |
| 618 | B218 / fetch transport, tests: the wait check cl | UNKNOWN | track A | 0 cited; all commits on main | 3; all there | no |
| 619 | B219 / Step 3 re-score timing: fit check and the | UNKNOWN | track A | 0 cited; all commits on main | 3; all there | no |
| 620 | B220 / Step 2 and Step 3 rig reply reader: a cut | UNKNOWN | track A | 0 cited; all commits on main | 3; all there | no |
| 621 | B221 / Step 3 after-jobs check: S109F_NODIR ca | UNKNOWN | track A | 0 cited; all commits on main | 4; all there | no |
| 624 | B227 / WATCHER, an approved request is used up a | UNKNOWN | track A | 1 cited; all commits on main | 6; run_logs/stops_main_loop0.txt | no |
| 625 | B228 / Gate 12 launcher, the other worker-kill l | UNKNOWN | M1,track A | 0 cited; all commits on main | 6; READY_s716a.md docs/drafts/loopback_round_a_fix1_s727a/READY_s727a.md docs/drafts/round_a_request_s736a/READY_round_a_r2.md | no |
| 626 | B230 / scraper U4, the run program daily3_scrap | FLEET | M1,track A | 3 cited; all commits on main | 16; data/dataset_staging/marks/host_waits.json | no |
| 627 | B225 / who approves a Chapter 13 retrain, M1 ite | UNKNOWN | M1,track A | 6 cited; all commits on main | 18; logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt | no |
| 631 | B234 / the practice stream joined to the learning loop (title shortened) | UNKNOWN | M1,track A | 3 cited; all commits on main | 19; retrain.json | no |
| 637 | B240 / Step 3 writes a failed training target as | QUESTION | M1,track A | 0 cited; all commits on main | 3; all there | no |
| 669 | C25 / separate track (scraper; §3(b) "Scraper /  | UNKNOWN | M1,track A | 8 cited; 4 not a commit here | 25; PLAN_6P2_SAFE_SCRAPER_20261126.md READY_s515a_corrected.md TW/_staging/scraper_check/rev6/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV6_DRAFT.md docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV9.md docs/drafts/scraper_6p2/READY_s276a.md docs/exchange/to_beta/X-6P2-SCRAPER_R2_ALPHA_REVIEW_REQUEST_rev6.md | no |
| 877 | Brief I final acceptance: report the Run-4 outco | REVIEW | track A | 0 cited; all commits on main | 0; all there | no |
| 878 | B7 remote_delete_status: a writer exists and h | FLEET | track A | 1 cited; all commits on main | 0; all there | no |
| 881 | Window-anchor **Brief II** (Optuna, registry, d | REVIEW | track A | 2 cited; all commits on main | 1; all there | no |
| 889 | L-2 / coordinator ingress bounded by count, not  | FLEET | track A | 0 cited; all commits on main | 0; all there | no |
| 898 | Post-Step-6 autonomy trigger (4 list entries): c | REVIEW | track A | 2 cited; all commits on main | 4; all there | no |
| 903 | Phase 9B.3 proposal heuristics: propose_transfo | REVIEW | track B | 2 cited; 1 not a commit here | 2; OWNER_RULING_item3_scope_20261127.txt selfplay_proposer.py | no |
| 904 | Selfplay promotion seam: ACCEPT does not change  | REVIEW | track B | 3 cited; 1 not a commit here | 1; all there | no |
| 907 | Attribution activation P0-C: ranked-prediction a | NONE | track C | 8 cited; all commits on main | 14; OWNER_RULING_four_track_lanes_20261209.txt predictions/ranked_predictions.json ranked_predictions.json | no |
| 909 | Chapter 14 diagnostic-guided learning: Chapter 1 | PARKED | M1,M2 | 2 cited; all commits on main | 3; all there | no |
| 917 | Scraper into a scheduler / 6-P2: daily3_scraper | REVIEW | track A | 1 cited; all commits on main | 2; docs/exchange/to_beta/X-6P2-SCRAPER_R2_ALPHA_REVIEW_REQUEST_rev6.md | no |
| 920 | S179-authorized KPI governance: ranked unique ar | REVIEW | track A | 3 cited; all commits on main | 3; all there | no |
| 943 | Run Step 2 on current survivors. Through WATCHER | REVIEW | track A | 2 cited; all commits on main | 3; all there | no |
| 944 | D3.0-B: convert_survivors_to_binary.py fabrica | REVIEW | track A | 0 cited; all commits on main | 1; all there | no |
| 945 | forward_matches / reverse_matches are in the | REVIEW | track A | 1 cited; all commits on main | 0; all there | no |
| 946 | P0-A: canonical 91-feature extraction and 89-fea | NONE | track A | 3 cited; all commits on main | 0; all there | no |
| 947 | P0-B: Step-3 semantic parity — exact metadata gu | NONE | track A | 1 cited; all commits on main | 0; all there | no |
| 948 | Step-3 output validation floor is < 46 against | NONE | track A | 1 cited; all commits on main | 0; all there | no |
| 965 | Three  lines still announce changes the step f | REVIEW | track A | 2 cited; all commits on main | 2; all there | no |
| 988 | recommended_window_size is read and never used | REVIEW | track A | 1 cited; all commits on main | 1; all there | no |
| 991 | BoTorch dual-GPU sampler | REVIEW | track A | 1 cited; all commits on main | 0; all there | no |
| 996 | min_workers defaults: 1 in the signature, 24 a | REVIEW | track A | 0 cited; all commits on main | 0; all there | no |
| 999 | --rig-profile / --execution-set-nodes not in | HAND | track A | 1 cited; all commits on main | 1; all there | no |
| 1004 | 2019-01-25 evening-only record | UNKNOWN | track A | 0 cited; all commits on main | 0; all there | no |


## The UNKNOWN rows (162), named (the same 162 on the edited list)

| Section | Line at `72128a7` | Row | Why UNKNOWN |
|---|---|---|---|
| 0 Build order | 293 | 4 / 3 | open (not started), its words name no column |
| 0 Build order | 294 | — / 3 | open (not built), its words name no column |
| 0 Build order | 295 | — / 3 | no verdict in its words |
| 0 Build order | 300 | — / not placed | no verdict in its words |
| 0 Build order | 302 | — / not placed | open (not landed), its words name no column |
| 0 Build order | 304 | — / not placed | open (not built), its words name no column |
| 0 Build order | 308 | 6 / 5 | open (off until), its words name no column |
| 0 Build order | 309 | — / 5 | no verdict in its words |
| 0 Build order | 315 | — / R-22 follow-up (LL-15/LL-16) | no verdict in its words |
| 0 Build order | 316 | 7 / 6 | open (PARTLY), its words name no column |
| 0 Build order | 318 | — / Run 3 (Step 1 progress JSON) | no verdict in its words |
| 0 Build order | 320 | — / after the Step 0-6 run | open (NOT BUILT), its words name no column |
| 0 Build order | 327 | — / not placed | open (OPEN), its words name no column |
| 0 Build order | 329 | — / not placed | no verdict in its words |
| 0 Build order | 331 | — / after the Step 0-6 run | open (OPEN), its words name no column |
| 0 Build order | 332 | — / after the Step 0-6 run | open (OPEN), its words name no column |
| 0 Build order | 333 | — / after the Step 0-6 run | open (OPEN), its words name no column |
| 0 Build order | 334 | — / after the Step 0-6 run | open (OPEN), its words name no column |
| 0 Build order | 336 | — / not placed | no verdict in its words |
| 0 Build order | 339 | — / not placed | open (default off), its words name no column |
| 0 Build order | 340 | — / not placed | open (OPEN), its words name no column |
| 0 Build order | 341 | — / not placed (LL-15/LL-16, R-22) | open (NOT LANDED), its words name no column |
| 0 Build order | 344 | — / not placed | open (OPEN), its words name no column |
| 0b (A) built, not on main | 369 | A2 / order (4), item 7 | open (UNLANDED), its words name no column |
| 0b (A) built, not on main | 370 | A3 / order (3), selfplay LL-12, LL-14 | open (OPEN), its words name no column |
| 0b (A) built, not on main | 373 | A6 / not placed (Step 6, item 4) | open (NOT ON MAIN), its words name no column |
| 0b (A) built, not on main | 374 | A7 / order (3), learning loop | open (NOT ON MAIN), its words name no column |
| 0b (A) built, not on main | 378 | A11 / not placed (docs) | open (UNVERIFIED), its words name no column |
| 0b (A) built, not on main | 381 | A14 / not placed (addresses; O-6) | open (still open), its words name no column |
| 0b (A) built, not on main | 383 | A16 / not placed (Observation Console) | open (UNLANDED), its words name no column |
| 0b (A) built, not on main | 385 | A18 / not placed (PWC backup) | open (UNLANDED), its words name no column |
| 0b (A) built, not on main | 386 | A19 / not placed (relay ledger) | open (UNLANDED), its words name no column |
| 0b (A) built, not on main | 387 | A20 / not placed (not a TFM item) | open (UNLANDED), its words name no column |
| 0b (A) built, not on main | 388 | A21 / not placed (R-22, item 4 piece C) | no verdict in its words |
| 0b (A) built, not on main | 389 | A22 / not placed (Step 1 warm start) | open (NOT ON MAIN), its words name no column |
| 0b (B) open items and owner questions | 408 | B10 / order (4), walk-forward | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 409 | B11 / order (3), selfplay lane 3 | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 411 | B13 / order (1), runs 1-3 (Step 5) | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 412 | B14 / not placed (attribution) | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 413 | B15 / order (3), selfplay | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 414 | B16 / item 8 (practice streams) | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 417 | B19 / not placed (Chapter 14) | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 423 | B25 / order (3), first screen trial | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 426 | B28 / not placed (Brief II) | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 427 | B29 / not placed (registry) | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 428 | B30 / order (2) or (3), WATCHER route | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 429 | B31 / not placed (leads) | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 433 | B35 / not placed (hash policy) | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 434 | B36 / order (1)-(2), rigs | open (UNVERIFIED), its words name no column |
| 0b (B) open items and owner questions | 439 | B41 / order (3), selfplay; also B37 (U-34) | open (GAP), its words name no column |
| 0b (B) open items and owner questions | 440 | B42 / not placed (Beta exchange) | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 441 | B43 / not placed (tests) | open (PARTLY), its words name no column |
| 0b (B) open items and owner questions | 442 | — / tests, docs (Gemini X-B43-TESTFIX R1 F1 | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 445 | B46 / after the audit sign-off | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 447 | B48 / scraper track (6-P2) | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 448 | B49 / item 4 (with B4) | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 450 | B51 / order (3), selfplay | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 453 | B54 / not placed (git objects; with B53) | no verdict in its words |
| 0b (B) open items and owner questions | 454 | B55 / not placed (git objects) | no verdict in its words |
| 0b (B) open items and owner questions | 455 | B56 / not placed (PWC, non-certifying) | no verdict in its words |
| 0b (B) open items and owner questions | 477 | B78 / scraper track (6-P2) | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 478 | B79 / run 1 fix list R1-8 (Step 5 retry setti | open (PARTLY), its words name no column |
| 0b (B) open items and owner questions | 496 | B97 / infrastructure (halt flag) | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 497 | B98 / infrastructure (Zeus crash 2026-12-05) | no verdict in its words |
| 0b (B) open items and owner questions | 500 | B101 / Step 0-6 runs (run 1 evidence) | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 502 | B103 / infrastructure (Zeus SSD) | open (UNVERIFIED), its words name no column |
| 0b (B) open items and owner questions | 509 | B110 / Observation Console, phase O1 | open (NOT STARTED), its words name no column |
| 0b (B) open items and owner questions | 510 | B111 / Observation Console, phase O2 | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 511 | B112 / Observation Console, phase O3 | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 513 | B114 / Observation Console, phase O5 | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 515 | B116 / Step 5 (run06r2c finding, 2026-12-06) | no verdict in its words |
| 0b (B) open items and owner questions | 551 | B152 / Step 1 and rigs, skip bound at the GPU | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 553 | B154 / d3 follow-on, not in d3 (owner 2026-12 | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 556 | B157 / Step 1 skip bounds, order between the  | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 557 | B158 / Step 1, a lost run record blanks the s | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 558 | B159 / Step 4 gets its designed Step 1 inputs | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 563 | B164 / Step 0 test, L-kill landing gate red o | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 570 | B168 / U-34, a retried kernel failure that st | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 572 | B173 / Beta relay, own-copy round 3 (d6, s329 | no verdict in its words |
| 0b (B) open items and owner questions | 573 | B174 / Gate 22 allowlist, U-34 entries added  | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 579 | B180 / Route B ranking, a separate flag-selec | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 581 | B182 / dataset authority, resolve_pointer r | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 584 | B185 / dataset authority, narrow the embedded | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 589 | B190 / Step 5, a long exponent splits the rea | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 593 | B194 / Chapter 13 attribution, the bundle loa | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 594 | B199 / Step 5, non-finite cells outside the t | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 595 | B195 / Chapter 13, "owner notice written" pri | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 596 | B196 / Step 5 compare mode does not pass --t | open (stays open), its words name no column |
| 0b (B) open items and owner questions | 597 | B197 / grading intake, INTAKE_SOURCE_RE acc | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 602 | B203 / M1 path, the walk-forward gate's first | open (switch stays off), its words name no column |
| 0b (B) open items and owner questions | 605 | B206 / scraper, move the grader and the relea | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 606 | B207 / the v1 owner-notice reader on main sto | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 610 | B211 / proof-lane tool, the serial list is no | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 611 | B212 / land_defaults, should the BOUNDARY sca | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 613 | B213 / B161 follow-on, a counted grade whose  | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 614 | B214 / B161 follow-on, the contributor check  | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 615 | B222 / the check of released draws, M1 item 5 | open (stays open), its words name no column |
| 0b (B) open items and owner questions | 616 | B216 / fetch transport, tests: a short succes | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 617 | B217 / fetch transport, tests: a time limit r | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 618 | B218 / fetch transport, tests: the wait check | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 619 | B219 / Step 3 re-score timing: fit check and  | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 620 | B220 / Step 2 and Step 3 rig reply reader: a  | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 621 | B221 / Step 3 after-jobs check: S109F_NODIR | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 624 | B227 / WATCHER, an approved request is used u | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 625 | B228 / Gate 12 launcher, the other worker-kil | open (OPEN), its words name no column |
| 0b (B) open items and owner questions | 627 | B225 / who approves a Chapter 13 retrain, M1  | open (switched off), its words name no column |
| 0b (B) open items and owner questions | 630 | B233 / a retrain that WATCHER or a person app | open (GAP), its words name no column |
| 0b (B) open items and owner questions | 631 | B234 / the practice stream joined to the learning loop (title shortened) | open (switched off), its words name no column |
| 0b (B) open items and owner questions | 633 | B236 / a regime day recorded and asked for, a | open (the switch off), its words name no column |
| 0b (B) open items and owner questions | 635 | B238 / the learning loop on real draws, M1 it | open (OFF), its words name no column |
| 0b (C) evidence held only in scratch | 645 | C1 / record of d1dfa3f | open (OFF), its words name no column |
| 0b (C) evidence held only in scratch | 646 | C2 / record of items 4, 4b, 4c | open (OFF), its words name no column |
| 0b (C) evidence held only in scratch | 647 | C3 / record of 435a46b | open (OFF), its words name no column |
| 0b (C) evidence held only in scratch | 648 | C4 / record of Unit W | open (OFF), its words name no column |
| 0b (C) evidence held only in scratch | 649 | C5 / record of 2eb65de | open (OFF), its words name no column |
| 0b (C) evidence held only in scratch | 650 | C6 / record of item 6 | open (OFF), its words name no column |
| 0b (C) evidence held only in scratch | 651 | C7 / record of 2b71e40 | open (OFF), its words name no column |
| 0b (C) evidence held only in scratch | 652 | C8 / record of b7f2a8c | open (OFF), its words name no column |
| 0b (C) evidence held only in scratch | 653 | C9 / record of aa29a31 | open (OFF), its words name no column |
| 0b (C) evidence held only in scratch | 654 | C10 / record of the loop overview | open (OFF), its words name no column |
| 0b (C) evidence held only in scratch | 655 | C11 / record of 406c889 | open (OFF), its words name no column |
| 0b (C) evidence held only in scratch | 656 | C12 / order (3), learning loop | open (OFF), its words name no column |
| 0b (C) evidence held only in scratch | 657 | C13 / not placed | open (NO DURABLE HOME), its words name no column |
| 0b (C) evidence held only in scratch | 658 | C14 / not placed | open (OPEN), its words name no column |
| 0b (C) evidence held only in scratch | 662 | C18 / not placed (infrastructure) | open (Still open), its words name no column |
| 0b (C) evidence held only in scratch | 665 | C21 / not placed | open (ONE COPY), its words name no column |
| 0b (C) evidence held only in scratch | 666 | C22 / not placed | open (OFF), its words name no column |
| 0b (C) evidence held only in scratch | 667 | C23 / not placed | no verdict in its words |
| 0b (C) evidence held only in scratch | 669 | C25 / separate track (scraper; §3(b) "Scrape | open (OPEN), its words name no column |
| 0b (C) evidence held only in scratch | 671 | C27 / not placed (agent run records) | open (NOT ASSESSED), its words name no column |
| 0b (C) evidence held only in scratch | 675 | C31 / not placed (lead's open read) | no verdict in its words |
| 0b (C) evidence held only in scratch | 700 | C56 / not placed (landing staging folders) | no verdict in its words |
| 0b (C) evidence held only in scratch | 701 | C57 / not placed (classed agent folders, SUB) | no verdict in its words |
| 0b (C) evidence held only in scratch | 702 | C58 / not placed (classed agent folders, API) | no verdict in its words |
| 0b (C) evidence held only in scratch | 703 | C59 / not placed (classed folders, TW) | no verdict in its words |
| 0b (C) evidence held only in scratch | 704 | C60 / not placed (main checkout) | open (ONE COPY), its words name no column |
| 0b (C) evidence held only in scratch | 705 | C61 / in-flight (2026-12-04) | no verdict in its words |
| 0b (C) evidence held only in scratch | 706 | C62 / backup | no verdict in its words |
| 0b (C) evidence held only in scratch | 707 | C63 / backup | no verdict in its words |
| 0b (C) evidence held only in scratch | 710 | C66 / not placed | no verdict in its words |
| 0b (C) evidence held only in scratch | 713 | C69 / not placed (old archives) | no verdict in its words |
| 0b (C) evidence held only in scratch | 715 | C71 / backup | no verdict in its words |
| 0b (C) evidence held only in scratch | 716 | C72 / record | no verdict in its words |
| 0b (C) evidence held only in scratch | 717 | C73 / in-flight (2026-12-04) | no verdict in its words |
| 0b (C) evidence held only in scratch | 718 | C74 / not placed (audit work data) | no verdict in its words |
| 0b (C) evidence held only in scratch | 719 | C75 / not placed (test scratch; with B46) | no verdict in its words |
| 0b (C) evidence held only in scratch | 720 | C76 / not placed (agent run records) | no verdict in its words |
| 0b (C) evidence held only in scratch | 721 | C77 / not placed (governance; with C19) | no verdict in its words |
| 0b (C) evidence held only in scratch | 722 | C78 / not placed (backup records) | no verdict in its words |
| 0b (C) evidence held only in scratch | 723 | C79 / in-flight (2026-12-05) | no verdict in its words |
| 3 (a)-(c) | 935 | Gate-12 brief corpus lives in ~/dashboard_wo | no verdict in its words |
| 3 (d)-(e) | 972 | Fallback parity pass 2 (needs .127 booted;  | no verdict in its words |
| 3 (f) | 1003 | TRSE confirmed_windows accumulation analysi | no verdict in its words |
| 3 (f) | 1004 | 2019-01-25 evening-only record | open (OPEN), its words name no column |
| 4 Unknown | 1057 | Two doc-generator defects "carried forward, n | section 4: not settled |
| 4 Unknown | 1058 | Chapter 2 F-3: is the three-lane redundancy r | section 4: not settled |
| 4 Unknown | 1061 | Claude Project housekeeping (2 entries): remo | section 4: not settled |
| 4 Unknown | 1062 | Display Phase 1 live items 1.2–1.5 (GPU uti | section 4: not settled |
| 4 Unknown | 1063 | Rig host settings from S154 (3 entries): disa | section 4: not settled |
| 4 Unknown | 1064 | DPM harness (900 mV / 2100–2200 MHz) as a p | section 4: not settled |
| 4 Unknown | 1065 | crash_forensic_daemon.py three bugs | section 4: not settled |
| 4 Unknown | 1066 | rig crash monitors deployed before launch | section 4: not settled |


## What I ran (l237a)

- `sha256sum -c --quiet SHA256SUMS_lead` in `~/l237a_inputs`: exit 0.
- `count_rows_l236a.py` on the list at `72128a7`, at `da96766` and on the edited list: the numbers above.
- `check_rows_l236a.py docs/TODO_CONSOLIDATED.md --head 72128a7` on the edited list: 134 rows, as before.
- `todo_edit_docs5.py` in `/tmp/l237a_scratch/`: `--check` exit 0; applied once, exit 0; a second time on its own output: "STOP, nothing written: this edit is already in the list", exit 1; `--check` on the output: the same refusal, exit 1. The count's table in the texts was compared with the script's output on the edited list: equal. Then the output was copied over the worktree's list (sha256 in `READY_docs5.md`).
- Before running, `tests/test_todo_landing_check.py`, `tests/test_proof_select.py`, `tests/test_proof_select_measured.py`, `scripts/todo_landing_check.py` and `scripts/proof_select.py` were grepped for `/home/michael/distributed_prng_analysis`, `daily3`, pointer, ledger and seal: no hit in any. The landing-check tests make their own folders (`tests/test_todo_landing_check.py:111`, `:449`, `tempfile.mkdtemp`); the proof-select tests use pytest's `tmp_path` (`tests/test_proof_select.py:34`).
- Tests on the edited tree, one file at a time, in the foreground, with `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`, under `~/venvs/torch/bin/python3 -m pytest -q -p no:cacheprovider FILE`: see `READY_docs5.md` for the counts and peaks of the final run.
- `python3 -I scripts/todo_landing_check.py --base 72128a7`: pass; with `--include-untracked`: pass.

**Not run:** no other test file. Nothing of items 45 or 47. No training, no GPU, no pipeline step, no network, no ssh.

## Limits

- The count is by words, not by reading: UNKNOWN is large (162). Rows B10 and B46 are examples of words that may be out of date and that main cannot decide.
- "Wanted?" was read from each row's own words and checked against main only where named above; it is not a new audit of every open row. Seven rows stay undecided on purpose.
- The proofs of the four points are lines on main and the M1 table in short; `claude/M1_TABLE.md` itself was not read. The third fix round of correction 2 (9:06 PM, at most 541 lines) is from the l237a brief, not a ruling file.
- Line numbers of `docs/TODO_CONSOLIDATED.md` in this page are at `72128a7` unless said; the edit moves them.
- Folders made by l237a: the worktree (the launcher's) and `/tmp/l237a_scratch/`, removed at the end (see READY).

## l238a: statements changed by the short read (2026-12-27; findings and proofs in `READ_l238a.md`)

| Where | Statement as it stands now | Proof |
|---|---|---|
| S0, A, Works | predict, seal and grade by themselves; the retrain by itself only where WATCHER's approval is switched on in that workspace with the owner's yes for that run (on main `trigger_approver.retrain` ships at `person`) | `watcher_policies.json:229-231`; `scripts/practice/run_practice_loop.py:184-185`; row B129 note on `c380e5f` (`docs/TODO_CONSOLIDATED.md:528` at `72128a7`) (BREAK 1) |
| S0, A, Next | correction 2, which waits for Team Beta's answer and the owner's yes | the advisor, 2026-12-27, 9:10 AM (GAP 1) |
| S0, C, off | the gate's apply switch, until its first real test and the owner's go; the four owner answers of the M1 table are in no row | `configs/walk_forward_gate.json:6`; item 7 row (`:316`, "each switch-on is the owner's go"); row B203 (`:602`) (GAP 2) |
| S0, C, Next | correction 2, which waits for Team Beta's answer and the owner's yes; then Step 3's false zero | the advisor, 2026-12-27, 9:10 AM; row B240 (GAP 1) |
| S0, correction 2 line | 2026-12-27, 9:10 AM: built; rounds done; 541 program lines in all, counting the console's note; read by somebody else; tested on SER8, the Kamrui and VM101, no failing test left that it causes; handed to the owner for Team Beta; not on main, waits for Team Beta's answer and the owner's own yes | the advisor (brief of l238a); no commit for it on main (GAP 1) |
| S0, holds line | from the M1 table; no tracked file holds his words for these three | `git grep` of `READ_l238a.md` Prior record (GAP 4) |
| S2, M1, correction 2 | 2026-12-27: not a start; built, read, tested on SER8, the Kamrui and VM101, handed to the owner for Team Beta; not on main | the advisor (GAP 1) |
| S2, M1, gate's switch | the owner's go, after its first real test; the four answers of the M1 table are in no row | as for S0, C (GAP 2) |
| S2, rest, B1 | the push's targets come from the execution set; the three fixed addresses only with `TFM_RIG_PROFILE=config` | `run_scorer_meta_optimizer.sh:266-272` (NIT 1) |
| S2, rest, B6 | on main already (`final_fit_settings.overrides`, from `d6b2e54`); left: the row's closing line | `meta_prediction_optimizer_anti_overfit.py:4166-4181`, `:4591-4592` (GAP 3) |
| BUILD | the same state of correction 2 as S0, short | the advisor (GAP 1) |
| TENSORBOARD note | the owner said yes to the lead's answers, Q7 among them: no TensorBoard | row B22 (`:420`) (NIT 2) |

## Laid on `9691f25` by the launcher (2026-12-27, by hand)

| Where | Statement as it stands now | Proof |
|---|---|---|
| S0 (A, C and the line on correction 2), S2 (its M1 line, the held third run), BUILD | correction 2 landed `9691f25`, on main but off; its first use is the third practice run, with the owner's separate yes | row B241; `scripts/practice/play_once.py`, `--sequence-alignment practice`; Team Beta, X-ALIGN-PLACE R1, final disposition, 2026-12-27 |
| S2, row B240 | the owner's authorization; no longer "behind correction 2" | row B240; `9691f25` |
| S1 | open 321 (202 with a column, 119 without), 528 rows | the count script; new row B241 open, row B240 open without a column now |

These replace the statements on correction 2 in the table of l238a above, which stays as history.

## The owed words (the launcher, by hand, 2026-12-27, afternoon)

| Where | Statement as it stands now | Proof |
|---|---|---|
| S0 (A, C and the line on correction 2), S2 (its M1 line, Held), BUILD | the third practice run is under way since 10:42 AM on the owner's word of 10:41 AM, with correction 2 switched on; it is not held any more | `claude/ADVISOR_TO_LEAD_PART2.md`, block of 2026-12-27, 10:42 AM; `/home/michael/practice_third.out` on VM101, seen 2:07 PM (draw 101 of 300, retrain 2 under way) |
| S0 C, S2 | row B240 is deferred; it moved from what can start to Held | the same file, block of 10:00 AM (Team Beta, posted by the owner), and of 1:58 PM ("held by him") |

These replace the statements on the third run and on row B240 in the tables above, which stay as history. The count of section 1 does not move: no row changed.

## Parallel training as active priority (the launcher, by hand, 2026-12-27, afternoon)

| Where | Statement as it stands now | Proof |
|---|---|---|
| section 0 "Step 5 trees in parallel"; section 3 "vmap batching for selfplay" and "Phase 3B"; section 5 "Step-5 `n_jobs`"; S0 C; S2 | ACTIVE PRIORITY, no longer parked or unplaced; nothing built; each step waits for the owner's yes | the owner, 2026-12-27, 2:05 PM, in `claude/ADVISOR_TO_LEAD_PART2.md`, block of 2:18 PM; `PARALLEL_TRAINING_SCOPE_20261227.md` beside this page (advisor) |
| S1 | open 323 in all (204 with a column, 119 without), PARKED 8 (was open 321, 202 with a column, PARKED 10) | the count script: two rows went from PARKED to QUESTION, one from REVIEW to QUESTION; the fourth stands in section 5, which is not counted |

## The last words (the launcher, by hand, 2026-12-27, evening)

| Where | Statement as it stands now | Proof |
|---|---|---|
| S0 A and C, S2, BUILD | the third practice run ended after 211 graded draws on the owner's order | his words of 5:20 PM in `claude/ADVISOR_TO_LEAD_PART2.md`, block of 5:31 PM |
| S0 A and C, S2, the notes TREES and FOLDS | released for building: parallel training P1 and P2, the rerun with the write-back, the seal's time check, the judged model beside the refitted one | his words of 2:16 and 2:22 PM, same page, blocks of 2:21 and 2:25 PM |
| S2 | M1 item 42 met | the lead's reading, `claude/LEAD_TO_ADVISOR.md`, 2:11 and 4:27 PM; the advisor, 3:44 PM |
| S1 | the totals stand; two rows went from QUESTION to FLEET | the count script |
