## Prior record

**Searches run** (task s810a, 2026-12-24, worktree HEAD `aaea577`):

- S1 `/bin/grep -rlE --exclude=LEDGER.md 'ITEM25B|item 25 part b|part b of item 25|B225|trigger_approver' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`: 5 files. `docs/TODO_CONSOLIDATED.md` (rows B225 `:543`, B129 `:446`, the top line of `169096a` `:15`); part a's Gemini request and review; the item 41 request (`:40`, names part b's request as the source of the owner's yes, nothing more); the item 27 Beta request (`:19` row numbers; `:205` its limit 5 names `trigger_approver` in the same policy file). Each hit was read at its line.
- S2 `ls docs/exchange/to_gemini docs/exchange/from_gemini docs/drafts | grep -iE '25b|ITEM25B'`: only this set's own folder. **No request, review, ledger line or record of part b is on main.** `docs/exchange/GEMINI_LEDGER.md` ends with the X-M1-ITEM41 line (`:13`, the last line); after this set it has 15 lines.
- S3 the documents Gemini R2's finding 1 names, each opened at its line on `aaea577` (table below).
- S4 `scripts/owner_land.py:20-35`, `:84-92`, `:536-551` and `scripts/gate12_parity_gate.py:174-185`: which paths the script refuses.
- S5 the code lines of the seven points, read on a `git archive aaea577` tree with the package applied (section "Before the switch goes to `watcher`").
- S6 the inputs given (`~/s810a_inputs`, 36 files, `sha256sum -c --quiet SHA256SUMS_lead` exit 0): `READY_lm25.md`, `package_lm25.diff`, `delta_since_ly25.diff`, the attacks l101a, l109a and l087a, both Gemini requests, reviews and ledger diffs, the R1 build sheets, the row text of s808a; item 41's landing set as the form.

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:543` (row B225) | Item 25 part a, DONE `169096a`; the switch `trigger_approver.retrain` ships at `person` |
| `docs/TODO_CONSOLIDATED.md:446` (row B129) | WATCHER as the autonomous operator (owner 2026-12-10); part a's six limits that act only under `watcher` on its activation checklist |
| `docs/drafts/m1_item25_landing_set_s757a/READY_i25_land.md` | Part a's landing record: "What acts while the switch says `person`" (`:48-60`), "Stated limits" (`:61`), "Before the switch goes to `watcher`" (`:95-97`) |
| `docs/drafts/item25_gemini_r1_20261224/READY_lg25.md:28-34` | "Item 26 handoff": the fields item 26 must return; **no grade or ingest time** among them |
| `docs/WATCHER_POLICIES_REFERENCE.md:116-120`, `:163-168` | `trigger_approver.retrain`: `person` or `watcher`, shipped `person`; switch to `watcher` only with the owner's approval after item 26, the shared launch reservation and manual-approval follow-on, live sealed grading and practice refusals |
| `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192` | The review route: Codex-built code gets a Claude attack and a Gemini review, not Beta |
| `docs/exchange/to_gemini/X-M1-ITEM25B_R2_…` (in this set) "Request" | Owner's yes for the route, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list", naming items 25 and 52; his "yes" of 2026-12-24 2:52 PM to one more small fix round (cx-lm25) |
| Advisor's ruling, 2026-12-24 3:48 PM, under the owner's delegation (quoted in the R2 request and in this job's brief; the ruling file was not read) | Lands at `person`, no further round; l109a's BREAK 1 is not accepted as a limit: it is closed in item 26's build |

**Documents Gemini R2's finding 1 says the R2 request did not name, each opened by s810a on `aaea577`**

| Gemini's cite | Opened at | What it holds |
|---|---|---|
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:51,64,122` | same lines | `:51` "approver (25)" among earlier packages: confirm state, advance necessary ready packages; `:64` learning-loop integration: "advance the approver (25)"; `:122` milestone B: "25/26 as ruled". Row 26 at `:87`: "Keep held until the existing gate and the actual built per-swap package are compared to the recorded December 10 requirement" |
| `AGENTS.md:83` | `:87-89` | Gemini's line holds "Measured problems are still reported with full force"; the v1.4a section is at `:87-89`. **Cite off** |
| `CLAUDE.md:97-130` | `:95-130` | "Governing execution strategy: Four-Track v1.4a" and "Necessity before development" |
| `docs/WATCHER_POLICIES_REFERENCE.md:116-174` | same lines | The switch's reference (row above) |
| `docs/CHAPTER_13_AUDIT.md:80-84,124-135` | `:80-84`; B5 `:98`; B7 `:108` | B2: the appended draw does not reach the steps that relearn from it; B5: two of three approve commands cannot execute; B7: cooldown and the N-draw counter are never reset by a retrain WATCHER runs. `:124-135` holds selfplay and promotion items (B11, B12), not B5 or B7. **Second range off** |
| `docs/drafts/m1_item25_landing_set_s757a/READY_i25_land.md` | whole outline | Part a's landing record (row above) |
| `docs/TODO_CONSOLIDATED.md:444,458,459,538,541` (B129, B143, B144, B224, B225 on Gemini's copy `f6f5ec3`) | `:446`, `:460`, `:461`, `:540`, `:543` | The rows moved by 2 lines with item 41's top line. B143: WATCHER `--run-pipeline` exits 0 after a halted step; B144: WATCHER skips Step 3 as fresh on old default histories; B224: Chapter 13 takes one failed look at a file for "no file" |

**Labels**

| Item | Label |
|---|---|
| The switch ships at `person`; WATCHER approves only under `watcher`, within its registered switch | ALREADY RECORDED (rows B225, B129; `docs/WATCHER_POLICIES_REFERENCE.md:116-168`) |
| The seven points before the switch goes to `watcher` | ALREADY RECORDED each in its source (l109a "Findings"; Gemini R2 findings 2, 3, 4, 6); NEW to the master list (row B225 by `todo_edit.diff`) |
| l109a BREAK 1 closed in item 26's build, not a limit | ALREADY RECORDED (advisor's ruling of 3:48 PM, quoted in the R2 request); it does not change an owner ruling |
| l101a GAP 2-6, NIT 1-3; l087a GAP 5, 6; l109a GAP 3, NIT 1, 2; Gemini R1 findings 3, 4 and Q3-Q5 as not changed | ALREADY RECORDED (`READY_lm25.md` "Limits from l101a"; R2 request "What became of…"; the attacks) |
| Gemini R2 finding 5 (person-mode differences while the store holds a row; module loaded on every scan) | NEW to the repository; stated below |
| Gemini R2 finding 1 documents | ALREADY RECORDED each in its own file; NEW to this item's prior record (table above) |
| Gemini R2 Q4, Q5 | NEW, records only; Q5 items are finding 5 and finding 4 again |
| Anything that changes a ruling | none |

**Not searched:** the host beyond this worktree, the Kamrui, SER8, the rigs, the private repository, `logs/` (the owner's and advisor's words are quoted from the R2 request and from the brief, not read in the ruling file), project files outside the repository, item 26 (absent on `aaea577`: `agents/watcher_retrain_grade.py` does not exist), the packages of the landings named to come first, the builder's `/tmp/lm25-evidence`, the attacks' probes, `delta_since_r1.diff` (not given), R1's records `READY_lp25.md` and `ATTACK_l065a.md` (not given), and the relay's own test file (not opened; `PROOF_LIST_i25b.md` line 57).

## What lands

**Base: `aaea577369351f6b16f125e6db9e0b83bea727a0`** (main, item 27's Beta exchange). Proof and scratch folders: none left (s810a's tree `/var/tmp/s810a_t.*` and scratch `/var/tmp/s810a_scr` are removed at the end of the job).

**M1 item 25 part b** (row B225), five files, the package as built by cx-lm25:

| Changed file | sha256 after the package | Lines | READY_lm25 |
|---|---|---|---|
| `agents/watcher_dispatch.py` | `6340a8e54c98978c78fcfeec69b94eb6d9eecdf4ff20a232c114d7b805319440` | 1059 | same |
| `agents/watcher_trigger_approval.py` | `283d2a1add0716a7dfbfcbb66605a3b64b8b08a157f2cf72bfb3d65af817031d` | 950 | same |
| `chapter_13_orchestrator.py` | `0e66480f71cf574f862ff00881abfa89fb4f6cfc35d914c712cae8579c3d886d` | 1593 | same |
| `chapter_13_triggers.py` | `a4b7ae86fb02ff126afc709c2faafcffc1ac6fa19c131bdea88a548272ca3ee8` | 1187 | same |
| `tests/test_watcher_trigger_approval.py` | `86fbff8a9eaecfbdb63ec0eff7fb001d50e8f53b8b26a86ab7769eb1dff136d9` | 2529 | same |

`package_i25b_land.diff` is `package_lm25.diff` byte for byte (sha256 `111955dc…416092c`, 66 hunks). On a `git archive aaea577` tree after `git init`, `git apply --check -v --whitespace=error-all` passes with no offset and no fuzz, and the five files then hash as above, 5 of 5 equal to READY_lm25's list. The bytes built (cx-lm25), attacked (l109a) and reviewed (Gemini R2 read the same five hashes in its copy) are the bytes that land. None of the five files, nor `pool_contract.py`, changed between the build base `8b4c015` and `aaea577`.

**One commit, with the exchange inside it** (21 paths, `landing_paths.txt`): the package, the to-do, the ledger's two lines, both requests and both reviews, the three records under `docs/drafts/item25b_gemini_r2_20261224/` (the folder the R2 request names), and this folder's top level. `scripts/owner_land.py` refuses none; by the owner's hand: 0.

## Who built, attacked and reviewed it, all rounds

- **Built:** Codex. cx-lp25 (part b's first package), then rounds cx-lq25, cx-lx25, cx-ly25 and cx-lm25. The last round was on the owner's "yes" of 2026-12-24 2:52 PM to one more small fix round. Base of the last round `8b4c015`. The builder marks it `BUILT: partly`: the live grade time is not verified because item 26's module does not exist.
- **Attacked:** Claude agents l065a (on cx-lp25), l087a (on lq25), l101a (on ly25), l109a (on lm25: BREAK 1, GAP 5, NIT 2).
- **Reviewed:** Gemini in Beta's place. X-M1-ITEM25B R1, 2026-12-24 11:56 PST, on `d563a51` with item 25 and part b as of cx-lp25: Q1, Q2 NO OBJECTION; Q3, Q4, Q5 SUGGESTION; Q6 OBJECTION, THEORETICAL; six findings. X-M1-ITEM25B R2, 2026-12-24 16:01 PST, on `f6f5ec3` with the package: Q1, Q2, Q3, Q6 OBJECTION, THEORETICAL; Q4, Q5 SUGGESTION; six findings. Not binding; it holds nothing. Owner approval quoted in both requests: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list".
- **Decided** (advisor, 2026-12-24 3:48 PM, under the owner's delegation): it lands at `person`; no further round on this package.
- **Tests:** 232 passed by the builder and by l109a, on `8b4c015` with the package. **Nobody has run a test on `aaea577`.** The landing proof (`PROOF_LIST_i25b.md`) is the first run on this base.

## What it does, in six sentences

1. Before WATCHER starts a retrain it approved, it looks for the person's own answer to the same draw in three places: Chapter 13's history, the pending slot, and the archive that `watcher_agent.py --approve` writes; if he rejected or already approved that draw, WATCHER does not start.
2. An answer that names no draw counts against the draw unless the draw's grade time (or, if that is missing, its ingest time) is later than the answer; with no time at all the answer counts.
3. An approval kept for a retry is checked again at each look, and is closed with one notice when the policy file's hash changes, when the request changes or is gone, or when it can no longer launch.
4. An unreadable policy at the hand-over, or a damaged or zone-less answer file, makes WATCHER wait without charging anything, the damaged answer file tells him once, and after the repair it goes on.
5. While WATCHER's approval store holds a request, Chapter 13 writes the draw (stream and draw id) into the pending request and into its history, and writes those two files in one step.
6. The switch stays at `person`, where a person approves as today; WATCHER approves nothing before item 26 supplies the grade.

## l109a's BREAK 1

**Open, not acting today, closed in item 26's build.** It is not a stated limit (advisor's ruling, 3:48 PM). It acts only under `watcher`, and the switch ships at `person`. Under `watcher` too, WATCHER approves nothing before item 26 exists: `read_authority` returns `None` while `agents/watcher_retrain_grade.py` is absent (`agents/watcher_trigger_approval.py:88-96`), and `_reason` then refuses with `AUTHORITY_UNAVAILABLE` (`:618-619`). It is closed by points 1 and 2 below, in item 26's build, each with a test.

## Before the switch goes to `watcher` (row B225; each with a test)

Each was opened again by s810a on a `git archive aaea577` tree with the package applied (the same five files Gemini R2 read).

| # | Point | Code place | Reads so? |
|---|---|---|---|
| 1 | Item 26's hand-over carries the grade's time (l109a GAP 1) | `agents/watcher_trigger_approval.py:164-170` (`_grading_time` takes `graded_at_utc`, else `ingested_at`, else `None`); `:88-96` (the provider is item 26's `read_trigger_authority`, absent); `docs/drafts/item25_gemini_r1_20261224/READY_lg25.md:28-34` (no time in the hand-over) | **Yes.** With `graded_at = None`, `:200` never passes over an answer without a draw, so one old answer refuses every later draw |
| 2 | A rejection without a draw never lets that draw start (l109a BREAK 1). Widened by Gemini R2 finding 3: the same draw graded again under a new dataset version is a new line with a new time, so it needs no lost file and no clock set back | `:200` (`if answer_draw is None and graded_at is not None and when < graded_at: return None`); `pool_contract.py:1570-1577` (`grade_key` holds `grading_dataset_sha256`); `:2015-2026` (an unseen key gets `graded_at_utc = stamp`, the time now) | **Yes.** A new dataset version gives a new key, so the same draw gets a new, later `graded_at_utc`, and `:200` then passes over his older answer. l109a's "the shipped grader keeps the first final time, also under another dataset version" (`ATTACK_l109a.md:41`) does not hold at these lines; that is about the regrade of one key (`:2018-2019`) |
| 3 | A damaged request slot tells him once (l109a GAP 2) | `:141-147` (`_person_record` raises on a non-regular or unreadable file); `:608` and `:927` (`_legacy_pending` on the slot, outside any notice); `:948-949` (one error line, return 0) | **Yes.** No notice is written on this road; the error line repeats at every look |
| 4 | A rejection counts when the arm or a path has changed (l109a GAP 4) | `:77-78` (`stream_id` = digest of the dataset pointer, the sealed ledger and the primary arm); `:111-115`, `:188` (an answer whose draw has another `stream_id` is passed over) | **Yes** |
| 5 | The three planted faults k08, m12 and m13 are caught by a test (l109a GAP 5) | k08: `:188-202` (a rejection with its draw older than the grade); m12: `:217-234` (the slot is read before the archive); m13: `:229-235` (a damaged archive file is not skipped); tests in `tests/test_watcher_trigger_approval.py` | **Yes**, the code does each today (Gemini R2 Q6); no test fails when each is planted (`ATTACK_l109a.md` section 11) |
| 6 | With a pending request in his slot, the look for his answer runs before the grade is known, so an old answer without a draw can close a kept approval or refuse a new request; and the slot is not looked at again at the hand-over (Gemini R2 findings 2 and 6) | `:608` (`LEGACY_PENDING` returned before `:618`'s `snapshot is None` check); `:676-686` (`grade = {}` unless the snapshot's draw matches, then `_person_prevention` runs for `LEGACY_PENDING` too); `:732-746` (`prevention()` checks policy, halt, busy and the person's answer, not `_legacy_pending`) | **Yes** |
| 7 | His answer loses its draw in the history when WATCHER's store has emptied between the request and the answer (Gemini R2 finding 4) | `chapter_13_triggers.py:922-925`: `durable = "draw" in request or store_holds`, then `if store_holds: row["draw"] = …` where `if durable` is meant | **Yes** |

**Points 2 to 7 need changes in `agents/watcher_trigger_approval.py`, `chapter_13_triggers.py` and `tests/test_watcher_trigger_approval.py`. Item 26's brief must allow these files.** The other switch-on conditions stay as `docs/WATCHER_POLICIES_REFERENCE.md:163-168` and row B129 state them.

## Other limits, one sentence each

**From READY_lm25 and l101a (still open):**
- l101a GAP 2: once WATCHER's store folder exists, `python3 chapter_13_triggers.py --reject` fails before recording his answer where that `python3` lacks `pydantic`.
- l101a GAP 3: Chapter 13's shipped `--approve` cannot run a retrain (it has no connected WATCHER), yet its recorded attempt ends WATCHER's approval of that draw.
- l101a GAP 4: when he approves a draw that WATCHER already ran, no command tells him, and a second retrain can start.
- l101a GAP 5: a retrain he runs with Chapter 13's `--execute` leaves no approval record for WATCHER to read.
- l101a GAP 6: Chapter 13 keeps only the last 100 history rows, so enough later answers and a reused slot can erase the rejection WATCHER needs.
- l101a NIT 1: if a new request takes the slot between WATCHER's last two reads, his rejection is missed.
- l101a NIT 2: a long-lived Chapter 13 manager can write its old copy of the history over his rejection; no shipped program does this today.
- l101a NIT 3: `docs/WATCHER_POLICIES_REFERENCE.md` names none of the new refusal reasons.
- l087a GAP 5 (as l101a records it): `LAUNCH_UNRESOLVED` and a charged cooldown can follow though nothing ran.
- l087a GAP 6: a request lands in his slot when Chapter 13 cannot find the policy file.
- l087a NIT 1 and NIT 2 (l101a section 1): a reboot ends an approval without a notice; with the LLM stopped, a log line comes at every look.

**From l109a (not in the seven points):**
- GAP 3: an answer without a draw can refuse a draw it was not about (two draws graded in one run, a draw graded during a long `--approve`, or an answer dated in the future).
- NIT 1: with an old damaged line in the history, he is told again after each new answer.
- NIT 2: a look while an archive file is half written can give a needless "repair" notice (3 of 50 with the pending hold removed, 0 of 100 as shipped).
- Section 7: at `person`, 10 of 108 request cases differ from main, all with a store that kept its "initialized" mark and lost its state file, by one line `"draw": null` in `pending_approval.json` and `retrain_history.json`; 6 of 24 queue-file cases differ as known since l101a section 8.

**From Gemini R1 (not changed by any round):**
- Finding 3 in part: `read_trigger_policy` has no depth cap; a deep policy in `process` ends the look as "nothing to do" with no log line of its own and no notice.
- Finding 4: `read_jsonl` (`agents/watcher_loop.py:217-218`) does not catch `RecursionError`.
- Q3: WATCHER reads the policy from its program folder and the store from `Path.cwd()` (`agents/watcher_dispatch.py:494-498`).
- Q4: a request that is never readable is never told, and a named pipe is not handled.
- Q5: deep `state.json` and child journal files are not capped.

**From Gemini R2 (not in the seven points):**
- Finding 5, what differs under `person` while WATCHER's store holds a row: Chapter 13 adds `"draw"` (or `null`) to the request and history, writes both files atomically, reloads the history before it appends, and `chapter_13_triggers.py:1163-1168` leaves `trigger_approval_context` on the manager after `--request-approval`; and a kept approval found under `person` takes the claim and is closed `POLICY_CHANGED` (`agents/watcher_trigger_approval.py:904-910`).
- Finding 5, **the approval module is now loaded on every WATCHER scan under `person`**: `agents/watcher_dispatch.py:495` imports it before the `person` test at `:497`, and so loads `agents/watcher_loop.py` and `pool_contract.py`; part a's READY (`READY_i25_land.md:52`) and row B225's "the approval module is not imported" hold for part a only.
- Finding 6, second half: the CLI path `chapter_13_triggers.py --evaluate --request-approval` (`:1139-1141`, `:1163-1168`) has no test.
- Q4: on a retry with `LEGACY_PENDING`, `_person_prevention` runs with an empty grade (point 6 again); `LAUNCH_UNRESOLVED` and `CHILD_RUNNING` are not among the retry tests.

**Not tested by anyone:** the live grade time and item 26's real provider (all such paths ran on made-up authority records); anything on `aaea577`.

## Gemini R1 and R2: each finding, what became of it

| Round, finding | What it says | What became of it |
|---|---|---|
| R1 F1 | Prior record missed governing documents | Answered in the R2 request's prior record; not code |
| R1 F2 | An unreadable policy at the hand-over used up the approval as `POLICY_CHANGED` | **Fixed** (lq25 onward): `POLICY_UNAVAILABLE`, nothing charged before the intent (`agents/watcher_trigger_approval.py:732-736`) |
| R1 F3 | A deep policy passes the reader and fails in `digest` | **Fixed at the hand-over** (`:735`); in `process` it ends the look with no notice; no depth cap in the reader: a limit above |
| R1 F4 | `read_jsonl` lacks `RecursionError` | **Not changed** (`agents/watcher_loop.py` is in no round): a limit above |
| R1 F5 | Test assertion gaps | **Fixed in the tests** (R2 request, "What became of each point") |
| R1 F6 | Two person-mode differences missing from READY | READY replaced; `READY_lm25.md` "Disposition" point 5 gives the 108-case comparison |
| R1 Q3 | The store follows the start folder | **Not changed**: a limit above |
| R1 Q4 | A never-readable request is never told; a named pipe | **Not changed**: a limit above |
| R1 Q5 | Deep `state.json`, journal, policy | Policy at the hand-over fixed; the others **not changed**: a limit above |
| R1 Q6 (OBJECTION, THEORETICAL) | Eight policy-path faults and A9 uncaught | **Fixed in the tests** in lq25 (`ATTACK_l087a.md` section 7, not landed) |
| R2 F1 | Prior record missed governing documents | **Answered in this READY's prior record**, each opened at its line; two cites off (`AGENTS.md:83`, `CHAPTER_13_AUDIT.md:124-135`) |
| R2 F2 | `LEGACY_PENDING` runs the person look with an empty grade | **Point 6**, item 26's build, with a test |
| R2 F3 | A regrade under a new dataset version gives a new grade time | **Point 2** (widens BREAK 1), item 26's build, with a test; true at its lines |
| R2 F4 | `_record_trigger` drops the draw when the store emptied | **Point 7**, item 26's build, with a test |
| R2 F5 | Module loaded under `person`; store-holding differences | **Stated** above (two sentences) |
| R2 F6 | Hand-over does not look at the slot again; CLI `--request-approval` untested | First half **point 6**; second half **stated** above |
| R2 Q1-Q3 (OBJECTION, THEORETICAL) | BREAK 1, GAP 1, GAP 2 and the `LEGACY_PENDING` road | **Points 1, 2, 3, 6** |
| R2 Q4, Q5 (SUGGESTION) | Retry checks; person-mode differences | Q4 stated above; Q5 is F5 and F4 |
| R2 Q6 (OBJECTION, THEORETICAL) | k08, m12, m13 uncaught | **Point 5** |

No line of the package changes for any of them. Each R2 finding was read at its lines by s810a (table above and "Before the switch…").

## Landing order and what to check first

Landings named to come first: round A, items 9, B196, 24, 59, 43, 27 and 50. Before this one lands, on the main of that moment (`M`):

1. **Code lines.** `git diff --stat aaea577 M -- agents/watcher_dispatch.py agents/watcher_trigger_approval.py chapter_13_orchestrator.py chapter_13_triggers.py tests/test_watcher_trigger_approval.py` empty means no landing moved a line of the five files. Then `git diff --stat aaea577 M -- pool_contract.py agents/watcher_loop.py agents/watcher_agent.py agents/__init__.py watcher_policies.json chapter_13_diagnostics.py draw_ingestion_daemon.py docs/drafts/item25_gemini_r1_20261224/READY_lg25.md` for the code the five files import or the points cite: the approval module imports `agents.watcher_loop` and `pool_contract` (`agents/watcher_trigger_approval.py:13`, `:20`); the archive reader reads what `agents/watcher_agent.py --approve` writes. **Item 27 changes `agents/watcher_loop.py`** (its Beta request, file table `:93`); if it lands first, line 29 of the proof list must be compared with 232 passed, and its result is unknown until it runs. **Item 59** writes near the approved request's hand-over (`ATTACK_l109a.md` section 8); **item 43** changes WATCHER. If any of these files moved, the points' line numbers are found again by their functions (`_grading_time`, `_matching_answer`, `_person_prevention`, `_reason`, `_decide`, `_launch`, `_record_trigger`, `grade_key`). Then on a fresh `git archive M` tree after `git init`: `git apply --check -v package_i25b_land.diff` must pass, and the five files must hash as in "What lands"; if a hunk fails, the package is refitted (context only) and its `+` and `-` lines compared, as part a's was on item 20.
2. **The to-do.** `git apply --check todo_edit.diff` fails once any earlier landing rewrites the "at this commit" line at the top (each landing does). Then redo by hand: the earlier landing's "at this commit" becomes "at `<its sha>`", its row's "this commit" gets the same sha, and this set's top line goes on top with row B225's two cells unchanged. `git diff aaea577 M -- docs/TODO_CONSOLIDATED.md | grep -E '^[-+]\| B225 '` empty means row B225 itself is untouched; if B203's "LANDED this commit" was already filled, drop that part of the hunk. The file's sha256 then differs from `landing_paths.txt` and is recorded at landing.
3. **The Gemini ledger.** `exchange/gemini_ledger_i25b.diff` applies while the X-M1-ITEM41 line is the last (checked on `aaea577`). If an earlier landing adds a Gemini line, add the two X-M1-ITEM25B lines, byte for byte the `+` lines of that diff, R1 then R2, as the new last lines; the sha256 then differs and is recorded at landing. `git diff aaea577 M -- docs/exchange/GEMINI_LEDGER.md` empty means nothing moved.
4. **Paths taken.** `git ls-tree -r --name-only M -- docs/exchange/to_gemini docs/exchange/from_gemini docs/drafts/item25b_gemini_r2_20261224 docs/drafts/m1_item25b_landing_set_s810a | grep -i 25b` must print nothing.

## Records not on main

The R2 request names `delta_since_r1.diff` and `package_lm25.diff` in `docs/drafts/item25b_gemini_r2_20261224/`; the R1 request and review name `READY_lp25.md`, `ATTACK_l065a.md` and `delta_part_b_on_item20.diff` in `docs/drafts/item25b_gemini_r1_20261224/`. Of these only `package_lm25.diff` lands (as `package_i25b_land.diff` in this folder); the rest were not given to s810a, so those cites in the reviews do not resolve on main.

## READY

The package is ready to land on `aaea577` at `person` after the targeted proof in `PROOF_LIST_i25b.md` (not run here). One commit: the package, the to-do, the X-M1-ITEM25B R1 and R2 requests, reviews and ledger lines, three records and this folder; paths in `landing_paths.txt`; `scripts/owner_land.py` refuses none. Base: `aaea577369351f6b16f125e6db9e0b83bea727a0`. Proof and scratch folders: none.

Nothing here measures hit rate.
