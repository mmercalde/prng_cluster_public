# Attack l109a on item 25 part b, the last small round (Codex cx-lm25)

## Prior record

**Base.** `git rev-parse --short=7 HEAD` = `8b4c015`. `sha256sum -c --quiet SHA256SUMS_lead` in `~/l109a_inputs`: no error. `package_lm25.diff` applies cleanly on this base, and the five file hashes are those in READY.

**Searches run:** `git grep -lE PATTERN HEAD --` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (also matches the ruling requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`.

| Pattern | Files |
|---|---|
| `trigger_approver\|B129` | 22 |
| `graded_at_utc` | 1 (a Gemini review of B179) |
| `completed_by_cli\|failed_by_cli` | 3 |
| `PERSON_ANSWER_UNAVAILABLE\|PERSON_REJECTED_DRAW` | 0 |
| `retrain_history` | 2 |
| `read_trigger_authority\|watcher_retrain_grade` | 1 (the Gemini request for item 25) |
| `request_binding` | 0 |

I read file names and a few lines of these hits, not the files. Read whole: both diffs' program code, `delta_since_ly25.diff`, `READY_lm25.md`, `ATTACK_l101a.md`. Read in part: `READY_lg25.md` ("Item 26 handoff"), the grader, the Chapter 13 sealed grading, the approve command. The older tests in the package diff were run, not read line by line.

| Item | Label |
|---|---|
| l101a BREAK 1 and 2, GAP 1 | ALREADY RECORDED (`ATTACK_l101a.md`); this round was built to close them |
| l101a GAP 2 to 6, NIT 1 to 3 | ALREADY RECORDED; still open, not counted again |
| Queue cases that differ at `person` | ALREADY RECORDED (`ATTACK_l101a.md` section 8) |
| BREAK 1, GAP 1 to 5, NIT 1 and 2 below | NEW. GAP 1 is partly stated in READY's last section |
| CHANGES A RULING | none |

**Not searched:** VM101, SER8, the rigs, the private repository, `logs/`, the ruling files, the builder's `/tmp/lm25-evidence`. The owner's and advisor's words come from the brief.

## Result

**BREAK 1, GAP 5, NIT 2. Not ready for Gemini until BREAK 1 is fixed or stated as a limit.**

- **The two roads that l101a found are closed.** In every order, kill point and race I tried on them, WATCHER did not start after his answer, with the exception below.
- **BREAK 1. A rejection without a draw is overlooked when the grade's time is later than the rejection** (`agents/watcher_trigger_approval.py:200`). WATCHER then starts the retrain he rejected. The same holds for his approval: WATCHER starts a second retrain.

**How likely is BREAK 1?** Low. It needs three things together:
1. His answer has no draw. That is so for answers given before WATCHER's store was ever used, which is the first switch to `watcher`.
2. The same draw is asked again after the switch.
3. The grade's time is later than his answer. Grading again does not do that: the shipped grader keeps the first final time, also under another dataset version. **It does happen when the grade file is lost and rebuilt.** Then the draw gets a new time, and Chapter 13's sealed grading reports it as newly counted, which lets it ask again. A clock that was ahead at grading and then set back does it too.

I showed this in two parts: the rebuilt grade file with the shipped grader (`probes/test_regrade_l109a.py`), and the start with a made-up later time (`probes/test_l109a.py`, `test_time`). I did not run both as one chain, because item 26 does not exist yet.

At the shipped setting `person` none of this can happen.

## 1. l101a's findings, run again

| l101a finding | State | Run |
|---|---|---|
| BREAK 1, second retrain after `watcher_agent.py --approve` | **fixed**, waiting, kept, and with the switch back at `watcher` | `ways`, `approve_at_watcher` |
| BREAK 2, rejection without a draw | **fixed** for all six store states, the real cycle and `draw: null`; one road left (BREAK 1 here) | `reject_first`, `real_cycle`, `null_then_newer`, `time` |
| GAP 1, damaged history stops WATCHER silently | **fixed for the history**: one notice, goes on after repair. Not for the slot (GAP 2 here) | `history`, `slot_damage` |
| GAP 2, plain `python3` lacks `pydantic` | not fixed, stated | `python` |
| GAP 3, Chapter 13's approve cannot run a retrain, yet blocks | not fixed, stated | `seq approve_failed` |
| GAP 4, not told that WATCHER already ran | not fixed, stated | `after_ran` |
| GAP 5, `--execute` leaves no record | not fixed, stated | `other_ways` |
| GAP 6, 100 later answers push his rejection out: **WATCHER starts** | not fixed, stated | `hundred` |
| GAP 7, uncaught faults | k15 is now caught; k08 only in part (GAP 5 here) | `logs/mutk.log` |
| NIT 1, slot reused between the last two reads: WATCHER starts | not fixed, not stated | `slot_reused_in_read` at look 4 and 5 |
| NIT 2, a long-lived manager drops his row: WATCHER starts | not fixed, not stated | `stale_history` |
| NIT 3, the reference does not name the new reasons | not fixed | reading |

The older probes: l087a's 261 passed and 72 skipped, l065a's 21 passed. After removing ids and times, l065a's rows are the same as before; l087a's differ in three rows: two only in the order of the entries, one only in the time stamps of cut log lines.

## 2. The two roads

**He approves with `watcher_agent.py --approve`, then WATCHER looks.** Never a start, in 20 of 20 cases:

| Where his command stops | What WATCHER does |
|---|---|
| Runs, or fails | closed as `PERSON_RETRAIN_APPROVED` |
| Killed during the steps | held by his pending slot, `LEGACY_PENDING` |
| Killed or disk full while the archive file is written | waits; he is told once to repair the file |
| Killed after the archive, slot still there | closed as `PERSON_RETRAIN_APPROVED` |
| Chapter 13's own approve killed after "approved" | closed as `PERSON_RETRAIN_APPROVED` |

**He rejects without a draw, then the switch, then the same draw.** No start, unless the grade's time is later than his answer (BREAK 1).

## 3. Orders

Seven orders of ask, answer, switch, look, stop file, second request and a second dataset version; reject and approve; with and without a draw: **28 runs, no start** (`order` rows).

| Two processes at once | Tries | Result |
|---|---|---|
| Rejection against a look, manual hold removed (l101a's probe) | 200 | 102 starts. In none was the rejection on disk before the last look of the slot. In 7 it landed between that look and the start (0.1 to 2.3 ms) |
| `--approve` against a look, as shipped | 100 | 0 starts |
| The same, pending hold removed | 100 | 72 starts, none after his archive was written, no second start at the next look |
| Two WATCHERs, same request | 200 | exactly one start each time |

The window after the last look is stated in READY.

## 4. The time that decides an answer without a draw

It is compared with `graded_at_utc`; without a usable one, with `ingested_at`; without either, the answer always counts. An answer that has its draw is not affected by any of these.

| Case, answer without a draw | WATCHER |
|---|---|
| Graded before his answer, or at the same instant | does not start, right |
| **Grade time written again after his answer; clock was ahead at grading; only a later ingest time** | **starts (BREAK 1)** |
| Grade time without a zone, garbage or `null` | uses the ingest time, else his answer counts: safe |
| No time at all | his answer counts, **for every later draw too (GAP 1)** |
| Draw graded days late | right for the rejected draw; the next draw starts |
| Two draws graded in one run, he rejects the first | the second is refused as well; the third starts (GAP 3) |
| His answer comes from a clock 400 days ahead | every draw refused, 5 of 5, until that date (GAP 3) |
| His `--approve` ran for hours, a new draw was graded meanwhile | the new draw is refused as if he had approved it (GAP 3) |

**Does an old answer ever stop WATCHER for good?** Yes when item 26 gives no time. With an answer dated in the future, until that date.

## 5. The hand-over from item 26

The look needs `stream_id`, `draw_id` and **one time** (`graded_at_utc`, or `ingested_at`), in `current` or in the last entry of `grades`. The written hand-over (`READY_lg25.md`, "Item 26 handoff") lists seven fields per grade and five references. **It has no time.** I found no item 26 package in the inputs or by name under `docs/`.

With a stand-in module that follows that hand-over exactly, one old answer without a draw stopped **8 of 8 new draws**. It is the safe side and not silent, but the notice says `PERSON_REJECTED_DRAW` (or `PERSON_RETRAIN_APPROVED`) for draws he never saw, and nothing says that a time is missing.

## 6. A damaged answer

| Damaged | WATCHER starts? | Told | After repair |
|---|---|---|---|
| History: cut, empty, wrong type, a folder, a line without a time or zone | no | once | goes on |
| Archive: 14 of the 22 cases, the damaged ones for this or an unknown draw | no | once | goes on |
| Archive: other draw, other action, other file name | yes, right | - | - |
| **Slot: cut, empty, wrong type, a folder** | no | **no notice; one error line at every look (GAP 2)** | goes on |
| Slot: readable, but without time, action or a known status | no | once | goes on |

**Unrelated damage** does stop it when the file cannot be read, for example a cut archive of a full pipeline run: nobody can tell what it was. He is told once. If one old damaged line stays in the history, each later answer rewrites the file and he is told again (NIT 1).

3,000 archive files cost 0.33 s for one look that started a run.

## 7. At `person`

- **Requests and answers: 98 of 108 equal to this base, byte for byte.** That includes every case where the switch was never at `watcher`.
- **The ten others** all have a store that kept its "initialized" mark and lost its state file. The only difference is a line `"draw": null` in `pending_approval.json` and `retrain_history.json`; screen, log and return value are equal. He would notice nothing unless he opens the files. I do not know whether VM101 has such a store.
- **Queue files, from the programs' own folder with the shipped policy: 6 of 24 cases are not equal** (dry run of a record-only selfplay file, unreadable or too deeply nested files). They were known before this round (`ATTACK_l101a.md` section 8).

## 8. For item 59: where the approved request would be handed over

`request_binding` does not exist on this base. The hand-over is `ok, run_id = launch(hook)` in `_launch` (`agents/watcher_trigger_approval.py:788`), which calls the small `launch(hook)` in `agents/watcher_dispatch.py:507-510`, and that calls `dispatch_learning_loop(..., _approval_hook=hook)`. Both would need one more argument. This package stands on these lines: `:786` builds the hook with the check for his answer, `:732-746` is that check, and `:692` and `:726` are the two calls of `_launch`. **Note:** this round replaced the last argument of `_launch`, `request`, by `grade`, so `_launch` no longer has the request. The decision still has its id, sha256, path, evidence and steps (`:697-712`), and `authoritative_evidence` (`:722`). Item 59 can build its binding from those, or pass the request again.

## 9. Off is off

With the shipped settings and no new option: requests, answers and status are equal on both trees with a healthy or never-used store. The six queue cases of section 7 are not. 232 cases on each tree, no retrain started. From another start folder more cases differ (134 of 232 in all), as before.

## 10. The withdrawn test

No line of the package contains any of the four phrases.

## 11. Planted faults: 18 of 31 caught

29 new ones in this round's lines, and k08 and k15 again (`logs/mut.log`, `logs/mutk.log`).

| Caught | By |
|---|---|
| m01 `Z` not read; m08 no-draw answer always counts; m26 no grade time at the last look | `test_person_draw_history_matching[old]` |
| m02 archive time refused; m11 archive not read | `test_cli_archive_prevents_repeat[False-True-True-waiting]` |
| m04 ingest before grade time | `test_person_answer_uses_grade_time_and_recovers[next-draw]` |
| m06 no time, answer ignored | `test_person_draw_history_matching[current]` |
| m09 failed `--approve` does not count | `test_cli_archive_prevents_repeat[True-True-False-waiting]` |
| m16 pending slot counts as damaged | `test_legacy_pending_during_switch_and_busy_retry` |
| m18 told at every look; m20 first notice not saved | `test_person_draw_history_matching[bad-json]` |
| m19 second damage not told | `test_person_answer_uses_grade_time_and_recovers[cut]` |
| m22 oldest answer decides | `test_person_draw_history_matching[rejected-after-approved]` |
| m23 other action; m24 other steps | `test_person_draw_history_matching[other-action]`, `[other-steps]` |
| m27 other draw without a time | `test_person_answer_uses_grade_time_and_recovers[other-draw]` |
| m29 wrong time field for a rejection | `test_same_draw_person_answer[reject-PERSON_REJECTED_DRAW-kept]` |
| k15 same draw approved twice | `test_person_answer_uses_grade_time_and_recovers[different-cycle]` |

| Not caught | What the fault does |
|---|---|
| **k08, on the new comparison** | **a rejection WITH its draw is ignored when it is older than the grade: WATCHER would start** |
| **m12** | **archive read before the slot: `--approve` in between is missed, a second retrain** |
| **m13** | **a damaged archive file is skipped: his approval is missed** |
| m17 | an unknown status is passed over |
| m15, m28 | a damaged draw, or an archive folder that cannot be listed, is let through |
| m03 | archive time taken as local time |
| m05 | no fallback to the ingest time |
| m07 | an answer at the very time of the grade is ignored |
| m10 | the daemon's own archives are not known |
| m14 | every file in the archive is taken as an answer |
| m21 | the notice of the last look is not saved |
| m25 | the time is looked for only in `current` |

READY's k08 test has the rejection older than the request but newer than the grade. That catches the builder's fault, not this one. The program file was put back and compared byte for byte.

## 12. READY's sentences

Confirmed by run: 232 passed; 108 comparisons, 98 equal and 10 different; the file hashes; the package applies; the delta touches two files; the 22 code and test lines I looked up are right; GAP 2 to 6 as limits.

| Not true as worded | Why |
|---|---|
| "A later graded draw proceeds." | not when two draws are graded in one run, or when it was graded during his `--approve` (GAP 3) |
| "An answer at or after that time applies even to a later request." | true, but the time can move (BREAK 1); READY does not say so |
| "k08 ... Passed in both" | true for the fault as planted there; the new comparison has the same fault untested (GAP 5) |

Point 3 speaks only of the history and of an answer without a zone, so the damaged slot is unstated rather than wrong.

Not checked: the comparison with the refitted ly25, the builder's red runs and mutant logs, the hunk table, and "Hand-landed paths are none".

**What is left**
- `agents/watcher_trigger_approval.py:200`: an answer without a draw loses against a later grade time (BREAK 1).
- `agents/watcher_trigger_approval.py:164`: item 26's hand-over has no time (GAP 1).
- `agents/watcher_trigger_approval.py:608`, `:927`: a damaged slot gives no notice (GAP 2).
- `agents/watcher_agent.py:5199`: the archive time is the end of the run (GAP 3).
- `chapter_13_triggers.py:931`: only 100 answers are kept (known limit).

## 13. The smallest part that does the job (this round's hunks)

| Hunk | Needed? | Why |
|---|---|---|
| Archive reader in `_person_prevention` | yes | closes the `--approve` road |
| Archive time without a zone read as UTC | yes | the shipped writer writes it so |
| `_grading_time` and the comparison | yes | closes the no-draw road without letting one old answer stop all later draws |
| Fallback to `ingested_at` | not strictly | without it the answer counts, the safe side; it is also untested |
| `_matching_answer`, skipping other actions, steps and draws first | yes | unrelated lines do not stop WATCHER |
| Daemon statuses `..._by_watcher` | not strictly for his rejection | they cover the automatic approval in test mode |
| `notice_once` with fields, `_notice_person_unavailable`, the two saves | yes, for being told once | not needed to prevent a start |
| `grade` in place of `request` in `_launch` | yes | the last look needs the time |
| Tests | yes | - |

## Findings

| Finding | In one sentence |
|---|---|
| **BREAK 1** | An answer without a draw is overlooked when the grade's time is later than it, for example after the grade file was rebuilt, and WATCHER starts (`agents/watcher_trigger_approval.py:200`; `test_time`, `test_regrade`) |
| **GAP 1** | Item 26's written hand-over has no grade or ingest time; without one, a single old answer without a draw refuses every later draw, with a reason that misleads him (`test_contract_without_times_blocks_for_good`) |
| **GAP 2** | A damaged `pending_approval.json` stops WATCHER with an error line at every look and no notice (`test_slot_damage`) |
| **GAP 3** | An answer without a draw can refuse a draw it was not about: graded in the same run, graded during a long `--approve`, or an answer dated in the future; not stated (`test_two_draws_one_minute`, `test_long_run_blocks_next_draw`, `test_answer_from_a_clock_ahead`) |
| **GAP 4** | A rejection with its draw does not count once the primary arm or the dataset or ledger path changes, because that changes `stream_id`; WATCHER starts the same draw; not stated (`test_primary_arm_changed`) |
| **GAP 5** | 13 of 31 planted faults are not caught; k08, m12 and m13 matter most |
| NIT 1 | With an old damaged line in the history, he is told again after each new answer (`test_told_again_when_the_file_changes`) |
| NIT 2 | A look while the archive file is half written gives a needless "repair" notice: 3 of 50 with the pending hold removed, 0 of 100 as shipped |

**For the owner and the advisor.** The round did what it was asked to do. My recommendation is to state BREAK 1 and GAP 1 as limits, and to put one line in item 26's hand-over: the grade time is needed. The switch ships at `person`, where none of this can happen. Whether to fix or state is your decision.

## Test runs

CPU only, foreground, one test process at a time. The race probes fork two child processes inside that one test process, as the brief asks. The two byte-comparison scripts ran on both trees side by side, four small processes; they are not test files. Nothing was killed for memory; the largest process peaked at 129 MB.

| File | Result |
|---|---|
| `tests/test_watcher_trigger_approval.py` | 232 passed |
| `tests/test_watcher_safety_repairs.py`, `test_watcher_followup_repairs.py` | 21/21, 17/17 |
| `tests/test_watcher_halt_persistence.py` | 59 passed |
| `tests/test_watcher_b143_b144.py`, `..._proposal.py` | 61, 3 passed |
| `tests/test_watcher_dispatch_nollm_notify.py`, `test_watcher_retries_zero_r18.py` | 35, 32 passed |
| `tests/test_attack_s451a_`, `s467a_`, `s478a_`, `s488a_b143_b144.py` | 15, 26, 27, 4 passed; one expected failure each in the last two |
| `tests/test_chapter13_previous_result.py`, `test_why_report_flags.py` | 89, 32 passed |
| `tests/test_c13_audit_result_g.py` | 10/10 with a tree of `2eb65de` |
| `tests/test_grading_link.py --only G53`, `tests/test_outcome_known_k125.py --only KB3` | 1/1, 1/1 |
| My new probes | 167, 6 and 2 passed. They print rows; "passed" does not mean "safe" |

First runs that were red, and why: the safety, follow-up and s467a suites need git history, which an exported tree does not have; they passed once they could read this worktree's git data. The audit suite was 9/10 until it had the `2eb65de` tree.

**Fixed paths.** None of the files run names `/home/michael/distributed_prng_analysis`. These name `daily3`, and each writes under a folder I set to a temporary one:
- `test_c13_audit_result_g.py` (`G_SELFTEST_DIR`), `test_grading_link.py` (`GRADING_SELFTEST_DIR`), `test_outcome_known_k125.py` (`OK_SELFTEST_DIR`); lines as in `ATTACK_l101a.md`.
- `test_seal_damaged_b133.py:104` (`B133_SELFTEST_DIR`) and `test_stage_release_k3.py:71` (`K3_SELFTEST_DIR`, set by `test_seal_damaged_b133.py:105`). I used only their helpers, to make a made-up practice root.

The approval suite's ledger and pointer names are made-up strings, and its files sit under `tmp_path` (`:21-22`).

**Not run**, for the landing proof: the rest of the G53 and KB3 files, `test_loop_wiring.py`, `test_loop_entry_replay.py`, `test_watcher_loop_lane_a.py`, `test_step0_switches_item6c.py`, `test_proof_select.py`, `test_selfplay_nn.py`, `test_walk_forward_gate_blind.py`, `test_u5_grading_output.py`, the b160, b161, b179, ll5, ll6, ll7 and run4 suites, and the core list except those above.

## Notes on how I worked

- Two trees at most at any time. In the package tree I ran `git init` so that `git apply` works there, and removed that git folder at once.
- Test folders were in memory, so real disk timing is not measured.
- My tree folder `/tmp/l109a.uwAD` and scratch folder `/dev/shm/l109a` are removed. Seven folders of other jobs in `/tmp` (five `b133_*`, two `watcher_*_repairs_*`) were left alone.
- Nothing here measures hit rate.
