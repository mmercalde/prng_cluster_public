# X-B109-LIMITS R1 - Alpha review request: CODE review before commit (WATCHER's loop-back with its limits, switch off, row B109)

## Prior record

**Thread check.** No existing thread on this subject: `ls docs/exchange/to_beta docs/exchange/from_beta | grep -i B109` gives nothing on main at `a1f7597` (2026-12-10), apart from this file once staged. Three exchange files name B109 in passing: the request and the review of X-B94-COMPARE R1, and `X-R22-FINALFIT_R3_ALPHA_REPLY.md:7` (only in its list of searches). This thread is new; this is Round 1.

**Searches run** (2026-12-10, at `3f1d274`; the keyword search repeated at `a1f7597` with the same hits. Between the two only the to-do list and three files of the scraper exchange changed):
- `/bin/grep -rlE "B109|step1_loopback|watcher_loopback|take-over-window" docs --include=*.md`. This covers `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (and the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`. Hits outside `docs/drafts/`: `docs/TODO_CONSOLIDATED.md`, `docs/SESSION_CHANGELOG_20261206.md` (not read) and the three exchange files above.
- `docs/TODO_CONSOLIDATED.md`, rows B94 `:304`, B109 `:319`, B129 `:339` (at `a1f7597`). Find them by id if the lines have moved.
- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md`, by keyword: `:54`, `:220-235`, `:384`.
- Owner rulings in `logs/e2e_session/` (git-ignored, main tree). `OWNER_RULING_four_track_lanes_20261209.txt` was read from line 14 to its end at `:234`; below it is called **F**. The others are named in the table.
- All six attack reports and the round reports in `docs/drafts/watcher_b109_20261210/`: the sections on breaks, limits and open items.

**What is already decided**

| Point | Decided where |
|---|---|
| A failing window gets a new window search; B109 is HIGH and has to work as designed | `CLAUDE.md`, learning loop, item 5; `OWNER_RULING_run3_decisions_b109_high_20261207.txt:4-5` |
| The check counts the run's **own** survivors, not the cumulative file | `OWNER_RULING_lead_list_20261208.txt:2-3` (2026-12-08 17:07) |
| Step 5 exits non-zero when every family fails, and WATCHER treats that as a loop-back | `OWNER_RULING_owner_questions_batch2_20261207.txt:10` (2026-12-07 19:44) |
| WATCHER may open a Step 1 search by itself with no person present | F `:18` (07:47), F `:25` (07:57, "approved"); `CLAUDE.md` section 1 rule 3 |
| The old rule that reruns wait for a walk-forward baseline no longer holds | F `:31` (09:20); marked superseded in the proposal at `:54`, `:229`, `:384` |
| Plan question 1: opening a new window search no longer waits for item 7. "It takes effect when B109 lands with its limits working." What a search finds still goes through the gate | F `:34` (09:54) |
| Plan questions 2 to 5: self-started retrains, their N = 3, the 3-draw cooldown, request files. They concern the approver switch, row B129 | F `:35-46`, restated at F `:53-56` |
| Plan question 6: after an escalation halt, a person clears it | F `:48-49` (10:00) |
| The halt after an ordinary stop stays: "keep the halt for now. Revisit after B109 has run unattended." | F `:98` (10:50) |
| Fix round 4 first, "so Beta reviews the code once" | F `:139` (11:06) |
| "Cooldown: B129 only. ... B109's loop-backs already have their own limit N inside a run" | F `:194-199` (18:52) |
| **The limit is 3, as a setting** | F `:233-234` (19:33) |
| Beta reviews WATCHER code before commit; the owner lands it by hand | Row B109, `docs/TODO_CONSOLIDATED.md:319` |
| This relay may be sent tonight; landing waits for the owner's yes | F `:220-223` (19:12) |

**The limit is the owner's decision.** Owner, 2026-12-10 19:33: "Yes, the B109 loop-back limit inside a run is 3, as a setting. State it as my decision in the Beta request." The package ships it as `step1_loopback.max_loopbacks: 3`. There is no second cooldown: owner, 18:52, "Cooldown: B129 only."

The owner's words are "inside a run". The build counts per chain of searches, also across restarts. That is stricter, and no owner line names the chain rule. See Q4.

**Labels**

| Item | Label |
|---|---|
| Loop-back, own-survivor count, limit, no cooldown, the halts | ALREADY RECORDED (table above). Built here |
| The all-families-failed trigger | ALREADY RECORDED. WATCHER's half is built here; Step 5's exit code 3 is **not** built |
| The limit counts per chain of searches, also across restarts | NEW in this package; stricter than the owner's words |
| Every open item in `PACKAGE_B109_FINAL.md` section 5 | ALREADY RECORDED in the attack and round reports, except the closed-terminal item in table C, labelled NEW in that file |
| Close and open of a search in one ledger transaction (`replaces`) | NEW in this package |
| Window notes in the decision log, the refused start, the take-over | NEW in this package |
| The command line option `--take-over-window` and exit code 3 of `watcher_agent.py` | NEW in this package (round 5) |

No CHANGES A RULING item.

**Not searched:** the host, ser8 archives, the private repository, the rigs, project files outside the repository, and other agents' work folders apart from the build's own and one keyword search in a B94 report.

## Request

- **Review class:** BEFORE COMMIT. WATCHER code, the launch path for runs that count.
- **Base commit:** `a1f7597004d3f7166651d06b9eaaacafb64910b9` (main). The last fix round and the sixth attack ran on `3f1d274`. The commits between the two change documents only.
- **Where the work is:** `/home/michael/tfm_worktrees/b109-20261210`, a clone of the base with the package applied and uncommitted. `git -C /home/michael/tfm_worktrees/b109-20261210 diff` is the whole change to tracked files. The new files are untracked there. The main tree does not hold the package.
- **Files under review (sha256 in the staging folder):**
  - `agents/watcher_agent.py` `ae56091b46639a60d59ed7ae10d93280202f30cdb1bf04d09ebce08124d01eb6` (794 lines added, 10 replaced; also as `watcher_agent_s216a.diff`)
  - `utils/step1_search_ledger.py` `ccf50bd56aeacc4652ffc52407b1913b946158a892d397f5b089b37115f2d4b7` (20 added, 5 replaced)
  - `watcher_policies.json` `55925c6d3f38cd0ea9b3f9ba65da22bfd176f74983685ce3d37ddadeb803cc72` (new section `step1_loopback`)
  - `tests/test_watcher_b109_loopback.py` (new) `d9cf81af1ac2a6c60c7862ca97f4e8b646b66992cdf9a28460f46c45cf33360e`
- **Records,** in `docs/drafts/watcher_b109_20261210/` of the staging folder:
  - `PACKAGE_B109_FINAL.md` `290891fb82a773a07db066bdae6499fe3109376c39ae212f3103df8c8e422e1f`: what the package does, all file hashes, every open item with its source. **Start here.**
  - `READY_s216a.md` `e1eed30b74b0efd177e98a518ad422c6d4089f317952128fdd57f3e91a65f3e8`: the last fix round, its tests and limits
  - `watcher_agent_s216a.diff` `4474c9b080b0178659714434636602d252bf909c4107f7aaf5bae21e21ca1427`
  - `ATTACK_s182a.md` `b03ec04b90d81b8b678f27358beddadb5b52857727d7fb04b036cb08d3b5edc7`
  - `ATTACK2_s187c.md` `a91ed18b88d9d9bc13644a21d424e830e17bc6f368c9a6dc743b17f06c3519ea`
  - `ATTACK3_s192a.md` `e1c5a8d40c2acee3791a1ce806319417f4333619b09e4bd489f302c6f40008eb`
  - `ATTACK4_s197a.md` `e161da065da90d22ac753cf66fb780163d8e6455f3d41287a4a65d960e6d8e84`
  - `ATTACK5_s211a.md` `27caa50acd0214e2541d80efd7b1d008ec9b9cb5d503360fbef94fb40f3403eb`
  - `ATTACK6_s220a.md` `6a01e1a2be0162338bd05f63d9c435c9020c1df64dbbf693d2ac6e91c9d8e10e`
- **Who wrote what:** every build and fix round was written by Claude agents, and each attack by another Claude agent that did not write the code. No Gemini code.

### What lands

**The package lands with `step1_loopback.mode` set to `off`.** Landing it starts nothing. Turning the switch on is a separate, later step, after the items under "Open before the switch goes on" below.

Two severities therefore need care. A defect that shows with the switch off affects this system as it is today. A defect that needs the switch on cannot happen in the shipped configuration. Please say for each objection which of the two it is, and for the second kind whether it must be closed before the switch goes on.

### Evidence, with its limits

As reported by the builder (s216a). The sixth attack has its own section below. No test was run for this request itself.

| Check | Result |
|---|---|
| Switch off equals main | 40 of 40 and 51 of 51 cases. The sixth attack reran both with the same result |
| Build's test file | 219 of 219 |
| Fifth attack's file | 92 of 92 |
| 19 other suites | 16 pass; 3 red, with the same failure lines on clean main |
| All attack files | 41 red, plus 1 unstable: 29 need the switch on and are recorded open, 0 matter with it off, 12 are out of date |

**What was not run:**
- No real pipeline, no GPU, no rig, no real training.
- No live search ledger and no real text message.
- The full fresh-copy proof. It runs after this review and before the owner lands.
- Child processes, fleet checks, dataset checks and Telegram were stubbed. The killed, hung and idle WATCHERs were real processes.
- The exit code of the `watcher_agent.py` command is in neither of the two switch-off comparisons (40 and 51). The sixth attack's own cases compare the exit that `main()` raises inside the test process. Nobody compared the exit status of the real command. See Q9.

Nothing here measures pool hit rate.

### Sixth attack

Attack s220a on fix round 5, by an agent that did not write the code. Report: `ATTACK6_s220a.md`. No file under review changed after it.

**Verdict:** "Ready for Beta as a build that lands with the switch off. Not ready to be switched on."

**With the switch off** (its section 3):
- Equal to main in all cases: the 40, the 51, and 20 new cases of its own, each under two policy files.
- One known difference: an unusable policy file adds one ERROR line.
- No red test matters with the switch off.

**With the switch on: five new breaks, all open.** Nothing was fixed after this attack. Details and minimum fixes are in its section 2.

| Break | Severity, its words | What happens |
|---|---|---|
| 1 | Low, rare. New in round 5 | A good window can be thrown away as "Step 3: 0 own survivors", though Step 3 never ran for it. It costs one of the three loop-backs |
| 2 | Low to medium | `--take-over-window` can take the window from a WATCHER that the refusal never named and that is working |
| 3 | Low. New in round 5 | After a full disk in a process that lives on, the next start is refused, against that process's own text |
| 4 | Low, a gap of about 1 s | The refusal says "no step was started, no search closed or opened" after the run did both. An approved request stays pending and would run again |
| 5 | Low | For a window of a shorter run, `--start-step` 4 or 5 does not lift the block, and says nothing |

**Mutants** (its section 6): 16 new ones against the build's 78 gates, 2 red, **14 survive**. It marks six survivors as ones that matter. For four of them it wrote tests that can be taken over as gates (`attack6_aux_s220a.py`). They are not gates yet.

### The two replaced tests

Both old tests are still in the package, unchanged and red.

| Old test | What the builder did | What the attacks judged |
|---|---|---|
| `test_passed_by_hand_with_switch_off_halts_once` (`attack4_replacements_s204a.py`) | It had itself replaced `test_passed_by_hand_with_switch_off_is_not_halted` (`attack4_s197a.py`) in round 4. Round 5 removed the extra halt it asks for, and the original is green again | Attack 5, on round 4: an honest record of a new cost, but not a test of the same hazard. Attack 6: it can be dropped |
| `test_fact_two_starts_on_one_unfinished_window` (`attack3_s192a.py`) | It needs both starts inside the ledger, and round 5 refuses the second one before that. Replaced by `attack3_replacement_s216a.py` | Round 5 came after attack 5, so only attack 6 judged it: accept it, as good as the old one, **but neither proves the protection.** The gates `g_one_winner` and `g_second_start_during_a_loop_back` do |

Sources: `READY_s216a.md`, "For the lead"; `ATTACK5_s211a.md` section 7; `ATTACK6_s220a.md` section 4.

### Open before the switch goes on

None of these is fixed in this package. Sources and the other recorded items are in `PACKAGE_B109_FINAL.md` section 5.

1. **Step 5's exit code 3** (row B94, question 4). Today Step 5 exits 0 when every family fails, so that loop-back never fires.
2. **`chapter_13_triggers.py:717-725`** treats a refused start as a success. Needed before WATCHER starts runs by itself (B129).
3. **Breaks 4, 5 and 6 of the third attack** (`ATTACK3_s192a.md` section 2):
   - 4: an old failure note replaces a search that has since passed.
   - 5: health retries lift the limit of 3. Not reachable with 0 retries, as shipped.
   - 6: a pass after a restart at a later step is not recorded, so the count is not reset.
4. **The five new breaks of the sixth attack,** table above.
5. **Gates for the six surviving mutants that matter** (`ATTACK6_s220a.md` section 7).
6. Two decisions: whether an idle daemon settles its own window, and the value of `window_trials`.

## Questions

Allowed answers: `NO OBJECTION` / `OBJECTION` (with `LIVE` or `THEORETICAL` and one sentence) / `SUGGESTION` / `NEEDS EVIDENCE`.

Line numbers are `agents/watcher_agent.py` in the staging folder unless another file is named.

**Q1. Switch off equals main.** The switch is read at `:1178-1208` and once per run at `:4293-4304`. The changed lines that also run with the switch off are `:1614-1630` (decision log), `:2269-2273` (after a halt), `:4333-4355` and `:4392-4402` (the step loop), `:4529-4543` (the end of a run), `:4934-4962` (approval poll) and `:5465-5468`, `:5521-5526` (command line). The known differences are in `PACKAGE_B109_FINAL.md` section 2. Is there any other change in behaviour with the switch off, absent or unusable? (The command's exit code is Q9.)

**Q2. The search ledger, which the operator's own route uses too.** In `utils/step1_search_ledger.py`, `open_search` takes `replaces` (`:732-787`) and `close_search` takes `conn` (`:832-843`). Without these arguments, does the ledger behave exactly as before? With them, can a crash, a lock or a refusal leave both searches closed or both open? One gap is recorded: a search that is no longer current can be replaced (`ATTACK3_s192a.md`, BREAK 11).

**Q3. The own-survivor count.** `count_own_survivors` (`:1226-1260`) takes `l2_winner_count` from the generation this run published, and refuses any generation that is not the direct child of the one before. Does it count what the owner ruled, and can it ever count the cumulative rows or another run's survivors? Known: at Step 3 the count can charge earlier runs' rows, and the trigger cannot fire with the real Step 3 script (`ATTACK_s182a.md`, BREAK 2).

**Q4. The limit.** `loopbacks_used` (`:1029-1061`) counts per chain of searches, also across restarts. Only an operator's search, or a Step 5 that wrote a new model and sidecar (`:1162-1175`, `:4137-4146`), starts a new count. Is there a sequence with more than `max_loopbacks` loop-backs and no such pass, other than the recorded one with health retries above 0 (`ATTACK3_s192a.md`, BREAK 5)? The owner decided the number, 3 inside a run. Does counting across restarts ever allow more than that?

**Q5. No window ends without a word.** The rule for which log line settles a window is at `:1064-1133`. A later start deals with an open window at `:4014-4088`, and a run continued by hand at `:3919-3968`. Can a window with too few own survivors still be settled, or dropped, with no loop-back, halt or text, beyond the cases in `PACKAGE_B109_FINAL.md` section 5?

**Q6. The refused start and the take-over.** A start beside a living WATCHER is refused (`:3970-3990`); an approved request stays pending (`:4934-4962`, `:5015-5022`). `--take-over-window` (`:5193-5196`) is the only way to lift the block of a hung or idle process, and nothing checks that the process is really idle. Can any caller other than a person at the command line reach the take-over? Is there a caller of `run_pipeline` that mistakes a refused start for a finished run, besides `chapter_13_triggers.py:717-725`?

**Q7. The tests.** Twelve red attack tests are called out of date, including the two replaced ones above (`READY_s216a.md`, "Red attack tests"; reasons in `ATTACK5_s211a.md` section 6 and `ATTACK6_s220a.md` sections 4 and 5). Does any of the twelve still show a real fault? Does any changed gate now pass for a wrong build? Is it enough that the two named gates, and not the replacement test, prove the one-winner protection?

**Q8. Is the list of open items complete before the switch goes on?** The list is in "Open before the switch goes on" above. `PACKAGE_B109_FINAL.md` section 5 has it in full, in three tables: A (needed first, the list above), B (recorded open, 25 tests) and C (no valid red test). Is an item missing from all three tables? Does an item in B or C belong in A?

**Q9. The command's exit code.** On main, `watcher_agent.py --run-pipeline` and `--approve` ignore what `run_pipeline` returns. The package adds exit code 3 for a refused start (`:5465-5468`, `:5521-5526`). By reading, only the switched-on path can give that answer. With the switch off, absent or unusable, can the command end with a different exit code than on main? With the switch on, does any caller misread code 3?

**Q10. Anything else in the diff** that would give a wrong result on this system as it lands, with the switch off.

## Not asked

These are decided; see the Prior record for file and line.
- Whether WATCHER may open a search with nobody present.
- Whether B109 needs a cooldown: no, B129 only.
- Whether the halt after an ordinary stop stays, and who clears an escalation halt.
- Whether the count is the run's own survivors.
- Whether Step 5 should exit non-zero when every family fails. It should; it is built separately.
- The approver switch for retrains and reruns (row B129). Not in this package.
