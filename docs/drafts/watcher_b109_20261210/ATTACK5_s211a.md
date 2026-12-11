# ATTACK 5 s211a on B109 fix round 4 (s204a) (2026-12-10, base 3f1d274)

## Prior record

**Searches run**
- `READY_s204a.md`, `ATTACK4_s197a.md` and the s204a diff (this folder), read in full; `READY_s193a.md` in part; the other READY and ATTACK files by keyword
- `grep -rnE "B109|step1_loopback" -l` over `docs/PROPOSAL_*`, `docs/TB_RULING*` (covers the requests), `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/PROJECT_FILE_CATALOG.md`, `docs/exchange`: only three exchange files, two on B94 (read by keyword) and `to_beta/X-R22-FINALFIT_R3_ALPHA_REPLY.md` (not read)
- `docs/TODO_CONSOLIDATED.md`, rows B109 `:317` and B129 `:337`
- Main tree `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, and every `OWNER_RULING_*` by the words B109 and cooldown
- `PLAN_s191a.md` (work folder `20261210-092354-s191a`), the sections on limits, the switch and the owner questions

| Item | Label | Record |
|---|---|---|
| Fix round 4 before Beta | ALREADY RECORDED | Ruling file `:139` |
| Two WATCHERs starting in the same moment | ALREADY RECORDED | `READY_s204a.md`, Limits 1 |
| The losing WATCHER's halt file stops the winner (BREAK 3) | ALREADY RECORDED; that fix 2 does not cover it is NEW | `attack2_s187c.py`, `test_two_watchers_loser_does_not_halt_winner` |
| A run that did nothing is archived as completed (BREAK 4) | Cause ALREADY RECORDED (`run_pipeline` returns nothing); that a refused start does it is NEW | `PLAN_s191a.md:238` |
| Idle daemon blocks other starts | ALREADY RECORDED; measured here | `READY_s204a.md`, operator point 2 |
| One extra ERROR line if the policy file is unusable | ALREADY RECORDED | `READY_s189a.md:125` |
| BREAKs 1, 2, 5 and 6 | NEW | |

**Not searched:** the host, ser8, the private repository.

## Verdict

**Ready for Beta as a build that lands with the switch off. Not ready to be switched on.**

- No red test matters with the switch off, so there is no class (b) blocker.
- The five round-4 fixes hold for the cases they were built for.
- I still found two ways to lose a window without a word in normal use (BREAKs 1 and 2). Both are older than round 4.
- **If Beta should read this code only once, fix BREAKs 1 and 2 first.** Both look small.

Nothing here measures hit rate.

## 1. Applied work

The patch applied cleanly to 3f1d274. `agents/watcher_agent.py`, the ledger and the policy file are the same in da96766 and 3f1d274. Every sha256 in `READY_s204a.md` matches, logs included.

## 2. BREAKs (all with the switch on)

Line numbers are `agents/watcher_agent.py`. Tests are in `attack5_s211a.py`.

| # | Break | Severity | Red on round 3 too? |
|---|---|---|---|
| 1 | **A run continued by hand settles a window that had too few survivors** | Medium | Yes |
| 2 | **A halt for another reason settles the window, if the same process runs twice** | Medium, daemon only | Yes |
| 3 | A second start during the loop-back itself is not refused, and the loser's halt file stops the winner | Low to medium | Yes |
| 4 | A refused start uses up the approved request | Low to medium | The refusal is new |
| 5 | A hand run that starts in the same moment as a Step 1 start can cover its window | Low, a race of milliseconds | Yes |
| 6 | The text of fix 5 can be wrong | Low | The text is new |

**1. Hand run (6 red tests).**
1. Step 1 publishes 0 own survivors. WATCHER is killed before it judges that.
2. A run starts at Step 2, 3 or 5. It takes the window over (`:3852-3866`) without looking at the survivor count.
3. It passes Step 5 on the cumulative file. Its `proceed` settles the window.
4. The next start from Step 1 says nothing. If the search is complete, nothing runs at all.

- Without the hand run, that start loops back correctly.
- With the switch **off** for the hand run, it also loops back correctly. So here the switch makes it worse.
- The kill need not hit a short gap. By reading, Step 1 runs in its own session (`:3698`), so it can finish after WATCHER was killed at any time during it.
- The approval route uses the same entry (`run_pipeline(min, max)`, `:4817`), so no person is needed.
- **Minimum fix:** before the take-over, count the window's own survivors as `_loopback_judge_started` does. If there are too few, do not take it over.

**2. Halt for another reason (2 red tests).** Run 1 is stopped in Step 3. Run 2 in the same process starts at Step 6 and halts because Step 6 failed.
- `halt_written` names the process, but not the search or the run (`:2237-2242`), so it settles run 1's window (`:1089`). The person is told only about Step 6.
- Today one process runs twice only as a daemon in test mode with auto-approve. Both settings are false in the shipped file. It matters for B129.
- **Minimum fix:** write the search id into `halt_written` and let only a run that has this window settle it.

**3. Second start during a loop-back (1 red test).**
- After A notes `window_failed`, the note has no `end_step`, and the check for a living WATCHER is skipped (`:3921`).
- B then replaces the search. A is refused by the ledger, halts and writes the halt file. B's run stops at its next check, or at its end a halt file is left.
- The gap is the time for freezing the dataset, git and the ledger lock (up to 30 s). The limit holds: one new search.

**4. Refused start (1 red test).** `run_pipeline` returns the refusal, but no caller reads it.
- The poll archives the request as `completed_by_watcher`, although no step ran.
- By reading, `--approve` does the same (`completed_by_cli`), `chapter_13_triggers.py:717-725` starts its cooldown and logs success, and the command line exits 0.
- On main, a start stopped by the halt file is treated the same way. The refusal adds a second way into it.

**5. Race.** The hand run reads the dead note. Before it writes its own, another start notes a new window. The hand run's note then covers that one. I forced the order.

**6. Wrong text.** Any system error ends in "WATCHER cannot write its files", for example a closed terminal (`BrokenPipeError`). The same halt file then stops every other WATCHER. That fix 5 catches all such errors is recorded (`READY_s204a.md`, Limits 6).

## 3. What holds

| Attack | Result |
|---|---|
| Live WATCHER hung, suspended or idle; hand runs at Steps 2, 3, 4 and 5 | Never taken over. Judged once that process is gone |
| Two hand runs take the same dead window | **Both can take it.** The last note counts. Here the last one passed, the other was killed, and that was correct |
| Hand run killed in Step 3, 4 or 5 after the take-over | The next start halts with a text |
| Disk full from one line on, at each of 8 kinds of line | 8 of 8: halt file, CRITICAL text, and the next start deals with the window. Never more than N loop-backs |
| Same, in a run that starts at Step 2 | Halt and text |
| A daemon that finished normally | Blocks nobody |
| Low disk in a daemon, then the person starts from Step 1 | Loops back, not refused |
| Attack 4's test on a really full file system | Green |
| An error other than `OSError` (`ValueError`, `MemoryError`) | Nothing at that moment except the traceback; the next start halts with a text |

**What a full disk leaves behind**
- **The decision log** ends in a cut line. The next line starts on a new one.
- **The halt file** may be empty (0 bytes). It still stops every start. The reason is then only in the text.
- **`watcher_history.json`** is empty, because it is opened for writing first (`agents/history/analysis_history.py:363`). The next start replaces it. Same on main.
- **No `halt_written` line,** so the window stays open and is dealt with later. That is right.

## 4. The idle daemon, measured

I ran a real `run_daemon` in its own process, with a poll of about 0.02 s instead of 30 s.

| Question | Answer |
|---|---|
| Who is blocked? | Every start from Step 1 on the same search, by any route |
| Who is not? | Starts at Step 2 or later, starts with the switch off, and any start after the operator opened a new search |
| How long? | No time limit exists. 49 of 49 starts were refused in 20 s |
| Does a pass by hand end it? | **No.** Steps 2 to 5 ran and passed, and Step 1 was still refused. Once the daemon ended, the next start halted once for that window |
| What ends it? | The daemon ends (SIGTERM, as `--stop` sends), or it runs again itself |
| Can it be forever? | Yes, if nobody acts. By reading, a process stuck in the kernel cannot be ended at all and blocks until a reboot |
| When can it happen today? | Only with test mode and auto-approve on |

**The text** (one for each start, with no limit on repeats):

> [WATCHER][START REFUSED][ACTION REQUIRED] … WATCHER process 1951328 is still running and has the window of Step 1 search s1s-6e248b790ffb. It is working on it, or it hangs, or it is idle after a stopped run. Changed: nothing: no step was started, no search closed or opened, no halt file written. Next: none if process 1951328 is working. If it hangs or is idle, end it and start again: the window is then judged

The text is clear and correct. For unattended running, a program that retries would send a text each time. An idle daemon could judge its own unfinished window, or give it up, when its run stops.

## 5. Switch off equals main

- **The 40 cases:** 40 of 40, and both controls behave.
- **My own:** 17 new situations under 3 policy files, 51 of 51 equal. They include a full log, history and halt file, low disk, SIGTERM, a Step 2 crash, retries, a cut log line, B109 notes already in the log, starts at Steps 0, 3 and 5, and two runs in one process.
- I compared child commands, log, texts, halt file, ledger row counts, files, console and log output, and errors.
- **The ledger alone:** the same calls give the same results. Only the refusal text for an unknown reason differs: it lists the new reason.
- **The one known difference:** an unusable policy file adds one ERROR line.

## 6. Red tests, counted and sorted

**All counts are confirmed:** 6, 12, 10 and 12 red, with the same test names as in s204a's logs. The build's own file passes 156 of 156, the replacements 2 of 2.

**(a)** matters only with the switch on and is recorded as open. **(b)** matters with the switch off. **(c)** is wrong or superseded.

| File | (a) | (b) | (c) |
|---|---|---|---|
| Attack 1 (6) | 5: `step3_overlapping_old_rows`, `stale_step3_file`, `pass_decision_records_hashes`, `step5_record_names_evidence`, `step1_nonzero_no_survivor` | 0 | 1: `unparseable_policy_same_as_main` |
| Attack 2 (12) | 5: `stop_in_gap_text`, `next_start_after_gap` (2), `restart_with_policy_window_trials`, `two_watchers_loser` | 0 | 7: `process_dies_in_gap` (2), `log_lost`, `control_log_kept`, `old_record_duplicated`, `two_processes` (2) |
| Attack 3 (10) | 9: the tests of BREAKs 4, 5, 6, 8, 9, 10 and 11 | 0 | 1: `all_families_failed_with_todays_exit_0` |
| Attack 4 (12) | 10: the tests of BREAKs 7, 8 and 9 | 0 | 2: the two tests of section 7 |
| **Total (40)** | **29** | **0** | **11** |

Why the (c) tests are out of date:
- **`unparseable_policy`** is the only one that runs without the switch on. It asks for identical logs, but the build is meant to report a bad policy file. Nothing else differs (section 5). I do not count it as (b). A stricter reader could, and then it needs a yes from the lead.
- **`process_dies_in_gap`** needs a search that is closed with none opened. That is one transaction now.
- **`log_lost`, `control_log_kept`, `old_record_duplicated`** end at Step 3, but only Step 5 counts as a pass now. Even their own control is red.
- **`two_processes`** hooks into the old two-step replacement. The build's own two-process test is green.
- **`all_families_failed`** requires a start that now halts earlier.

**The 19 other suites:** 16 pass, 3 are red (`test_pwc_backup_stage3`, `test_seed_domain_cursor_amendment`, `test_s172_miner_seed_start`). On clean main the same 3 are red with the same failure lines, so this build does not cause them. One of them contains a gate that compares `watcher_agent.py` with an old version (`G-WATCHER-FLEET`). It is already red on main, so it says nothing about this diff.

## 7. The two replacement tests

**`test_second_watcher_is_refused_and_the_first_ones_pass_stands`: fair, accept it.**
- The old test needs B to run Step 1 beside A. Fix 2 forbids that on purpose.
- The old hazard (A's pass settles B's window) is still tested, but in the gate `g_note_settled_only_by_its_writer`. Both tests are needed together.

**`test_passed_by_hand_with_switch_off_halts_once`: an honest record of a new cost, but not a test of the same hazard.**
- The old test asked for no needless halt. The new one asserts the opposite. This is a changed behaviour, and the lead should accept it as such.
- I think the behaviour is right: one extra halt with a text is the safe side. The builder's reason is also right. My test `test_fact_hand_run_with_switch_off_does_not_lose_the_window` shows it, and neither replacement covers it.
- Suggestion: name it `test_fact_…` and keep the old one as superseded.

## 8. Where the record puts N = 3 and the cooldown

I report this and decide nothing.

| Place | What it says |
|---|---|
| `PLAN_s191a.md:133`, `:178` | B109's loop-back limit N = 3 (`step1_loopback.max_loopbacks`). **No cooldown is named for B109** |
| `PLAN_s191a.md:189-204` | B129's block `trigger_approver` has its own `max_self_runs_in_a_row: 3`, "a placeholder, the same number as B109" |
| `PLAN_s191a.md:123`, `:242` | The cooldown of 3 graded draws already exists at `watcher_policies.json:45`, but never starts on WATCHER's route. Repairing it is listed among what must land **with the B129 switch** |
| `PLAN_s191a.md:351-354` | Question 3 defines N as "self-started retrains in a row without a counted hit". Question 4 asks for "N and the cooldown" |
| Ruling file `:38-43` | Answer 3 uses the same N. Answer 4: "N = 3 and a cooldown of 3 graded draws to start. Both in the settings file." |
| Ruling file `:56`, `:96` | "retrain moves to watcher … with the cooldown and the cap"; refused retrains "count toward N = 3" |
| Ruling file `:34` | B109 "lands with its limits working". The limits are not listed |

- **What the record says:** the owner's answer of 10:00 is about the B129 approver. The plan has two separate settings that are both 3.
- **What it does not say:** whether a loop-back must also wait 3 graded draws. No line asks for it or rules it out.
- **This build:** N = 3, no cooldown. `READY_s204a.md` calls it "the owner's N = 3". By the record, the owner's number was given for retrains.

## 9. My mutants

15 mutants, none from the builder's list, each run against all 56 gates: **10 red, 5 survive.**

| Survivor | Meaning |
|---|---|
| Full disk in a run that starts after Step 1 is silent | **No gate.** My test covers it and the code is right |
| The switch does nothing inside a daemon | **No gate** runs a real daemon. My section 4 tests do |
| A pass of another search settles this window | No gate. Needs one process with two searches |
| WATCHER takes over its own note too | Harmless: one extra line |
| A refusal without a writer is accepted | Harmless: refusals always name their writer |

## 10. Still open before the switch is turned on

1. BREAKs 1 and 2.
2. BREAKs 3 and 4: needed before WATCHER starts runs by itself (B129).
3. Step 5's exit code 3 (B94 Q4), and earlier breaks 4, 5 and 6, as `READY_s204a.md` says.
4. Gates for the first three survivors.
5. The idle daemon: decide whether it should settle its own window when its run stops.

BREAKs 5 and 6 can wait.

## Limits of this attack

- Child processes, fleet, dataset checks and Telegram were stubbed. The killed, hung, suspended and idle WATCHERs were real processes.
- BREAKs 1, 3 and 5 use a kill or a forced order. I did not measure how often any break occurs.
- No pipeline, GPU, rig or relay was used. Nothing was committed, and no build code was changed.

## Files (sha256)

| File | sha256 |
|---|---|
| `attack5_s211a.py` | `0101571104fe5c5ac5ec2cad5bc79eb9a3663c981f14ea6fe0c7122615a0fd7b` |
| `mutcheck5_s211a.py` | `ad74e1cf18e95c6d8f5ff0928d43d59ac1c094a79c759d38c238b41fead97f40` |
| `agents/watcher_agent.py` (attacked, unchanged) | `354f920d7d8cb3f9e1e84869682397cb86734afed4b8b7492310b97b9c74f77c` |
| `utils/step1_search_ledger.py` (attacked, unchanged) | `ccf50bd56aeacc4652ffc52407b1913b946158a892d397f5b089b37115f2d4b7` |
| `watcher_policies.json` (attacked, unchanged) | `55925c6d3f38cd0ea9b3f9ba65da22bfd176f74983685ce3d37ddadeb803cc72` |
| `tests/test_watcher_b109_loopback.py` (attacked, unchanged) | `4e342a3a6145e42f36c35219cfa0da4f6e03c147b459c8ad106389cf10f25738` |
| `PLAN_s191a.md` (read) | `22c32939f8c4792f2c952d4933d3907689d8000ea9f41a82e8d93814d0c91b99` |
| `logs/s211a/a5_final.log` (git-ignored, as all logs) | `0a754a192ebd89453632da82676da4923728ef7f6e44982ebb65c7c7863d757e` |
| `logs/s211a/a5_round3.log` | `d28743d4abdbbe71255807251e029de04cfaf063361124ffa085deafb1045a8a` |
| `logs/s211a/mutants.log` | `863725a90caba252dd6dffaa133ae58a3eea11b742ae8386fd41233520eee6d1` |
| `logs/s211a/suites.txt` | `c270d61b27a7dfbaa0fca52966a4147430e41c8161a0ea81bf65c894876aa2bc` |
| `logs/s211a/a4_tmpfs.log` | `ebf800ced0b015f939ec4c679c685914c9d9160c6af1ca03ef470f21b544ed02` |

## How to run

- `python3 -m pytest -q -p no:cacheprovider docs/drafts/watcher_b109_20261210/attack5_s211a.py`. Expected: 12 failed, 80 passed. The 12 are the BREAKs of section 2 (6, 2, 1, 1, 1 and 1 tests).
- `ATTACK5_SRC=<round 3's watcher_agent.py>` runs the same tests on that source.
- `mutcheck5_s211a.py` with `-s` prints one `OWN` line per mutant.
