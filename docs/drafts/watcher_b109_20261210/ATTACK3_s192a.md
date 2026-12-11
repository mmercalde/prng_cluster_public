# ATTACK 3 s192a on B109 fix round 2 (s189a) (2026-12-10, base 6601982)

## Prior record

**Searches run**
- `READY_s189a.md` and `ATTACK2_s187c.md` (this folder), read in full. `READY_s180c.md` and `ATTACK_s182a.md`: the exit-code lines only
- `/bin/grep -lE "B109|step1_loopback|loopback_run_passed|window_failed"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (covers the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`: only the to-do list (rows B94 `:290`, B109 `:305`, B129 `:325`; B94 and B109 read in part)
- `/bin/grep -rlE "B109|step1_loopback" docs/exchange`: `to_beta/X-R22-FINALFIT_R3_ALPHA_REPLY.md`, which names B109 only in its list of searches
- `/bin/grep -rnE "every family fails|all families fail" docs --include=*.md -l`: the to-do list and two other files, not read

| Item | Label | Record |
|---|---|---|
| WATCHER may open a search with nobody present | ALREADY RECORDED | `CLAUDE.md` section 1 rule 3; B129 |
| Step 5 exits 0 when every family fails; the owner wants a non-zero exit | ALREADY RECORDED | B94 Q4, answered 2026-12-07 19:44 |
| That exit 0 resets the loop-back count (BREAK 1) | NEW | |
| WATCHER dies before it judges a window on a complete search (BREAK 2) | ALREADY RECORDED (by reading), now run | `READY_s189a.md` Open 7 |
| An old failure is acted on after a pass by hand (BREAK 4) | ALREADY RECORDED (by reading), now run | Same, Open 8 |
| BREAKs 3 and 5 to 11 | NEW | |

**Not searched:** the host, ser8, the private repository. The other documents above were searched by keyword only.

## Verdict

**Not ready to go to Beta as a build that can be switched on.** One short fix round first.

- **Fix A's ledger transaction holds** under every kill, full disk and lock I tried.
- **Fix B holds for the case it was built for.** A stop caused by low disk is still silent (BREAK 3).
- **Fix C does not hold with today's Step 5.** When every model family fails, Step 5 exits 0, and WATCHER records that as a pass and resets the count (BREAK 1).
- **Switch off equals main 6601982** in all 40 cases.

## 1. The second attack's 13 failures

**3 of the 13 now pass. 10 still fail.**

| Tests | Now | Why |
|---|---|---|
| `test_cleared_stop_does_not_disarm_escalation`, `test_open_refusal_is_found_before_close`, `test_partial_run_does_not_reset_n` | Pass | Fixes B, A and C |
| `test_process_dies_in_gap_next_start_recovers` (2), `test_two_processes_one_winner` | Fail | The broken state they first create can no longer occur. My tests below cover the same ground |
| `test_log_lost_after_a_passed_run`, `test_old_record_duplicated_after_a_pass`, `test_two_watchers_loser_does_not_halt_winner` | Fail | Left out on purpose, listed in the round 2 report |
| `test_stop_in_gap_text_says_stopped`, `test_next_start_after_gap_same_command`, `..._daemon_route`, `test_restart_with_policy_window_trials` | Fail | Listed there as open |

**Two that were green are now red:**
- `test_two_processes_one_new_search` forces a wait inside the transaction, so both sides time out and are refused. No search is opened twice.
- `test_control_log_kept_after_a_passed_run` expects a run that ends at Step 3 to reset the count. The new rule says it does not.

**One is unstable:** a `test_fact_stop_after_last_check[sleep-...]` case went red once under load and passed 3 of 3 runs alone.

The file's total in the loaded lane is 77 passed, 13 failed, the same numbers as before by coincidence.

## 2. BREAKs

My file `attack3_s192a.py` has 52 tests: 34 passed, 18 failed. The 18 failures are the 11 BREAKs below. Line numbers are `agents/watcher_agent.py` unless another file is named.

| # | Break | Severity, switch on | Test |
|---|---|---|---|
| 1 | **Step 5 exits 0 when every family failed, and that resets N** | High | `test_all_families_failed_with_todays_exit_0_does_not_reset`, `test_stale_step5_output_does_not_reset` |
| 2 | **WATCHER dies before judging a window on a complete search: the next start stops without a halt or text** | High | `test_killed_before_judging_a_complete_search` (3) |
| 3 | **Low disk at a failing window: no halt, no text** | Medium | `test_low_disk_at_a_failing_window_is_not_silent` |
| 4 | An old failure note replaces a search that has since passed | Medium | `test_hand_pass_after_a_stop_ends_the_window`, `test_passing_runs_with_the_switch_off_end_the_window` |
| 5 | With health retries on, N never applies | Medium, not reachable as shipped | `test_health_retry_does_not_lift_the_limit` |
| 6 | A pass reached after a restart at a later step is not recorded | Medium | `test_restart_at_a_later_step_records_the_pass` |
| 7 | The note of a failing window can be lost | Low | `test_resume_survives_one_failed_lookup`, `test_window_note_after_a_torn_line`, `test_window_note_survives_an_unrelated_escalation` |
| 8 | The pass record does not say what passed, and can be written twice | Low | `test_pass_record_says_what_passed`, `test_pass_record_once_with_a_health_retry` |
| 9 | One failed log write turns a passing Step 5 into a halt | Low | `test_passing_step5_not_halted_by_one_failed_log_write` |
| 10 | "Nothing was closed or opened" can be false | Low | `test_failure_after_commit_is_reported_truthfully` |
| 11 | The ledger accepts replacing a search that is no longer current | Low | `test_replaces_refuses_a_search_that_is_not_current` |

**1. A failed Step 5 counts as a pass** (`:3817`).
- I ran this tree's real compare runner with every family's child stubbed to exit 1 and an earlier model file present. It returned 0 and left the earlier file in place (`meta_prediction_optimizer_anti_overfit.py:448`, `:464`).
- WATCHER's Step 5 check only looks for a valid file, so it recorded `loopback_run_passed`.
- With N = 2, three starts made 6 loop-backs (attempts 1, 2, 1, 2, 1, 2). No Step 5 had trained anything.
- The manifest ships `compare_models: true` (`agent_manifests/reinforcement.json:185`) and `step2_apply: null` (`:199`). With `step2_apply` on, the runner exits 1 instead and WATCHER halts.
- With no earlier model file, the file check should halt (by reading, not run).
- **Minimum fix:** count a pass only if this Step 5 wrote the model file, shown by its hash before and after. Exit code 3 (B94 Q4) is needed as well.

**2. Death before the window is judged.** Real SIGKILL straight after the failing child, at Steps 1, 3 and 5. State left:

| Item | State |
|---|---|
| Old search | `completed`, still the selected one |
| New search | None |
| Survivor generation | Published, `current` points to it |
| Decision log | Only the earlier steps' `proceed` lines; empty for Step 1. No `window_failed` |
| Next start | Prints `STEP1_SEARCH_CLEAN_STOP (search_complete)`. No child, no halt file, no text, no new log line |

Every later start does the same until a person opens a search. If the search is not complete, the next start should run its next seeds instead (by reading, not run).

**3. Low disk.** The stop check also covers free disk and memory (`agents/safety/kill_switch.py`, `check_all`). If free disk is under the limit when Step 5 exits 3, WATCHER logs `loopback_skipped_stop` and ends. With the switch off, the same case halts and sends the CRITICAL text. The window is kept for the next start, but nobody is told that one is needed.

**4. Old note.** After a stop during a failing Step 5, Step 5 was run by hand and passed. The next start still replaced the search, citing the old failure. The same happens if the switch is off for a full passing run and then on again. Nothing but an escalation or a new search ends a note.

**5. Health retries.** Step 5 exits 0, the pass is recorded, the health check rejects the model, and the retry exits 3. Six loop-backs ran with N = 2, each as attempt 1, and stopped only because my test data ran out. `max_retries` is 0 in the shipped policy; the code's default is 2 if the key is missing (`:3498`).

**6. Restart at Step 4.** Both loop-backs were used, and the third window passed Steps 1 to 3 before WATCHER was killed. Restarted at Step 4, it passed Step 5. The loop-back state exists only for runs that include Step 1 (`:3961`), so no pass was recorded and the next failing window halted. This errs on the safe side but stops an unattended WATCHER.

**7. Lost notes.** Three ways, each ending like BREAK 2 when the search is complete:
- The lookup at the next start fails once, for example on a lock (`:3762`).
- An earlier log line was cut short by a full disk, and the note is glued to it.
- An unrelated step escalates in between (`:1075`).

**8. Pass record.** On a normal Steps 1 to 6 run it is written once and its hash is correct (HOLDS). It carries only the search id and a count of 0: no step, run number or file hash. A health retry writes it twice.

**10. False text.** If the read-back after the commit fails (`utils/step1_search_ledger.py:830`), the escalation says nothing was closed or opened (`:1205`), but both happened. The state itself is correct.

**11. Stale replace.** If the old search was `completed`, its successor has also completed and the settings differ, `open_search` accepts the old one again (`utils/step1_search_ledger.py:781`). WATCHER checks the selection first, so this needs a narrow race.

## 3. What holds

**Fix A**

| Attack | Result |
|---|---|
| SIGKILL and SIGTERM before and after each of the 15 statements, real second process | Old search open alone, or new one open alone after the commit. 60 of 60. The next start continued with the right count |
| SIGTERM through WATCHER's own handler at each statement | One new search, no child, no halt; the next start runs it |
| Full disk injected at each statement; SQLite's own page limit at 12 sizes | All or nothing. WATCHER halts when it was refused |
| Another reader holds the ledger open | No effect |
| Another writer holds it for 3 s | Waits, then continues |
| Another writer holds it past the 30 s timeout | Nothing changes, WATCHER halts |
| Winner killed inside the transaction while a second WATCHER waits | The second one takes over |
| Two WATCHERs start on the same unfinished window | One new search, one child. The loser still writes the halt file (known) |

**Fix B.** Halt set at each of 10 points and cleared either at the next point or at the pause: 20 of 20 gave one loop-back, count 1, and no child while the file was there. WATCHER does loop back once the file is cleared, as on main, where a cleared halt lets the run go on. After SIGTERM it never continued. Someone who wants no loop-back at all must close the failed search, as the round 2 report says.

**Fix C**
- An operator search opened during a loop-back's Step 5 is left alone and starts its own count at 0.
- A restart by itself does not reset the count (the build's `g_restart_keeps_count`, re-run).

## 4. Switch off

All 40 cases equal main, and both controls behave. I ran the comparison against 6601982 itself. The known exception remains: one extra ERROR line when the policy file is not valid JSON.

## 5. Suites and mutation check

**Suites:** 20 files, side by side, each in its own clone with the work applied. 17 pass, including the build's 82 tests. The 3 red ones also fail on clean 6601982:

| Suite | Compared with clean main |
|---|---|
| `test_pwc_backup_stage3` | Failure lines identical |
| `test_seed_domain_cursor_amendment` | Failure lines identical |
| `test_s172_miner_seed_start` | `G-R5-ROUTES` red on both. `G-E2E` also went red on main, not with the work; the round 2 report puts that down to load |

The first attack file gives 61 passed and 6 failed, the same counts as before.

**Round 2's gates:** `g_cleared_stop_is_not_silent`, `g_killed_anywhere_next_start_continues`, `g_partial_run_keeps_count` and `g_stop_then_next_start_loops`. Each passes unmutated and goes red on all its own `watcher_agent.py` mutants (6 of 6).

**Twelve mutants of mine:** 4 red, 8 survive every gate. Of the survivors, these matter for the record:
- the loop-back record loses its `count_file`
- the refusal record loses its evidence and policy hash
- the ledger's close reason is replaced
- a resumed window is noted a second time
- the health-retry counter is not reset after a loop-back

The other three change only the wording of a reason, or are caught later by another refusal.

## 6. Still open for round 3, most important first

1. **Reset the count only on a Step 5 that trained something** (BREAK 1). Land exit code 3 (B94 Q4) before or with the switch.
2. **Two of the three triggers cannot fire today.** Step 5 never exits 3, and the Step 3 trigger cannot fire with the real Step 3 script (`ATTACK_s182a.md`, not re-checked). A Step 1 where no trial completes halts instead of looping.
3. **No silent end** (BREAKs 2, 3 and 7). Note that a window is being judged before Step 1 starts, and settle it at the next start. Send a text when a safety check, not a person, ends a failing window.
4. Two WATCHERs: the loser's halt file stops the winner.
5. A restart whose settings do not match the new search halts.
6. End an old note when that search later passes Step 5, and record passes from runs that start after Step 1 (BREAKs 4 and 6).
7. Record the pass after the health check, once, with step, run number and file hashes (BREAKs 5 and 8).
8. Hashes on passing counts and on Step 5 loop-backs; keep "passed" in the ledger too, so a lost log does not refuse a valid loop-back.
9. BREAKs 9, 10 and 11, and the text that still says "Next: new window search" after a stop.
10. Gates for the surviving mutants, `count_file` first.

Items 1 and 3 are what I would fix before Beta. The owner questions in `READY_s189a.md` are unchanged.

## Limits

- Child processes, fleet and dataset checks were stubbed, as in the build's tests. BREAK 1 used the real compare runner with stubbed family children, not real training.
- BREAKs 7, 9, 10 and 11 use injected failures. I did not measure how often they occur.
- The full-disk tests used SQLite's own limit and injected errors, not a full file system.
- No pipeline, rig, GPU job or relay was started, and no build code was changed. Nothing here measures hit rate.

## Files (sha256)

- `attack3_s192a.py` `8c9a6a2e8fc26099bc016cbb9e13dbc3a546bfdfd6931f430449a9d0fa304307`
- `mutcheck3_s192a.py` `8beda7588d63f480c953ffa2f5aaa44705ec7923fa93b19049b2922d100e94e2`
- Attacked, all equal to the round 2 report: `agents/watcher_agent.py` `ceb23c9ada3aa90ae11964b2a6a7e26c05cd54060d35462e3e50bcbc5557b2f8`, `utils/step1_search_ledger.py` `ccf50bd56aeacc4652ffc52407b1913b946158a892d397f5b089b37115f2d4b7`, `watcher_policies.json` `55925c6d3f38cd0ea9b3f9ba65da22bfd176f74983685ce3d37ddadeb803cc72`, `tests/test_watcher_b109_loopback.py` `75c83f5952af3c355ec3dd52f384c9f28cf690395e39243df60be7c66fe7e534`
- `logs/s192a/` (git-ignored): `attack3_3.log` `3b3a234baac493b5271bdad47b95492dea49779c273177e463d92a6ba1cc470a`, `mut3.log` `4cfa5ad913e1b6121d10cf8ec8a096fe35d82d158087b9638f6db9963d1f6b95`, `mut3_pick.log` `0d54f465ddf3c915d0d09e3dccd35dd4b7f32f4eca10b165266577789e352513`, `off.log` `b04eb6d16442c7114334c09605a70814f5385d3310a645b736b7d1120c83c28e`, `suites.txt` `c62aaabab540611aed0d244902944a14b034b39b072becd93a9f51d4b1a14649`, `suites/work_attack2_s187c.log` `c509ed134f3902cb67b729265c4d1ae822bcd5c9c3590b5b0a4c07a66511a07c`

Run: `python3 -m pytest -q -p no:cacheprovider docs/drafts/watcher_b109_20261210/attack3_s192a.py` (18 red expected on this build).
