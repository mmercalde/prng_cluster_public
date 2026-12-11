# READY s189a: B109 loop-back, fix round 2 (2026-12-10, base 2ca1340)

## Prior record

**Searches run**
- `ATTACK2_s187c.md`, `attack2_s187c.py`, `READY_s184b.md` (this folder)
- `grep -E '^\| (B109|B129) ' docs/TODO_CONSOLIDATED.md`
- `grep -nE "B109|loop-back|loopback"` in `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/PROJECT_FILE_CATALOG.md`: no hit on this subject
- `/bin/grep -rlE "B109|step1_loopback|watcher_loopback"` over `docs/TB_RULING_*` (covers the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/exchange`: one file, `docs/exchange/to_beta/X-R22-FINALFIT_R3_ALPHA_REPLY.md`, where only the matching line was read
- `grep -nE "one transaction|supersede" docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md` (`:174`)

| Item | Label | Record |
|---|---|---|
| WATCHER may open a Step 1 search with nobody present | ALREADY RECORDED | `CLAUDE.md` section 1 rule 3; row B129 |
| Fix A, the gap between close and open | ALREADY RECORDED | `ATTACK2_s187c.md` BREAKs 2 and 3 |
| Fix B, WATCHER stops escalating | ALREADY RECORDED | same, BREAK 1 |
| Fix C, the count resets too easily | ALREADY RECORDED | same, BREAK 4 and question 1 |
| A full run of Steps 1 to 6 never counted as a pass | NEW | found while fixing C, see below |

**Not searched:** the host, ser8, the private repository. The other documents above were searched by keyword only.

## State

The three fixes are built and tested. The switch `step1_loopback.mode` stays **off**. Nothing was committed, pushed or launched, and no GPU, rig or relay was used.

## Fix A: one ledger transaction

- The ledger already had what was needed: `open_search` runs inside `BEGIN IMMEDIATE`, and `_append_event` can write inside a caller's transaction (`conn=`).
- `open_search` now takes `replaces` (`utils/step1_search_ledger.py:778-787`). It closes the old search and opens the new one in that same transaction. `close_search` gained the same optional `conn`.
- It refuses if the old search is no longer the current one. When two WATCHERs race, one wins and the other is refused.

**What the next start does.** When a window fails, WATCHER first writes a hashed `window_failed` line to the decision log.

| State found | Next start |
|---|---|
| Old search open or complete, window failed, nothing new | Does the loop-back first. The failed search is not run again. Escalates if N is used |
| Old closed, new open, with or without its log record | Runs the new search. The count is right in both cases |
| The failed window could not be counted before the stop | Escalates and says so |

A real SIGKILL at five points in a second process gave only these states.

**Operator note:** after a stop during a failing window, the next start opens a new search without pins, even if the command carries pins. To prevent that, close the failed search first.

## Fix B: never silent

- The flag that disabled escalation is gone.
- After a recorded stop, WATCHER goes back to the top of its loop, where main's own check ends the run. If the stop was cleared meanwhile, the loop-back is taken up again.
- **Changed with the switch on:** if a stop lands while Step 5 fails for every model family, WATCHER records the stop and writes no halt of its own.

## Fix C: the count

> The count belongs to the chain of searches opened by loop-backs, and only a search opened by the operator, or a window that passed Step 5, starts a new count.

- The rule is stated in the code at `agents/watcher_agent.py:1030`.
- I read "a passing window" as one that passed Step 5, the last step that can send a run back. A run that ends at Step 1 or 3 does not reset the count, and neither does a Step 5 skipped as fresh.
- **NEW defect, fixed here:** after round 1 a full run of Steps 1 to 6 was never recorded as a pass, because the loop ends differently after Step 6. WATCHER would have used N loop-backs in total and then halted at every failing window. The pass is now recorded when Step 5 passes.

## Changed lines

**`agents/watcher_agent.py`, applied by the owner by hand.** `watcher_agent_s189a.diff` in this folder is the complete change against main (2ca1340) and replaces the s184b diff. It adds 393 lines and replaces 2.

| Lines (new file) | Content | Changed this round |
|---|---|---|
| 988-1212 | settings, count, unfinished window, replacing the search | 1028-1031, 1062-1086, 1174-1176, 1190, 1202-1206 |
| 1487 | `__init__` | no |
| 2840 | `run_step` remembers the search | no |
| 3739-3879 | trigger and loop-back | 3751-3785, 3810-3823, 3843-3862 |
| 3959-3963 | `run_pipeline` reads the switch | 3962 |
| 3991-4001 | before Step 1 | 3999-4001: main's two lines for running the step, replaced |
| 4043-4051 | the hook | 4046 |

Round 1's record at the end of the run is removed.

- **`utils/step1_search_ledger.py`:** 69, 735-744, 778-787, 832-843.
- **`watcher_policies.json`:** as in round 1, with the description text updated to the new rule.

## Tests

**Tests first.** I wrote 8 gates that were red on round 1's code (`logs/s189a/red_first.log`). With the fixes, the build's test file passes 82 of 82. Every gate has at least one mutant, and every mutant goes red. It also holds ten forced races between two processes, with one winner each time.

**Switch off equals main:** all 40 comparison cases pass, and both controls behave. The script compares against dcbd478, whose three changed files are identical in 2ca1340.

**First attack file:** 61 passed, 6 failed, the same six as before.

**Second attack file:** 78 passed, 12 failed (was 77 and 13).

| Red tests | Why |
|---|---|
| `test_two_processes_one_new_search`, `test_two_processes_one_winner` | They hold both processes inside the close, which one transaction makes impossible. My ten races replace them |
| `test_process_dies_in_gap_next_start_recovers` (2) | They first require the broken state (old closed, nothing open), which no longer occurs. The SIGKILL gate replaces them |
| `test_control_log_kept_after_a_passed_run` | **Was green.** It expects a run that ends at Step 3 to reset the count. The same case through Step 5 is green in my file |
| `test_log_lost_after_a_passed_run`, `test_old_record_duplicated_after_a_pass` | Left out by the brief (BREAK 5). Both also end at Step 3 |
| `test_two_watchers_loser_does_not_halt_winner` | Left out by the brief (BREAK 6) |
| `test_stop_in_gap_text_says_stopped` | Open (BREAK 7) |
| `test_next_start_after_gap_same_command`, `..._daemon_route`, `test_restart_with_policy_window_trials` | Open (BREAK 8): WATCHER halts and names the mismatch |

A 13th, `test_fact_stop_after_last_check[sleep-halt_file]`, is sometimes red: twice in the loaded lanes and once in five runs alone. Its hook on `time.sleep` can also fire while Python waits for `git`, so the stop lands earlier than the test means. WATCHER then leaves the old search open, which is correct.

**Named suites:** 20 files side by side, each in its own clone. 17 pass. The 3 red ones are red at the same gates on clean main, and I did not touch them:

| Suite | Compared with clean main |
|---|---|
| `test_pwc_backup_stage3` | same failure lines |
| `test_seed_domain_cursor_amendment` | same failure lines |
| `test_s172_miner_seed_start` | `G-R5-ROUTES` red on both |

- In `test_s172_miner_seed_start`, `G-E2E` also went red under load: 3 of 3 runs with this work and 1 of 2 on main, both red when run at the same time. Both of those logs show the test's 300 s serve timeout. Run alone on the final code it passes (274 s), leaving only `G-R5-ROUTES`, as on main.

**Limits:** child processes, fleet checks and dataset checks are stubbed. Nothing here measures hit rate.

## Open, not changed

**Left out by the brief**, with the attack's evidence:
1. The Step 3 trigger cannot fire with the real Step 3 script, and its count charges earlier runs' rows (`test_b_step3_overlapping_old_rows_not_charged`, `test_b_stale_step3_file_not_counted`).
2. No hashes on passing counts or on Step 5 loop-backs (`test_b_pass_decision_records_hashes`, `test_b_step5_record_names_evidence`).
3. A Step 1 where no trial completes halts instead of looping (`test_step1_nonzero_no_survivor_run_loops`).
4. If the log is lost after a passed run, a valid loop-back is refused (BREAK 5).
5. Two WATCHERs: the loser still writes the halt file, which stops the winner (BREAK 6). The double launch in that break is closed by Fix A.

**Also open:**

6. BREAKs 7 and 8: the text after a stop still says "Next: new window search", and a restart with other settings than the new search halts.
7. If WATCHER dies after Step 1 ends but before it judges the window, no `window_failed` line exists. The next start runs the search's next seeds. If the search was already complete, it stops cleanly without a word. By reading, not run.
8. A failed window recorded before a stop is still acted on, even if a person then runs Step 5 by hand and it passes. By reading, not run.
9. If `watcher_policies.json` is not valid JSON, one extra ERROR line appears compared with main.

## Questions for the owner

The attack's two, quoted:

1. "Should a run that covers only Step 1 reset the count? I suggest resetting only when a run reaches at least the step that failed."
   The brief settles the first part: it does not reset. I built the stricter rule (Step 5 must pass), because otherwise failures at Step 1 followed by a short run could give more than N loop-backs with no Step 5 ever passing. The cost is that people who only run Steps 1 to 3 never reset the count.
2. "If the log and the ledger disagree, which wins? Today the log does. Taking the higher number is safer, but it needs round 2 item 8 first, or BREAK 5 gets worse."
   Not changed: the log still wins.

Still open from round 1: what N should be (3 is a placeholder), and whether the 07:47 ruling also replaces the walk-forward baseline condition.

## Files (sha256)

- `agents/watcher_agent.py` `ceb23c9ada3aa90ae11964b2a6a7e26c05cd54060d35462e3e50bcbc5557b2f8`
- `utils/step1_search_ledger.py` `ccf50bd56aeacc4652ffc52407b1913b946158a892d397f5b089b37115f2d4b7`
- `watcher_policies.json` `55925c6d3f38cd0ea9b3f9ba65da22bfd176f74983685ce3d37ddadeb803cc72`
- `tests/test_watcher_b109_loopback.py` `75c83f5952af3c355ec3dd52f384c9f28cf690395e39243df60be7c66fe7e534`
- `watcher_agent_s189a.diff` `c4cff39ac4d53c65d15b7b8cd7bb589fefb4b1370a3ddda002189fc3fa2410ca`
- `logs/s189a/` (git-ignored): `red_first.log` `38ebe6b6999dd9223fe2fa3c774db6b402aeecd913833d501b1ea088fd7eefda`, `suites.txt` `7189b5925032f18ae143a5332d5593912a5d3cdf19a642ffcaa559b80bcdd757`, `suites/work_attack2_s187c.log` `fde329376960ca71ac650064a9dd209f3f743f59b280a549dc503086ba9695a4`, `suites/work_attack_s182a.log` `20fc6d73b4adfcb0b325344ee9d2d488182ed6d4ec67e1d117a42ad2b49d04df`; earlier lanes in `round1/`
