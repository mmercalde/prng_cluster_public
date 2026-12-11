# READY s193a: B109 loop-back, fix round 3 (2026-12-10, base 1d6e2f1)

## Prior record

**Searches run**
- `ATTACK3_s192a.md` and `attack3_s192a.py`, `READY_s189a.md` from "State" to the end (this folder)
- `grep -n 'B109\|B129' docs/TODO_CONSOLIDATED.md`: rows B94 `:292`, B109 `:307`, B129 `:327`, read in part
- `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:30-52` (main tree)
- `/bin/grep -lE "B109|step1_loopback|window_started|loopback_run_passed"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (covers the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`: only the to-do list
- `/bin/grep -rlE "B109|step1_loopback" docs/exchange`: one file, `to_beta/X-R22-FINALFIT_R3_ALPHA_REPLY.md`, not read

| Item | Label | Record |
|---|---|---|
| WATCHER may open a Step 1 search with nobody present, once B109 lands with its limits working | ALREADY RECORDED | `CLAUDE.md` section 1 rule 3; ruling file, 09:54 |
| A person clears an escalation halt | ALREADY RECORDED | ruling file, 10:00, answer 6 |
| Step 5 exits 0 when every family fails | ALREADY RECORDED | row B94, Q4 |
| Fix 1, a failed Step 5 resets the count | ALREADY RECORDED | `ATTACK3_s192a.md` BREAK 1 |
| Fix 2, silent ends | ALREADY RECORDED | same, BREAKs 2, 3 and 7 |
| A start while another WATCHER runs the same window must not judge that window | NEW | created by fix 2 itself, closed here |
| After an ordinary stop in mid-run, the next start from Step 1 halts once | NEW | see "What changes for the operator" |

**Not searched:** the host, ser8, the private repository. The other documents above were searched by keyword only.

## State

Both fixes are built and tested. The switch `step1_loopback.mode` stays **off**. Nothing was committed, pushed or launched. No GPU, rig or relay was used.

## Fix 1: a real pass

- Just before Step 5, WATCHER hashes the files named `best_model*` in Step 5's model folder. After Step 5 it hashes them again.
- The window counts as passed only if **two** files have a new sha256: the sidecar, and the model file the sidecar names.
- Both are needed. A family that fails can leave a changed model file behind while the earlier sidecar is put back.
- The pass record `loopback_run_passed` now holds both files with their hashes before and after.
- If they did not change, or the model is missing, WATCHER writes `loopback_pass_not_counted` with the same hashes. The count stays as it was.
- The test uses the real compare runner with stubbed families. All families fail: exit 0, no pass, 2 loop-backs with N = 2. One family trains: a pass.

**Still depends on B94**
- Until Step 5 exits with code 3, a Step 5 where every family failed does **not** trigger a loop-back. WATCHER still goes on to Step 6 with the earlier model, as on main.
- Nobody gets a text about it. If the search is then complete, the next start stops cleanly.
- So B94's exit code must land before, or together with, switching this on.

## Fix 2: no silent end

**(a) WATCHER dies before it judges a window.** Before Step 1 starts, WATCHER writes a hashed `window_started` line. The line is settled when that run's last judged step proceeds, or when WATCHER escalates. If it is not settled, the next start from Step 1 does this:

| What is found | What WATCHER does |
|---|---|
| Step 1 published, too few own survivors | Loops back, with the count right |
| Step 1 published, enough own survivors | Halts with a text: the later steps have no recorded result, judge it with `--start-step 2` |
| Step 1 published, cannot be counted | Halts with a text |
| Nothing published, search open | Runs Step 1 again |
| Nothing published, search complete | Halts with a text |
| The WATCHER that wrote the line is still running | Leaves the window alone, as before this round |

- Tested with a real SIGKILL after the child of Steps 1, 3 and 5, with the search open and complete.
- If the search lookup or the note itself fails, WATCHER halts with a text and the window is kept.

**(b) Low disk or memory at a failing window.** WATCHER records the stop, writes the halt file and sends the CRITICAL text, as with the switch off. The search stays. After the halt is cleared, the next start loops back. A halt file or shutdown request from a person is only recorded, as before.

**BREAK 7's three lost notes**

| Case | Now |
|---|---|
| One failed lookup | Closed by the same code |
| An earlier torn log line | Closed, because the first note takes the damage. Open: if the torn line is directly before the `window_started` line **and** WATCHER is killed before it notes a failure, the window is still lost |
| An unrelated escalation | Closed. This needed one extra condition: a failed window now ends only with its own refusal |

The attack's three tests are green, and `g_window_outlives_other_escalations` and `g_torn_line_keeps_the_window` cover them.

## What changes for the operator (switch on only)

1. **An ordinary stop now costs one halt.** If a run is stopped or killed between Step 2 and Step 5 and then started again from Step 1, WATCHER halts once and says the window was not judged. Continuing at the step where it stopped avoids this, provided that run reaches Step 5. Before this round, WATCHER silently went on to the next seeds.
2. After a low-disk halt, the standard text suggests the failed step. The reason line adds that the next start from Step 1 takes the window up.

**For the lead to decide:** instead of halting in case 1, WATCHER could continue at Step 2 by itself. That suits unattended running better. It needs more code, because half-written files of Steps 2 to 5 must be ruled out. I built the halt because the brief allows it and it is smaller.

## Changed lines

**`agents/watcher_agent.py`, applied by the owner by hand.** `watcher_agent_s193a.diff` in this folder is the complete change against main (1d6e2f1) and replaces the s189a diff. It adds 498 lines and replaces 2. Applied to a clean copy, it gives this tree's file exactly.

| Lines (new file) | Content | Changed this round |
|---|---|---|
| 988-1262 | settings, count, unsettled window, model hashes, replacing the search | 1003-1004, 1065-1136 |
| 1537 | `__init__` | no |
| 2890 | `run_step` remembers the search | no |
| 3789-3980 | stop reasons, next start, trigger, loop-back | 3792-3866, 3910-3918, 3936-3958 |
| 4060-4065 | `run_pipeline` reads the switch | 4064-4065 |
| 4093-4106 | before Steps 1 and 5 | 4101-4104 |
| 4148-4156 | the hook | no |

- `utils/step1_search_ledger.py` and `watcher_policies.json`: unchanged this round, same sha256 as s189a.
- `tests/test_watcher_b109_loopback.py`: 13 new gates. The test rig now writes a model file as a real Step 5 does. `g_edited_window_not_used` now expects the window to be judged again from the files. The clearing hook of `g_cleared_stop_is_not_silent` was made stable: it went red once here under load, before the change.

## Tests

- **Tests first:** 10 gates were red on round 2's code (`red_first.log`). One of them, `g_judged_window_is_not_settled_again`, was red only because of a mistake in the test rig, now corrected; it guards the new code. The rest were written with or after the fix and are shown to work by their mutants.
- **Build's test file:** 119 of 119, with 44 gates, 67 WATCHER mutants and 3 ledger mutants. Every gate has at least one mutant and every mutant goes red.
- **Switch off equals main:** all 40 cases pass against 1d6e2f1, and both controls behave. The three changed files are identical in 6601982 and 1d6e2f1 by sha256.

**Third attack: 10 red, was 18.** These 8 are green now: the stale Step 5 file, the three kills before judging, the failed lookup, the torn line, the unrelated escalation and the low disk.

| Still red | Why |
|---|---|
| `test_all_families_failed_with_todays_exit_0_does_not_reset` | **The break is closed**: attempts [1, 2], no pass. The test first requires a Step 5 in all three starts, but the second start now halts at Step 1. `g_real_compare_runner` replaces it |
| `test_hand_pass_after_a_stop_ends_the_window`, `test_passing_runs_with_the_switch_off_end_the_window` | BREAK 4, left out by the brief |
| `test_health_retry_does_not_lift_the_limit` | BREAK 5, left out |
| `test_restart_at_a_later_step_records_the_pass` | BREAK 6, left out |
| `test_pass_record_says_what_passed`, `test_pass_record_once_with_a_health_retry` | BREAK 8, left out. The record now has file hashes, but no step or run number |
| `test_passing_step5_not_halted_by_one_failed_log_write` | BREAK 9, left out |
| `test_failure_after_commit_is_reported_truthfully` | BREAK 10, left out |
| `test_replaces_refuses_a_search_that_is_not_current` | BREAK 11, left out |

**Earlier attacks:** the first gives 61 passed and 6 failed, the second 78 and 12. Both match the counts in the round 2 report.

**Named suites:** 20 files, each in its own clone, 17 pass. The 3 red ones also fail on clean main:

| Suite | Compared with clean main |
|---|---|
| `test_pwc_backup_stage3`, `test_seed_domain_cursor_amendment` | Same failure lines |
| `test_s172_miner_seed_start` | `G-R5-ROUTES` and `G-E2E` red on both, same messages |

**Limits:** child processes, fleet and dataset checks are stubbed. The compare runner is real, its families are not. Nothing here measures hit rate.

## Open, not changed

**Left out by the brief** (evidence in `ATTACK3_s192a.md`, sections 2 and 6):
1. BREAKs 4, 5, 6, 8, 9, 10 and 11.
2. The Step 3 trigger cannot fire with the real Step 3 script.
3. A Step 1 where no trial completes halts instead of looping.
4. Two WATCHERs: the loser's halt file stops the winner.
5. No hashes on Step 5 loop-backs, and gates for the attack's other surviving mutants.

**Also open:**

6. If WATCHER dies in the moment after Step 3 or Step 5 fails, the next start halts with a text. It does not loop back, because the step's result is gone.
7. If disk or memory is already low when WATCHER starts, main's own check prints "Cannot start" and sends no text. Same with the switch off. By reading, not run.
8. If the decision log cannot be written at all, WATCHER ends with a traceback, as main does. By reading, not run.
9. A Step 5 that retrains and writes a byte-identical model is not counted as a pass. This follows the brief and errs on the safe side.
10. If `watcher_policies.json` is not valid JSON, one extra ERROR line appears compared with main (known).

## Files (sha256)

- `agents/watcher_agent.py` `fe2b9ca243e43fe6cc3312ee736cafd3f6b17e31f8351a182a7bb256737cf0b4`
- `utils/step1_search_ledger.py` `ccf50bd56aeacc4652ffc52407b1913b946158a892d397f5b089b37115f2d4b7`
- `watcher_policies.json` `55925c6d3f38cd0ea9b3f9ba65da22bfd176f74983685ce3d37ddadeb803cc72`
- `tests/test_watcher_b109_loopback.py` `5b2918b95740d8b2d34b36525dc7fd893eddb15393c897373f6e8c551a71eccd`
- `watcher_agent_s193a.diff` `555b14a9cf858f85792bb10ac82fdf6db1fded99d1466498e4c40a98e01dace0`
- `logs/s193a/` (git-ignored): `red_first.log` `ab6f01901079c05fdd17ef949f188252b7a7d0c342898612240deca2aaea914a`, `off.log` `c301e4cbc2977d27f64d8f23d2705e8ab793b7e6d15aafa27d1766f4e56c615c`, `suites.txt` `4e7f8a59c4ce629a00e69d8dc79c4c70eb59836b2ab1502638882def353043dd`, `suites/work_test_watcher_b109_loopback.log` `59dcd4840013a8c40e138e525e648c6888c1ec7b8be6366b3f75941fff7006ec`, `suites/work_attack3_s192a.log` `716014412c56140a0bbd0e57205ab1767684342c133ce3e76aec8a6e9ff95332`
