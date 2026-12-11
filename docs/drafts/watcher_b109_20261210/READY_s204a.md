# READY s204a: B109 loop-back, fix round 4 (2026-12-10, base da96766)

## Prior record

**Searches run**
- `READY_s193a.md`, `ATTACK4_s197a.md`, `READY_s201a.md` (this folder), read in full
- `/bin/grep -rlE "B109|step1_loopback"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (covers the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`: the to-do list (row B109 `:313`, read in part) and `to_beta/X-R22-FINALFIT_R3_ALPHA_REPLY.md` (not read)
- `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (main tree): lines 30-52, and every line naming B109

| Item | Label | Record |
|---|---|---|
| Fix round 4 before Beta | ALREADY RECORDED | Ruling file, 11:06 |
| Keep the halt after an ordinary stop | ALREADY RECORDED | Ruling file, 10:50 |
| A person clears an escalation halt | ALREADY RECORDED | Ruling file, 10:00, answer 6 |
| Breaks 1 to 5 | ALREADY RECORDED | `ATTACK4_s197a.md` section 8, items 1 to 5 |
| The design, with points (a) and (b) | ALREADY RECORDED, never run before | `READY_s201a.md` |
| A retried Step 1 is recognised by the run itself, not by the log's `retry` line | NEW | Fix 3 below |
| An idle daemon blocks other starts until it ends | NEW | Created by fix 2; see "What changes for the operator" |

**Not searched:** the host, ser8, the private repository. The other documents were searched by keyword only.

## State

**All five fixes are built and tested.** The switch `step1_loopback.mode` stays **off**. Nothing was committed, pushed or launched. No GPU, rig or relay was used. Nothing here measures hit rate.

"Fixes 1 to 5" are items 1 to 5 of the attack report's section 8. They are its BREAKs 1, 3, 4, 5 and 2, and most of BREAK 6.

## The fixes (switch on only)

| Fix | What it does now |
|---|---|
| 1. Cut line | If the log does not end with a line break, the next line starts on a new one. Also tested on a really full file system: the window is no longer lost |
| 2. Live WATCHER | Every log line names the process that wrote it, and only that process can settle its own note. A start from Step 1 beside a living WATCHER that has the window runs no step. It sends one START REFUSED text, writes one `start_refused` line and ends. It writes no halt file, because that would stop the other one. A killed process that its parent has not collected yet counts as dead |
| 3. Order of the halt | A new line `halt_written` comes after the halt file and the text. Only that line settles the window, not `escalate`. A halt for low disk or a failed lookup is marked as not settling it |
| 4. Recorded pass | The pass record settles the window by itself, if its hash is right |
| 5. Unwritable files | If the decision log or the history cannot be written, WATCHER writes the halt file if it can, sends the CRITICAL text and then raises the same error as before. An existing halt file keeps its text |

**s201a's two warnings, both confirmed and handled**

- **(a) Continuing by hand.** With the strict writer rule, a run started at a later step could not settle the dead WATCHER's note. Such a run now first takes the window over: it writes the note again under its own name. A start from Step 1 does the same when it halts for a dead WATCHER's window, so it halts once and not at every start. If the take-over fails, the run still goes on, and the next start from Step 1 judges the window.
- **(b) Full disk.** The history file is written before the decision log, so it fails first. The error is therefore caught in `run_pipeline`. Both cases are tested.

**One change from s201a's design:** the `retry` line no longer settles anything. The run itself knows that it is repeating its own Step 1. A kill right after a `retry` line therefore loses nothing.

## What changes for the operator (switch on only)

1. **A start can be refused.** The text names the process. If that process hangs or is idle, end it and start again.
2. **An idle daemon blocks other starts from Step 1** if its last run was stopped in the middle of a window. This lasts until the daemon ends or runs from Step 1 itself.
3. **A run finished by hand with the switch off still costs one halt** at the next start with it on. With the switch off, lines cannot name their writer, because off must equal main.

## For the lead and the owner: two attack tests

Both old tests are unchanged in `attack4_s197a.py` (same sha256) and are red. Their replacements are in `attack4_replacements_s204a.py` and are green.

| Old test, red | Replacement | Reason |
|---|---|---|
| `test_note_of_one_watcher_not_settled_by_another` (red before too) | `test_second_watcher_is_refused_and_the_first_ones_pass_stands` | It needs the second WATCHER to run Step 1 beside the first, which fix 2 forbids. The rule it checks is covered by `g_note_settled_only_by_its_writer` |
| `test_passed_by_hand_with_switch_off_is_not_halted` (**was green**) | `test_passed_by_hand_with_switch_off_halts_once` | Point 3 above: one extra halt with a text |

**Recommendation:** accept both. The other choice for the second one is to let lines without a writer settle a note. A WATCHER running with the switch off could then settle another one's failing window without a word.

One gate of the build itself also changed. `g_limit_then_escalate` now expects the `halt_written` line after `escalate`. I also changed the cut text in `g_torn_line_keeps_the_window`, so that the reader really meets it.

## Tests

| Suite | Result |
|---|---|
| Build's test file | **156 of 156**: 56 gates (12 new), 92 WATCHER mutants and 3 ledger mutants, all red |
| New mutants for round 4 | 26, all red. I checked the reason for each in `why_red.log` |
| Switch off equals main `da96766` | **40 of 40**, and both controls behave |
| Fourth attack | 146 passed, 12 failed (was 28 failed), 60 of 60 random sequences within the limit |
| Fourth attack, really full file system | 1 of 1 (was red) |
| Third attack | 42 passed, 10 failed: the same 10 as before |
| Second attack | 78 passed, 12 failed: the same count as round 3's report |
| First attack | 61 passed, 6 failed: the same 6 |
| Replacements | 2 of 2 |
| 19 other named suites, one clone each | 16 pass, 3 red |

- **The 3 red suites** (`test_pwc_backup_stage3`, `test_seed_domain_cursor_amendment`, `test_s172_miner_seed_start`) fail on clean main with the same failure lines.
- **Red on round 3's code:** 10 of the 12 new gates. The other two, `g_pid_of_another_program` and `g_dead_watchers_window_halts_once`, were already right there and guard the new code. `g_halt_that_keeps_the_window` and `g_hand_run_does_not_need_the_take_over` also check new line names and texts, so their red alone does not prove a break.
- **Second attack, unstable tests:** its `sleep-*` cases depend on timing. Up to 4 of them went red in runs under load, on round 3's code and on this one. None did in the final run. I did not look into it further.
- **The 12 red of the fourth attack:** the two above, plus BREAK 7 (1 test), BREAK 8 (3) and BREAK 9 (4 plus 2 about a Step 5 that still writes). The brief left those out.
- **The attackers' own mutants:** of the four that survived in the fourth attack, two are now covered by gates here. Two still survive: a pass counted although the hashes before were unreadable, and the model hashed only before a run's first Step 5. Ten old mutants of the three attackers could not be applied, because their text is no longer in the code (8 of them already in round 3).

## Limits

1. **Two WATCHERs started in the same moment** can both find no note and both run. Neither can settle the other's note, but only the newest note is looked at, so the older one's window can be lost if that WATCHER is then killed.
2. **A WATCHER running with the switch off** leaves no note, so another start cannot see it.
3. **A run started by hand at Step 2 or later beside a living WATCHER** is not refused. It goes on as on main and does not take the window over.
4. **Killed between the text and the `halt_written` line:** the person is told twice. This errs on the safe side.
5. **If Telegram fails and the halt file cannot be written,** only the traceback is left.
6. **Fix 5 catches every file or system error that ends the run,** not only a full disk. The text quotes the error.
7. **Low disk between two steps, or at start,** is still silent, as on main.
8. Child processes, fleet, dataset checks and Telegram are stubbed. The hung, suspended, uncollected and idle WATCHERs were real processes, but not a real `--daemon` run.

## Still needed before the switch is turned on

- Step 5's exit code 3 (row B94 Q4). Without it, a Step 5 where every family fails never loops back.
- Earlier breaks 4, 5 and 6, which the fourth attack marks as required (`ATTACK4_s197a.md` section 8). Not touched here.
- **The owner's N = 3 is in the settings (`max_loopbacks: 3`). There is no cooldown of 3 graded draws in this build.** The ruling (10:00, answer 4) answers a question on the approval plan, row B129. The lead should say whether B109 must have one too.
- No attack agent has seen round 4 yet. `CLAUDE.md` asks for one before the Beta round.

## Changed lines

`watcher_agent_s204a.diff` is the complete change of `agents/watcher_agent.py` against main `da96766` (624 lines added, 5 replaced). **The owner applies it by hand.** It replaces `watcher_agent_s193a.diff`. Applied to a clean clone it gives this tree's file exactly.

| Lines (new file) | Content |
|---|---|
| 1064-1113 | which line settles a window; a dead process |
| 1549, 1587-1596 | writer name, cut line |
| 2199-2204, 2237-2242 | `halt_written` |
| 3832-3944 | take-over, refused start, unwritable files, before Step 1 |
| 4172-4180, 4226-4228, 4400-4404 | `run_pipeline` |

`utils/step1_search_ledger.py` and `watcher_policies.json` are unchanged from round 3 (same sha256) and belong to the package.

## Files (sha256)

- `agents/watcher_agent.py` `354f920d7d8cb3f9e1e84869682397cb86734afed4b8b7492310b97b9c74f77c`
- `utils/step1_search_ledger.py` `ccf50bd56aeacc4652ffc52407b1913b946158a892d397f5b089b37115f2d4b7`
- `watcher_policies.json` `55925c6d3f38cd0ea9b3f9ba65da22bfd176f74983685ce3d37ddadeb803cc72`
- `tests/test_watcher_b109_loopback.py` `4e342a3a6145e42f36c35219cfa0da4f6e03c147b459c8ad106389cf10f25738`
- `watcher_agent_s204a.diff` `27f947d57ae39b15570b4fd8fe7bddb9982119499f2bb1aba0717ed7da567e2a`
- `attack4_replacements_s204a.py` `6f4af9e7e3f0b47aa1186c06f2f6d3c1a92942e3bb46ae04308b346b9ac0096d`
- `attack4_s197a.py` (unchanged) `cf3cb119f72a8b64d88dd4b1bc31e02fee2c02a0bb15bc2958450edd7e81f410`

Round 3's files were checked against `READY_s193a.md` before the work: all five sha256 values were equal.

Logs in `logs/s204a/` (git-ignored):
- `red_first.log` `d16775377135f70bd869e067ce0daee329466660a3e3616bfc68eb004082d60e`
- `why_red.log` `ad353506326926561d1cf3cd2d582147636430c4ffcdd0e7ded9ce22d2edf93d`
- `a4_tmpfs.log` `fde70468f75b8d93dbcd635a65845b36677bdc7f5f5c10d6d8463607371bbffc`
- `suites.txt` `a3d39aea0a6cd8999169e9f44be2f6f8c32922c3ac831a9d153029eecd458ebb`
- `off_vs_main.py` `0fd68fdcdb48ab569d51d5c9d9e337cb6e97201961b7c1cdc5b1a6e986500328`
- `suites/work_off_vs_main.log` `81caad001b94d4801fc532b8c61e22891b7fa0eca95b84f112fe6fe2e31a1ca1`
- `suites/work_test_watcher_b109_loopback.log` `1850092c04670c20d078dd10857c1e66d161abb4d3e099481d29f750c4d251e6`
- `suites/work_attack4_s197a.log` `ccb581c9af581a2073fc7be1e89bb0e6bff832475b3e925ad42ecef1a3e80786`
- `suites/work_attack4_replacements_s204a.log` `3517726d8987fe784db8a76e33919ac5753e5b61c28457850da053361206770c`
- `suites/work_attack3_s192a.log` `11adca9bfc1db6ea91ad53e2d78f1d62735e554d214cff93fd17527d1a2e5c51`
- `suites/work_attack2_s187c.log` `c29392c0c85b086cfe10c252f7a704856454baf5fd1979c99a09527953a1338d`
- `suites/work_attack_s182a.log` `edb5821c089ddd7bbefdea83b05fd20a97d58cee03e5d2f7edabcfa7c97d7342`
