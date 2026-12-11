# s201a: B109 fix round 4 - NOT DONE, blocked by a denied command (2026-12-10, base da96766)

The file name is the one the brief asked for. **Nothing here is ready to land.**

## Prior record

**Searches run**
- `ATTACK4_s197a.md` and `READY_s193a.md` (this folder), read; long lines were cut off at 900 to 1800 characters
- `git diff --name-only 9d17f3a HEAD`: only `docs/TODO_CONSOLIDATED.md`
- `/bin/grep -rln "watcher_decisions.jsonl" --include=*.py .`: outside tests and docs, `agents/watcher_agent.py`, `agents/watcher_dispatch.py`, `watcher_agent.py`, `update_stale_docs_v1.py` and one backup

| Item | Label | Record |
|---|---|---|
| Fixes 1 to 5 (attack 4 BREAKs 1, 3 and 6, 4, 5, 2) | ALREADY RECORDED | `ATTACK4_s197a.md` sections 2 and 8 |
| WATCHER may open a search by itself; a person clears a halt; the halt after an ordinary stop stays for now | ALREADY RECORDED | `OWNER_RULING_four_track_lanes_20261209.txt`, as quoted in the brief; not opened by me |
| The five design points below | NEW | from reading the code; nothing was run |

**Not searched:** the catalog, TB rulings, proposals, chapters, audits, the to-do list, backlog, leads and `docs/exchange/` (I relied on the two earlier reports for these), the ruling file itself, the host, ser8, the private repository.

## What happened

1. I applied the s193a work to this worktree. The three changed files and the test file are identical to those of s193a and s197a (`cmp`).
2. I read the code and worked out the five fixes.
3. I sent one Bash command that wrote an edit script and ran it on `agents/watcher_agent.py`. **Permission was denied.** No reason was given. Nothing from it was written: `git diff --stat` still shows the s193a numbers (500, 25 and 12 lines) and `logs/s201a/` holds only `s193a.patch`.
4. The brief says a denied command is not retried another way. A note in the agent memory (2026-08-29) says to switch to the Edit tool after such a denial. I followed the brief, because the same change through another tool is the same change.

## State

- **No fix is built.** `agents/watcher_agent.py` is round 3's file, unchanged.
- **No test was written or run.** There are no new gates or mutants, no 40-case comparison and no suite results.
- **No `watcher_agent_s201a.diff` was written.** The current diff against main is still `watcher_agent_s193a.diff`.
- Nothing was committed, pushed or launched. No GPU, rig or relay was used.

## Decision needed from the lead

**May the next agent change `agents/watcher_agent.py` in its own worktree with the Edit tool?** If yes, say so in the brief, because the "do not retry" rule otherwise stops the job at the same place. The text of the denied edit is in this session's transcript. It has never been run.

## Design, for whoever continues

All of it is by reading and **UNVERIFIED by any run**. Line numbers are round 3's file. Everything applies with the switch on only.

| Fix | Change |
|---|---|
| 1. Cut line | `_log_decision` (`:1572`) starts a new line first if the log does not end with one |
| 2. Live WATCHER | Each line names its writer (pid and start time). `unfinished_loopback` (`:1064`) lets only the note's writer settle it. `_loopback_process` (`:1099`) treats state Z or X as gone. A start that finds another live writer sends a text, writes one `start_refused` line and ends, with no halt file and no note |
| 3. Escalation | `_handle_escalate` (`:2190`) writes a `halt_written` line after the halt file and the text. Only that line settles the window, not `escalate` |
| 4. Pass | A `loopback_run_passed` line with a valid hash, for the same search, settles a `window_started` note |
| 5. Unwritable log | `run_pipeline` catches `OSError`, tries the halt file, sends the CRITICAL text and raises the error again |

**Five points the brief does not mention**

1. **Continuing by hand breaks under the strict writer rule.** A run with `--start-step 3` is another process, so its lines would no longer settle the note. It must first take the window over: write the note again under its own name, if the earlier writer is dead. The same is needed when a start from Step 1 halts for a dead WATCHER's window, or it would halt at every start.
2. **One test that is green today would turn red:** `test_passed_by_hand_with_switch_off_is_not_halted`. With the switch off no writer can be recorded, so the next start with it on halts once. The other choice, letting lines without a writer settle a note, leaves part of BREAK 6 open. I would take the extra halt.
3. **The history file is written before the decision log** (`execute_decision`, `_save_history`, then `_log_decision` at `:2056`). On a full disk the history fails first, so catching the error only in `_log_decision` would miss the real case. Hence the catch in `run_pipeline`.
4. **A retry that runs out halts without an `escalate` line** (`_handle_retry` calls `_handle_escalate` directly), and the `retry` line of Step 1 already settles the note. The `halt_written` line covers the halt. The `retry` line should then settle only for the process that wrote it.
5. **A low-disk stop also goes through `_handle_escalate`.** Its `halt_written` line must not settle the window, or the next start no longer loops back.

**Would stay open:** two WATCHERs that start within the same moment can both find no note and both write one. A WATCHER running with the switch off leaves no note, so another start cannot see it.

**Attack test that cannot turn green as written:** `test_note_of_one_watcher_not_settled_by_another`. It needs the second WATCHER to run Step 1, which fix 2 forbids. It needs a replacement gate.

## Open, not touched (evidence in `ATTACK4_s197a.md` sections 2 and 8)

- Attack 4 BREAKs 7, 8 and 9, and earlier breaks 4, 5, 6, 8, 9, 10 and 11.
- Step 5's exit code 3 (row B94 Q4), the Step 3 trigger, and a Step 1 where no trial completes.
- Gates for the attack's four surviving mutants.
