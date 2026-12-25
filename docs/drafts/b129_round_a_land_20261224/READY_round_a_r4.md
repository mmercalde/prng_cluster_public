## Prior record

**Searches run** at `c7f34e3`: `grep -rlE -- "<term>" S`, with S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (`TB_RULING_*` covers the requests).

| Term | Files |
|---|---|
| `safety_start_blocked` | the Alpha request and the Beta review of X-B129-ROUND-A R1 |
| `loopback_stopped` | the same Alpha request |
| `APPROVAL_HALT_EXIT_CODE`; `pre-step halt\|before the first step` | the same Beta review |
| `stays pending\|approval pending` | those two, and the Alpha request of X-B109-LIMITS R1 |
| `take-over-window` | those two, `TODO_CONSOLIDATED.md` (row B129, `:411`), the request and review of X-B109-LIMITS R1 |
| `X-B129-ROUND-A` | those two, `DEFERRED.md`, `LEDGER.md` |
| `s749a\|s727a\|s731a` | those two |

**Read:** Beta's review, whole; `docs/drafts/b143_b144_landing_20261222/READY_s527a.md:105-118,172-183`; rows B129 and B143 of the to-do list (their first part); in the inputs the request, `READY_round_a_r3.md`, `CHANGES_r3.md`, s727a's `DELTA_FOR_ATTACK.md`, `OWNER_POINTS.md`, the ruling excerpt, s731a's fault runner and probe.

| Item | Label |
|---|---|
| Q1: a safety halt before any work uses up the approval | ALREADY RECORDED: Beta R1 Q1; s731a A1 (L18). The rule it broke: `READY_s527a.md:109-116`, exit 4, "halt before the first step only", pending |
| Q2: seven faults that no test caught | ALREADY RECORDED: Beta R1 Q2; s731a A2 (L19) |
| Q3 (the name does not say which search), N4 (the operator's text) | ALREADY RECORDED: Beta R1; L11, N4. They stay limits |
| The owner's approval of P1 to P11 | ALREADY RECORDED: **December 22, ruling line 4478**. Earlier records say line 4476, some of them December 23; 4476 is the heading |
| L21, L22 (two halts at the top of the loop that still use up the approval) | NEW as measured cases. The rule at that line is main's (B143) |
| L23 (a shutdown request uses up the approval) | NEW as a stated limit; the behaviour is unchanged by this job's brief |

CHANGES A RULING: none. **Not searched:** VM101, SER8, the rigs, the private repository, `logs/`, the owner's ruling file outside the excerpt, project files outside the repository. No dataset, pointer, draw, ledger or key file was opened.

# s749a: loop-back round A, fix round 2 of 2

**Q1 is fixed: a safety halt read just before Step 1 leaves an approved request pending when nothing was done, and `--approve` exits 4. All seven faults now turn a test red. Two related halts still use up the approval (L21, L22). They stop at main's check at the top of the loop, which this job did not change. Nobody but the author has attacked this change. The switch stays off.**

Base: c7f34e3ba1830764c59b691a24e822f14e24f060, then B119's four diffs. base c7f34e3, main c7f34e3 (the worktree's HEAD; main itself was not read). Between `b7c5e93`, which Beta reviewed, and this base only `docs/exchange/` files changed.
STOPPED-MEMORY: none (highest peak 200,696 kB). `SHA256SUMS_lead`: all 305 files OK. No read or command was refused.
Proof and scratch folders: none left. Scratch was `/tmp/s749a.kUH8` on this host, removed at the end.

## Files

| Diff | State |
|---|---|
| `package_A-W_s749a.diff` | whole package on HEAD plus B119; replaces s727a's |
| `package_A-G_s749a.diff` | the same bytes as `package_A-G_s727a.diff` |
| `hand_landed_s749a.diff` | `agents/watcher_agent.py` and `gate12_launch.sh` |
| `delta_since_s727a.diff` | this round only |

Order: B119's four diffs, then A-W and A-G in either order. Both orders, and the delta on s727a's tree, give the tested tree byte for byte; the hand-landed diff gives the same two files (`logs/apply_checks.txt`, with the sha256 of all 11 files). The launcher is landed with or after the witness script.

## What changed

**The fix, `agents/watcher_agent.py:4661-4662`.** Two lines, using main's marker `safety_start_blocked`. There is no new value, setting, policy, gate or wait. Work means what the owner's P8 says: a step whose child was started, or a search that was replaced.

Beta's table, with made-up requests for Steps 1 to 3 and child steps that do nothing real (`logs/probe_five_stops_before.txt`, `_after.txt`):

| Stop | Child steps | s727a: `--approve`; poll | Now: `--approve`; poll |
|---|---|---|---|
| Safety false at the top of the loop | none | 4, pending; pending | the same |
| Halt file after the lookup | none | 1, failed; failed, with a failure notice | 4, pending; pending, no notice |
| Safety false after the lookup, no file | none | 1, failed; failed, with a failure notice | 4, pending; pending, no notice |
| Halt after the lookup, complete search | none | 1, failed; failed, with a failure notice | 4, pending; pending, no notice |
| Same halt after an executed Step 0 | 0 | 1, failed; failed, with a failure notice | the same |
| Same halt after a skipped Step 0 | none | 1, failed; failed, with a failure notice | 4, pending; pending, no notice |

**A skipped Step 0** (still fresh, so no child was started) is no work: the request stays pending. This is P8, and the refusal text already counts it that way.

**Unchanged, by run:** a halt after an executed step or a replaced search is a failed run, exit 1, archived. The direct command exits 1 on a safety halt. A shutdown request gives the direct command exit 0.

**After the block is lifted,** one retry does the work once, on both routes. With a complete search the retry has nothing to run; it uses up the request.

**The seven faults,** s731a's own edits, each red (`logs/probe_reasons.txt`):

| Fault | What the gate sees |
|---|---|
| F2, F3, F5 | Step 1's child was started; the exit code is the right one |
| F4 | exit 1 instead of 0 after a shutdown request |
| F6 | exit 1 instead of 3 |
| F9 | exit 0 instead of 1 |
| F10 | the records `window_failed` and `loopback_skipped_stop` are missing |

**N4** was not touched: the change is not in that branch. It stays a limit.

## Switch off

**Unchanged by this round.** s727a's WATCHER against this one, by the package's own comparison: 28 of 28 equal in child commands, files, texts, log lines, output, exit code, search state and request state. Both get the same command line, the name included. The control with the switch on differs (`logs/probe_off_old_new.txt`).

**What the 28 comparisons with the WATCHER before round A show,** as Beta asks: equal behaviour for corresponding commands. In four of the 28 only the new parser gets the name, because the old one does not know it. They do not show that arguments which were invalid before are handled as before: the old parser refuses `--take-over-window 12:34` with exit 2, and round A accepts it, ignores it with the switch off, and runs the steps (Beta's measurement).

## Tests

One test process at a time, in the foreground.

| File | Result |
|---|---|
| `test_watcher_b109_round_a.py` | 139 passed (39 gates, 71 mutants, 28 switch-off comparisons, 1 coverage check); 117 before |
| `test_watcher_b109_loopback.py` | 219 passed |
| `test_gate12_b109_round_a.py` | 41 passed |
| `test_attack_s467a_b143_b144.py` | 26 passed |
| `test_attack_s478a_b143_b144.py` | 27 passed, 1 expected failure |
| `test_why_report_flags.py` | 32 passed |
| `attack6_aux_s220a.py`; `attack6_s220a.py`; `attack5_s211a.py` | 23 passed; 28 red, 44 passed; 55 red, 37 passed. The red tests are the same ones by name as in s727a's logs |

Red first: on s727a's WATCHER the "stop before any work" gate is red, and so is the old gate that now expects the marker. The other new gates are green there, because that code was right and only untested (`logs/red_s727a_watcher_new_gates.txt`).

**Path rule:** no file I ran names a path into `/home/michael/distributed_prng_analysis`. One test names `/tmp/agent_halt` and gets a stand-in for it (`logs/grep_paths.txt`). My test trees held a `.git` file that points at this worktree's git folder, because some of these tests read old versions with `git show`.

**Owed, not run here:** `tests/test_loop_entry_replay.py` and `tests/test_loop_wiring.py`.
**Not run, not in this job's list:** the other files s727a ran (`test_watcher_b143_b144.py`, its `_proposal`, `s451a`, `s488a`, the two B35 files, B119's seven, `test_b136_step5_all_families_failed.py`) and those `READY_round_a_r3.md` lists as not run. The landing proof has to cover them.

## Limits that changed

| Limit | Old | New |
|---|---|---|
| L18 (A1) | An approved request is used up although nothing ran, when the new read stops the run before any step | Closed for the new read. What is left is L21 to L23 |
| L19 (A2) | Seven of s731a's ten faults turn no behaviour test red | Closed: all seven turn a test red |
| N8 | A complete search with a halt in that instant exits 1; the base stops cleanly with 0 | The direct command: the same. `--approve`: exit 4, and the request stays pending |
| Silent stop | The new stop writes no line in the decision log and sends no text | The same, but `--approve` now prints the reason and "The request stays pending." |
| Switch-off comparison | "All equal", WATCHER equals the base | Equal for corresponding commands; four of the 28 give the name only to the new parser |
| Approval of P1 to P11 | ruling line 4476, 2026-12-23 | ruling line 4478, 2026-12-22 |

**New:**

- **L21.** Step 0 is skipped and the halt is seen at the top of the loop, before Step 1: nothing ran, but the request is archived as failed. Main's line `:4612` asks whether the loop reached a step, not whether it did work.
- **L22.** The window's WATCHER died before judging it, and a halt appears after the lookup. The window is noted as failed, no step runs, the top of the loop sees the halt, and the request is archived as failed.
- **L23.** A shutdown request after the lookup: no step runs, the request is archived as failed, and `--approve` exits 1. Left as it is, by the brief.

All other limits of `READY_round_a_r3.md` stand word for word: L1 to L17, L20, N3 to N5, N7. L11 is the process name (Beta's Q3, no objection).

## For the lead to decide

**Should L21 and L22 be closed too?** I left them because the brief limits this job to the new read and says no other line changes. Both would probably close with one condition at `:4612`: `if not step_started or (_lb and not any(_lb["work"].values())):`. This is not built and not tested, and it changes a line of B143. This was the last fix round, so building it needs the owner's word; otherwise they stay limits.

## Next

An attack by someone who did not write this (`DELTA_FOR_ATTACK.md`). The to-do row text in `READY_round_a_r3.md` still stands.
