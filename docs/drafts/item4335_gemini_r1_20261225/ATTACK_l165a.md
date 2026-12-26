# l165a: short read of the correction to items 43 and 35 (l161a)

Base `e08f9ba` (the first command printed `e08f9ba`). I wrote none of the package.
Result: **1 BREAK, 8 GAP, 2 NIT. Not ready for Gemini. It goes on top of item 54.**

- **The old BREAK is closed.** On every normal start I tried, Step 6 gets the newest draws as of the start of the run, or of the next search.
- **The correction makes one new BREAK.** A hand run of Steps 1 to 3 or 1 to 4 is no longer refused while another WATCHER is at work.
- **No real unattended start is taken for a single run.** The poll's test mode is, on purpose.

Nothing here measures hit rate. W = `agents/watcher_agent.py`, RB = `tests/test_watcher_b109_round_b.py`, LB = `tests/test_watcher_b109_loopback.py`, all with the package on this base. "Main" = the same base without it.

## Prior record

Searches in this worktree, with `P='B109|B129|B175|single run|used up its'`:

| Command and scope | Hits |
|---|---|
| `grep -cE "$P"` on `docs/PROJECT_FILE_CATALOG.md`, `docs/BACKLOG.md`, `docs/LEADS.md` | 0 each |
| the same on `docs/TODO_CONSOLIDATED.md` | 42 lines; rows B109 (`:442`), B129 (`:462`), B175 (`:508`). I read only the start of each row |
| `grep -lE` on `docs/TB_RULING_*` (holds the requests) | 0 |
| `grep -lE` on `docs/PROPOSAL_*` | `PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md`; read `:85-100` and the lines on the clean stop |
| `grep -lE` on `docs/CHAPTER_*`, `docs/*_AUDIT.md` | 0 |
| `grep -rlE` on `docs/exchange` | 49 files; not opened |

| Item | Label |
|---|---|
| BREAK 1, a short run beside a WATCHER at work | NEW. The refusal itself is on main |
| GAP 1 to 5, GAP 7 | NEW |
| GAP 6, nothing starts Step 1 by itself | ALREADY RECORDED in part: READY, Limits, "Nothing here makes that start" |
| GAP 8, proofs I could not do | NEW, about this job |
| Changes to a ruling | none proposed |

Not searched: VM101, SER8, the rigs, `logs/` with the owner's ruling files, the private repository.

## BREAK

**1. A short run is no longer refused while another WATCHER is at work.** W:1277, W:5176-5179. Probe: `test_short_run_beside_step`.

One WATCHER runs Steps 1 to 5. During one of its steps, a second process starts Steps 1 to 3.

| Second start during | Package as shipped | Main, switch on | Main as shipped (off) |
|---|---|---|---|
| Step 1, 2 or 3 | it runs; the first WATCHER **halts** with a CRITICAL text | refused; the first one finishes | both run, no halt |
| Step 4, or 5 before it has read its input | it runs; at Step 5 the **second run's survivors** are in place, and the first one records **its own window as passed** | refused; the first one finishes | both run; no pass is recorded |

- **Cause:** the rule for a single run switches everything off for that run, including the look for another WATCHER's window. The refusal is on main and was in lu43.
- **Harm:** the false pass sets the failed count back to 0 and can count as "the last window passed" for a used-up range. The halt stops the unattended run until a person clears it.
- **Who can cause it:** a person or a script that starts Steps 1 to 1, 2, 3 or 4 while WATCHER works (I ran 1 to 3; the rule is the same for the others). By reading, the poll's test mode too.
- **Why no test sees it:** LB:81 turns the rule off for the whole older suite, and that suite tests the second start with short runs. The new rule has no test beside a second WATCHER.
- A second start of Steps 1 to 5 is still refused.

## GAP

1. **A short run halts when a newer draw is there.** W:5179. Steps 1 to 1, 3 or 4 on a search older than the newest draw: refused, halt file, CRITICAL text. The same happens after WATCHER opened the next search by itself. Main does the same and lu43 did not. The halt file then also blocks the next unattended start. READY does not say it.
2. **A second run in the same process can still use the old draws.** W:1689, W:5209. A run on an older search ends at Step 1; the same process then runs Steps 3 to 6. Package: Step 6 gets V1. Main: V2. Only a run that includes Step 1 clears the old version. I found no program on main that does this today: the command line makes one run and ends, and Chapter 13's manager is made without a WATCHER (`chapter_13_orchestrator.py:239`).
3. **A used-up range after the last try stays stopped without a text.** W:4807. Searches of one chunk, four failed windows, his clear: each later start then ends at once, with no step, no text and no halt. He was told once, at the halt. READY names only the range that ends on a pass.
4. **12 of my 24 planted faults are not caught.** See point 9. The worst is D01: if the test-mode mark stayed on, no later run of that process would open a next search.
5. **READY's line for `test_why_report_flags.py` drops a guard of item 54.** On main the undo runs only if item 54's lines are in the file, because `test_why_report_auto.py` runs this test in an old scratch copy. READY's line always runs it, and `_lp54_undo` stops when the lines are missing. By reading, that suite then goes red. I used READY's line, as ordered. Keeping main's two guard lines and adding the package's own line would avoid it.
6. **Nothing on main starts Step 1 by itself outside test mode.** See point 4. The next search follows a failed window inside a run that somebody started.
7. **The later-steps rule has one untested branch.** W:1714: if the newest version cannot be read, Step 1 goes on and the later steps look it up themselves. Fault D10 there is not caught.
8. **Not proven here.** Two of my calls that would have let the temporary trees read the shared git folder, or run a test in my worktree, were refused by the permission check. So was a stand-in for `git show`. I did not go round it. Open for the finisher, in a real checkout with the package:
   - `test_why_report_flags.py`: 27 passed, 5 need git, among them `test_argv_builders_unchanged`, **the refitted one**.
   - `test_attack_s467a_b143_b144.py`: 25 passed, 1 needs git, also **a refitted one**.
   - `test_item54_inputs.py` (three tests) and all of `test_practice_loop_item54.py`.
   - `test_watcher_loop_lane_a.py`, gate g21; the gates of the two safety suites that read old versions.
   - `test_discovery_boundary.py`: not run, it needs more than 4 GB.

## NIT

1. The description of `step1_loopback` in `watcher_policies.json` names neither the rule for short runs nor the used-up range.
2. Late texts still arrive newest first (3 of 3, 2 of 3, 1 of 3), as in the first attack.

## Point 1: the first attack's findings, run again

Its probes ran twice: with the real rule for short runs, and with that rule off, because the old probes drive the loop with short runs. The three red results of the first pass were that mismatch and are green in the second.

| Finding | Now | By |
|---|---|---|
| BREAK 1, old draws up to Step 6 | **fixed** | `test_new_draw_after_the_search_was_opened`, `test_which_draws` |
| GAP 1, red suites | fixed for the two safety suites: no FAIL, same as main; some gates need git (GAP 8). Third suite not run | both suites on both trees |
| GAP 2, file fails by itself | fixed | 88 passed, no path set |
| GAP 3, a single run searches on | **changed**: fixed, but the fix makes BREAK 1 | `test_person_pinned_a_single_window` |
| GAP 4, used-up range | fixed after a pass; GAP 3 above remains | `test_which_draws[range_used_up]` |
| GAP 5, busy database | fixed: he is told why; the window is kept | `test_request_after_a_busy_database` |
| GAP 6, faults not caught | the three named ones have tests; 6 of the 7 others I planted again are still not caught; P08 not planted | point 9 |
| GAP 7, halt after an ordinary stop | not fixed, stated | `test_stopped_by_him_and_started_again` |
| GAP 8, a text can come twice | not fixed, stated | `test_killed_around_the_opening[5]`: 3 times |
| NIT 1, order of late texts | not fixed | `test_sender_down_then_up` |
| NIT 2, close-only branch | not fixed, stated | reading |

The chain still holds: six kill places, always 3 searches, one open, a halt at the limit. The two race probes of the first attack were not run again.

## Point 2: which draws each step gets

V1 = the search's draws, V2 = newer, V3 = newer still. Children are stand-ins; the dataset check is the real one.

| Start | Step 1 | Steps 2 to 6 |
|---|---|---|
| Search and newest draws the same | V1 | V1 |
| V2 arrives between Steps 1 and 2 | V1 | V1, as on main |
| Search older than the newest draw (V2) | V1 | V2 |
| The same, V3 arrives between Steps 1 and 2 | V1 | V2, the newest at the start |
| Next search after a failure at Step 1, 3 or 5, V2 arrived meanwhile | V2 | V2 |
| Killed after the failure note, then started again | V2 | V2 |
| Stopped in Step 3, then started at Step 2 by hand | not run | V2 in Steps 4 to 6; nothing fixed yet in 2 and 3; the same as main |
| Approved request, Steps 1 to 6 | V1 | V2 |
| Used-up range, next start | V2 | V2 |
| Start at Step 0 (its own child skipped) | V1 | V2 |
| WATCHER's loop, which calls the steps itself | not run | V2 in Steps 5 and 6, the same as main |

The real Step 6 program was not run.

## Point 3: extra things and changed tests

I found nothing in the program part of the delta that nobody asked for. The four tests READY names:

| Test | Weaker? |
|---|---|
| `test_b175_step1_child_manifest.py` | No. Five tests asked for the old BREAK and now ask for the opposite. The refusal for a missing version is still tested for Step 1 |
| LB | **Yes, in effect.** LB:81 turns the rule off for the whole file, which hides BREAK 1. Four checks went from `["own_survivors"]` to `.get(...)`; still exact |
| `test_watcher_b143_b144.py` | No. Same check, on a run to Step 5 |
| `test_why_report_flags.py` | Recorded lines only; the comparison itself needs git (GAP 8) |

## Point 4: who starts a run, and is it taken for a single one?

| Start | Steps | Taken for a single run? |
|---|---|---|
| Command line, `--approve` with Steps 1 to 6 | 1 to 6 | no; three next searches seen |
| Chapter 13's executor with Steps 1 to 6 | 1 to 6 | no; but on main it is made without a WATCHER |
| Poll, production | none; it only notifies | does not apply |
| Poll, test mode | as asked | **yes, on purpose** |
| Approved retrain (item 25) | 3, 5, 6 (`watcher_trigger_approval.py:24`) | no; it never reaches Step 1 |
| WATCHER's loop and the practice loop | 3, 5, 6 only (`watcher_loop.py:61`) | no; they do not go through this rule |
| A request for Steps 1 to 3 | 1 to 3 | yes; I found nothing on main that makes one. Chapter 13 asks for 1 to 6 |

## Point 5: with item 54 under it

| Suite | Main | Package |
|---|---|---|
| `test_item54_inputs.py` (git readable for old versions) | 64 passed, 3 failed | the same |
| `test_practice_loop_item54.py` | not run: it needs `tests/` on the path, and my rerun was refused | the same |
| `test_watcher_loop_lane_a.py` | 29 passed, 1 needs git | the same |
| `test_b140_loop_staged_name.py` | 35 passed | 35 passed |

**The three failures are the tree, not a fault.** The setup prints `REFUSED source ... is not a git checkout`: a copied tree has no git folder. I could not show them green in a real checkout.

**Refit.** `package_on_base.diff` applies on `e08f9ba` and gives exactly the files I tested. No program file collides; 29 hunks of W only moved, by 1 to 38 lines (`logs/hunks_moved.txt`). By hand, tests only, with READY's lines:

| File | What |
|---|---|
| `tests/test_why_report_flags.py` | hunk 5: READY's two lines in place of main's three (GAP 5); hunk 6 moved by 159 lines |
| `tests/test_attack_s467a_b143_b144.py` | hunk 1: READY's line in place of main's two |
| `tests/test_watcher_b109_round_a.py`, RB | READY's `F._lp54_undo(...)` around the file read, one line each |

## Points 6 and 9: planted faults

H1 to H3 are the three that would do most harm. All three are caught. Tests that compare source text were left out, since any edit turns them red.

| Fault | Caught by |
|---|---|
| **H1** Steps 2 to 6 keep the older draws | `test_step6_predicts_from_the_newest_draws` |
| **H2** every run from Step 1 is a single one | the same test |
| **H3** any finished range is searched again at every start | `test_a_used_up_range_gets_its_next_search` |
| D01 the test-mode mark stays on | **not caught** |
| D02 test mode loops | `test_a_single_run_opens_no_next_search` |
| D03 a second run keeps the first run's version | `test_step6_predicts_from_the_newest_draws` |
| D04 a window settled before Step 5 counts as passed | **not caught** |
| D05 an edited pass record is believed | **not caught** |
| D06 the next search leaves out the first seed | `test_a_used_up_range_gets_its_next_search` |
| D07, D08 a used-up range counts as a failure (two places) | the same test, both |
| D09 busy database: the work done is not told | `test_a_request_meets_a_busy_database` |
| D10 no newest version: Step 1 refused | **not caught** |
| D11 used-up range taken while another WATCHER has it | **not caught** |
| D12 the pass of any search counts | **not caught** |
| D13 the version the run began with is lost at Step 1 | `test_later_steps_use_the_runs_own_version` |
| P01 a sender that did not start counts as told | **not caught** |
| P05 the pin stays on after the run | **not caught** |
| P06 the pin also in later starts | **not caught** |
| P07 a text value for the pin accepted | **not caught** |
| P09 every database error counts as busy | **not caught** |
| P18 reason of a finished search lost | `test_a_used_up_range_gets_its_next_search` |
| P19 the child does not check the bytes | `test_child_refuses_unusable_pin` |
| P20 a named old version stays after a restart | **not caught** |

For D01, P05 and P09 my probes show that the code itself does the right thing.

## Point 7: off is off

- **Switch off on both sides:** 12 of 12 routes equal in commands, texts, log lines, output and result.
- **As shipped (on), Steps 1 to 1, 3 or 4, alone:** the same as main, apart from one log line, "a single run, no next search is opened".
- **As shipped, a start at Step 2, 3 or 5:** the same commands, texts and result. The decision log also names the WATCHER, and one more line can appear after Step 5.
- **As shipped, Steps 1 to 5 or 6:** different, which is the purpose.

## Point 8: the withdrawn test

None. The four phrases are not in the added lines.

## Point 10: is the READY true as worded?

True by my runs: points 1, 2 (what I could run), 3 and 5 to 7; the suite counts for round B (163), loop-back (219), round A (139), b175 (88) and b143_b144 (61).

| Sentence | Why not, or not quite |
|---|---|
| "a single run stays single ... **Fixed**" | true for a run alone; beside another WATCHER it makes BREAK 1 |
| "An approved request ... stays pending, by the existing retry" | true for `--approve`; the poll's own path can no longer get there, since test mode is now a single run |
| "Four lines by hand, tests only" | the lines work in the trees, but one drops item 54's guard (GAP 5) |
| "TFM can now follow a failed or used-up search with the next one by itself" | within a run, or at a start that somebody makes; a used-up range only after a pass |

Not checked: "10 fail and 14 pass" on lu43, and the suites READY lists that are not named here.

**Left open:** W:5176 (BREAK 1); W:5179 (GAP 1); W:1689 (GAP 2); W:4807 (GAP 3); `tests/test_why_report_flags.py`, `test_argv_builders_unchanged` (GAP 5); LB:81 (hides BREAK 1).

## Point 11: the smallest part that does the job (the delta)

| Hunk | Needed | Why |
|---|---|---|
| Search's version for Steps 0 and 1 only, the run's own from Step 2 | yes | closes the old BREAK |
| Three later-step hunks taken out | yes | they were its cause |
| `clear_frozen_dataset` at a new run | yes | otherwise a second run uses old draws (D03) |
| `_run_meant_as_single` | yes, but too wide | it should stop next searches; it also stops the refusal beside another WATCHER |
| `_test_run` mark in the poll | yes | tells a test from a real run |
| Used-up range: trigger, last-window check, count | yes | owner's brief, a search that ends |
| `_loopback_db_stayed_busy` and its two uses | yes | he is told why |
| Path line in the b175 test | yes | the file runs by itself |
| Registration in `test_discovery_boundary.py` | yes | that suite compares the file's text |
| LB:81, the rule off for the whole file | no, not for the second-start tests | hides BREAK 1 |

## What TFM can do now that it could not do before

After a failed window, or a range used up by a pass, a run to Step 5 or 6 goes on with the next search and predicts from the newest draws. BREAK 1 stands in the way of leaving it on beside hand runs.

## How it was run

- Input hashes: all match. Two trees from `git archive HEAD` in `/tmp/l165a_TvgANA`; one test process at a time, two threads. Highest peak 0.53 GB; no memory kill.
- For the first runs of the item 54 suites and `test_b140_loop_staged_name.py`, `GIT_DIR` pointed at this worktree. None of them makes a repository, and HEAD was the same afterwards. Later runs had no git access.
- **Fixed paths:** `/home/michael/distributed_prng_analysis` is in none of the files I ran. Dataset, pointer and ledger names sit in the tests' own temporary folders, for example RB:788 (`release`), `test_b140_loop_staged_name.py:69` and `test_watcher_loop_lane_a.py:50`.
- `test_watcher_applied_record.py`: 2 failed, 30 passed, 13 skipped on both trees.
- Clean-up: `/tmp/l165a_TvgANA`, with both trees and all scratch files, was removed at the end. No folder of another job was touched. Nothing was committed, staged or pushed.

Files: `package_on_base.diff`, `probes/`, `logs/` (facts, fault list, suite summary, moved hunks).
