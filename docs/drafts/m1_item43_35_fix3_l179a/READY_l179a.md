BUILT: yes. All five points were true, and all five are closed.

Base: `0d4f19c9fc0334f77e718e2360c445d1e68f9904`. Ships ON.
Proof and scratch folders: `/tmp/l179a_work` and `/tmp/l179a_l168a_watcher.py` on this machine, both removed at the end.
Input hashes: all match. `package_l168a.diff` applied on this base without a refit; `package_l179a.diff` replaces it.

W is `agents/watcher_agent.py`, RB `tests/test_watcher_b109_round_b.py`, LB `tests/test_watcher_b109_loopback.py`, all with this package.

## Prior record

Searches run on `0d4f19c`. The record set: `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`.

- `grep -rlE <pattern>` over the record set, with six patterns: `B210|old Step 2 pin|_file_sha256`; `window_failed|window_started|failed window`; `used-up range|search_range_used_up|loser's halt`; `loopbacks_used|window_settled|loop-back count`; `repeat_of|STEP1_MANIFEST_PIN_INVALID|explicit version`; `ITEM43|item 43|item 35|B175`. I read the to-do rows below; most other hits only as file names.
- `grep -nE '^\| *(B94|B109|B129|B136|B137|B143|B144|B175|B202|B210) ' docs/TODO_CONSOLIDATED.md`: B210 read in full, the others in part.
- `git grep -nE 'l157a|l165a|l168a|l179a|two starts' HEAD -- docs`; `docs/drafts/watcher_b109_20261210/PACKAGE_B109_FINAL.md` section 5; `docs/drafts/b129_round_a_refit_s798a/READY_round_a_r6.md:72-114`.

| Item | Label |
|---|---|
| 1. A failed read of the old Step 2 pin | ALREADY RECORDED: row B210 (`docs/TODO_CONSOLIDATED.md:545`) |
| 2. A failed window can be forgotten | ALREADY RECORDED: Gemini R1, Q1 defect 1 and Q2 |
| 3. Two starts on a used-up range | ALREADY RECORDED: Gemini R1, Q1 defect 2. The older form, a losing start's halt file stops the winner: `PACKAGE_B109_FINAL.md:136` |
| 4. The count after a window settled at Step 5 | ALREADY RECORDED: Gemini R1, Q4 defect 1 |
| 5. A restart with an old version file | ALREADY RECORDED: Gemini R1, Q3 |
| Two starts, the second one inside the 1 s pause after the opening (see the limits) | NEW, measured here |

Nothing here changes a ruling. Not searched: `logs/` with the owner's ruling files, VM101, SER8, the rigs, the private repository.

## What TFM can do now that it could not do before

With items 43 and 35, a search that ends is followed by the next one by itself. With this correction that also holds in these cases:

- a failed window still gets its new search after any number of short runs;
- two starts at the same moment on a used-up range leave one of them working instead of none;
- a window that passed at Step 5 with the switch off starts the count of loop-backs again;
- a restart with the first command works after several new searches;
- an old Step 2 result can no longer pass for a new one after a read error.

## The five points

Each was first shown by a run on the old text (`package_l168a.diff` on `0d4f19c`): **34 of 38 new cases were red there; the other 4 are controls. With the correction all 38 are green.** The new tests use the shipped policy and the real rule for short runs. One more test, RB:1111, was added afterwards as a guard and was not run on the old text.

| Point | What was wrong, by run | Now | Test in RB |
|---|---|---|---|
| 1. Row B210 | Step 2 exited 0, wrote nothing, and passed with the old pair | If the old pin is there and its hash cannot be taken, Step 2 is refused before it starts: `STEP2_OLD_PIN_UNREADABLE` (W:3663-3678). Only a pin that is truly absent counts as no old pin | `:899`, three cases |
| 2. A failed window | After short runs the note was gone and the next full start did not open the new search for it | A short run over a failed window writes no fresh `window_started` (W:4855), so the failed one stays | `:930`: Steps 1 to 1, 2, 3, 4 and test mode, each after a noted and after a killed window, two short runs in a row. `:1111`: a full start beside such a short run is still refused |
| 3. Two starts | The loser halted the winner, 20 of 20 | The loser looks up the search again. If another one has followed, it ends with the existing text START REFUSED and writes no halt file (W:5024, W:4726) | `:956`, **20 of 20**: two real processes; one does Steps 1 to 5, the other ends |
| 4. The count | An early "3 of 3" and a halt | A window settled at Step 5, with a valid hash, sets the count to 0 (W:1077). One settled at an earlier step does not | `:996`, `:1018` |
| 5. Old version file | Refused by name after two and after three new searches | The start looks at every search back to the operator's own (W:5330). The change is under ten lines | `:1031`, one, two and three searches |

No new switch and no new kind of notice. The refusal of point 1 is an error text of Step 2 and halts as a refused step does.

**Point 3, more than the test.** 20 runs with both starts released together, the second up to 76 ms later: one worked, one ended, no halt, every time. 10 runs with the second start inside the pause after the opening: the same, see the limits. 10 runs of two starts on an ordinary open search, here and on main: one was refused every time. These probes are not in the package.

**Two test files changed beside the new tests.** `tests/test_why_report_flags.py` holds a word-for-word record of round B's changes in WATCHER; I made it again by the same rule, which reproduces the old record exactly. In LB one planted fault looks for the line of point 2; its search text follows the new line.

## Row B129, list BEFORE SWITCH-ON: the points round A did not close

| Point | State |
|---|---|
| (1) Count tied to its search and chunk | Closed: W:1383-1390; RB:72 |
| (2) A skipped Step 3 | Closed: W:4956; RB:120 |
| (4) Step 3 trigger on the real Step 3 script; hashes; order of a stop; shared-file writers | **Open in part.** Hashes closed: W:4950, W:4967; RB:394. A stop during the wait for the database closed: W:1468; RB:430. I found no test that drives the trigger with the real Step 3 script (`full_scoring` is in none of the three B109 test files). Shared-file writers: not checked |
| (11) The 34 recorded red switch-on tests | **Open.** Round A closed points (6) to (10), which hold five of them. I did not run the other 29 and did not match them one by one |
| (12) Step 5 exits non-zero when every family fails | Closed on main: `meta_prediction_optimizer_anti_overfit.py:84`, row B136; its test with WATCHER is `tests/test_b136_step5_all_families_failed.py:1233`, not run here |
| (13) Rest of PKG table A | Closed by reading: a refused start is no success (`chapter_13_triggers.py:809-810`); an old failure after a pass (W:1161, RB:305); no health retries (W:5247, RB:373); a pass from a later start (W:4638, RB:187); an idle process lets its window go (W:1260, round A); trial count of the new search (W:5012, RB:416). For the six surviving faults RB:1427 has a group of tests, not matched one by one |
| (14) A dead rig in Step 3 | Closed on main: `16b1e35`, row B137 |
| (15) A step that ran can count as "nothing was done" | **Open.** W:5360 still goes by `skipped` and `blocked_by` in the step's answer. No program is known that writes such a file (s756a) |
| (16) Three faults that no test notices (X1, X8, X11) | **Open.** I planted all three: the 37 round A gates and 74 RB cases that I ran on them stay green. The code has none of these faults; the tests are missing |
| (17) A request is used up though no step ran | **Open.** By reading: W:5288 still asks only whether a step had begun |

**The open ones, (4) in part, (11), (15), (16) and (17), are outside the five points.** The row says of (15) to (17): each is fixed or stated as a limit by the owner.

## Suites

This worktree, two threads, one test process at a time. Highest peak 0.56 GB; nothing was killed for memory.

| Suite | Result |
|---|---|
| round B | 232 passed (193 before) |
| loopback | 219 passed. First run: 218 and one red, the search text named above; run again in full |
| round A | 139 passed |
| `test_b175_step1_child_manifest` | 88 passed |
| `test_watcher_b143_b144` | 61 passed |
| `test_attack_s467a_b143_b144` | 26 passed |
| `test_why_report_flags` | 32 passed |
| `test_why_report_auto` (script) | 24 of 24 gates, 21 of 21 mutants |
| `test_item54_inputs` | 67 passed |
| `test_practice_loop_item54` (`tests/` on the path) | 46 passed |
| `test_watcher_loop_lane_a` (script) | 30 passed, 0 failed |
| `test_watcher_safety_repairs`, `test_watcher_followup_repairs` (scripts) | 21 of 21 and 17 of 17, both PASS |
| applied_record 45, trigger_approval 232, b160 20, b140 35, b35_step2_pin_default 87, b35_attack_s566a 28 | all passed |

**Not run:** `test_discovery_boundary` and `test_watcher_halt_persistence`, both as ordered. `test_b136`: not named in the brief, and it runs the real Step 5.

**Fixed paths.** `/home/michael/distributed_prng_analysis` is in none of the files I ran. Pointer, dataset and ledger names sit in temporary folders: RB `release()`; `test_b175_step1_child_manifest.py:29-45`; `test_item54_inputs.py:469`; `test_practice_loop_item54.py:53-59`; `test_watcher_loop_lane_a.py:343`; `test_b140_loop_staged_name.py:69-79`. In `test_watcher_applied_record.py:79` the name is only a label; the function that would open it is replaced.

`test_why_report_auto` makes a scratch clone by itself; I ran no `git clone`.

**One refused command.** The first command that was to write this file was refused by the permission check. No reason was given; I take it to be the text of WATCHER's start command, which this file quoted. Nothing was launched. I left that command out and wrote the file with the file tool.

## For the finisher

- Run `tests/test_discovery_boundary.py` and `tests/test_watcher_halt_persistence.py` where they may run.
- Run the two safety suites in a clone: with the switch on they make `prng_analysis.db` in the folder they run in. I removed the one they made here.
- **No independent reader has seen this correction.** `delta_since_l168a.diff` is all of it.

## Limits

The limits in `READY_l168a.md` stand, except the one on two starts at the same moment, which is point 3.

- A second start that arrives in the second between the opening of the next search and its first step takes that search over. The start that opened it then ends with START REFUSED, and its answer says what it had done. One goes on, no halt. By reading, an approved request behind the refused start counts as failed.
- A failed window gets its new search even if a later short run did better. That is the older limit; it now really holds.
- The new search starts at the failed window, so seeds that short runs searched after it are searched again.
- The record of applied settings writes the refusal of point 1 as `blocked:other`, because the list of names is in a file outside this package. The log and the text name it.
- A directory or a pipe in the place of the old pin is not refused before Step 2, as on main; the check after Step 2 fails it.
- A version file from before the operator's own search is still refused by name.

**Gemini's remarks on wording, taken over from its review, not built:**

- A run that starts at Step 2 or later is not the same as on main with the switch on. It holds a lock file, writes names on its log lines, opens the search database, can take over a window, and can record a pass at Step 5.
- Every run that includes Step 1 uses the search's own dataset version, also a short one.
- A short run over a killed window that had enough survivors logs "this window is not judged" and then halts all the same. The log line misleads.
- When `window_trials` in the policy changes the number of trials, the text does not say so.
- `docs/WATCHER_POLICIES_REFERENCE.md` names neither `step1_loopback` nor `step1_manifest_pin`.
- Most loopback gates switch the rule for short runs off. The new tests keep it on; the old ones are unchanged.

All children, datasets, texts and databases in these tests are made up. No pipeline step, training, GPU job or real text ran.

## What forbids "on", and which run turns it on

Nothing in the code: the policy file in the package says `"mode": "on"`, so landing turns it on. The first run that uses it is a WATCHER start of Steps 1 to 6 (the command is in `READY_l168a.md`, point 7), with the owner's yes. Open before that: the owner's word on the open points of row B129's list above.

**Nothing here measures hit rate.** TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
