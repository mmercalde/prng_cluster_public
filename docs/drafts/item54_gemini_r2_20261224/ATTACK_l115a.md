# ATTACK l115a: item 54 round 3, both packages together (built by cx-lm54)

## Prior record

Searches, run in this worktree at `f6f5ec3`, with `grep -rnEi` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`:

| Text searched | Result |
|---|---|
| `grade_without_decision`, `PRACTICE_GRADE_INTERRUPTED`, `practice loop\|practice_loop`, `item 54\|ITEM54`, `practice stop` | no line |
| `step2_apply` | the switch and its default "off" (`docs/exchange/to_beta/X-ITEM4C_R1_…code.md:219`, `docs/TODO_CONSOLIDATED.md:348`), and the loop's plan to hand it on (`docs/exchange/to_beta/X-ITEM6-PLAN_R1_…plan.md:107`) |
| `TFM_WATCHER_HALT_PATH` | item 45's review request and review |

Also read: the three earlier reviews in the input folder, and `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:60-123`.

| Finding here | Label |
|---|---|
| GAP 1, main's stop-file test and message list go red | NEW |
| GAP 2, a kill inside Chapter 13 stops the stream for good | CHANGED from l089a and READY: the stop is stated there, not that it cannot be repaired without cutting the grade book |
| GAP 3, Step 5 would refuse Step 3's rows | NEW. The missing files before it are ALREADY RECORDED (l102a, READY) |
| GAP 4, main's stop file does not stop practice | ALREADY RECORDED as l089a's older "two stop flags"; changed by this round |
| GAP 5, faults not caught | NEW |

No finding changes a ruling.

**Existing component / reuse.** The package reuses the practice library, K3, Chapter 13 and WATCHER's loop. I found no second grader, publisher or ledger in it. **Necessity:** section 15.

**Not searched:** VM101, SER8, the rigs, the private repository, the owner's ruling file, the builder's logs under `/tmp/lm54-*` (not in my inputs), and the packages of items 16, 43, 47 and 61, which are not in the repository.

## Result

**BREAK 0, GAP 5, NIT 4. Not ready for Gemini, because of GAP 1.** The core of the round works: each draw is graded, judged, counted and released once, no draw is seen too early, and off is off.

### GAP 1. Main's own tests go red, and READY does not say so

- On the builder's own base `8b4c015`: `tests/test_watcher_halt_persistence.py::test_reader_matrix_on_flag_added_after_first_check`, both cases. 2 failed, 57 passed. Without the package: 59 passed.
- Cause: the test builds a `LoopRunner` without its constructor, and `_halted` now reads `self.practice_request` (`agents/watcher_loop.py:1338`). `AttributeError`.
- This is item 45's test of the stop file, and item 45 is the base commit itself. READY lists the suites it ran; this one is missing.
- With a class default `practice_request = None` set in memory, both cases pass (`fixcheck.log`).
- On HEAD there is one more: `tests/test_b140_loop_staged_name.py::TestEverySite::test_7_every_site_is_listed` (item 17). It keeps a list of every refusal in `watcher_loop.py`; the package adds 13 entries to look at (`sites.log`). Without the package: 35 passed.
- Real programs always run the constructor, so no wrong stop follows from this.

### GAP 2. An ordinary kill inside Chapter 13 can stop the stream for good

- When: after Chapter 13 writes its grade line and before its result file exists. About 3 ms in my runs; a full disk or a crash of Chapter 13 there would do the same (by reading).
- What the person sees: `PRACTICE_GRADE_INTERRUPTED … inspect c13_stdout.log and the durable grade before restarting`, then on every later start `LATEST_CYCLE_STOPPED … operator decides`.
- What helps, tried one by one (`p4r.log`):

| Repair | Result |
|---|---|
| Nothing, start again | stops |
| Remove `cycle.json` | stops |
| Remove the cycle folder | stops, `grade_not_counted` |
| Remove the cycle folder **and** the last line of `pool_grades.jsonl` | goes on |

- The last repair cuts a file that is only meant to grow. If the kill came after Chapter 13 raised its counter, the draw is then **counted twice**: 4 instead of 3.
- Main's loop has the same stop (`agents/watcher_loop.py:1431-1440`). For the practice stream it is new in this round: before, the written grade was reused and the run went on.
- Neither the message nor READY tells the person what to do. Setting up a new practice workspace is the clean way out, since the draws are made up.

### GAP 3. An approved retrain would stop at Step 5, after Step 3 worked

- Step 3 with `--step2-apply on` marks every scored row.
- The package removes that setting for every step but 3 (`agents/watcher_loop.py:1883-1884`), so Step 5 runs with it off.
- Step 5 with it off refuses marked rows: exit 1, "this Step 5 run has --step2-apply off" (`utils/step2_config.py:466-474`, called at `meta_prediction_optimizer_anti_overfit.py:4979`). Shown with the real check on made-up rows (`p7_step5.log`).
- READY says only that Step 3 is unproved. As the brief asks, this is a point for the next build, not a fault of this one; it should be in READY's limits.

### GAP 4. Main's stop file does not stop a practice run or approval

- Only `<workspace>/STOP` does. Main's stop file, also at item 45's new place, is ignored (`agents/watcher_loop.py:1338-1339`; `p5_stop.log`, `p5b.log`).
- The package's test wants it so, and Gemini proposed it. READY says that the workspace STOP refuses, not that main's stop does not. A person who stops "everything" must know.

### GAP 5. 17 of my 28 planted faults are not caught

Section 13. Those worth a test first: the loop never looks at STOP during a run (F01, F13), and Chapter 13's result is not compared with the written grade (F04).

### NITs

- **NIT 1.** A damaged line in the draw journal is refused with "Expecting value: line 1 column 11", without the file's name.
- **NIT 2.** A line nested 100,000 deep ends in an uncaught `RecursionError`. Nothing is written.
- **NIT 3.** The last practice draw leaves a graded cycle folder with no `cycle.json` and no seal. READY says so; a reader that counts folders gets one too many.
- **NIT 4.** READY's proof logs are in `/tmp` on another machine; I could not check them.

## HEAD

HEAD is `f6f5ec3`, one step past the base (items 17 and 19 landed). `git apply --check` on HEAD: all hunks fit except **two in `agents/watcher_loop.py`**, both because of item 17.

| Hunk | Refit |
|---|---|
| `:1257`, `_freeze` | Put the package's `if self.practice_request and (…): raise LoopRefusal("PRACTICE_BINDING", …)` between `fr = DA.freeze_run_dataset(…)` and `if fr.sha256 != …`. Keep item 17's `note_block(…)` and `snapshot_changed_text(…)`. |
| `:2209`, `main_entry` | Replace the last four lines before `except` by the package's block (`practice_request`, umask, `try/finally`). Keep item 17's `ws = None` and `shown_text(ws, …)`. |

I made this refit in a scratch copy of HEAD (`refit_watcher_loop.diff`); it adds and removes exactly the same lines as the package. Results there: practice suite 31 passed, `test_item54_inputs.py` 67 passed, loop suite 30 passed, the twelve-draw run the same as in section 2. Red: the three tests of GAP 1. A practice workspace is in `replay` mode, so item 17 hides nothing in it.

## 1. The earlier attacks, run again

| Finding | Now | Run |
|---|---|---|
| Gemini Q1: approval uses main's stop file | **fixed** (own STOP; see GAP 4) | `p5a`, `p5b`, `p5_stop` |
| Gemini Q1: approval starts the LLM router | **fixed** | `p5a` |
| Gemini Q1: main's program accepted in the workspace | **fixed**, `PRACTICE_WORKSPACE_PROGRAM` | `p5a` |
| Gemini Q3: Chapter 13 never judges a practice draw | **fixed** | `p2` |
| Gemini Q3: records carry no practice mark of their own | not fixed, stated | reading |
| Gemini Q4: torn journal line stops recovery | **fixed** | `p6` |
| l102a GAP 1, 13 red tests of main | **fixed** for those four files; a fifth file is red (GAP 1 above) | section 8 |
| l102a GAP 2, survivors file replaced later | not fixed, stated | `a1_p5_after` |
| l102a GAP 3, failed set-up gives no advice | **fixed**: both folders named; a wrong file name leaves nothing. after a kill or a disk error at each of 17 points, set-up works again once both folders are removed | `a1_p5_names`, `a1_p6_*` |
| l102a GAP 4, leftovers of the ordinary import | not fixed, not in this round | `a1_a7b` |
| l102a GAP 5, check and command differ | Step 3 with `true`: **fixed**. Steps 4 and 5 as before, stated; the count of 68 is the same because the probe also counts the new refusal of `true` | `a1_a4` |
| l102a GAP 6, nine faults not caught | seven **caught** (N03, N04, N08, N17, N18, N19, N23) by the builder's runs; the two others (N29, N32) not claimed | reading; the tests pass here |
| l102a GAP 7, survivors file not tied to the stream | not fixed, stated | `a1_p5_after` |
| l102a NIT 1, `default_params: null` | **fixed**, same words as main | `a1_p4_*` |
| l102a NIT 2 | as before, same as main | `a1_p4_*` |
| l089a BREAK 1, GAP 1 (Step 3 refuses) | changed: the guard lets it by, then the files are missing | `a1_p8`, section 7 |
| l089a GAP 2, 4, 5, 7 | **fixed**; a file with no rows is still accepted | `a1_a7a`, `a1_a7c`, `a1_p5_setup`, `a1_p5_names` |
| l089a GAP 9, older faults | fixed according to l102a; I did not plant them again | reading |
| l089a GAP 3, 6, 8 | not fixed, stated | `a1_p5_after`, `a1_a7b`, `a1_a4` |
| Input comparison, 167 cases | equal except for files a person names | `a1_a5_cmp` |

## 2. The new order

Twelve made-up draws (miss, hit, miss, abstention, five misses, hit, two misses), one approved stand-in retrain, the real Chapter 13 (`p2.log`): **12 graded, 12 released, none twice; 12 seals.** A second start changes nothing.

| | Main | Practice loop |
|---|---|---|
| 1 | draw D is released | D is staged, not visible |
| 2 | Chapter 13 grades and judges D | Chapter 13 grades and judges D on the pinned candidate |
| 3 | learner decides | D is released |
| 4 | learner seals D+1 | learner decides, with the result from row 2 |
| 5 | | learner seals D+1 |

- **Triggers fire at the same draw:** 13 of 13 rows equal in grade, outcome, trigger, cooldown, misses and hit rate. The two counter files are equal.
- Where they differ: the result file lies in the *next* cycle's folder before the release; the learner starts at "decide", not at "grade"; the last draw has a graded cycle with no learner step; the stream lies under `data/practice/`.

## 3. Does the learner see a draw too early?

**No.** 269 looks at the whole workspace, after every rename and link, before and after each step and after Chapter 13: no row and no name of a draw before its pool was sealed. The detector works: with a wrong path in my first run it raised 294 false alarms. Limit, stated by READY: learner and vault run under one account.

## 4. Kills

A two-draw run has 194 write and call points. 181 single kills and 33 double kills, all with real kill signals.

| | Went on | Stopped with a message |
|---|---|---|
| Single | 133 | 48 |
| Double | 23 | 10 |

**Never** was a draw lost, graded, counted or released twice, or released without a grade. The stops, all exit 2:

- After the grade line, before the result: GAP 2.
- Between the two names of `c13_result.json` or the request file: "linked or non-regular path". The person removes the `.tmp`. Stated.
- Between a child's "intent" and its process number: `CHILD_UNKNOWN`. Same as main.
- Between a seal and its receipt: `partial_seal`. Same as main.

I chose more points inside Chapter 13 than elsewhere, so 48 of 181 is not a rate. The logs of 168 single kills are here; the log of the first 13 (9 went on, 4 stopped) was overwritten by a later run of mine.

## 5. `--approve-loop`

| Case, practice workspace | Answer, exit 2 | Written |
|---|---|---|
| main's program, run in the workspace | `PRACTICE_WORKSPACE_PROGRAM` | nothing |
| from main's tree or another folder | `NOT_A_LOOP_WORKSPACE` | nothing |
| practice STOP there | `PRACTICE_STOP` | nothing |
| main's stop there, wrong request | not stopped, `BINDING_MISMATCH` | claim file, refusal log |
| wrong request | `BINDING_MISMATCH` | claim file, refusal log |
| with `--dry-run` or `--loop` | refused | nothing |

The LLM is off in practice whatever the setting. **Every other workspace:** the same ten command lines and all loop runs are equal on both trees (section 9).

## 6. The draw journal

28 kinds of damage. A line is passed over **only** when it ends in the exact closing mark; hiding a good row, an intent or the closing record behind that mark is refused. All other damage is refused, exit 2, and the journal is kept. The same intent twice passes and is harmless.

## 7. Step 3, and what an approved retrain needs

Confirmed with the real script: behind the guard it wants `train_history.json` and `holdout_history.json`, then `optimal_scorer_config.pin.json` (`p8`, package test).

For Steps 3, 5 and 6 to run through, in order:

1. **The two default history files** in the workspace. Step 1 writes them; `derive_histories()` can write them too.
2. **A Step 2 pin made on the same survivors file.** Step 3 compares the file's sha256 with the pin.
3. **Step 5 must get `--step2-apply on` and the pinned config** (GAP 3). It then also wants Step 3's binding record beside the scored file.

Must Steps 1 and 2 have run once? Their files must be there. Step 1 itself is not needed when the finished survivors file is imported and the histories are written another way. Step 2 has no substitute today.

What stops them in the workspace:

- The loop allows only 3, 5 and 6 (`agents/watcher_loop.py:60,1130`).
- Started by hand, Step 1 finds no pointer at the workspace root; the practice one is under `data/practice/` (`p7_steps12.log`).
- Step 2 is stopped by the missing histories.
- A new Step 1 would write another survivors file than the one recorded at set-up.

The rows, configs and jobs in this section were made up; no real Step 3, 5 or 6 result was made.

## 8. Main's tests

| File | Result |
|---|---|
| `test_watcher_b143_b144.py`, `…_proposal.py` | 61 and 3 passed |
| `test_watcher_applied_record.py` | 45 passed |
| `test_watcher_loop_lane_a.py` | 30 passed |
| `test_why_report_flags.py`, `test_attack_s467a_b143_b144.py` | 32 and 26 passed |
| `test_watcher_b109_loopback.py`, whole, with Optuna | 219 passed |
| `test_practice_streams.py` | **33 passed**. The builder's red `test_format_and_loader` is the missing CuPy on their machine |
| `test_practice_loop_item54.py`, `test_item54_inputs.py` | 31 (in parts) and 67 passed |
| **`test_watcher_halt_persistence.py`** | **2 failed**, 57 passed (GAP 1) |

On HEAD with the refit, also green: `test_attack_s519a`, `test_b179…`, `test_b183_*` (2), `test_b189…`, `test_dataset_histories`, `test_watcher_trigger_approval`, `test_b35_*` (2), `test_b94…`, `test_watcher_fixes_r14…`, `test_release_status`. Red: `test_b140…` (GAP 1), and 10 of `test_walk_forward_gate_loop_hook`, the same 10 without the package, because it refuses to run under `/tmp`.

Not run: `test_loop_entry_replay`, `test_loop_wiring`, `test_step3_history_guard`, the preflight, Step 0 and Step 2 suites (ssh or launchers in them, not traced to a stand-in one by one), and `test_step3_stale_chunk_repro.py` (names main's tree, `:81,227,234`).

Fixed paths: none of the files run names main's tree. Their draw, pointer and ledger names lie under `tmp_path` or a `*_SELFTEST_DIR` that I set to my scratch folder, for example `test_watcher_loop_lane_a.py:50`, `test_practice_loop_item54.py:55-67`, `test_item54_inputs.py:468`, `test_watcher_halt_persistence.py:16-18`, `test_b179_no_final_before_target.py:44`, `test_b183_ledger_header.py:51-54`. Highest memory 0.56 GB; nothing was stopped.

## 9 and 11. Off is off

**Yes, as far as I could run it.** An ordinary replay workspace on both trees: set-up, import, eight publications, `--loop` twice after each, approve, reject, and ten command lines of the real program. 190 messages, exit codes and files compared, **0 different** after masking times, process numbers, random names and digests (`p9_*.log`). The step seam: 167 cases, equal except for files a person names.

**Not run by me: `--run-pipeline`.** That command is blocked for this session. The builder reports a comparison for it, and the package's `test_ordinary_preflight_matches_main` passes here.

## 10. Neighbours, by reading

| Item | Clash |
|---|---|
| 17, landed | two hunks, refit above, and its message list (GAP 1) |
| 45, landed | its test goes red (GAP 1); its stop file does not reach practice (GAP 4) |
| 6, landed `36c0a3b2c` | none: it adds the read-only real status to `scripts/stage_release.py`, which this package does not change |
| 19, landed | none, all hunks fit |
| 16, 43, 47, 61 | **packages not in the repository.** Likely places: 43 at `watcher_loop.py` `pin` and `_params`; 47 at `watcher_agent.py`, the moved manifest block; 16 at `LoopRunner.start`; 61 below |

What item 61's runner must change because of the new order:

- Chapter 13 now runs in the coordinator's process **before** the release and writes to the learner's folder. The coordinator therefore needs write access to `loop_runs/`, the grade book and the counter file.
- The program and Chapter 13 read the candidate pointer then. The learner's account must not be able to.
- The learner starts at "decide". It must be able to read the finished `c13_result.json` of a folder it did not make.
- The last cycle folder stays open, without `cycle.json`.

## 12. The withdrawn test

No line of the package or READY has "counted test", "commitment", "independent schedule" or "governing commitment". `governing_grade` is main's existing function for the valid grade of a draw.

## 13. Planted faults

28 faults, one at a time, file restored by hash each time. **My first pass did not count:** it "caught" all 28 because a file mode in my scratch tree made every set-up refuse. I then ran each test choice on the unchanged tree first. The 17 not caught were also planted together, and both new test files whole and the loop suite stayed green.

| Fault | Caught by |
|---|---|
| F01 practice loop never looks at STOP | **not caught** |
| F02 grading pins the current pointer, not the candidate | `test_four_draws_are_counted_before_release` |
| F03 candidate need not follow the current version | **not caught** |
| F04 Chapter 13's result not compared with the written grade | **not caught** |
| F05 `step2_apply` also sent to Steps 5 and 6 | **not caught** |
| F06 marker without `step2_apply` | `test_step3_script_history_guard` |
| F07 every unreadable journal line passed over | `test_torn_intake_then_stage_link_crash` |
| F08 closing record paired with any intent | **not caught** |
| F09 `--approve-loop` does not look at STOP | `test_practice_approval_uses_local_stop_and_config` |
| F10 program of another folder accepted | `test_foreign_practice_approval_refuses_before_watcher` |
| F11 LLM stays on | `test_practice_approval_uses_local_stop_and_config` |
| F12 `approve()` itself does not look at STOP | **not caught** |
| F13 grading does not look at STOP | **not caught** |
| F14 check "current advanced before its grade" gone | **not caught** |
| F15 one of Chapter 13's two options is enough | **not caught** |
| F16 grading cycle of another request accepted | **not caught** |
| F17 digest of the grading cycle not checked | **not caught** |
| F18 grading cycle of another candidate accepted | **not caught** |
| F19 set-up refusal names one folder | `test_second_setup_names_both_directories` |
| F20 survivors file checked after the folder is made | `test_missing_survivors_leaves_setup_dirs_absent` |
| F21 Step 3 `true` read as a name | `test_step3_true_is_named` |
| F22 stopped grading cycle not refused as such | **not caught** |
| F23 a judged cycle judged again after a restart | `test_candidate_handoff` |
| F24 "newly written" not asked | **not caught** |
| F25 "counted" not asked | **not caught** |
| F26 pinned pointer copy not compared | **not caught** |
| F27 malformed defaults pass | `test_bad_manifest_reaches_ordinary_preflight` |
| F28 workspace not checked at approval | **not caught** |

F24 and F25 sit in lines this round set back to main's text. F03, F12, F14, F17, F18 and F26 are second checks behind another one.

## 14. READY, sentence by sentence

True as worded: the refit positions, points 1 to 8 and 10, the restart boundaries, the seven planted faults (their tests pass here), the limits, and the file hashes (checked). Not complete:

- **Point 7** gives four stand-in edits as all that main's tests need: a fifth is missing (GAP 1).
- **Point 6** and the limits stop at Step 3: Step 5 is missing (GAP 3).
- **Restart boundaries**, the grade without a result: does not say what the person must do (GAP 2).
- **Point 3**: does not say that main's stop is ignored (GAP 4).
- **Point 9**: I could not repeat the `--run-pipeline` part.

What is left, on base `8b4c015` with the package:

- `agents/watcher_loop.py:1338`: `practice_request` has no class default; two tests of main red.
- `agents/watcher_loop.py:1776-1778`: the message names no repair.
- `agents/watcher_loop.py:1883-1884`: Step 5 does not get the Step 2 setting.
- `scripts/practice/run_practice_loop.py:251-252`: the workspace has no default histories and no Step 2 pin.
- `scripts/practice/run_practice_loop.py:475-483`: journal errors do not name the file.
- On HEAD: two hunks, and 13 entries for `tests/test_b140_loop_staged_name.py`.

## 15. The smallest part that does the job

Requirement: the practice loop runs by itself on made-up draws, and every draw is judged as main judges a real one.

| Hunk of this round | Needed | Why |
|---|---|---|
| `watcher_loop.py`, `grade_practice_candidate`, `pin(candidate=…)`, `start` for grading | yes | Chapter 13 before the release |
| `watcher_loop.py`, reused-grade exception removed | yes | without it Chapter 13 did not judge |
| `watcher_loop.py`, resume at "decide" | yes | the learner goes on with that result |
| `watcher_loop.py`, own STOP and settings | yes | an approval must not depend on main's files |
| `watcher_agent.py`, approval block | yes | main's program must not run steps in the workspace |
| `run_practice_loop.py`, `grade_candidate` and the comparison after it | yes | binds the result to the grade |
| `run_practice_loop.py`, journal line passed over | yes | a kill there stopped the stream |
| `run_practice_loop.py` and `_params`, `step2_apply` | half | gets past the guard, but no retrain runs through yet (GAP 3) |
| `run_practice_loop.py`, both folders named, file checked first | yes | small, closes l102a GAP 3 |
| `preflight_check.py`, Step 3 `true`; `watcher_agent.py`, null defaults | no | the practice loop never sends these; harmless, asked for by l102a |
| four stand-in lines, the changed history tests | yes | main's tests |
| new tests | yes | |
| **Missing:** the class default or one test line, and the list of item 17 | yes | GAP 1 |

## What I did, and one breach of my rules

- **I started one real Step 6 by mistake.** A case of my probe `p5_approve.py` used a valid request, so the workspace's own WATCHER started `prediction_generator.py` once: on made-up data in my scratch folder, on the CPU, without network. It ended with exit 1. I removed the case; no process was left.
- Otherwise every step was a stand-in, and Chapter 13 was the real program on made-up draws. No network, no ssh, no GPU, one test process at a time.
- No commit, push, branch, stash, `git remote`, `git config` or `git clone`. In my scratch trees I ran `git init` and `git read-tree`, because the set-up program needs a repository.
- At most two trees at once. `/tmp/l115a_scratch` was mine and is removed.
- Nothing here measures hit rate, and nothing was judged by whether a seed is found.

Files: `probes/` (`a1/` holds the earlier attack's probes with the folder name changed), `logs/`, `refit_watcher_loop.diff`, `SHA256SUMS`.
