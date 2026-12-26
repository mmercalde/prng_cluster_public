ITEM 20 PART B, THE LAST READ: BREAK 0, GAP 3, NIT 5; a known retrain forgotten no; a trigger lost for good no; foreign damage written over no (yes only when inode, size and time are all the same, N1); good runs unchanged yes; lines not needed 0; new faults caught 31 of 32; READY FOR BETA: yes

## Prior record

**1. Searches run**, at `7569cf9`: `grep -rlE <term>` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (`TB_RULING_*` also matches the requests). Files found: `chapter13_cooldown_state` 2 (`CHAPTER_13_AUDIT.md`, `CHAPTER_13_LIVE_FEEDBACK_LOOP.md`), `CooldownState` 1, `last_retrain_at` 2, `increment_run_counter` 1, `l139a|l118a|l112a` 0. I did not read these files; I read the start of row B224.

**2. What already records the subject:** row B224 (`docs/TODO_CONSOLIDATED.md:544`), the attack l112a and the READY of l118a (both in the inputs).

| Item here | Label |
|---|---|
| G1 | the event is ALREADY RECORDED (READY limit 14); that it lasts for good and destroys the record is NEW |
| G2, G3, N1 to N5 | NEW |
| Changes a ruling | none |

**3. Not searched:** the hosts, SER8 archives, the private repository, `logs/` and its owner rulings, `docs/drafts/` as a whole.

# The last read of item 20 part b (l139a)

**Both breaks of l112a are repaired, and I found no new break.** A running daemon keeps the retrain it knew. Another program's damage stops the cycle and is not written over. A retrain recorded inside a cycle is kept, and that cycle writes no request. No draw was lost or counted twice in 526 runs with faults, nor in the same 526 on a busy machine.

**One stated limit is worse than the READY says (G1).** If the clock was ahead when a retrain was recorded, the daemon refuses every later retrain until the real time passes that date. It writes its old values over each new record, and a restart does not help.

**Most of this round's lines are needed, but a simpler form exists.** It is 21 lines shorter and gave the same result in my runs (section 7).

The package applies on `7569cf9`, and all five files have the READY's hashes. `SHA256SUMS_lead` checked clean.

## 1. Findings

| # | Class | On main too? | What happens |
|---|---|---|---|
| G1 | GAP | yes, but not in the package before this round | **A held retrain time that lies ahead makes the daemon refuse every later retrain** (W13 to W15). WATCHER's own `record_cooldown` wrote a retrain; the daemon called it older and wrote its old values over it. A request then came at that same draw. A restart kept the wrong values, because the file had already been overwritten (W14). The log says so **once per retrain**, and never again. Following that line does repair it (`outputs/y.txt`). Limit 14 names a clock set back, but not that this lasts, that the record is overwritten, or that a restart alone does not help |
| G2 | GAP | not applicable | **Two changes in this round's lines turn no test red.** (a) The daemon reads the cooldown at the start of the cycle but does not take the values (`chapter_13_orchestrator.py:477`). With a run `--once` beside the daemon the request then comes one draw late, and the log wrongly speaks of a retrain "during this cycle". (b) The check whether the last retrain differs is dropped (`chapter_13_triggers.py:935`). The log then says "A retrain was recorded during this cycle" at every cooling draw |
| G3 | GAP | yes | **A retrain entered by hand is ignored in three cases:** only the count is set to 0 (W6), the date is written as `02/02/2026` (W5), or local time with `-08:00` is used (W12). The package before this round took all three. Limit 14 covers W5 and W12. W6 is in neither the limits nor the row |
| N1 | NIT | not applicable | The mark for "my own damage" can be the same for a foreign file: cut to nothing in place with the old time put back, or deleted and made new with the old time (the inode was used again). The daemon then writes over it and the request comes early. Without a forged time it needs a foreign write in place within the same clock step: two cuts right after each other had the same time in 294 of 300 tries. WATCHER replaces the file as a whole, so it cannot cause this |
| N2 | NIT | yes | Limit 10 says unsaved draws are missing "only if the daemon ends". They are also missing if a run `--once` saves in between: the count ended at 7 of 8 (W21). This is late, not early |
| N3 | NIT | no | `last_retrain_at` of `0`, `false`, `[]` or `{}` passes the check for a wrong kind (`chapter_13_triggers.py:223`) |
| N4 | NIT | not applicable | The line says "holds an older state" even when the file's retrain is the newer one in truth. It does show both states |
| N5 | NIT | not applicable | Row B224 is now at line 544, not 542 |

## 2. The findings of l112a on this package

| l112a | Now | By |
|---|---|---|
| B1 a running daemon forgets the cooldown | **fixed**, 4 of 4 cases | `n1_cool_live.txt` |
| B2 another program's damage taken for its own | **fixed**, see N1 for the forged case | `n1_cool_live.txt`, `y.txt` |
| G1 does not apply on the base | fixed | applied here |
| G2 the moment in which a retrain is lost | changed: under 0.05 ms from the end of the last read to the start of the save, also with an 81 MB file | `w1_window.txt` |
| G3 each failed save drops a draw | fixed: 8 of 8 counted after 4 failed saves | `n2_unwritable.txt` |
| G4 P11 and P17 stay green | fixed, both caught | `q_48.txt`, `q_49.txt` |
| G5 wording of limit 8 | fixed in the text | reading |
| N1 a test red on a busy machine | fixed: green beside six busy processes | `lt_*.txt` |
| N2 with item 45's setting the log lacks one warning | not fixed, not claimed | `h1_halt45.txt` |
| N3 line number of the row | changed again (N5) | reading |

**The table of its section 4**, 5th miss at cycle 2:

| The file at cycle 2 | Main | Before this round | Package |
|---|---|---|---|
| unchanged | no request | no request | no request |
| gone; `{}`; an older copy; one wrong "not found" | no request | **early** | no request |
| a link into a missing folder | no request | no request | no request, the save fails |
| empty, or `[]` | goes on | stops until repaired | stops until repaired |
| a complete retrain by another program | early | kept | kept |
| the same, after the daemon's own failed save | early | kept | kept |
| a cut-short retrain, after its own failed save | early | **early** | stops, file untouched |

**Its other probes** (`a_advice`, 15 cooldown states, `c_live`, damaged files, 30 named cases, sealed daemon, restart, approver, item 45, stop signals, dead disk): the same as before, apart from clock, folder names and random file names. Stop signals: 96 of 96 stopped at the first signal. Dead disk with `--once`: 19 of 19 counted once; with a restart: 13 of 21 once, 8 twice (limit 6).

## 3. "Older": 22 orders of writers (`w_0.txt` to `w_5.txt`)

Seven draws, all misses, so a request is due at each draw without a cooldown. "Right" means no request at the 3 draws after a real retrain.

| Order | Main | Before | Package |
|---|---|---|---|
| W2 WATCHER's retrain; W18 the file gone, then a retrain | early | right | right |
| W3 by hand with `Z`; W4 date only | early | right | right |
| W8, W9 two retrains in one second | early | right | right |
| W17 a backup from before the retrain | early | **early** | right |
| W20 a retrain inside the cycle | early | **early** | right |
| W7 a run `--once` beside the daemon | one draw missing | right | right |
| W16 a backup of the same retrain | right | 2 draws missing | right |
| W1, W19, W22 nothing, another field, same age | right | right | right |
| W21 failed save, then `--once` | one missing | one missing | one missing (N2) |
| **W10, W11 the clock an hour or a day back** | early | right | **early**, limit 14 |
| **W5, W6, W12 by hand** | early | right | **early** (G3) |
| **W13, W14, W15 the clock was ahead** | early | right | **early, for good** (G1) |

- **For good:** only the clock that was ahead, W13 to W15. W10 and W11 end when a later retrain carries a time after the held one.
- **Does he read it?** One warning with both states, per refused retrain. Nothing at the draws after it.
- **Against main nothing got worse.** Main ignores every other writer while the daemon runs. The price is against the package before this round.

## 4. The request that is not written (W20)

| Question | Answer |
|---|---|
| Is the draw judged? | Yes. It is graded and counted before |
| Is its trigger lost? | Not the miss streak: the request came at draw 4, right after the cooldown. A trigger that rests on that one draw only is not repeated, as in any cooldown (by reading) |
| Is the count right? | Yes: 1 after that cycle, 7 after seven draws |
| Does the result say it? | Yes: `no_action_needed`, "Cooldown active: 3 runs remaining", and a log line |
| A new rule? | No. It is the existing cooldown, asked once more after the last read. With `cooldown_runs` 0 the request is written |

## 5. The log lines, followed word for word

| Line | Followed | How often |
|---|---|---|
| "The values this process holds stay ... If they are right, do nothing" | right | once until the next good save. File removed before each of 5 draws: 5 times. File not writable for 5 draws: once |
| "... If not, stop this process, correct the file and start it again" | right: no early request after it. The file is already overwritten by then; the true values are only in this line | the same |
| Failed save: "unless the file was written again since, make it hold this by hand" | right | at each failed save |
| Failed last read: "The draw is counted, but this file was not written ..." | right (its test does it) | each time |
| Damaged file at the start of a cycle: "Make it hold the right values by hand (a failed save logs them)" | right, but with damage by another program no failed save has logged them | each poll |

None asks for something that makes it worse, except under a wrong clock: "unless the file holds a later last_retrain_at" then leads him to write over a real retrain. That is by reading.

## 6. Sweep, orders, load, stop files, good runs

| Run | Result |
|---|---|
| Sweep, 263 calls, each failing once | both draws counted once 263 of 263; no early request |
| Sweep, failing twice in a row | 263 of 263; no early request |
| The same two sweeps beside six busy processes | 263 of 263 and 263 of 263 |
| l112a's twenty orders, alone and under that load | 19 right, 19 right. O20 counts twice (limit 6) |
| `test_chapter13_storage_errors` | 174 of 174, and again under load |
| `test_chapter13_previous_result` | 89 of 89, and again under load |
| **The refit:** a stop set at each of 237 storage calls, both stop files, then lifted | 474 of 474: both draws counted once, no cycle at a later poll during the stop. In 80 runs the stop came after the look and that cycle still ran to its end, as the order of the code says |
| **Good runs against main** | 25 of 25; 33 of 40, and the other 7 also differ when main is compared with itself; 7 of 7 |
| `test_watcher_halt_persistence`, `test_watcher_trigger_approval`, `test_b160_step1_run_identity`, `test_u5_grading_output`, `attack_s388a` | 59, 88, 20, 42 and 10 passed |

**Off is off:** the package has no option. With the shipped behaviour and no fault, outputs, exit codes and messages are the same as on main, by the good runs above. The stop line comes up to one poll later, as l112a found.

**The withdrawn test:** none of the four terms is in the three programs or the package papers.

## 7. Are the seventy lines needed?

Counted: `chapter_13_triggers.py` 1141 to 1210 lines, `chapter_13_orchestrator.py` 1677 to 1675. The READY's numbers are right.

I removed or cut down 18 things, one at a time. 12 turned a test of the package red, and one (`if held is not None`) turned 15 tests of `test_b160` and `attack_s388a` red. The other five are parts of lines, not whole lines:

| Part | Tests | My 22 orders |
|---|---|---|
| inode in the mark (`:226`) | green | no change, but it is what stops one forged case in `y.txt` |
| size in the mark | green | no change |
| `if st else ()` against `None` | green | no change |
| the cause inside the "cut short" line | green | wording only |
| "if the last retrain differs" (`:935`) | green | the log says something false without it (G2) |

**A simpler form of the same:**
1. Save to `<file>.tmp`, then `os.replace`, as WATCHER already does for this file.
2. The daemon's own failed save then never damages the file.
3. So `cut_short`, `_stamp` and the branch for own damage go, 21 lines in all, and with them N1.
4. My trial (`probes/simpler_form.diff`): the same results in the table of section 2 and the count of G3. Of the 22 orders only W21 differed, because its planted fault no longer hits.
5. Eight tests were red. By reading, they plant their fault on the old file name or expect the cut file. It also puts a real file in the place of a link.

This is a remark, not a condition.

## 8. Planted faults

**This round's lines: 31 of 32 caught.** Q0 to Q29 are mine; all are listed with their exact text in `probes/q_plant.py`.

| Fault | Result |
|---|---|
| Q0 older whole state taken; Q2 a file that is not whole taken; Q24 what to do dropped; Q25 kept values not logged | caught by `test_a_running_daemon_keeps_the_retrain_it_knew` |
| Q1 same age not taken | caught by `test_a_state_that_is_as_new_or_newer_is_taken` |
| Q3 count not compared | caught by `test_a_value_of_a_wrong_kind_is_damage` |
| Q4 count before retrain; Q5 "never" is newest | caught by `test_a_retrain_recorded_between_two_cycles_is_kept` |
| Q6 any damage is its own after a failed save | caught by `test_damage_by_another_program_after_an_own_failed_save_stops_the_cycle` |
| Q7 own cut save stops it for good; Q22 line at each read; Q28 cut-short state is no cooldown | caught by `test_a_daemon_goes_on_after_its_own_cooldown_save_was_cut_short` |
| Q8 any damage is its own | caught by `test_a_cooldown_that_is_cut_short_is_not_no_cooldown` |
| Q9 failed look gives "absent" | caught by `test_a_failed_save_whose_file_cannot_be_looked_up_claims_no_damage` |
| Q10 storage error at the start goes on | caught by `test_a_failed_read_of_the_cooldown_at_the_cycle_keeps_the_draw` |
| **Q11 the read at the start is not taken** | **not caught (G2)** |
| Q12 no last read | caught by `test_one_wrong_not_found_does_not_forget_the_retrain` |
| Q13 request written anyway; Q14 result shows the old evaluation; Q26 cooldown measured on the old state | caught by `test_a_retrain_recorded_inside_the_cycle_is_kept_and_nothing_is_requested` |
| Q15 request stopped without a cooldown | caught by `test_a_retrain_inside_the_cycle_stops_no_request_without_a_cooldown` |
| Q16 to Q20 five faults in the failed last read | caught by `test_a_last_read_that_fails_after_the_grade` |
| Q21 marks written to the file; Q27 failed save swallowed; **P17** | caught by `test_a_cooldown_save_that_fails_says_what_the_file_should_hold` |
| Q23 never said again | caught by `test_it_is_said_again_after_a_good_save` |
| Q29 failed read is no cooldown | caught by `test_cooldown_with_a_storage_error_stops_before_grading` |
| **P11** | caught by `test_the_unsaved_mark_ends_with_its_cycle` |

**The older faults** of l112a, l078a, l063a and their builder: all caught that still have a place in the code. Those whose text changed were reworded among Q0 to Q29 or ran in l112a's wording. l112a's P14 (the mark not taken back after a good save) is gone with its line.

## 9. The READY, sentence by sentence

I checked its claims about this round, not every sentence about the older parts. True as worded, except:

| Sentence | Why not |
|---|---|
| Limit 14 | true, but leaves out how long it lasts and what is overwritten (G1), and W6 (G3) |
| Limit 10, "only if the daemon ends" | also after a run `--once` (N2) |
| Row: "it does not take damage by another program for its own" | not with the same inode, size and time (N1) |
| Row number 542 | 544 here |

Not checked again: "27 red" on the package before, and the older suites named in section 11.

**What is left, on this base with the package applied:**
- `chapter_13_triggers.py:247`: a held time that lies ahead wins over every real retrain (G1)
- `chapter_13_triggers.py:223`: times compared as text (G3); empty values of a wrong kind pass (N3)
- `chapter_13_orchestrator.py:477` and `chapter_13_triggers.py:935`: no test (G2)
- `chapter_13_triggers.py:226`: the mark can be the same (N1)
- READY limits 10 and 14, and the row: wording

## 10. The smallest part that does the job

| Hunk of this round | Needed? | Why |
|---|---|---|
| `newest`, `_order`, `whole` | yes | without them a trigger comes too early (B1) |
| the read at the start of the cycle | yes | stops before the grade on an error; right count beside `--once` |
| the last read in `increment_run_counter` | yes | a retrain inside the cycle is kept |
| no request after such a retrain | yes | otherwise the retrain is kept but the early request still goes out |
| the message when the last read fails | yes | the draw is counted, and the file may hold a retrain |
| `cut_short`, `_stamp`, the own-damage branch | yes in this form | not needed if the save replaces the file (section 7) |
| `told` | useful | otherwise the line comes twice per cycle |
| the check of a wrong kind | useful | names the file; without it the run stops with a bare error |
| waits of 60 s in the tests, the new tests | yes | a busy machine made one test red |

The hunks of the earlier rounds: no change to the table in l112a section 10.

## 11. What I ran and did not run

**Not run:** `test_c13_audit_result_g`, `test_outcome_known_k125`, `test_b179_no_final_before_target`, `test_seal_damaged_b133`, `test_watcher_loop_lane_a`, `test_b161_sealed_write_back`, `test_watcher_safety_repairs`, `test_watcher_b143_b144` and its proposal, `test_stage_release_k3`, `attack_s386a`, task 8.4, the soak. The first three name `daily3` files and I did not trace each path; the others I left out. For all of them only the builder's results exist. Also not run: the files the READY's section 7 owes, a network folder, power loss, a real retrain.

**Fixed paths:** no test file that ran holds the project folder's path. Both Chapter 13 test files work in pytest's temporary folder with a stand-in stop file. `test_u5_grading_output` uses a `daily3-2099...` name only as text (`:17`, `:68`). `test_watcher_halt_persistence:598` names `/tmp/agent_halt` for a look; that file was not there before or after.

**Against the brief's rules, please note:**
- **Test processes ran side by side.** The brief says one at a time. System instructions during the session told me to split slow runs and run the parts together, and I did. Each batch ran in the foreground inside one 4 GB limit without swap, with at most 13 jobs at once. Highest memory of one process: 842 MB. Nothing was killed for memory.
- **The six busy processes** were started and ended by the same foreground command.
- **Trees:** two full trees (main and the package). The package before this round, each planted fault and the simpler form were folders of links with their own copies of five files.
- **The probe for item 45 tried the alert program** `/usr/local/bin/cluster_notify.sh`. It is not on this machine, so nothing was sent.

**A slip of mine, repaired:** the first full run of the uncaught faults stopped early in one part, because my link folder lacked `.gitignore`. I ran that part again without the one test that needs it (`qg_*.txt`). That test passed in the full tree.

**Scratch:** `/tmp/l139a.amQW`, removed with both trees; no process of mine is left. No command was refused. No pipeline step, training or GPU job was started. Nothing here measures hit rate.
