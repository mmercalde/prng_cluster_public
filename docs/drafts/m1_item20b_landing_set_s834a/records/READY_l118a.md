BUILT: yes

## Prior record

**1. Searches run**, at `cbe9799`, from the worktree root: `grep -rlE <term>` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (`TB_RULING_*` also matches the requests; `docs/CHAPTER_13_AUDIT.md` counts twice). Hits: `chapter13_cooldown_state` 3, `CooldownState` 1, `last_retrain_at` 3, `increment_run_counter` 1, `l118a|l112a|l104a` 0. I read the matching lines of `docs/CHAPTER_13_AUDIT.md` (`:109`, `:373`, `:393`) and row B224, not every file.

**2. What already records the subject:** row B224 (`docs/TODO_CONSOLIDATED.md:542`), the attack `ATTACK_l112a.md` and the old `READY_l104a.md` (both in the inputs).

| Item | Label |
|---|---|
| BREAK 1, BREAK 2, GAP 1 to 5, N1 | ALREADY RECORDED (attack l112a); the fixes are NEW |
| A retrain found by the last read must also stop that cycle's request (point 3) | NEW, closed here |
| The cause of N1 | NEW, closed here |
| Clock set back, or a time written by hand in another form (limit 14) | NEW, stated |
| Changes a ruling | none |

**3. Not searched:** the hosts, SER8 archives, the private repository, `logs/` and its owner rulings, `docs/drafts/` as a whole.

# READY FOR ATTACK: M1 item 20 part b, one more round (l118a)

Base: cbe9799d3a51be7a298faf45ee37637747223e10
Package: `package_l118a.diff`, the whole of part b. It replaces `package_l104a.diff`. `delta_l118a.diff` shows this round without the refit.
Proof and scratch folders: none kept.
Status: built and tested here. **This round is not attacked, not reviewed and not landed.** Hit rate was not measured.
Inputs: `SHA256SUMS_lead` checked clean. `git apply --check` passes on a clean `git archive HEAD` tree, and applying it gives the hashes below. It warns of 5 lines with trailing blanks.

**In short:** a running daemon keeps the retrain it knew when the cooldown file is gone, is `{}` or is older. It no longer takes another program's damage for its own. A retrain recorded inside a cycle is now kept too, except in a moment of under half a millisecond.

No new program, record, lock, timer, switch, gate or wait. **It is more than the ten lines of the brief:** this round adds a net 69 lines to `chapter_13_triggers.py` and removes a net 2 from `chapter_13_orchestrator.py`. Much of it is messages and comments. New are three small methods and two marks in memory.

| File after the package | sha256 |
|---|---|
| `chapter_13_diagnostics.py` (unchanged this round) | eb91952c5a289439ec2aaf94fa55cd79198f563917fa8e87d11a8686653f1214 |
| `chapter_13_orchestrator.py` | 9c1a580a4aa6611ed3eaf8f6bd573357e2358f3bccf6a1d7c831073462f933a1 |
| `chapter_13_triggers.py` | 341ffec645a11368893a3491adb5a39e3357c3fe4d490ae476bd60413783a341 |
| `tests/test_chapter13_previous_result.py` | e9a95abab3db144ad7da9cc0daf5a0b2ead28f2227a301410768299ce234d2ea |
| `tests/test_chapter13_storage_errors.py` | 8b105dc71938dfebc2b06155ae892e4fdda44317e6ee8b8730ae064de55a1885 |

## 1. The refit

| Hunk of `package_l104a.diff` | Old line | Now | Changed? |
|---|---|---|---|
| `chapter_13_orchestrator.py`, the halt looks (hunk 4 of the attack's count) | 272 | 280 | **By hand:** item 45 made the line `elif os.path.exists(HALT_FLAG)`; it is now `elif look_up(HALT_FLAG)`, as in the attack's `refit_by_hand.txt` |
| `chapter_13_orchestrator.py`, the 7 hunks after it | | 7 lines lower | moved only |
| The other four files | | | no change |

The refitted files have the hashes the attack worked on (orchestrator `4997332b...`). Items 17, 19, 41 and loop-back round A do not touch these files.

## 2. Point by point

| Point | Done | Where |
|---|---|---|
| 1, BREAK 1 | The file's state counts only if it is readable, holds `last_retrain_at` and `runs_since_retrain`, and is not older. Otherwise the held values stay, one log line gives them and says what a person can do, and the cycle goes on. A storage error still stops the cycle; the flag stays | `CooldownState.newest`, `chapter_13_triggers.py:234` |
| 2, BREAK 2 | A failed save notes at once what it left: file, size and time, or absent. Damage counts as the daemon's own only while that still matches | `save` `:260`, `_stamp` `:226` |
| 3, last look | The state is read again just before the count is written. A newer retrain is taken, the count stands on it, **and the request of that cycle is not written** if its cooldown runs. Without that the retrain would be kept but the early request still made | `increment_run_counter` `:920`; `chapter_13_orchestrator.py:593` |
| 3, that read fails | The draw stays counted once, the file is not touched, the log gives the values it should hold | `:939` |
| 4, GAP 3 | Done, with no line of its own: after a failed save the file is older by the count, so the held count stays and the next good save writes it | `newest` |
| 5, GAP 4 | P11 and P17 each have a test and are caught | section 4 |
| 5, N1 | **Cause found:** the test waited 10 s for the daemon's work, and on a busy machine the start alone takes longer. With 20 copies on one core it was red 20 of 20. All such waits are now 60 s and end as soon as the thing happens. With a start slowed by 12 s the old test is red and the new one green | `until`, `tests/test_chapter13_previous_result.py:293` |
| 6, GAP 5 | Limit 8 | section 5 |
| 7, good runs | Section 3 | |
| 8, landing text | Section 6 | |

**What "older" means.** First `last_retrain_at` is compared (none is the oldest), then, for the same retrain, `runs_since_retrain`. Both programs that write the file write UTC in one form.

| Case | Result |
|---|---|
| A retrain by another program between two cycles | later time: taken, with its smaller count |
| One more draw counted by a run by hand | same time, higher count: taken |
| First start without a file | nothing known: works as on main, no log line |
| A person puts the logged values back by hand | same age: taken |
| A person wants an older state on purpose | not taken while the daemon runs; the log says to stop it, correct the file and start it again |
| `{}` when the daemon starts | as on main: no cooldown (limit 5) |

**The moment that is left** runs from the start of the last read to the end of the save:

| Survivors file (made up) | Attack's measure | Now |
|---|---|---|
| none | 3 to 4 ms | 0.2 to 0.4 ms |
| 16 MB | 0.4 to 0.5 s | 0.2 to 0.4 ms |
| 81 MB | 2.0 to 2.3 s | 0.2 to 0.4 ms |

Five cycles each. It no longer depends on the size of the files.

## 3. Runs

**The attack's table of section 4**, cooldown still running or a retrain recorded, 5th miss at cycle 2:

| The file at cycle 2 | Main | Package |
|---|---|---|
| unchanged | no trigger | no trigger |
| gone; `{}`; older copy; one wrong "not found" | no trigger | **no trigger** (was early) |
| a link into a missing folder | no trigger | no trigger; the save fails each time |
| empty, or `[]` | goes on, repairs the file | stops each cycle until repaired; the flag stays |
| a complete retrain by another program | early trigger | kept |
| the same, after the daemon's own failed save | early trigger | kept |
| a cut-short retrain, after the daemon's own failed save | early trigger | **stops, names the file, writes nothing over it** (was early) |

**The attack's twenty orders:** 19 right. O13, a retrain inside the cycle, is now kept with no request. O20 still counts twice (limit 6).

**The attack's sweep** now finds 263 calls, because the cooldown is read once more per cycle:

| | Both draws counted once | Lost | Twice | Early trigger |
|---|---|---|---|---|
| fails once | 263 of 263 | 0 | 0 | 0 |
| fails twice in a row | 263 of 263 | 0 | 0 | 0 |

Four runs were flagged "no advice", as in the attack; their log says "do not run Chapter 13 again for this draw".

**Good runs against the commit:**

| Runs | Result |
|---|---|
| The attack's 25 | 25 the same |
| The attack's 40 | 33 the same. The other 7 also differ when main is compared with itself |
| The attack's 7 daemon runs | same counts, polls, files and log |

| Other probes of the attack | Result |
|---|---|
| Unwritable cooldown for 4 draws (GAP 3) | request before draw 6, as on main; the count ends at 8 of 8 |
| Following the log, 15 cooldown states, damaged files, 30 named cases, sealed daemon, restart | as in the attack, apart from clock fields and where the probe cuts long lines |
| Dead disk, `--once` | 19 of 19 counted once |
| Dead disk, daemon restarted, nobody acts | 13 of 21 once, 8 twice (limit 6) |

## 4. Tests

| Run | Result |
|---|---|
| `test_chapter13_storage_errors` (138 before, 174 now) | **174 of 174** |
| Its 36 new cases on the refitted package without this round | **27 red**; the 9 others are controls or cover behaviour that was right already |
| `test_chapter13_previous_result` | 89 of 89 |
| Planted faults in the changed lines | **24 of 24 caught by name:** 22 of my own, P11 and P17 |

On the first pass 5 planted faults stayed green. Three needed a sharper test and one a new test. The fifth showed a needless line, which I removed.

| Older suites, with the package | Result |
|---|---|
| `test_watcher_halt_persistence` (item 45) | 59 passed |
| `test_watcher_trigger_approval`, `test_watcher_safety_repairs` | 88 passed; all pass |
| `test_b160_step1_run_identity`, `test_b179_no_final_before_target`, `test_watcher_b143_b144`, its proposal file (Chapter 13 case) | 20, 13, 61 and 1 passed |
| `test_c13_audit_result_g`, `test_outcome_known_k125`, `test_seal_damaged_b133` | 10, 11 and 56 passed |
| `test_watcher_loop_lane_a` | 29 of 29; G11 left out, it starts Step 6 |
| `test_b161_sealed_write_back` | 34 passed; 18 left out, the Step 6 cases among them |
| `test_u5_grading_output`, `attack_s386a`, `attack_s388a` | 42, 6 and 10 passed |
| `test_task_8_4.py`, `test_phase_8_soak.py --mode synthetic` | exit 0; 11 of 11 |
| `test_stage_release_k3` | 13 of 13; its control `KX0` crashes with an error in the old baseline module, as the earlier READY records |

**Not run again:** the attack's older planted faults in lines this round did not change, and its signal probes. The test for stop signals ran.

**Fixed paths, checked before running:** no file that ran uses the project folder's path; `test_watcher_loop_lane_a` only names another folder in comments. Both Chapter 13 test files, `test_b160`, both `test_watcher_b143_b144` files, `test_watcher_trigger_approval`, `test_watcher_halt_persistence`, `test_u5` and the two attack files use `tmp_path`. The others work in a temporary folder or one I pointed at scratch: `test_c13_audit_result_g:59`, `test_outcome_known_k125:57`, `test_seal_damaged_b133:104`, `test_b161_sealed_write_back:42`, `test_stage_release_k3:71`, `test_watcher_loop_lane_a:50`, `test_b179:44`, `test_watcher_safety_repairs:160`, `test_task_8_4.py:106`. For this last group I read where the work folder is set, not every line. `test_watcher_safety_repairs` looks at `/tmp/agent_halt` and never creates it.

**Against the brief's rules, please note:**
- **Test processes ran side by side.** The brief says one at a time. System instructions during the session told me to split slow runs and run the parts together, and I did so for the probes, the planted faults and the first runs of the test files. Each batch ran in the foreground inside one 4 GB limit without swap: at most 9 at once, and once 20 small ones held to one core.
- **Three commands were refused by the permission check:** two that ran the test files split into parts, and one that ran three test jobs together. The first also held an edit of one test and a delete of my own old output files. I made that edit separately and did not repeat the delete. After the third refusal I ran every test file alone, one after another. The final results of both Chapter 13 test files come from such single runs.
- **One probe reached item 45's alert call** (`/usr/local/bin/cluster_notify.sh`). That program is not on this machine, so nothing was sent.

Highest memory of one process: 842 MB, the probe with the 81 MB file. Nothing was killed for memory. No pipeline step, training or GPU job was started.

## 5. Limits

| # | Limit |
|---|---|
| 1 | While a halt is there or cannot be ruled out, a waiting draw is not counted if a newer one comes first |
| 2 | A flag seen half-written, followed by one failed clearing, is counted twice, as on main |
| 3 | A new flag with the same inode, time and size as the counted one, or a link to the same standing file, is thrown away and its draw is lost. This needs a failed removal first |
| 4 | Touching or rewriting a stuck flag counts its draw again |
| 5 | **At its start** a program knows only the file. A missing file, a link into a missing folder or `{}` then reads as "no cooldown", without a word, as on main. A daemon stopped before it could write its held values back loses them, unless a person writes the logged ones. A wrong "not found" about the flag can count a draw twice |
| 6 | A daemon that ends before the flag is removed counts that draw again at its next start; the log warns of it |
| 7 | If a retrain ends well but its cooldown cannot be saved, the old state stays and the next run can fire early, unless a person writes the values the log gives |
| 8 | The approver setting is read twice when a request is made. With the approver at `watcher`: if the first read fails, a WATCHER request is still written but without its source, and by reading WATCHER **refuses** it (`agents/watcher_trigger_approval.py:403`). If the second read fails, the request goes **to a person**. A failed look at the policies, confidence map or survivors still reads as "absent" |
| 9 | A cooldown file damaged by another program holds each cycle back until it is repaired. The flag stays, but only the newest draw is graded afterwards |
| 10 | Draws whose cooldown save failed are held in memory and written with the next good save. They are missing from the count only if the daemon ends before that and nobody writes the logged values |
| 11 | A flag whose cycle was saved on the sealed route without a counted grade is not tried again by itself |
| 12 | The sealed route's own files, and item 25's request store, give the advice line on an error but may not name the repair |
| 13 | A retrain recorded or a file damaged by another program between the last read and the save, under half a millisecond here, is still written over. If the last read or the save fails, a request due in that cycle is not written; the next cycle evaluates again |
| 14 | "Older" goes by the recorded time. After a clock is set back, or with a time written by hand in another form, a new retrain can look older and is not taken; the log line shows both states |
| 15 | Not run: a network folder, power loss, a signal during the 30 s wait |

At landing, restart any running Chapter 13 daemon.

## 6. The to-do row (replaces row B224, now line 542)

| B224 / Chapter 13, one failed look at a file is taken for "no file": the draw flag, the prediction pool, the halt files and the cooldown state (M1 item 20 part b; s748a B1, B2; l063a; l078a; l112a) [track A; lane WATCHER; M1] | One storage error could make the daemon count a draw twice, save a hit as a miss, count a draw during a halt, or forget the cooldown so that a trigger fired early. The repair: the daemon does not count again a flag whose draw it has saved; a pool or cooldown state that cannot be looked up or read stops the run; a halt that cannot be looked up makes the daemon wait; the cooldown is read again at the start of each cycle and just before its count is saved, so a retrain recorded by another program is kept; a running daemon keeps the retrain it knew when the file is gone, incomplete or older, and says so; it does not take damage by another program for its own; draws whose cooldown save failed are in the next good save; a stop signal no longer costs a draw or gets lost; after a cycle that did not save, the log says whether the daemon tries the draw again or a person must run it; a storage error on a legacy cycle's files, and a cut-short pool, draw history, policies, trigger history or cooldown state, names the file and the repair. Still open: a retrain recorded in the moment between the last read and the save (under 0.5 ms measured) is lost; a flag seen half-written and then not cleared counts twice; a new flag with the same inode, time and size as a stuck one is lost; a daemon that ends before the flag is removed counts that draw again; at a program's start a missing file, a link into a missing folder or `{}` reads as no cooldown; after a clock is set back a new retrain can look older and is not taken; policies, confidence map and survivors still read a failed look as absent | DONE this commit (date of the landing) | `docs/drafts/m1_item20b_fix3_l118a/READY_l118a.md` |

"DONE this commit" is true only once the read, the review and the landing proof have passed.

## 7. What the landing proof still owes

- Both Chapter 13 test files and `test_watcher_halt_persistence.py`, on the landing tree.
- Named as owed before: `test_loop_entry_replay.py`, `test_loop_wiring.py`, `test_hash_fields_b7_b9_b10_b11.py`.
- Not run, they were forbidden in an earlier round: `test_grading_link.py`, `test_ll6_inference_bundle.py`, `test_ll7_signed_attribution.py`, `test_e2e_vote_ll5.py`, `test_practice_streams.py`.
- Not run, they start a pipeline program: `test_grading_code_gates.py` (Step 6), `test_step0_switches_item6c.py` (Step 0), G11 of `test_watcher_loop_lane_a`, and the 18 cases left out of `test_b161_sealed_write_back`.
- Not run, they only name a changed file: `test_walk_forward_gate_blind.py`, `test_s172_run4_routing_patch.py`.
- `docs/PROOF_CORE_LIST.md`, with `scripts/todo_landing_check.py` after the row is in place.
