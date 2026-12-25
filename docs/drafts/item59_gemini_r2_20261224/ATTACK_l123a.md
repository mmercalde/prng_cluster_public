# ATTACK l123a, M1 item 59, the last round (cx-la59)

Base: `a2341e600`. First command printed `a2341e6`. `sha256sum -c --quiet SHA256SUMS_lead`: exit 0.
The package was built on `cbe9799`; the commit between the two adds only review-exchange files. It applies here with no offset, and all ten file hashes match READY.

## Prior record

Searches. S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (`TB_RULING_*` covers the requests).
- `grep -rlE 'retrain_grade|retrain_histories|run_pending' S`: the item 25 request to Gemini.
- `grep -rlE 'HISTORIES_PREPARING|RETRAIN_REFUSED|RepairableRefusal|RetrainHalted' S`: none.
- `grep -rlE 'LAUNCH_UNRESOLVED|INTERRUPTED_BEFORE_HANDOFF' S`: Gemini's item 25 review; its lines on reboot (`:49`, `:71-74`) read.
- `grep -rlE 'l114a|la59|ITEM59|l109a' S`: none.
- Handoff v1.4a, lines on item 59; READY_la59; ATTACK_l114a.

Labels:
- NEW: BREAK 1, GAP 1 to 5, 7 and 8, NIT 1 and 2.
- ALREADY RECORDED: GAP 6 in part (l114a, "the ordinary pipeline still owns the loop-back window"); GAP 9 in part (l114a, BREAK 1 and GAP 4); everything in section 7.
- CHANGES A RULING: none.

Not searched: VM101, SER8, the rigs, the private repository, the owner ruling file. The patches of items 43, 47 and 54, and l109a's own cases, are not in the inputs or the repository.

## Result

**BREAK 1, GAP 9, NIT 2. READY FOR GEMINI: no.**

- **The three breaks of l114a are closed,** at every entry, by run.
- **One approval never ran twice** in 11 kill points. His rejection counted in all six moments tried.
- **Off is off:** 468 scenarios, no difference in exit codes, printed text, calls or files.
- **What is wrong now is the waiting.** A refused approval is kept and tried again at every look. If the cause changes, he is not told (BREAK 1). Every look also leaves a folder (GAP 2).
- **One test on main turns red with this package,** and READY does not say so (GAP 1). It will show up in the landing proof.

The switch ships off, and BREAK 1 needs it on. Nothing here measures hit rate.

## Break

**BREAK 1. He is told the first reason only. A second, different reason is never told.**
- The notice is sent once per approval; the reason is not compared (`agents/watcher_trigger_approval.py:883`, `notice_once` at `:396`). The log line is left out as well while no step has run (`agents/watcher_dispatch.py:616-624`).
- Run: Step 5's setting is wrong, he is told and mends it, then Step 3's setting is wrong. The store says "Step 3 needs step2_apply=on"; his only message still says Step 5 (`test_g5`). Same with a reservation refusal followed by a wrong setting (`test_b1`).
- The second reason is only in the approval store and `watcher_decisions.jsonl`. From his side he has repaired it and nothing happens.
- Ordinary case: two settings forgotten at activation.

## Gaps and nits

| # | Finding | Shown by |
|---|---|---|
| GAP 1 | `tests/test_watcher_safety_repairs.py` (script form) goes from 21/21 to 20/21. `R3-SCAN` (`:601`) wants exactly 4 calls of `_halt_requested` in the dispatcher; the package has 7. By reading, the package before this round had 6, so it was red then too. READY and l114a do not name it | run on both trees |
| GAP 2 | A kept refusal builds both histories again at every look and leaves the folder: 5 looks, 5 folders. l114a's NIT 1 was one folder per refusal. The daemon looks every 30 s. **Estimate:** 122 KB for 18,000 made-up rows is about 340 MB a day, until he repairs it or the next draw is graded | `test_b2`, `test_f1` |
| GAP 3 | The notice gives a reason but not what he can do. When Step 3 is blocked before its child (a rig not reachable, for example) it says only "The first step did not reach launch"; the cause is in the log | `test_b3`, `test_b5` |
| GAP 4 | An error of a kind the package does not list (a manifest nested too deep, a failed import) is retried at every look with a traceback in the log and no notice. After repair it runs. Before this round the approval was marked unresolved, with a notice | `test_b4` |
| GAP 5 | A kept approval that ran no step can still be used up: by a machine reboot, by any edit of the policy file, or by a change to the request file. A fresh request for that draw is then refused as `CYCLE_ALREADY_APPROVED`. After a reboot he is not told that the first one was closed. No waiting time starts. With the switch off, a stop followed by a reboot does the same | `test_a2`, `test_b7` |
| GAP 6 | With the switch on, `--approve` no longer asks whether a loop-back window forbids the start; with it off it does (exit 3, request stays). It matters once `step1_loopback` is also on. READY no longer says it | `test_g3` |
| GAP 7 | A refusal followed by a new request gives one message per request: 6 requests, 6 messages (section 6) | `test_d1` |
| GAP 8 | 11 of my 26 planted faults and 8 of l114a's 14 are not caught (section 11) | fault runs |
| GAP 9 | A kill between the launch note and the child's first journal line holds every later retrain, also after a reboot. He is told to "reconcile the existing approval"; I found no command for that. Item 25 alone does the same, and this round makes the moment much shorter | `test_a1`, `test_g6` |
| NIT 1 | Chapter 13's manager writes the old request back after a stop, over a newer one that arrived during the build (`chapter_13_triggers.py:763`) | `test_g2` |
| NIT 2 | Several line numbers in READY are a few lines off (`agents/watcher_dispatch.py:63`, `:89`, `:635`) | reading |

## 1. l114a's findings again

Its probes: 23 red then, 12 now (one of the 12 only expects the old outcome word). l046a's adapted file: 17 red then, 16 now.

| Finding | Now | By which run |
|---|---|---|
| BREAK 1, reservation refusal | fixed | `test_r1`, `test_r2`; `test_real_reservation_refusal` |
| BREAK 2, refusal starts the waiting time | fixed | `test_r4`, three causes |
| BREAK 3, stop during the build | fixed | `test_r5`, `test_k4`; `test_halt_during_history_build` |
| GAP 1, two versions in one request | not fixed, stated | `test_h5` |
| GAP 2, release never asked | not fixed, stated | `test_g1` (l114a) |
| GAP 3, approved after the switch went off | not fixed, stated | `test_k5` |
| GAP 4, kill during the build | fixed: runs once after restart | `test_a1[build]` |
| GAP 5, one file started twice | not fixed, stated | `test_w1` |
| GAP 6, faults not caught | changed: 6 of the 14 now caught | section 11 |
| GAP 7, settings list | mostly fixed | section 9 |
| NIT 1, folders left | **worse**, see GAP 2 | `test_k6`, `test_b2` |
| NIT 2, field name | not fixed, stated | reading |
| Another version frozen in the daemon | changed: the approval is kept and retried, not used up | `test_k3` |
| Halt uses up a dispatch request (l046a GAP 3) | fixed | `test_r3` (l046a) |

## 2 and 3. The moment of the launch

| Killed | After restart | Waiting time | Told |
|---|---|---|---|
| before or after the approval is written, after the build, before the launch note | runs 3, 5, 6 once | starts once | nothing to tell |
| after the launch note, before or after the first journal line | nothing runs; every later request held | started | yes |
| after "started" or "ended" of Step 3, before Step 5's line | nothing runs again; closed as interrupted | started | no (item 25's rule) |
| after Step 5's first line | nothing runs again; held | started | yes |

- Can one approval run twice? Not in any run.
- Can a retrain run without its launch on record? Not on WATCHER's path: the note is on disk before the child. Taking that write out is caught by item 25's test (M11).
- Waiting time twice or never? No (`test_e1`). After a refusal it is not started; the next draw's good request runs.
- Held for good? Only GAP 9, with a message. GAP 4 is retried for as long as the cause lasts, without one.

## 4. Told once

| Case | Messages |
|---|---|
| Five looks; five restarts | 1 |
| Two causes, one after the other | 1, the second is missing (BREAK 1) |
| Next draw graded while it waits | 2: the refusal, then the closing |
| Request repaired on disk | 3: refused, changed, and the fresh one refused (GAP 5) |
| Stop during the build | 0; the wait is only in the log |

## 5. His rejection

Nothing started when he rejected: while a refusal waits, after a closed refusal, during a stop, during the build, after a reboot, and before a new request for the draw (`test_c1`, six cases). Item 25 part b's file: 232 passed. l109a's cases were not in my inputs, so they were not run.

## 6. A second request for the same draw

- WATCHER writes no request itself, so it cannot circle alone: 20 looks at one refused request gave one message (`test_d2`).
- The only door I found is Chapter 13 writing a new request for the draw. By reading, its daemon runs one cycle per new-draw flag; a person can repeat `--once`.
- So the bound is the number of Chapter 13 cycles for that draw. Each costs one message, no folder and no waiting time when the version is missing.

## 7. What stays: can it act by an ordinary event with the switches on?

- GAP 1 (two versions in one request): no ordinary way found; Chapter 13 writes both from one record.
- GAP 2 (release not asked): only through a hand-made person request.
- GAP 3 (switch turned off before approval): yes, if he turns the switch off with a request waiting in person mode.
- GAP 5 (one file twice): yes, if the command is given twice.
- NIT 1 (folders): yes, every kept refusal (GAP 2 above).
- NIT 2 (field name): it does nothing.
- Overlapping retrains sharing Step 3's scores: yes, in person mode or beside an ordinary pipeline run. Two WATCHER approvals cannot overlap; one claim guards them.

## 8 and 12. Off is off

| Compared with | Exactly the same | Differ | Differ without the traceback frames |
|---|---|---|---|
| item 25 part b alone | 448 of 468 | 20 | 0 |
| main | 448 of 468 | 20 | 0 |

The 20 are tracebacks of a crash I forced; they name the new function. `person` and `watcher` are both covered. Times, ids and process numbers are masked. `--help` shows the new option.

## 9. The activation list

Followed on the shipped manifests with a made-up version and pin: Steps 3, 5 and 6 run on the request's histories. One item left out at a time:

| Left out | Result |
|---|---|
| Step 5's `holdout_history`; `step2_apply` in Step 3 or Step 5; Step 5's pin | refused by name, no step |
| Item 26's reader | WATCHER waits, `AUTHORITY_UNAVAILABLE` |
| `trigger_approver.retrain` = `watcher` | WATCHER does nothing |
| `retrain_histories.mode` | Steps 3, 5, 6 run on the shared files, without a word |

- **Missing by name:** `trigger_approver.retrain` ships as `person`. The list only says "the existing item 25 approval policy".
- The B35 test goes red with the settings, as READY now says.
- Changing the policy file last closes any approval that is waiting at that moment (GAP 5).

## 10. The refit

- `agents/watcher_agent.py`: all seven hunks sit where they mean the same. The two approval calls still come before round A's handling of a refused start.
- `tests/test_attack_s467a_b143_b144.py`: 26 passed. `tests/test_why_report_flags.py::test_argv_builders_unchanged`: 1 passed.
- Neighbours 43, 47 and 54: their patches are not here, so **no clash could be checked**. Compare at these lines of this base:

| File | Hunks at |
|---|---|
| `agents/watcher_agent.py` | 5318, 5337, 5576, 5619, 5877, 5892, 5982 |
| `agents/watcher_dispatch.py` | 53, 284, 307, 349, 365, 483, 504, 541, 553, 681, 702, 917, 939, 948, 977, 1016 |
| `chapter_13_orchestrator.py` | 55, 177, 219, 237, 256, 412, 593, 606, 1387 |

## 11 and 14. Planted faults

Suites: the package's new file and item 25's file.

**l114a's 14 that lived: 6 caught now** (N04, N12, N13, N14, N15, N16). Still not caught: N06, N11, N17, N24, N25, N26, N27, N29.

**New: 15 of 26 caught.**

| Caught | By |
|---|---|
| M01 reservation refusal not listed; M03 it closes the approval | `test_real_reservation_refusal` |
| M02 a setting refusal closes the approval | `test_refusal_uses_no_cooldown[settings]` |
| M06, M22, M24 a person's request after a stop | `test_halt_during_history_build` |
| M09, M17, M25 refusal between steps; no reason in the notice; launch noted before the build | `test_request_matrix` |
| M10 waiting time never starts | `test_restart_and_cooldown` (item 25) |
| M11 launch not on disk before the child | `test_durable_write_failure_and_failed_launch` (item 25) |
| M13 fresh request stays refused | `test_new_binding_can_run_for_same_draw_after_permanent_refusal` |
| M15, M16 journal beside an approval | `test_recover_after_kill_at_first_step_boundary` |
| M26 person check before the first child | `test_person_rejection_at_start_boundary` (item 25) |

Not caught:
- M04 an I/O error closes the approval; M05 a stop during a refused build is not seen.
- M07 after a stop behind Step 3 a person is told "No step ran" and the request stays; M08 a stop at the start of dispatch uses the request up.
- M12 no second look after the launch note.
- M14 and M18 a changed policy starts or keeps the waiting time.
- M19 a launch noted without a child is kept as approved; M20 an invalid switch counts as off.
- M21 the notice does not name the journal; M23 the manager keeps `approved_at`.

The unplanted code does the right thing for M07 (`test_g4`).

## 13. The withdrawn test

No line rests on it. The four phrases do not occur in the package or in READY.

## 15. READY, where it matters

| Sentence | True? |
|---|---|
| Applies; ten hashes; 120, 232, 26, 1, 35, 61 and 3 passed; 468 scenarios | yes, repeated |
| "All five fault removals went red" | yes, repeated |
| "A named pre-step refusal records its reason and emits one owner notice" | for the first reason only (BREAK 1) |
| "A new, valid request can run for the same draw after a permanent pre-step refusal" | yes; not after a kept refusal that is then closed (GAP 5) |
| NIT 1, "a settings refusal may leave a folder" | understated: one at every look (GAP 2) |
| The configuration order | works; one setting is not named (section 9) |
| The list of test results | does not name the test that turns red (GAP 1) |

What is left (package lines on this base):
- `agents/watcher_trigger_approval.py:883`: the reason is not compared; no action in the notice.
- `agents/watcher_trigger_approval.py:879`: the general text hides why Step 3 did not start.
- `agents/watcher_trigger_approval.py:856-858`: an unlisted error is retried without a notice.
- `agents/watcher_trigger_approval.py:583`: closed after a reboot without a notice; `:677`: the fresh request is refused.
- `agents/watcher_dispatch.py:505`: a new folder at every look.
- `agents/watcher_dispatch.py:407`: the bound route does not ask about the loop-back window.
- `tests/test_watcher_safety_repairs.py:601`: wants 4 calls, finds 7.
- `chapter_13_triggers.py:763`: writes over a newer request.

## 16. The smallest part that does the job

| Hunk of this round | Needed? | Why |
|---|---|---|
| `ReservationError` in the refusal list | yes | closes l114a BREAK 1 |
| `RepairableRefusal` and the kept / closed choice | yes for the owner's point; closing every refusal and allowing a fresh request would be smaller | it also brings BREAK 1 and GAP 2 |
| `RetrainHalted`, dispatcher and manager | yes | a stop leaves a person's request |
| Launch note moved to the first child | yes | closes l114a BREAK 2 |
| `HALTED_BEFORE_STEP` as temporary | yes | closes l114a BREAK 3 |
| Fresh request allowed after a closed refusal | yes | the refusal spends no approval |
| Recovery that reads the journal beside an approval | yes | the launch note now comes later, so the old shortcut is not safe |
| Text and journal name in the unresolved notice | no | helps him, does not change what runs |
| Start message after the halt check | no | order of a log line |
| Tests | yes | |

The hunks from before this round are as l114a listed them: needed. Item 25 part b was not judged here; it has its own landing set.

## Test runs

One test process at a time, in the foreground, no GPU. Highest measured peak 0.77 GB (the fault, parity and script-form runs were not measured). None was killed for memory.

| File | Package tree |
|---|---|
| `test_retrain_histories.py` | 120 passed |
| `test_watcher_trigger_approval.py` | 232 passed |
| `test_attack_s467a_b143_b144.py`, `test_watcher_dispatch_nollm_notify.py`, `test_watcher_b143_b144.py`, `test_watcher_b143_b144_proposal.py` | 26, 35, 61, 3 passed |
| `test_why_report_flags.py::test_argv_builders_unchanged`; the B35 guard, shipped settings | 1 passed; 1 passed |
| `test_watcher_halt_persistence.py`, `test_chapter13_previous_result.py`, `test_b160_step1_run_identity.py` | 59, 89, 20 passed |
| `test_b161_sealed_write_back.py`, `test_item41_watcher_step2_argv.py`, `test_u5_grading_output.py` | 52, 14, 42 passed |
| `test_watcher_followup_repairs.py`, `test_step0_switches_item6c.py` (script form) | 17/17, 16/16 |
| `test_watcher_safety_repairs.py` (script form) | **20/21** (21/21 with item 25 part b alone) |
| `test_attack_l123a.py`, `test_attack2_l123a.py` (mine) | 24 passed, 13 failed, 1 skipped; 3 passed, 5 failed |

- Of my red cases, `test_a1[started_after]` (closed as interrupted without a message) is item 25's rule and not counted.
- **Fixed paths.** No test file I ran names `/home/michael`. The `daily3`, pointer, ledger and seal names sit under pytest's `tmp_path`: `test_retrain_histories.py:44-65`, `test_u5_grading_output.py:65-88`, `test_b161_sealed_write_back.py:966`. `test_step0_switches_item6c.py:48` makes its own temporary folder.
- **Not run:** `test_watcher_loop_lane_a.py`, `test_grading_link.py`, `test_loop_wiring.py`, `test_loop_entry_replay.py`, `test_c13_audit_result_g.py`, `test_b179_no_final_before_target.py` and `test_s172_run4_routing_patch.py`: I did not show from their source that every such path is temporary. `test_ll7_signed_attribution.py` collected nothing under pytest. About 101 test files on main name a changed file; the rest were not run either.
- `GIT_DIR` pointed at this worktree so that tests could read old commits. No commit, branch or stash was made.

Trees and scratch: `/tmp/l123a_g59vbx` (two trees; a main tree stood there briefly as a third for one comparison) and `/tmp/l123a_path`, both mine, both removed.
