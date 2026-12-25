# ATTACK l114a, M1 item 59, both halves (cx-ly59, cx-lz59), last round

Base: `f6f5ec32b`. First command printed `f6f5ec3`. `sha256sum -c --quiet SHA256SUMS_lead`: exit 0.

## Prior record

Searches. S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (`TB_RULING_*` covers the requests).
- `grep -rlE 'retrain_grade|retrain_histories|run_pending' S`: `X-M1-ITEM25_R1` request to Gemini.
- `grep -rlE 'HALTED_BEFORE_STEP|LAUNCH_UNRESOLVED' S`: `X-M1-ITEM25_R1_GEMINI_REVIEW.md` (listed, not read).
- `grep -rlE` for `ReservationError`, for `build_from_frozen|derive_histories`, and for `ly59|lz59|l046a|ITEM59` in S: none.
- Rows B35, B109, B129, B175, B179 of `docs/TODO_CONSOLIDATED.md`: first part of each.
- Handoff v1.4a `:84-115`; both READY files; `ATTACK_l046a.md`; Gemini's review of item 59.

Labels:
- NEW: BREAK 1 to 3, GAP 1 to 7, NIT 1 and 2.
- ALREADY RECORDED: every line of the section 1 table (l046a, Gemini).
- CHANGES A RULING: none.

Not searched: VM101, SER8, the rigs, the private repository, the owner ruling file, and the patches of items 20 part b, 27, 43, 47 and 54 (not in the inputs).

## Result

**BREAK 3, GAP 7, NIT 2, all new. READY FOR GEMINI: no.**

- **The hand-over holds.** In every run each step got the histories of the approved version, or no step ran.
- **What breaks is a request that does not run.** On WATCHER's own path a refusal, or a stop at the wrong moment, uses up the approval and can hold later ones. In one case it holds all of them.
- The switch ships off, and all three breaks need it on. Nothing here measures hit rate.
- One old break is still open and is stated by READY: two retrains at once share Step 3's scores (l046a BREAK 2, also on main).

## Breaks

**BREAK 1. A version refused by the reservation rule crashes the route, and WATCHER then approves no retrain any more.**
- The history builder asks Step 1's reservation rule (`utils/dataset_histories.py:153`). Its refusal, `ReservationError`, is not in the package's list of refusals (`agents/watcher_dispatch.py:78`).
- WATCHER's own path: the launch is marked `LAUNCH_UNRESOLVED`, and every later request is held with that reason (`agents/watcher_trigger_approval.py:558-560`). I tried three later draws; none ran (`test_r2`). I found no command that clears this state.
- `--dispatch-learning-loop`: a traceback, and the request file is not archived. `--approve` and the daemon: a traceback in the log, then archived as failed. Chapter 13's manager names it properly (`test_r1`).
- The package's tests cannot see it: their fixture replaces the rule (`tests/test_retrain_histories.py:65`).
- When it happens: by reading, when the reservation file is missing or damaged, or a version's dates no longer match the reserved ones. A plain made-up version passes the real rule (`test_real_reservation_l114a.py`). I did not test a real version.

**BREAK 2. On WATCHER's path, a request refused before any step holds the next good ones.**
- The refusal is stored as a launch that failed, so it starts the waiting time: 3 graded draws as shipped (`agents/watcher_trigger_approval.py:782`, `watcher_policies.json:211`). The next draw's good request got `COOLDOWN` (`test_r4`).
- Same result for three causes: the draw is not in the version, one setting was forgotten, or Chapter 13 gave no version.
- The reason is not in the approval store, which says `ELIGIBLE`, `failed`, reason empty, with no notice (`test_r3`). It is said once in the log and written to `watcher_decisions.jsonl`.
- Item 25 alone starts the same waiting time when a launch fails. What is new is that a refusal counts as a launch.

**BREAK 3. A stop that arrives while the histories are built uses up the approved request.**
- The package adds a halt check before each step and reports `HALTED_BEFORE_STEP` (`agents/watcher_dispatch.py:604`). The store does not know that word as temporary (`agents/watcher_trigger_approval.py:753`), so it closes the approval for good (`test_r5`).
- Item 25 alone keeps the approval and runs it once the stop is lifted (control `test_k1`).
- The four person entries also use the request up: no step ran, and it is recorded as failed (`test_k4`).

## Gaps and nits

| # | Finding | Shown by |
|---|---|---|
| GAP 1 | WATCHER checks the grade's version but never compares it with the version in `retrain_grade`. A request with two versions ran on the second. Chapter 13 writes both from one record, so I found no normal way to get there | `test_h5` |
| GAP 2 | Release is never asked, though main now has the check (`utils/dataset_release.py:578`). A hand-made person request for a version that nothing shows as released ran | `test_g1` |
| GAP 3 | A request bound to a version, approved by a person after the switch went off, runs Steps 3 to 6 on the shared files without a word | `test_k5` |
| GAP 4 | A kill while the histories are built leaves `LAUNCH_UNRESOLVED`, which blocks as in BREAK 1. Item 25 has the same state for a kill before the first child; the package makes that moment longer | `test_h3` |
| GAP 5 | Two starts of `--dispatch-learning-loop --retrain-request` with one file run two retrains. The file is not marked as in use. By reading, main's `--approve` does not mark it either | `test_w1` |
| GAP 6 | 14 of 30 planted faults are not caught. Among them are all three guards that keep the person entries out in watcher mode or refuse used requests | section 12 |
| GAP 7 | READY's settings list leaves three things out (section 8) | run, reading |
| NIT 1 | The histories are built before the settings are checked, so each refusal over a setting leaves a folder in `watcher_requests/` | `test_k6` |
| NIT 2 | The field is still called `retrain_grade`, but holds no grade | reading |

## 1 and 2. The earlier findings again

Runs: l046a's file adapted to this package (`test_l046a_adapted.py`): 98 passed, 17 failed. Unchanged, it gives 65 failures, mostly because the test fixture changed. Four probes on the grade file were dropped with its code.

| Earlier finding | Now | By which run |
|---|---|---|
| **BREAK 1**, Step 5 refuses Step 3's rows | fixed: refused before Step 3 | `test_m3`, `test_m4`, `test_m6` |
| **BREAK 2**, two requests share scores | **not fixed**; stated in READY | `test_v7` |
| **BREAK 3**, request file ignored while off | fixed: exit 2, one line, file kept | `test_r4`, package test |
| **BREAK 4**, loop-back window left open | gone with its code | `test_p3` |
| **BREAK 5**, crash on a damaged grade file | gone with its code; the same kind of crash now comes from BREAK 1 | package test `:636`; `test_r1` |
| GAP 1, used or rejected request runs | fixed, but no test holds it (N15) | `test_r5` (l046a) |
| GAP 2, other step lists run unbound | not fixed | `test_r6` |
| GAP 3, halt uses up a dispatch request | not fixed | `test_r3` (l046a) |
| GAP 4, a process that froze another version | not fixed; it now also uses up a WATCHER approval | `test_v8`, `test_k3` |
| GAP 5, 26 of 32 faults not caught | mostly fixed; see section 12 | fault replay |
| GAP 6, refusals that do not name the input | mostly fixed; a cut manifest is still not named | `test_r2` (l046a) |
| GAP 7, a request that can only fail | not fixed; Chapter 13's default mode says nothing, a moved pointer is logged | `test_e2`, `test_c1` |
| GAP 8, Step 4 not mentioned | not fixed | `test_p1` |
| GAP 9, no halt file or alarm text | not fixed | `test_p2` |
| GAP 10, B35's test goes red with the settings | not fixed, and READY does not say it | run |
| GAP 11, the grade condition | gone | section 5 |
| NIT 1, files left behind | not fixed; stated in READY | `test_c1` (l046a) |
| NIT 2, NIT 3 | unchanged | reading |
| NIT 4, an older version replaces a newer model | not fixed | `test_g2` |

Gemini:

| Point | Now |
|---|---|
| Q1 | no objection then; the read of the sealed grade is unchanged |
| Q2 (its LIVE objection) | fixed, as BREAK 3 |
| Q3 | the draw file is hashed again before each step: fixed. The shared scores: not fixed |
| Q4 | fixed, as BREAK 1 |
| Q5 | gone |
| Q6 | gone |
| Q7 | mostly fixed: good requests now run through all five entries |

## 3. The hand-over when WATCHER approves by itself

| Case | Result |
|---|---|
| Request replaced, changed, cut or removed after the look; five moments, 20 runs | Steps 3, 5, 6 on the approved version; nothing runs twice |
| The same before the look, 4 runs | no step |
| Kill right after the approval | the restart runs the approved version |
| Kill after the launch note, or while building | no step; blocked (GAP 4) |
| Kill in Step 3, 5 or 6 | not repeated; closed as interrupted |
| Second request for the same draw, and a second WATCHER during Step 3 | the second WATCHER runs nothing; the second request is refused |
| The next draw is graded before the look | refused as a mismatch (`test_g3`) |

**Does a step ever get histories of another version, or of two in one retrain?** Not in any of these runs. Step 5 can still get *scores* made from another version when a second retrain runs in another process (`test_v7`).

## 4. The five entries

- The builder's 25 cases passed again, and good requests with my own data ran on the right version at all five entries (`test_e1`, `test_h1`).
- In watcher mode all four person entries refuse and leave the request pending (`test_w4`).
- **A sixth way in:** `python3 chapter_13_triggers.py --execute --steps 3 5 6` starts the three programs directly on the shared files, with the switch on and without asking who approves (`chapter_13_triggers.py:863`, `test_w2`). l046a named it by reading (GAP 2); it is on main too. READY does not list it.
- Plain `--dispatch-learning-loop` without a request is refused by name while the switch is on (`test_w3`).

## 5. The grade condition

It is gone from code, policy and messages. The names `pool_grades` and `primary_arm` remain only in tests that show they no longer matter.

| Must it be refused? | Result |
|---|---|
| A version without the requested draw | refused by name |
| An unreleased version | **not refused** on a hand-made person request (GAP 2). For WATCHER, item 25 compares the grade with the current one |
| A version older than the one in force | person entries: **runs, without a word**. WATCHER: refused as a mismatch |

## 6. A refused request

On the person entries the reason is said once and the request is archived or recorded once, except in the BREAK 1 case. On WATCHER's path see BREAK 1 and 2.

## 7 and 10. Off is off

468 made-up scenarios with the switch off, `person` and `watcher`, queue and command line, on three trees.
- Against item 25 part b alone: 448 the same, 20 differ.
- Against main: the same 448 and 20.
- The 20 are tracebacks of a crash I forced; the traceback names the new function. Exit codes, printed text, calls and files match in all 468 (times, ids and process numbers masked).
- `--help` of the two WATCHER programs shows the new option.

## 8. The settings list

The order works and the lines are right. Three things are missing:
1. Steps 1 and 2 turn a landed test red: `tests/test_b35_step2_pin_default.py:433` fails with the settings and passes without. READY cites the line but not the result.
2. Chapter 13's default is `--pool-source legacy` (`chapter_13_orchestrator.py:1418`). Without `sealed` it writes requests that can only fail. The list says "configure" and does not name the option.
3. A forgotten setting costs a WATCHER approval and its waiting time (BREAK 2).

| Forgotten | What happens |
|---|---|
| Step 5's `holdout_history` | refused by name, no step |
| `step2_apply` in Step 3 or Step 5 | refused by name, no step |
| `sealed` in Chapter 13 | a pending request with no version; approving it fails |
| Item 26's grade reader (`agents/watcher_retrain_grade.py`, not on this base) | by reading: WATCHER waits, nothing runs |

## 9. Neighbours

The patches of items 20 part b, 27, 43, 47 and 54 are not in the inputs or on this base, so **no clash could be checked**. These are the places to compare (line numbers with item 25 part b applied, before item 59):

| File | Hunks at |
|---|---|
| `agents/watcher_agent.py` | 5101, 5118, 5350, 5392, 5650, 5660, 5747 |
| `agents/watcher_dispatch.py` | 58, 285, 308, 352, 366, 925, 947, 956, 985 |
| `chapter_13_orchestrator.py` | 412, 612 |
| `chapter_13_triggers.py` | 87, 534, 560, 725, 772, 806 |

Most exposed, by reading: a patch that touches the step loop of `dispatch_learning_loop` (352, 366), because item 59 splits that function in two. `tests/test_why_report_flags.py` and `tests/test_attack_s467a_b143_b144.py` hold `agents/watcher_agent.py` word for word, so any neighbour that edits that file must also edit them.

## 11. The withdrawn test

No line rests on it. The four phrases do not occur in the package.

## 12. Planted faults: 16 of 30 caught

Suites: the package's new file, item 25's file, and four others (`faults_l114a.py`, `out/faults.txt`).

| Caught | By (`test_retrain_histories.py` unless named) |
|---|---|
| N01 snapshot hash | `test_invalid_binding_or_policy[snapshot]` |
| N02 version and dataset hash | `test_refusal_before_any_child[version]` |
| N03 requested draw | `test_request_matrix[missing_draw-cli]` |
| N05 draw file hashed again | `test_between_steps[frozen-3]` |
| N07 Step 6's file | `test_dispatch_binds_both_histories_from_one_build` |
| N08 Step 5's `step2_apply`; N09 its pin | `test_named_refusal_at_entry` |
| N10, N19, N20 WATCHER's request or policy lost | `test_request_matrix[good-watcher]` |
| N18 request lost on resume | `test_watcher_handoff_uses_approved_request[kill]` |
| N28 manager drops the request | `test_chapter13_manager_carries_failed_binding` |
| N30 steps may be skipped | `test_success_at_entry[cli]` |
| N21, N22, N23 edits in `watcher_agent.py` | `test_attack_s467a_b143_b144.py`, which compares the text, not the behaviour |

**Not caught:**
- N04 only the date of the draw compared; N06 build record not compared.
- N11 policy read again from disk; N12 halt not told to the store.
- N13, N14 person entries open in watcher mode; N15 used or rejected request accepted.
- N16 switch turned off before dispatch; N17 an earlier freeze cleared.
- N24, N25 Chapter 13 binds other step lists or in record-only mode; N26 snapshot left after a refusal; N27 bad policy file means off; N29 the switch ships on.

Of l046a's 32 faults, 18 could still be planted: 16 caught, F27 not caught (the same as N26). F15 made a file that does not load, so it proves nothing.

## 13. READY, where it matters

| Sentence | True? |
|---|---|
| The package applies; ten file hashes; 92 and 232 passed | yes, repeated |
| "The comparison against lm25 alone matched all 14 scenarios" | not repeated; my own 468 agree |
| "Missing draw: named refusal", WATCHER row | in the log only, not in WATCHER's store |
| "Item 25 still owns ... recovery after a kill" | yes, with the longer blocked moment of GAP 4 |
| "An incompatible freeze ... can still block a request" | yes; it also uses the approval up |
| "The ordinary pipeline still owns the loop-back window" | yes |
| The configuration order | incomplete (section 8) |

What is left on this base (package lines):
- `agents/watcher_dispatch.py:78`: `ReservationError` missing.
- `agents/watcher_trigger_approval.py:753`: `HALTED_BEFORE_STEP` missing; `:782`: a refusal starts the waiting time.
- `agents/watcher_dispatch.py:377`: no release question, no comparison with the grade's version.
- `agents/watcher_dispatch.py:395`: other step lists and a switch turned off run unbound without a word.
- `agents/watcher_dispatch.py:487`: histories built before the settings are checked at `:489`.
- `tests/test_retrain_histories.py:65`: the reservation rule is replaced.
- `chapter_13_triggers.py:863`: `--execute` is unbound.
- `agent_manifests/full_scoring.json:128`, `agent_manifests/reinforcement.json:205`: the settings are not made.

## 14. The smallest part that does the job

| Hunk | Needed? | Why |
|---|---|---|
| WATCHER, both approval calls to `run_pending` | yes | carry the request |
| WATCHER, `--retrain-request` and its refusals | yes | third entry, and it fixes old BREAK 3 |
| Dispatcher: refusal list, input path, draw check, dataset lookup | yes | say which version |
| Dispatcher: `publish_request_binding`; Chapter 13's `_request_approval` | yes | write the version into the request |
| Dispatcher: step settings, history check, bound dispatch | yes | hand over and check again |
| Dispatcher: halt check inside the step loop | yes for the person entries | on WATCHER's path item 25 already checks before each child; here it causes BREAK 3 |
| Dispatcher: split of `dispatch_learning_loop` | yes | one step loop for both routes |
| Approval store: `request` and `policies` on the hook | yes | the approved request is the one that runs |
| `chapter_13_triggers.py`, all hunks | yes | policy reader and manager route |
| `watcher_policies.json` | yes | the switch |
| Test files | yes | |

Nothing in the package is left over from the parts that were cut.

## Test runs

One test process at a time, in the foreground, no GPU. Highest peak 0.18 GB for the runs that were measured (the fault runs were not). None was killed for memory.

| File | Package tree |
|---|---|
| `tests/test_retrain_histories.py` | 92 passed |
| `tests/test_watcher_trigger_approval.py` | 232 passed |
| `tests/test_attack_s467a_b143_b144.py` | 26 passed |
| `tests/test_why_report_flags.py::test_argv_builders_unchanged` | 1 passed |
| `tests/test_watcher_dispatch_nollm_notify.py` | 35 passed |
| `tests/test_watcher_b143_b144.py` | 61 passed |
| `tests/test_watcher_b143_b144_proposal.py` | 3 passed |
| `test_attack_l114a.py` (mine) | 45 passed, 23 failed; each red is named above |

Fixed paths: none of the test files I ran names `/home/michael/distributed_prng_analysis`. The `daily3` names in `test_retrain_histories.py:44-46` sit under pytest's `tmp_path`.

`GIT_DIR` pointed at this worktree so that two tests could read old commits. No commit, branch or stash was made.

Not run: the other suites on main that name a changed file, and anything that starts a real step.

Refit: none needed. `package_lz59.diff` applied on this base with no offset and no reject; item 17 touches none of its files.

Proof and scratch folders: `/tmp/l114a_186Jsp` and `/dev/shm/l114a_bt`, both mine, both removed.
