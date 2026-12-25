## Prior record

**1. ALREADY RECORDED — governing material missing from the request.** `docs/TODO_CONSOLIDATED.md:603` (C25) identifies the corrected REV9. Its rules cover child logs and the restricted grade (1340–1345, 1508–1545), odd days and restart (1636–1669), and the first seal through the pointer move (1748–1765, 1780–1787, 1796–1820, 1945–1947). The last rule matters now that item 16 calls release. The item 7 request already warns that ordinary Chapter 13 prints the draw and the governed orchestrator refuses (`docs/exchange/to_gemini/X-M1-ITEM7_R1_ALPHA_REVIEW_REQUEST_release_safe_preview.md:89–97`).

- `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF), lines 204–208, 358–361, 393–396, 5593–5600 and 5626 govern continuity, unreadable seal evidence, the loop's reader, the switch and strict display. RF:5581–5583 assigns reboot restart to item 58. RF:6154–6159 withdrew the declared test. I did not add it back. RF:7165–7171 calls for integration and exercise before reporting operational completion.
- REV10b `CHANGES.md:14–20` updates the skip proof and also carries B179. RF:3074–3075 and `docs/TODO_CONSOLIDATED.md:518` say to keep a valid target pending until its row exists. I used that landed rule for Q3. The crosswalk still describes a separate proved-skip disposition at 19–20. I found no basis for turning a missing row into a miss.
- **ALREADY RECORDED.** I repeated the 14 searches at request lines 5–14 over Alpha's named sets in the review clone. Item 6 now has 11 matches and the real-mode/config pair has two. The other counts agree. I searched the rulings, proposals, chapter audits, TODO, exchanges, supplied attacks and READY files for missing decisions and boundaries, duplicate seals, pre-release output, first-seal locks, missing grades, checkpoint identity, child and lock recovery. I read `CLAUDE.md:68–100`. Item 27 already covers the lost decision on main (`docs/exchange/from_beta/X-M1-ITEM27_R1_BETA_REVIEW.md:48–60`). Item 6 Q7b already calls for the ledger lock (`docs/exchange/from_beta/X-M1-ITEM6_R1_BETA_REVIEW.md:107–109`).
- **NEW.** The integrated reproductions below include a duplicate with just the boundary read failing, a lost audit decision, a skipped trigger, an incomplete catch-up that never regrades, actual child log output and a delayed backlog publication. **CHANGES A RULING.** None proposed.
- **Not searched.** Other machines, private archives, live state, unrelated drafts or all historical worktrees. I verified the C25 SHA-256 of REV9 in `~/tfm_worktrees/i6-beta-r1-s806a-20261224/docs/drafts/m1_item6_beta_r1_20261224/governing/` and the item 6 review's SHA-256 of the crosswalk in `~/tfm_worktrees/u4-beta-r1-20261223/docs/drafts/u4_scraper_beta_r1_20261223/rev10b/`.

# X-M1-ITEM16 · R1 · Beta review before commit · 2026-12-25 PST

Base and review clone HEAD `56a15b1b77a267c2b245a61c5dc4de27c8d0c17e`. I read the applied files in `~/tfm_inbox/vm/lead_20261224/beta_copies/i16-beta-r1-20261225`. L means `agents/watcher_loop.py`, D means `chapter_13_diagnostics.py`, O means `chapter_13_orchestrator.py`, P means `pool_contract.py`, S means `scripts/stage_release.py` and T means `tests/test_loop_real_cycle.py`. Package records are relative to `docs/drafts/m1_item16_beta_r1_20261225/`.

Main workspace `git status --porcelain` at read

```text
?? docs/exchange/to_beta/X-M1-ITEM16_R1_ALPHA_REVIEW_REQUEST_the_real_cycle.md
```

Review clone `git status --porcelain` at read

```text
 M agents/safety/kill_switch.py
 M agents/watcher_loop.py
 M chapter_13_diagnostics.py
 M chapter_13_orchestrator.py
 M pool_contract.py
 M scripts/make_loop_workspace.py
 M scripts/outcome_known_backfill.py
 M tests/test_b140_loop_staged_name.py
 M tests/test_b183_ledger_header.py
 M tests/test_u5_grading_output.py
 M utils/scraper_guards.py
 M watcher_policies.json
?? docs/drafts/m1_item16_beta_r1_20261225/
?? tests/test_first_seal_u8.py
?? tests/test_loop_entry_real.py
?? tests/test_loop_real_cycle.py
?? tests/test_loop_real_mode.py
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Lost or twice | OBJECTION | LIVE — A single failed read on restart duplicated a receipt-backed seal, and the written context repair lost a decision. |
| Q2 · Handed on silently | OBJECTION | THEORETICAL — Recovery accepted contradictory checkpoint or clock evidence, but I did not establish that a normal Step 6 produces either contradiction. |
| Q3 · Passing fault or missed day | OBJECTION | LIVE — A missed predecessor lookup left release retrying without two required grades even after the fault cleared. |
| Q4 · Before release | OBJECTION | LIVE — An ordinary staged grade wrote the actual digits to the cycle log while the old pointer was still current. |
| Q5 · Ordinary Chapter 13 grade | NO OBJECTION | — |
| Q6 · First seal | OBJECTION | LIVE — A surviving backlog child published a new candidate after the first seal with no grade references. |
| Q7 · Switch off | NO OBJECTION | — |
| Q8 · Card setting | NO OBJECTION | — |
| Q9 · Children and waits | OBJECTION | LIVE — The next start did work while an earlier release child could still publish, and a config error after launch left a child running. |

**Five LIVE objections.** Q6 and Q9 share one failure sequence. The ordinary synthetic cycle works. The recovery and publication claims in `pkg/READY_l174a.md:52–59,186` are too broad. These are results on the submitted path with its switch enabled in fixtures. No real stream was enabled. Michael decides.

## Reasons and reproductions

### Q1 · One failed read can repeat Step 6

I used the first cycle with `ok_then_kill` from `tests/test_watcher_loop_lane_a.py:505–514`. One complete ledger line and its receipt stood before restart. In separate runs I raised one `OSError` on the first read of the named file. Both files remained intact.

| Failed read | Restart path | Same target after restart |
|---|---|---|
| `pre_seal.json` | L:2024–2028 has already classified the seal but returns to run because the boundary is null. | Two rows, `COMPLETE_UNSEALED / partial_seal` |
| `decision.json` | L:1942–1957 ignores the error, finds the result and decides again. | Two rows, same outcome |

Both runs sent `LOOP_NO_SEAL`. This is a duplicate write, with no evidence of double credit. L:229–237 collapses read failures into a null object plus an error. L:2912–2919 replaces the boundary before dispatch and P:469–487 appends. Preserve the read error and retry the read. Only a genuinely unsealed cycle should dispatch. Reuse the seal check in the item 27 review clone at `~/tfm_worktrees/i27-beta-r1-s807a-20261224/agents/watcher_loop.py:1679–1698`, keeping the single-read correction from that review. Do not let a missing boundary override positive seal evidence.

**The written step can lose a decision.** I interrupted immediately after a successful second-day `_judge`, damaged only `context.json`, then followed the notice after the two looks. The old result said `pending_approval`. The old cycle became `ABANDONED_BEFORE_GRADE`. A new cycle released and sealed with `no_counted_grade` and a null audit reference. The original audit remained on disk. L:1983–1988 can only reconstruct from a copy written after release at L:2411–2415. L:1935–1938 abandons the earlier cycle and L:2740–2745 only retries within a cycle. Preserve the initial pin at L:2400–2406 before grading. Recover that same cycle from the pin, deferring `_whole_context` until release. L:1970–1974 already checks the pointer digest on a pin-only restart. Extend T:1552–1579 to check the original decision and audit digest too. T:698–725 already checks audit reuse when only the result is lost.

### Q2 · What readback establishes

For an ordinary receipt at or after close, L:2244–2250,2698–2703 checks all arms, including on recovery at L:2033–2040. L:1347–1356,2198–2212,3335–3346 withholds partial seals. The known exception at L:2034,2155–2172 uses the reopened reason. T:980–1006 deliberately hands on the same mismatched seal after the stop and notice. Moving the file acknowledges that stop. It does not establish that the model changed back.

I found two narrower exceptions, both with injected evidence.

- I kept the expected scored and sidecar digests and supplied a different `w2_input.checkpoint_sha256` on an otherwise valid receipt-backed record. After a simulated kill it became `COMPLETE_RECOVERED`, hand-on `record`, no notice. L:1382–1390 checks the model on disk, but L:3176–3184 compares only the other two fields. T:821–830 changes the sidecar. Compare a reported model digest to the expected model for that dispatch, allowing for an abstention or an intentionally replaced checkpoint. `prediction_generator.py:1540–1563,2230–2248` already rejects a mismatch when the sidecar provides the digest.
- I supplied generation at 21:00:01Z with a 20:59 receipt for a 21:00 close. Result `COMPLETE`, hand-on `record`, no notice. L:1327–1333,2698–2703 uses the receipt alone. P:531–532,1492–1496 uses the later timestamp. A reversed clock or inconsistent record is needed. Use the same comparison for hand-on. This leaves the grader's counting rule outside the review.

### Q3 · Successful grade process, wrong decision or stalled release

I staged January 3, with the midday sealed and the evening unsealed. I changed only the first lookup inside the grade child. Later reads worked. In all three runs the midday grade was `GRADED_MISS`, evening was `ERROR_MISSING`, the pointer moved and there was no fault notice.

| First lookup | Due | Chapter 13 result |
|---|---|---|
| Healthy control | midday | `pending_approval` |
| Ledger raises one `OSError` | evening | `no_counted_grade` |
| Declared predecessor not found once | evening | `no_counted_grade` |

D:261–286 silently falls back to the latest row. P:916–935 can skip an unreadable file. The grader reads the ledger again under lock at P:2306–2315. It can find and settle the seal independently (P:2092–2105,2335–2339). L:1517–1537,1588–1603 accepts the expected grade while O:557–585 acts on the other due key. This loses the trigger even though the seal was graded normally. It differs from limit 4.

**Two-day catch-up.** I staged January 3 and 4 together. During just the first predecessor search I made hashing the files raise an I/O error. I also repeated with a direct lookup miss. The control graded all four keys and released. Both fault runs wrote only January 3 midday and January 4 evening. The trace over three looks was `status → check → preview → grade → release → release → release`. The pointer stayed put. S:1108–1125 requires the missing grades. L:1955–1960,2515–2517,2536–2551,3289–3294 reuses the result and treats exit 3 as a wait. Further identical looks have no way to fill those holes. I did not infer permanent silence from three looks.

For a declared predecessor, retry a failed lookup before accepting success. Select the due seal from the grader's consistent view. Check coverage of new keys before caching success and reuse the same-cycle retry at L:2174–2181,2738–2745 for an incomplete grade. An ordinary release delay needs no regrade.

**Other boundaries**

- A valid sealed target missing from the version stays pending with a notice (T:1132–1183, L:2643–2647). That agrees with B179. A missed day by itself worked in the control.
- A single injected config read failure with positive polling returned 2, `LOOP_REAL_REFUSED`, zero cycles. L:2458–2465,2475,3230–3259,3585–3587 gives that read no retry. Separate temporary read failure from invalid configuration. The default zero poll is one look (L:3254–3259,3509–3511).
- I stubbed only the last halt predicate inside `run_steps` before dispatch. The result was `STOPPED / halt`, exit 1, then refusal 2 after clearing it. An earlier halt pauses cleanly (L:2903–2906,3306–3334,1925–1929). Preserve a resumable pause for both checks if nothing started.
- **Owner conflict.** When a candidate is waiting, RF:393–396 and REV9:1796–1820 require a distinct outcome, owner notice, uncounted release and continuation for unreadable receipts or floor log. L:2475–2494,3231–3234 waits before it even reaches the candidate (T:1214–1234). S:1070–1079 still needs the floor evidence. Wire the specified exception through the caller and release check together, retaining the other checks. This is separate from waiting on a busy ledger.
- L:2279–2288 omits the last-cycle link. S:445–473,646–657,1246–1259 and `utils/dataset_publication.py:157–195` check the retained prefix and successor against the current pointer. I substituted a different valid current history in the same lineage, changed a historical row and staged its successor. I got `ERROR_STALE` and a release wait, no publication. This tests a substituted history. I did not see the regular writer create one. The local successor check alone does not prove continuity back to the loop's last release (REV9:1645–1648).

### Q4 · Draw in the ordinary grade log

I interrupted at entry to `_release_version` on day two. I verified that the released digest was still the previous one. **The cycle's `c13_stdout.log` already contained the exact three midday digits** from `tests/test_stage_release_u3.py:137–139` on the `Actual draw` line. This is a fourth location beyond limit 7. D:385–393,1329–1346 prints the draw. L:1448–1461,2745,2760–2765,3282–3294 captures both output streams before publication. The check and preview at L:2609–2627 and D:1248–1255 do not protect the subsequent ordinary grade. O:1352–1358 and D:405–427 also expose grade details beyond the permitted general output.

Use the restricted output fields in REV9:1508–1542 at the source, including for the child log and result. Keep full grades in the restricted record and defer rich diagnostics until the exact release. Do this without grading twice. Adding the preview flag alone would refuse at O:1496–1506.

**B232 (`docs/TODO_CONSOLIDATED.md:569`).** The order does protect this loop's own freeze and WATCHER dispatch in the normal path. L:2391–2406 pins metadata. L:2663–2669,2408–2437,1863–1888 checks the pointer and opens and freezes the version after release, before L:3293–3314 and `agents/watcher_agent.py:3324,4011–4014`. I saw no digits in the check or preview logs or the notices examined. No learner ran. This is narrower than closing limits 1 and 2 for every reader. L:407–422,858–864 handles metadata and `utils/dataset_release.py:565–575` trusts the recorded digest. The log above bypasses the ordering protection. L:488–518,2214–2225 writes identifiers. RF:5626 still assigns strict filtering to the display.

For limit 24, L:1855–1860 and `agents/safety/kill_switch.py:134–166` suppress free-form stop text for this caller and preserve the default for others. `agents/watcher_agent.py:5749–5756` dispatches the loop before the other probe. O:275–286,790,1606–1612 places its safety check on the daemon path. This assessment is by reading.

### Q5 · One new sealed draw

I compared the base functions from `git show HEAD` in memory with the applied functions on the same single new midday, fixed clocks, writes disabled. The complete `load_sealed_grading` return matched, including the counted miss. With that grading data and a controlled ordinary result, serialized `build_once_result` matched including the payload digest. D:261–286 selects the same sole key. O:560–581,732–746 reuses the decision on an identified retry. L:2740–2741 requests that only for an existing real grade call. O:1515–1535 requires an ID for the explicit option.

The result is scoped to the requested case. O:1317–1319,1357–1358 now round-trips JSON before sorting. For example, numeric keys 2 and 10 can change order when converted to strings. I did not establish universal byte identity for arbitrary payloads or separate live executions. `att/ATTACK_l170a.md:100,134` reports normalized comparisons. Q3 concerns several new keys.

### Q6 · The first-seal check must cover publication

**The journal test holds with its journal intact. The broader answer fails.** I reproduced a release after a first seal with all evidence intact, one loop at a time and no second sealer.

1. Stage A before the first seal. Pause the actual backlog child just before it executes the release program. I used a temporary wrapper that stopped itself and then executed the original argument vector on continuation. Simulate parent loss at launch.
2. Restart the fixture. It released A and sealed the next midday. Leave that seal, its receipt and all cycle files in place.
3. Stage B, including the sealed target. Resume the original child. It exited 0. The pointer named B and the release line said `route=backlog`, `grade_refs=[]`. B never went through the grade step.

This controls scheduling to test the crash interval. It does not estimate frequency. L:2559–2571 checks once, then launches a mutating command outside the cycle journal (L:2757–2758). L:2503–2507 supplies no expected candidate digest. S:1342–1355 reads whichever candidate stands then. S:1286–1289,1108–1110 leaves the first-seal decision to the caller and skips grades on this route. S:1368–1374,1414–1419 closes the grade lock before the move and lacks the ledger exclusion used by P:469–487.

Bind the release to the checked candidate. Journal and reconcile this child before resuming. Recheck first-seal evidence in the release critical section under stage, grade and ledger locks through the move and directory sync (S:733–742, REV9:1945–1947, `scripts/outcome_known_backfill.py:613–627`). This is the deferred item 6 Q7b with a live caller. A parent-side check alone cannot close that interval.

**Separate evidence-loss case.** I repeated T:1587–1602 with all three files reduced to their setup headers. The journal kept backlog closed. Moving only `children.jsonl` aside reopened it, with `cycle.json` still `COMPLETE` and hand-on still `record`. The next release was backlog with empty references. L:2580–2603 and P:1413–1419,1577–1592 treat the missing attempt like verified absence. s846a is right about path binding (L:808–819, `scripts/make_loop_workspace.py:243–249`). Even removing the whole workspace is unnecessary. Use surviving cycle and sibling evidence, accounting for legitimate bootstrap and backlog records (`scripts/outcome_known_backfill.py:369–385,415–424`). T:1605–1613 covers unknown with targets. L:2599–2601 refuses unknown without targets.

### Q7 · Off by default

I found no real stream work triggered with the switch off. `watcher_policies.json:213–216` and L:341–358 require the switch and binding. The workspace, halt, context, child limit and polling paths retain their real-mode checks (L:1840–1845,1855–1858,2364–2384,2752–2758,2787–2791,3230–3259).

There are shared effects. At `HEAD:agents/watcher_loop.py:820–830` a surviving group sufficed. At L:1072–1081,1124–1130 an unmarked group with a present leader after a start-time mismatch no longer suffices. That avoids treating a reused group number as proof. The sealed multi-key behavior in Q3, the JSON conversion and explicit retry in Q5, and the import change in Q8 also apply independently of the switch. I make no claim of replay byte identity.

### Q8 · Card inheritance

KE8 and KE9 passed (`tests/test_stage_release_k3.py:1114–1145`). S:125–131 now defaults an unset variable to empty only in the CLI. Importing from `daily3_scraper.py:140,760`, `scripts/outcome_known_backfill.py:22` or L:659,1802 no longer does that. WATCHER and Chapter 13 inherit the environment (`agents/watcher_agent.py:3927–3955,5690–5701`, L:2763–2765). The resolver deliberately passes empty to its own subprocess. Its wrapper comment still describes the old import (`scripts/make_loop_workspace.py:168–189`).

I intercepted `launch_learner` at the subprocess boundary. Unset, empty and `0` for `CUDA_VISIBLE_DEVICES` arrived unchanged. The known `CUDA_DEVICE_ORDER` omission remained in all three cases (`scripts/practice/run_practice_loop.py:307–318`). A device number alone need not preserve identity across different enumerations.

L:1231–1239 imports `prediction_generator.py:54–77`. The explicit import-time device query at `survivor_scorer.py:139–154` is conditional on named rig hosts. I found no new VM101 card call in these paths. `att/ATTACK_s843a.md:44–59` used stubs. Physical device use alongside training is **UNAVAILABLE** here.

### Q9 · Child ownership and waiting

I observed no unrelated kill. L:1042–1057 checks the saved start before signalling the group, and L:2763–2765 and `agents/watcher_agent.py:3947–3962` start new sessions. The Q6 child was alive and able to publish while the next start proceeded. The workspace scan at L:1134–1137,1154–1168 does not include the release script. A mark check for a journal intent at L:1171–1189 cannot recover an intent never written.

- **After launch.** I made the config load fail during `_child_seconds` for an out-of-cycle scratch sleep. I received `LOOP_REAL_REFUSED` while the child was still running and there was no latest cycle. I reaped it. L:2752–2785,2794–2798 calculates the limit after launch and only closes the log on this exception. Calculate it before starting, clean up and reap on post-launch exceptions, and bound the second wait at L:2775–2777 if signalling fails or is skipped.
- **False refusal beyond N2.** After a simulated kill I ran an unrelated sleeping Python process in the workspace with argument `notes-about-prediction_generator.py.txt` and no `--loop`. Restart returned 2, `CHILD_UNKNOWN` (L:1154–1168,1208–1219). Match the actual script argument. Separately, an exited child retained with `waitid(..., WNOWAIT)` showed state `Z` and was classified alive (L:966–980,1124–1130). Exclude zombies while still checking descendants.
- **Silent lock wait.** I held the loop's `sealed_pools.jsonl.mark.json.lock` for 0.4 seconds. `_need_files` blocked without a notice and resumed on unlock. This is a mark lock, separate from the ledger and notice locks. The unbounded wait follows from the blocking lock at `utils/scraper_guards.py:117,196,330–344,435–452`. I did not establish a second ordinary holder that keeps it indefinitely. Use the existing busy handling if this lock is contended.

## Verification and scope

I read both correction deltas, their applied code and the relevant base comparisons. I rechecked the request SHA-256 `287341d6bc4946d05119aea035ea72987d7aedc577f7c8c6c6722df04801dd91`. All 16 package and attack records and 13 of 15 after-file digests matched the request. The two differences from the older table are accounted for by item 59 on this base (`ee19d38`, O:418–429 and `watcher_policies.json:17–20`).

| Applied file | SHA-256 |
|---|---|
| `chapter_13_orchestrator.py` | `070ac059a9bbd5aea00877a79968a0f6ab89e76eeb4e92a2308c15c236a36de0` |
| `watcher_policies.json` | `027071cb622ab2046c11b6e49442c0819f79bc6af9a717c312d91f974523b62b` |

**Ran** with the torch environment in a temporary directory on synthetic streams. T:40–58,61–85,108–116 uses a stand-in WATCHER, with real grading and release programs on fixture files. The separate probes above use that setup. An observed bad outcome in a probe is evidence against the claim.

| Check | Result |
|---|---|
| `tests/test_loop_real_cycle.py`, excluding `stop_in_both_places`, `test_a_stop_ends`, `silent_step_of_a_rebuild` | 138 passed, 7 deselected |
| `tests/test_loop_real_mode.py`, selected switch, setup, binding, loader and visibility cases | 25 passed, 58 deselected |
| `tests/test_stage_release_k3.py --only` separately for KE8 and KE9 | Both passed |
| Review clone `git diff --check` | Clean |

**Remaining status.** Item 6 and the card fix are already on the base (`docs/TODO_CONSOLIDATED.md:7,9`). The proposed code exercised the ordinary synthetic day through release and a stand-in seal. The live objections above affect whether that can continue autonomously. The remaining activation work is recorded at `pkg/READY_l174a.md:164–182`, including item 18 integration, B176 setup, stream configuration and first release, workspace and checkpoint, B139 and B129. RF:5581–5583 already assigns reboot restart to item 58.

**UNAVAILABLE in this review** — real Step 6 timing and hardware behavior. I ran no real loop, pipeline step, training, rig operation or item 45 or 47 test. I did not repeat the full attack suites, assess hit rate or perform a landing proof. No further findings outside the questions beyond prior-record finding 1.
