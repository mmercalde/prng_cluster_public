# X-M1-ITEM20B R1 · Team Beta review before commit

## Prior record

2026-12-24 PST · Base and review clone HEAD `376c101c1728cafae594f141fea78eb6b6101ff0`. I read the applied refit in Alpha's `i20b-beta-r1-20261224` clone. Unprefixed code anchors below refer to that clone. “Base” means the unchanged checkout. The review is advisory.

I searched the rulings, proposals, chapter audits, TODO, exchange, selected drafts, handoffs, owner records and Python callers for B224, flag loss and clearing, pool read failures, cooldown resets, timestamps, counters and approval. I checked the learning loop in `CLAUDE.md:68–103`, part a, the Item 7 schedule, B129/B225 and the supplied READY and attacks. I did not search private archives, other hosts, live state or every draft. I did not inspect project draws or pools.

1. **ALREADY RECORDED — governing record missing from the request.** `docs/TODO_CONSOLIDATED.md:460,559` and `docs/TFM_SESSION_HANDOFF_20261210_ADDENDUM_2.md:24` and `docs/TFM_SESSION_HANDOFF_20261210_ADDENDUM_19.md:12` put three graded draws on B129 trigger-driven retrains. See `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:42–46,194–198` and the delegated Item 25 answer at `:5670–5681` placing the start at approval. The Chapter 13 counter has its own recorded order in `docs/drafts/item7_v1/PLAN_ITEM7_v3_20261201.md:470–481` and `docs/exchange/from_beta/X-ITEM7-PLAN_R2_BETA_REVIEW.md:73`. See Q4.
2. **ALREADY RECORDED** — B224 (`docs/TODO_CONSOLIDATED.md:554`), flag consumption after cycle errors and latest-only delivery (`docs/exchange/from_beta/X-M1-ITEM20_R1_BETA_REVIEW.md:86–90`, `docs/drafts/m1_item20_land_20261224/s748a/ATTACK_s748a.md:22`), l112a B1/B2 (`att/ATTACK_l112a.md:29–30`) and l139a G1–G3/N1–N5 (`read/ATTACK_l139a.md:31–38`). These are statuses.
3. **NEW** — independent evidence on this refit below. **CHANGES A RULING** — none.

`git status --porcelain` when read, in the review clone

```text
 M chapter_13_diagnostics.py
 M chapter_13_orchestrator.py
 M chapter_13_triggers.py
 M tests/test_chapter13_previous_result.py
?? docs/drafts/m1_item20b_beta_r1_20261224/
?? tests/test_chapter13_storage_errors.py
```

In the receiving checkout

```text
?? docs/exchange/to_beta/X-M1-ITEM20B_R1_ALPHA_REVIEW_REQUEST_failed_looks_and_cooldown.md
```

I matched the four base files, five reviewed files and six records by SHA-256 against request lines 78–91. `git apply --reverse --check` succeeded for `pkg/package_i20b_on_main.diff` (`a768bbfa7cc5d4355192c78ad376ab05dcf4a61ea08b7797ce457ad694e9dc04`). Record paths are relative to the clone's `docs/drafts/m1_item20b_beta_r1_20261224/`.

D = `chapter_13_diagnostics.py`, O = `chapter_13_orchestrator.py`, T = `chapter_13_triggers.py`, S = `tests/test_chapter13_storage_errors.py`, W = `agents/watcher_loop.py`.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · One failed look | OBJECTION | LIVE — A single pool I/O error consumes the flag for an ungraded hit and the next miss advances a stale streak. |
| Q2 · Clock correction | OBJECTION | LIVE — After a clock correction the daemon can overwrite a genuine WATCHER reset and immediately issue a request during cooldown. |
| Q3 · Hand entry | SUGGESTION | — |
| Q4 · Mid-cycle reset | NO OBJECTION | — |
| Q5 · Simpler save | SUGGESTION | — |
| Q6 · Error-free differences | SUGGESTION | — |

### Q1 · A hit can still be lost

B224's two specific failures are addressed in the tested cases. A failed post-save flag lookup no longer repeats the saved cycle (`D:681–682`, `O:807–814,831–844,851–867`, `S:214–242`). A pool I/O error stops grading before a false miss is saved (`D:97–107,139–150,202–210,1388–1396`). **The unattended daemon still loses the hit.** I started at four misses, supplied HIT in the pool and history, waited for the cycle and flag removal plus 0.45 seconds at 0.1 seconds per poll, then supplied NEXT, a miss. No manual run, halt, restart, overlapping draw or second fault.

| Fault on HIT | First cycle | Flag after cycle | Streak after HIT → after NEXT |
|---|---|---|---|
| None | HIT graded | Gone | 0 → 1 |
| One pool stat EIO | Error, no grade | Gone | 4 → 5 |
| One pool read EIO | Error, no grade | Gone | 4 → 5 |

`O:484–496,714–726,741–745` returns an error result. `O:830–844` knows the save did not happen but removes the flag before giving manual advice (`O:363–384`). This lies outside READY limits 1–6. It is recoverable **before** NEXT by hand. `S:342–352,602–634` explicitly perform that recovery, and the earlier sweep specifies a person following the log (`att/ATTACK_l112a.md:97–106`). Those results do not establish unattended recovery.

Keep the flag on a transient legacy pool lookup/read failure before saving, as for the start-of-cycle cooldown read (`O:473–479,830–844`). Retry at the next poll and give matching advice. Limit this to known pre-grade failures. A blanket retry of failed cycles could repeat work already saved, especially on the separate sealed path (`D:1380–1387`). Check the sequence above without a helper rerun.

There is also the recorded latest-only limitation. The second flag lookup still uses `exists` (`O:337–355,807–814`). I injected EIO there. The flag stayed, no I/O error was logged, and publishing NEXT before the next poll left only NEXT graded (`D:236–242`). Reuse the successful poll lookup or propagate this error. This second case requires a newer draw before retry. The pool case does not.

### Q2 · A future timestamp can erase a valid reset

I reproduced l139a G1 with a held UTC timestamp one hour ahead, without changing the host clock. Between cycles I used the real `record_cooldown` on a synthetic workspace (`W:2295–2303`, `S:667–675,757–767`). It wrote 04:04:06 UTC and count 0. The daemon called it older, saved 05:04:05 and count 5, and wrote a pending request. A restart and one more draw produced count 6 and another request. With an ordinary earlier held time the reset survived, count was 1 and no request appeared.

`T:243–246,270–281,977–996` orders strings and counts, then saves the winner. A finite lead can expire, but waiting cannot restore the overwritten reset. Parsing UTC alone cannot fix a clock rollback. When the held time is in the future and a complete, distinct, plausible reset has arrived, honor that reset before evaluation and at the final read. Keep the stale-backup and same-retrain count protections. Check both the one-hour case across restart and the older-copy controls (`S:774–791`). The two fields alone cannot settle every conflict between a restored backup and a clock correction.

### Q3 · What counts as a manual reset

In synthetic two-cycle checks, all three examples left the held timestamp in place and produced a request. In the offset case, 20:00 at −08:00 on February 1 was an hour **later** than 03:00 UTC on February 2, yet the text sorted earlier (`T:243–246,270–281`).

**W6** — No. A lower count with the same timestamp, or just a count without the timestamp, cannot establish a new retrain. Accepting it would also accept a stale copy and discard increments held after a failed save.

**W5** — No. A slash date gives neither time of day nor offset.

**W12** — A complete, offset-aware ISO timestamp identifies an instant. Compare in UTC if it is accepted, including an equivalent instant written two ways. A different spelling alone must not restart cooldown. The product writers use UTC (`T:882–884,953–955`, `W:2295–2303`). I found no owner requirement for additional hand-entry formats. For a manual repair, use the logged pair in the writer's format. For an intentional rollback, stop, correct and restart as advised at `T:274–280`.

### Q4 · Which rule applies

Chapter 13 already checks `acceptance_rules.cooldown_runs` before evaluating a trigger (`T:412–415,556–587`, base `T:490–505`). After a change of retrain time the refit repeats that check **before** incrementing. Only a positive remainder replaces the earlier decision (`T:977–996`, `O:589–603`). The in-flight grade counts as one, so a reset to zero with a limit of three ends the cycle at one. The two timing cases and zero-limit control exercise precisely that distinction (`S:910–932`). A sealed cycle without a newly counted primary grade returns earlier (`O:572–585`).

This is a request decision. WATCHER separately compares graded draws against `approved_at_draw` (`agents/watcher_trigger_approval.py:634–637,763–785`, `watcher_policies.json:45,201–208`). An early request alone does not demonstrate an early WATCHER launch.

### Q5 · The extra lines and atomic save

Keep the start read for evaluation on current state, the last read to catch a reset during grading, and the pre-increment check above. Keeping the larger count for the same retrain preserves unsaved draws. The failed-final-read path avoids writing over an unknown record (`O:473–477`, `T:257–281,977–996`). The warning suppression at `T:217,276–278,294` affects log volume. It is optional for B1/B2 correctness.

I favor replacing the in-place save and the ownership guess together. Reuse `W:175–183` with the existing JSON bytes for a regular file. It uses a sibling temporary name per process, flushes, syncs and replaces. `W:160–172` also works if sorted keys and the extra newline are acceptable. This removes the reason for `T:215,248–255,264–268,289–293` and the N1 collision. Preserve or explicitly address link behavior, and distinguish failure before replacement from directory sync failure afterwards. Retarget fault tests to the actual temporary write and replacement. This suggestion does not solve two writers racing after the final read (READY limit 13), and I did not run l139a's alternative (`read/ATTACK_l139a.md:146–153`).

### Q6 · Correct the comparison with main

I traced one healthy legacy daemon cycle with an existing cooldown file in both trees. Both graded NEW, ended at streak 5 and wrote identical cooldown values. The request understates the additional I/O relative to **this base**.

| Observed calls including startup and save | Base | Refit |
|---|---:|---:|
| Cooldown opens, including one write | 2 | 4 |
| Cooldown stat calls | 1 | 3 |
| Flag stat calls | 2 | 3 |
| Pool stat calls | 1 | 2 |

There are **two** additional cooldown reads on this counted path (`T:337–339,979`, `O:477`, base `T:272–274,900–908`), plus the extra flag and pool lookups (`O:339,807–814`, `D:141,203–206`, base `O:338,753`, base `D:100,155`). I measured calls, not wall-clock cost. A gone, incomplete or older state can also cause the new warning even with successful I/O (`T:270–281`). With valid JSON containing the wrong field type (`"last_retrain_at": 5`), base `--once` exited 0 and moved 4 to 5. The refit exited 1 before grading and stayed at 4 (`T:227–246`, base `T:220–225,500–502`, `S:840–847`). That is a useful change outside healthy input parity.

The two policy reads predate the refit (`O:626–650`, `T:629–640`, base `O:591–597`, base `T:563–574`). I found no new routing change there. In the refitted regions, durable history and a person request containing a draw still use the atomic writer. Ordinary writes retain their earlier paths (`T:366–379,641–652,757–764,1008–1018`, base `T:301–313,575–580`). I instrumented the two writer methods in scratch and observed two atomic calls in the durable/draw case and zero in the ordinary case.

## Checks and other findings

I activated `~/venvs/torch` and ran `python -m pytest -q -p no:cacheprovider` against the clone's `tests/test_chapter13_storage_errors.py` and `tests/test_chapter13_previous_result.py` from a temporary directory. **263 passed**, four Pydantic deprecation warnings. I ran the additional synthetic checks above using the fixture harness (`S:46–106,165–205,307–310`). I read the supplied reports. Independent replication of the full attack sweeps and landing proof is **UNAVAILABLE** in this review. No live data, pipeline, fleet or real retrain was used.

1. **NEW — request inventory only.** Request line 66 mentions the longer wait. The previous-result test also redirects the global halt fixture (`tests/test_chapter13_previous_result.py:101,293–297`). Both changes are appropriate.
2. **NEW — formatting only.** `git diff --check` flagged trailing whitespace on blank lines at `O:385` and `T:242,247,256,973`. No operational effect.
