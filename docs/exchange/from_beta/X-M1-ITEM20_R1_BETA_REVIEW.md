# X-M1-ITEM20 · R1 · Team Beta pre-commit review · 2026-12-24 PST

## Prior record

I repeated the seven searches in the request at `a682fa7`. Unique file counts match in order (8, 8, 2, 0, 4, 8, 3). The shell globs count two audits twice unless deduplicated. I also searched the rulings, proposals, chapter audits, TODO, exchange, drafts, owner records and tracked Python and shell files for previous diagnostics, poll and flag handling, lookup failures, EIO, link aliases, lock cleanup, B213 and the proof rules.

1. **ALREADY RECORDED** — The request omits the governing Four-Track v1.4a handoff (`docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:50,69,121–122`) and workflow (`docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:76,83–86`). Item 20 is part of routine practice. The Finisher retains the existing proof obligations. B161 feedback belongs in full learning acceptance. See finding 1.
2. **ALREADY RECORDED** — `CLAUDE.md:43–57`, `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md:94`, `docs/TODO_CONSOLIDATED.md:180,231,487`, `docs/drafts/grading_v1/ATTACK_GRADING_FIX6_20261130.md:176–201`, `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:767`, `docs/exchange/from_beta/X-ITEM7-PLAN_R1_BETA_REVIEW.md:95` and the 16:18 and 17:13 rulings in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:1431–1438,1544–1548`. P4, the first-miss convention, B213, both attacks and the two-draw loss are status. The analogous lookup failure in another reader is recorded in `docs/exchange/from_beta/X-F2-POINTER-READ_R1_BETA_REVIEW.md:53–67`.
3. **NEW** — The successful reset on a failed Chapter 13 lookup, the single-refusal timing, and the interaction with soak cleanup below. **CHANGES A RULING** — none.

I did not search other machines, private archives, live state or unrelated owner and exchange records.

## Trees and evidence

Review clone `~/tfm_worktrees/i20-beta-r1-s729a-20261223`, HEAD `a682fa7813b356e59945366c622e8768c6f8889a`. Initial `git status --porcelain` follows.

```text
 M .gitignore
 M chapter_13_diagnostics.py
 M chapter_13_orchestrator.py
 M tests/test_c13_audit_result_g.py
?? docs/drafts/m1_item20_beta_r1_20261223/
?? tests/test_chapter13_previous_result.py
```

Exchange checkout `b7c5e937406c26d4aa9eed63fa8958b56e7a4204` at read time.

```text
?? docs/exchange/to_beta/X-M1-ITEM20_R1_ALPHA_REVIEW_REQUEST_previous_result_file.md
```

All five file and twelve record SHA-256 values matched request lines 84–103. The refit diff passed reverse apply-check against the package. Removing hunk headers and index lines left identical diffs. Below, D is `chapter_13_diagnostics.py`, O is `chapter_13_orchestrator.py`, T is `tests/test_chapter13_previous_result.py`, W is `agents/watcher_loop.py`, and record paths start at `docs/drafts/m1_item20_beta_r1_20261223/` in the clone.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Legacy count | OBJECTION | LIVE — One storage lookup error on a valid file lets both saving programs report success and replace a four-miss streak with zero. |
| Q2 · Grade ordering | NO OBJECTION | — |
| Q3 · Daemon and L11 | SUGGESTION | — |
| Q4 · Loop refusal | NO OBJECTION | — |
| Q5 · Crash consistency | NO OBJECTION | — |
| Q6 · Folder sync | NO OBJECTION | — |
| Q7 · Leftovers | SUGGESTION | — |
| Q8 · GA2 | NO OBJECTION | — |
| Q9 · Compatibility | NO OBJECTION | — |
| Q10 · Limits and landing evidence | NEEDS EVIDENCE | — |
| Q11 · B161 | NO OBJECTION | — |

**One LIVE objection.** The lock and rename address the original competing writes. The reader still treats a failed lookup as permission to start over. This predates the patch and contradicts the package's stated behavior on an unusable file. My review is advisory. Michael decides.

## Findings

1. **Governing record omitted.** Apply the v1.4a scope and proof rules cited above to Q10 and Q11. No additional gate follows from this review.
2. **A reported storage error can silently erase the comparison** (Q1). I reproduced it with a previous file produced entirely by the package. The missing miss-limit flag is observable. I did not measure a change in subsequent decisions or hit rate.
3. **One refused poll suffices** (Q3). Both draws need not arrive while the lock is held.
4. **The soak script can delete a held lock** (Q7). I found no evidence this cleanup runs in the normal counted loop.

## Reasons and reproduction

### Q1 · Successful reset

Using T:104–119, I ran five ordinary standalone misses in a fresh folder to produce a complete file with streak 4. On the sixth I made `os.stat` raise `OSError(5, "Input/output error")` once, only for the previous path when called by `exists` from `load_previous_diagnostics`. All opens, reads and writes remained real.

| Sixth miss | Exit | Saved streak | Previous input SHA-256 | CONSECUTIVE_MISS_LIMIT |
|---|---:|---:|---|---|
| Control | 0 | 5 | Matched the pre-run bytes | Present |
| One EIO | 0 | 0 | null | Absent |

With T's smaller streak-4 fixture I repeated the control, EIO and EACCES separately through both programs on the package and unchanged Chapter 13 sources. All four fault cases on each tree saved zero. Standalone printed completion and `--once --no-llm --json` returned `pending_approval`. No hand corruption or concurrent writer was needed.

D:496,519–521 and base D:462–466 use `exists`, which catches `OSError` (`/usr/lib/python3.10/genericpath.py:16–22`). The read-error handler at D:498–507 never runs. T:411–422 injects inside the later loader. D:936,952–975,990–993,1073–1075,1364–1370,1405–1406 then save a first-run result over good state. The null digest masks why the input went unused.

**Smallest correction.** Make the previous-file lookup explicit under the lock. Allow only genuine absence to start over. Propagate other lookup failures with the existing keep-and-repair message. After a positive lookup, a failed second lookup or read should also stop. Exercise the fault above through both entry points, compare the prior bytes before and after refusal, then retry normally for 5. Retain the absent-file control. No configuration changes the lookup.

With successful I/O and a stable lock path I found no lost concurrent increment. L12 is consistent with the legacy rule. The first miss without a baseline saves zero, a subsequent miss adds one per invocation, and a hit resets it (D:936–975, T:216–234,527–535). Sealed streaks use the grade history when available (D:939–950).

### Q2 and Q4 · Ordering and refusal

Both saving entries acquire before generation. The daemon passes its acquired context. The standalone dry run disables grade writes (D:1556–1586, O:440–452,710–719). The sealed append occurs **inside the lock but before previous-file validation** (D:261–265,1220–1224,1257, `pool_contract.py:2028–2038`). Direct library callers must supply the locking discipline (D:1188–1192,1385–1388). I found no other production saving caller.

I held the lock over a synthetic sealed `--once` with a cycle ID and result path using `tests/test_c13_audit_result_g.py:393–430`. Exit was 0, outcome was `error`, sealed payload was null, and neither grades nor previous file appeared. I passed that result to W's real `check_grade` with a matching cycle ID and minimal context. It returned `c13_error`. After release a separate invocation produced a new counted due grade. The loop checks the payload and stops before deciding, and a stopped cycle requires operator disposition (O:629–634,1241–1265,1494–1511, W:960–976,1287–1293,1634–1647). Safe refusal costs availability. The retry was my separate call.

### Q3 · Daemon

On acquisition failure the daemon sleeps and continues without clearing. After entry the nested context closes the descriptor on normal return or exception before triggers, with the outer stack covering early exit (D:548–567, O:440–452,491–495,703–731). I found no retained lock in those paths. A cycle error still consumes the flag (T:333–345). L2 and the inherited descriptor in L8 remain separate limits.

I ran T's daemon at 0.2 s per poll (T:84–92,251–276), with synthetic history and flags carrying IDs. The control processed A then B, streak 2. I held the lock for A's first poll, released immediately after the warning, then published B **20 ms after release**. One warning, only B processed, streak 1. The lock was free when B arrived. L11 should say that A is lost if B becomes latest before the next successful read. Even a short overlap can do it.

The ingestion writer includes `draw_id` and a history hash (`draw_ingestion_daemon.py:286–297`). The injector omits the ID (`synthetic_draw_injector.py:355–362`). O:323–346,703–722 uses truthiness and deletes one path. D:180–186 takes the latest draw. I accept this narrower limit for the test/manual daemon in this landing (`docs/CHAPTER_13_AUDIT.md:366,410–412`). It provides no per-draw delivery guarantee. I would keep queue design outside P4.

### Q5 and Q6 · Durability

For an initially good or absent previous file on the stated local filesystem, I found no process-crash point that publishes partial JSON. D:570–597 flushes and syncs the sibling before replacement, then syncs the directory. T:162–209 covers kill, short write, rename failure, ordering and failed directory sync. Power loss is **UNAVAILABLE** experimentally. The conclusion assumes the filesystem honors those operations. Current output and archive can still tear (D:1400–1412).

Report the directory-sync error. The new file is visible and persistence is uncertain. Rolling back or blindly repeating a legacy miss risks another error. L13 correctly includes archive failure after replacement. The same warning about an already advanced count would help there.

### Q7 · Lock lifetime and leftovers

`git check-ignore -v` matched the lock and a representative temporary name (`.gitignore:41,55`, D:575). I found no normal reader of the temporary name. **Exception for cleanup.** `run_soak_c.sh:19,38,306–313` deletes every matching lock older than 60 minutes without checking ownership. In scratch I paused A before saving, aged the lock by 4,000 seconds, verified the script's find predicate, unlinked only that fixture and ran B, then released A. Both exited 0. The inode changed and streak 1 ended at 2 instead of 3 (T:69–79, D:549–567). I did not run the soak script. Exclude the persistent lock from age cleanup or keep that cleanup away from active writers. This needs a separate soak startup overlapping an unusually long holder.

Also retain the hard-link limit already visible in `fixattack/logs/probe_p20.log:6`. When I linked the lock name to the previous file in scratch, D:553–564 replaced JSON with the holder line before exit 2. The “left as it is” message was false. This needs externally prepared links. Rejecting a multiply linked lock before truncation would avoid it.

### Q8 and Q9 · Parity and file types

GA2 passed. The exact lock name must appear on both once legs and be absent on status. Remaining names, contents, stdout and exit codes are compared (`tests/test_c13_audit_result_g.py:510–520,587–614`). The exact message substitution also applies to file text and names. Scoping it to stdout would be cleaner. I found no fixture difference hidden by it.

I checked the six emitted fields in all seven revisions returned by the file history. In chronological order the D line ranges are `a7c13f7:403–555`, `358e615:425–577`, `d1dfa3f:564–744`, `aa29a31:589–769`, `34caccf:672–852`, `b3e949e:678–858` and `56515f3:694–874`. I found no rejected normal writer shape. D:483–490,511–518 accepts missing fields. L3 should call top features an object. Values inside it and unhashable members of the hit list can still cause general errors (D:810–812,857–881,909). The numeric type checks also accept booleans.

### Q10 · Landing evidence

Keep L15's three runs as planned, alongside the existing targeted proof on the landing base, including the lookup correction. L15 alone does not establish that the required comparisons ran. Verify matching assertions were reached on both sides. The refit explicitly leaves wider tests outstanding (`refit/READY_i20_s729a.md:125–127`). Both loop files and the full hash suite were **UNAVAILABLE** under this review's temporary-folder restriction. Their harnesses reject the writable scratch location (`tests/fixtures/loop_replay/loop_harness.py:34–43`, `tests/test_hash_fields_b7_b9_b10_b11.py:1160–1166`). My Q4 check covers the refusal handoff only.

L14's exit 2 applies to standalone contention and bad content. A lock open error can exit 99, and an ordinary `--once` cycle error exits 0 (D:548–551,1591–1601, O:1494–1511). L16 describes worktree comparisons, so clearing on a clean landing is an inference (`tests/test_s172_phase4_coordinator.py:1626–1630,2443`, `tests/test_gate12_cleantree_admission.py:941–958`). Item 10 has since appended seven lines to main's `.gitignore` (`53e23ae:.gitignore:194–200`). Preserve them and recompute its landing hash. `git diff --check` reported added whitespace at O:416,717. No other hold from L1–L17.

### Q11 · B161

Accept L18 for the default-off landing. O:188–197,440–469,1373 puts write-back after release. Extending this lock through the database call would not recover a grade made durable before a failed save. For (a) and (b), only a new counted due grade qualifies (D:380–401, O:362–375). I checked the recorded null case. The base wrote three rows. The package retained the grade and wrote none even after retry (`refit/logs/probe_on_base.json:71–101`, `probe_on_pkg.json:195–219`). B213 records a proposed warning and test, with no automatic credit repair promised.

Qualify (c) by the **grading snapshot**. A refusal writes no grade even with write-back off. A retry against a newer snapshot can grade multiple eligible records but only the latest due one is selected for credit (D:252–265,282–292,380–401, `pool_contract.py:1932–1937,2024–2038`). Arrival alone does not change a pinned snapshot (W:912–925). L11's sealed statement assumes both records remain eligible and available. I read Alpha's B161 evidence and did not independently run a database writer or the unprovided s735a cases.

## Checks run

With `~/venvs/torch` active, bytecode and pytest cache disabled, CPU only and synthetic fixtures under `/tmp`, I ran T (72 passed), GA2 (1 passed, one pytest return-value warning), and the focused probes above. For GA2 and baseline controls I used the exchange checkout after confirming its diagnostics, orchestrator, triggers and pool contract matched the four base blobs by SHA-256. This was not a whole-tree base proof. I ran the searches, hash, ignore and diff checks above. I only read the remaining attack and refit evidence. No pipeline, fleet, live state or landing action was used.
