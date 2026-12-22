## Prior record

**X-B137-DEAD-RIG · R1 · Beta pre-commit review · 2026-12-22 PST**  
Base read in both trees · `e461323be0fd97d46f2c4ff5818bc5bb45d46b2c`  
Candidate · `/home/michael/tfm_worktrees/b137-beta-r1-20261222`  
Request · `docs/exchange/to_beta/X-B137-DEAD-RIG_R1_ALPHA_REVIEW_REQUEST_dead_rig_rescore.md`

**Finding 1 · ALREADY RECORDED · Governing records omitted from the request's search.** Add `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt:8–14,20` and `CLAUDE.md:158` for Q5 and Q9, and `logs/e2e_session/OWNER_RULING_watcher_applied_record_20261130.txt:1` for Q8. The former requires traceable input and output bytes. The general WATCHER acceptance work H3 is parked (`docs/TFM_HASH_POLICY_TRACKER.md:79–83`). The latter specifies a record of applied settings that differ from defaults. The five B137 recommendations as put to Michael are also tracked in `docs/TFM_SESSION_HANDOFF_20261210_ADDENDUM_68.md:11–17`, confirmed in addendum 78 at lines 17–19. These agree with Alpha's summary.

- **ALREADY RECORDED** · I searched the Beta rulings, proposals, chapter audits, master list, exchanges and wider docs for B135/B137, dead rig, re-score, B143/B144, history inputs, partial replies, stale chunks, dry-run parsing, config and accepted hashes, timeout, stagger, move records and warnings. I checked `CLAUDE.md:43–76`, `docs/TODO_CONSOLIDATED.md:128–136,190,193,391,393,399–401`, X-ONE-DATASET R1/R2 and the owner log `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF) at 494–517, 586–588, 633–634, 2439, 2565 and 2906–2908. B143+B144 landed at `019c162`. B137 remains the separate recovery change. RF:2908 calls for a fix-or-limit list for Michael.
- **NEW** · The split argument parsing, lost mismatch, timing, config snapshot and warning cases below. The same-seed merge weakness is already recorded. The comparison against B137's new hash is new evidence.
- **CHANGES A RULING** · None proposed. I did not search the rigs, hosts, private repo, archives, other worktrees or live state. The earlier build reports held by the lead were unavailable here.

**Review clone, `git status --porcelain` at first read**

```text
 M agent_manifests/full_scoring.json
 M agents/registry/parameter_registry.py
 M agents/watcher_applied_types.py
 M run_step3_full_scoring.sh
 M scripts_coordinator.py
 M tests/test_item4b_input_binding.py
 M tests/test_s50c_c5_c1.py
 M tests/test_step3_history_guard.py
 M tests/test_step3_stale_chunk_repro.py
?? docs/drafts/b137_refit_20261222/
?? tests/_b137_r2_driver.py
?? tests/attack_s438a/
?? tests/test_b137_dead_rig.py
?? tests/test_b137_fix_r2.py
?? utils/step3_results.py
```

**Main, same command before writing**

```text
?? docs/exchange/to_beta/X-B137-DEAD-RIG_R1_ALPHA_REVIEW_REQUEST_dead_rig_rescore.md
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · B143+B144 | OBJECTION | LIVE — A missing margin value before `--dry-run` bypasses the dry-run stop and can leave the previous fresh pair after a failed real attempt. |
| Q2 · Process stop | SUGGESTION | — |
| Q3 · Margin and deadline | OBJECTION | LIVE — Time spent recording the plan can push a job past the stop deadline, and queued jobs keep consuming stagger delays after the stop. |
| Q4 · Moves | NO OBJECTION | — |
| Q5 · Accepted hashes | OBJECTION | THEORETICAL — Replacing a checked result before merge requires another writer in the private run folder, which I did not find on the ordinary path. |
| Q6 · Discard or stop | OBJECTION | LIVE — A dropped connection after a complete conflicting hash line can turn observed other draws into a successful run. |
| Q7 · Error reporting | SUGGESTION | — |
| Q8 · Registration | NO OBJECTION | — |
| Q9 · Other issues | OBJECTION | LIVE — When two rigs are discarded together each warning reports the other rig's jobs as its own. |

**Beta position · Hold for Michael's fix-or-limit decision.** The most consequential case is Q6. I reproduced publication and a fresh result after a positive mismatch. Q1 also defeats an explicit dry run. The Q9 warning affects the operator's record only.

Anchors below use the review clone. SH = `run_step3_full_scoring.sh`, SC = `scripts_coordinator.py`, SR = `utils/step3_results.py`, W = `agents/watcher_agent.py`.

## Evidence and reasoning

**Q1.** I started with an aggregate and history record that passed freshness. With `--rescore-margin-s --dry-run`, the early scan sees a dry run (SH:82–107), so cleanup preserves the old pair (SH:119–136). The main parser consumes `--dry-run` as the margin (SH:314,342–345,372–375). I measured `keep=true actual_dry=false margin=--dry-run`. The dry-run exit at SH:463–468 was bypassed. On a discarded rig the coordinator rejected the missing numeric value, the shell exited 3, and the old pair still passed freshness (SH:1142–1150,1158–1161). Reject a missing or option-shaped value before side effects and use one parse for both decisions. Test this exact argv with an existing fresh pair and assert no dispatch.

The ordinary controls behaved as intended. A complete mismatch removed the old pair and exited 3. The CLI mapper returned 1 (W:5146–5154,5599–5610). With stable histories, re-scores in both modes published a fresh pair (SH:1498–1508,1622–1637, W:1411–1432).

I also found a legitimate stale result. Changing only the supplied holdout during a simulated re-score stopped default mode with 3, but `--step2-apply on` finished with 0 and immediately checked stale. SH:1164–1188 skips the second source check on that arm. SH:1263–1270 and `utils/step2_config.py:841–873` check the train bytes and both row stamps. W:1424–1429 reads the current holdout. The record described the scored inputs correctly. This is a changing-input limit, independent of the dry-run objection.

**Q2.** The ordinary child, sibling isolation, timeout and TERM-resistant fixture tests passed (`tests/test_b137_fix_r2.py:169–228`). SC:1494–1515,1532–1560,1567–1591 tracks sampled descendants and checks start times. PID reuse between the snapshot and `os.kill` remains possible. The absolute claim at SC:638–639 is too strong. A stable process handle would close that particular race.

Limit 1 is real but narrower than the full exposure. WATCHER checks time around a blocking `readline` and sends group KILL only if the direct child is still running after TERM (W:3756–3759,3796–3813). If WATCHER intervenes first, a TERM-resistant descendant in the same group can survive when the coordinator and shell exit before escalation. This is an inference, with no such real worker observed. Keep the detached cases (`tests/attack_s438a/test_attack_s438a.py:174–200`) and track bounded group cleanup separately. A subreaper alone would still need to identify and reap adopted children.

**Q3.** Keep the same margin for admission and stopping. The reported 33.6 s and 51.6 s tails support 180 s provisionally at the two tested sizes. The two-point linear extrapolation to 395k is 157.8 s. Neither that size nor a worst-case bound was measured (request:135–137,187–189). Two timing defects are independent of that choice.

1. SC:1357–1372 uses the original remaining time. SC:1395–1416 computes the timer delay **before** the per-job plan writes and starts the timer **after** them. Each write calls fsync (SC:1245–1263). With 180.65 s left, the default 180 s margin, a 0.5 s estimate and 0.8 s injected plan delay, the fake job started and succeeded after the 0.65 s budget had expired. Total measured time was 0.94 s. Use one monotonic deadline, recalculate remaining time after setup and check it before launch and before accepting success.
2. SC:1625–1642 sleeps before checking the stop, even for every skipped job. With three jobs on one local slot, the first waited for the 11 s stop. No other job ran. Return took **17.01 s**, including two further 3 s sleeps (SC:76,398–399). With 61 queued jobs the sleeps alone consume 180 s. This is arithmetic, not a measured large run. The current local config has one GPU (`distributed_config.json:4–10`). Make the wait interruptible and record skipped jobs without sleeping. The stated 5 + 2 s process grace (SC:225–228) does not bound the time to the manifest and error line.

**Q4.** All four before/after rename kills and the completed-move control passed (`tests/test_b137_fix_r2.py:399–431`). SC:1477–1483 logs the pre-move digest, then renames, then logs completion. SR:293–322 checks both paths. I found no incorrect location or digest from a kill alone. The displayed digest is historical. If another writer changes the file, the reader does not rehash it.

**Q5.** Both local paths check JSON at execution and hash a later read (SC:1709–1720,1814–1836, SR:155–165,229–246). The missing-file test passed (`tests/test_b137_fix_r2.py:359–376`). Neither digest binds the merge read. In a controlled replacement after `after-rescore`, I changed only score 1 to 999. The accepted hash differed, Phase 5 merged 999, and freshness passed. SH:1383–1392,1436–1450 reads by glob and checks the seed multiset. The existing limitation is in `docs/TODO_CONSOLIDATED.md:190,193`. Compare the exact bytes parsed at merge with each job's accepted hash and require an exact file set. No ordinary concurrent writer was demonstrated.

**Q6.** SH:725–735 parses the digest lines, then returns unavailable on a transport error or missing end marker **before** comparing those digests at SH:741–748. SH:999–1019 retries and exempts remote `no_answer` from failure. SR:127–135,167–175,198–199 then permits recovery. I used the full SHA-256 of `[99]` against a train file containing `[1, 2, 3]`.

| Synthetic reply after jobs | Recorded rig state | Re-scores | Shell exit | Fresh |
|---|---|---:|---:|---|
| Wrong train hash, END, exit 0 | mismatch | 0 | 3 | no |
| Wrong train hash, disconnect, then silence twice | no_answer | 1 | 0 | yes |
| Wrong train hash and END, exit 255 on all tries | no_answer | 1 | 0 | yes |
| Wrong train hash, disconnect, then complete matching reply | matched | 0 | 0 | yes |
| Silence throughout | no_answer | 1 | 0 | yes |

In the retry case even the pulled rig result was accepted. The successful cases wrote `history_inputs.matched=true` (SH:1286–1292,1323). Preserve a complete, well-formed conflicting digest for a requested filename across all attempts. It must take precedence over transport failure and later matches. Require exit 3, mismatch evidence and no publication in all three mixed cases. Keep the silence control. The existing checks separate clean mismatch and silence (`tests/test_step3_history_guard.py:386–405`). For genuinely silent rigs the second localhost and source checks match recommendation 4. Accepted rigs need only their own post-job check.

**Q7.** Keep the shell as the single operator-facing reporter. Hand use already says refused or stopped and returns nonzero (SC:2090–2106, SH:1152–1161). Limit the one-line claim to the handled re-score errors. Profile resolution and other rc 2 paths can still print their own `ERROR:` (SC:2041–2064,2103–2106). I injected the conflicting profile and set ID only at continuation and counted two lines. The normal shell rejects that combination earlier (SH:141–145). This is diagnostic scope only.

**Q8.** Retain both entries. The null manifest default leaves the registry authoritative. WATCHER omits null and forwards a supplied value as a hyphenated option (`agent_manifests/full_scoring.json:119–130`, W:3077–3102, SH:375,1142–1150). The typed record has its own bounded allowlist (`agents/watcher_applied_types.py:1–12,115–124`). The registry bounds and path-based lookup agree (`agents/registry/parameter_registry.py:496–512`, SC:242–291). Qualify the claim about refusal. With unlimited time SC:1307 bypasses validation and provenance. I supplied −1 with no limit and the fake job succeeded. Validate supplied values consistently or document that they are ignored in that mode.

**Q9.** SR:247–256 assigns every successful job of the combined re-score to every discarded node. With rigX assigned only `chunk_0000` and rigY only `chunk_0001`, both warnings claimed two jobs and listed both IDs. The discard lists were correct. Intersect each list with successful re-score IDs. Assert the exact counts and IDs, including a rig with zero outstanding jobs. The current two-rig test checks the combined list and warning presence (`tests/test_b137_dead_rig.py:305–308,435–446`).

## Additional findings

**2 · NEW · Config hash can identify the wrong input.** SC:651–654 reads the config at dispatch, but SC:1228–1232 opens it again after execution for the first digest. I changed the local GPU count from one to two immediately before manifest writing. The first manifest described one GPU but recorded the second file's hash. Continuation accepted two GPUs (SC:1320–1329). This needed an external edit, so I treat it as theoretical. Hash and parse the same buffer on both reads, as SC:806–810 does for jobs. The existing change test edits only after the manifest exists (`tests/test_b137_dead_rig.py:772–787`).

**3 · NEW · Interaction test location.** In the supplied records folder, `docs/drafts/b137_refit_20261222/test_s543a_b137_b143_interactions.py:22–25,62–66` resolves its root to `docs/drafts`. Run it from a test location one directory below the clone root or fix the root lookup before reusing it. I did not count Alpha's three results as local reruns.

## Checks and limits

- All 15 request hashes matched twice. The five entries in the records folder's `SHA256SUMS`, reverse patch check, `bash -n` and `git diff --check` passed. The candidate status remained unchanged.
- With `~/venvs/torch` activated and local transport shims, pytest on `tests/test_b137_fix_r2.py` and `tests/test_b137_dead_rig.py` with `-k 'not mutant and not e2e and not test_gate and not test_step2_records_nothing_new'` gave **72 passed, 105 deselected**.
- Scratch checks used temporary files, synthetic replies and rows, the candidate's shell sections for cleanup, checks, decision, merge and publication, and the real continuation logic with job execution replaced. I supplied 7200 s for the shell fixture and ran W's extracted freshness function with the output path supplied locally. The dry-run case also ran both argument scans and the dry-run exit check. No pipeline, worker, live state or rig was used.
- **UNAVAILABLE** · Independent full paired proof, real fleet timing and production-size margin measurements. I read the refit evidence in `docs/drafts/b137_refit_20261222/READY_s543a.md:75–87,93–115,165–200`. Limits 2, 4, 5 and 7 stand. For limit 3, W starts its clock after launch (W:3756–3774), and SH:1140–1150 samples seconds before the new coordinator starts its clock (SC:631). The difference is unmeasured. Limit 6 is accurate (SH:1137, SR:25,214, `tests/test_b137_fix_r2.py:485`, W:3792–3794). No hit-rate conclusion follows from these checks.
