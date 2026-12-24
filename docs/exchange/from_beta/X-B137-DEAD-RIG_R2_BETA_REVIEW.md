## Prior record

**X-B137-DEAD-RIG · R2 · Beta pre-commit review · 2026-12-23 PST**

**Finding 1 · ALREADY RECORDED · Governing records missing from the search.** For Step 2 add `docs/TODO_CONSOLIDATED.md:355` (B83) and `logs/e2e_session/OWNER_RULING_s109c_3q_20261205.txt:4`. Michael required a hash check just before dispatch. The cited implementation report also points to that ruling at `docs/drafts/item7_v1/READY_STEP2_RECHECK_INPUTS_20261205.md:33,68–71`. For item 36 add `logs/e2e_session/OWNER_RULING_file_hash_policy_20261202.txt:8–14,20`. The job file is a step input even with a lock. Also record the relay condition in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:5691` (RF below). The six Step 2 results I located are for different launcher bytes. See Checks.

- **ALREADY RECORDED** · I searched the catalog, rulings, proposals, chapter audits, backlog, leads, master list, exchanges, drafts and wider docs for B135/B137, dead rig, re-score margin, B145/P-Q3, B208, s295a, s109f, ramdisk rechecks, NUL/zero byte, mixed NODIR replies, excess lines, deadline versus process start and duplicate errors. I checked `CLAUDE.md:43–74`, `docs/TODO_CONSOLIDATED.md:7,206,208,407,409,417`, `docs/exchange/DEFERRED.md:48,64`, X-ONE-DATASET R1:54 and R2:35–37, X-B137-DEAD-RIG R1:40–52,60–95, and the five recommendations in `docs/TFM_SESSION_HANDOFF_20261210_ADDENDUM_68.md:11–17` and `..._78.md:17–19`. B208 is available on this main and proposed in the package's `todo_rows.txt:10–12`. Q2, Q5 and Q8 retain R1 status.
- **ALREADY RECORDED** · I checked RF:633–634,2565,2906–2908,4751–4753,5260–5261,5409–5412,5482,5691. I used the request's quotations at lines 31–35 for the 2:22 and 4:48 PM rulings. The local RF ended at line 5707 before those entries. The later rulings govern the damaged field and added NUL cases here.
- **NEW** · The mixed NODIR reply, extra line boundary, process-start timing probe and double diagnostic below. The four original LIVE failures are resolved in the cases reviewed.
- **CHANGES A RULING** · None. I did not search rigs, hosts, private repositories, archives or live run state. I did not inspect the earlier agents' private work folders. I read the named review clone and the local B137 Step 2 proof summaries.

Review base `d1ec02ecf90452ad57f00c345e705af469f375f8` in `~/tfm_worktrees/b137-beta-r2-20261223`. Main at read `494a78ee18ab8a07b1b5ff531608e1770053ed6a`, one exchange-only commit past the request's `665e8b4`. Package SHA-256 `cc710ad8cab50877f1cca5b5f62d83a2c7a1f650d3fd5ae97431e30795e88df1`. Request SHA-256 `3900fee9719246a89c15e8b51e121f8e7b2f7ce04f8381655544f69bbace572b`.

Main `git status --porcelain` at first read

```text
?? docs/exchange/to_beta/X-B137-DEAD-RIG_R2_ALPHA_REVIEW_REQUEST_dead_rig_rescore.md
```

Review clone `git status --porcelain` at first read

```text
 M agent_manifests/full_scoring.json
 M agents/registry/parameter_registry.py
 M agents/watcher_applied_types.py
 M run_scorer_meta_optimizer.sh
 M run_step3_full_scoring.sh
 M scripts_coordinator.py
 M tests/test_item4b_input_binding.py
 M tests/test_s50c_c5_c1.py
 M tests/test_step3_history_guard.py
 M tests/test_step3_stale_chunk_repro.py
?? docs/drafts/b137_r4c_20261223/
?? tests/_b137_r2_driver.py
?? tests/attack_s438a/
?? tests/test_b137_dead_rig.py
?? tests/test_b137_fix_r2.py
?? tests/test_b137_fix_r3.py
?? tests/test_b137_fix_r4.py
?? tests/test_b137_fix_r4b.py
?? tests/test_b137_fix_r4c.py
?? utils/step3_results.py
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Refuse option-shaped margins | NO OBJECTION | — |
| Q3(a) · Deadline, waits and fit estimate | SUGGESTION | — |
| Q3(b) · Timing mutants | NO OBJECTION | — |
| Q6(i) · Conflict then silence | NO OBJECTION | — |
| Q6(ii) · Conflict with nonzero exit | NO OBJECTION | — |
| F5 · Full digest with incomplete name | NO OBJECTION | — |
| Hash rule (a–d) · File order, damage and cuts | SUGGESTION | — |
| Ruled rule versus C and added zero byte | NO OBJECTION | — |
| Step 2 · Copied block and callers | NO OBJECTION | — |
| Q6(iii) · Later clean reply, B208 | NO OBJECTION | — |
| Q9 · Per-rig warnings | NO OBJECTION | — |
| Q7 · One ERROR line | SUGGESTION | — |
| Item 36 Q0 · B145 | SUGGESTION | — |
| Additional finding 2 · Conflicting digest with NODIR | OBJECTION | THEORETICAL — The probe cannot emit both in one reply and I found no current source of the extra protocol line. |

**No LIVE objection remains.** I recommend the ruled rule with the stated NUL limit and option (a) for B145. Michael decides. This review covers launch and recovery behavior. It makes no hit-rate claim.

## Evidence and reasoning

Anchors below refer to the candidate unless marked main. SH is `run_step3_full_scoring.sh`, S2 is `run_scorer_meta_optimizer.sh`, SC is `scripts_coordinator.py` and SR is `utils/step3_results.py`.

**Q1.** The early scan refused missing, empty, `--dry-run`, `-5` and `-0` values with exit 2. Both orderings of a valid margin and dry run set the dry flag. This happens before the lock and cleanup (SH:82–119,121–136). The later parser consumes two words and honors the dry exit (SH:372–375,463–468). Keep the lexical rule. Negative zero is numerically in range, so describe the restriction as CLI syntax. The registry permits 0 through 1800 (`agents/registry/parameter_registry.py:528–534`). F3 stands. A refusal here leaves the earlier pair intact. I tested the scan and read the fresh-pair test (`tests/test_b137_fix_r3.py:57–95`).

**Q3(a).** The plan's fsync time now consumes the interval and both stagger waits wake on the stop. A late success is rejected (SC:1246–1264,1396–1423,1613–1622,1644–1663,1693–1696). The timing and first-pass controls passed. Accept the existing fit check as a documented cost for this round. It uses the original budget before set-aside work (SC:1357–1398). A marginally fitting estimate can consume the remaining run and still produce no usable result. At the next change, compare against remaining time at admission and report the headroom after setup. The quoted 7020-second case is Alpha's simulation.

Qualify “no job starts” as a check at entry to job execution. I used the suite's inert timer, delayed command construction by 0.74 s and replaced Popen with a recorder. Execution entered command construction 0.448 s before the deadline and reached the process call 0.293 s after it. The result was rejected, `overran=true`, accepted node null. No process was launched in this probe. SC:1651–1659 checks the clock before SC:1709–1714 builds and submits the command. SC:1503–1508 checks only the event under the lock. A delayed timer would have to lose that race. No ordinary late launch was observed. For a stronger guarantee, check the monotonic deadline again under that lock immediately before Popen. Avoid reacquiring the same non-reentrant lock through SC:1619 (SC:619).

**Q3(b).** Retire the race with WATCHER. The deterministic mutant removes the same subtraction and checks the stop directly (`tests/test_b137_fix_r2.py:609–611`, `tests/test_b137_fix_r3.py:123–151,393–396`). It failed as intended under the mutant harness. The old timer mutant can now record an overrun on a subsequent queued job even if the slow job runs to completion. Elapsed time distinguishes that failure (`tests/test_b137_dead_rig.py:847–877,1179–1182`, SC:1651–1663). I read that mutant and its assertion.

**Q6(i), (ii), (iii).** I ran the candidate reader and retry/classification loop with scripted replies and zero retry delay (SH:695–750,958–969,999–1026). These are guard outcomes. I did not run a full scoring job.

| First reply | Later tries | Observed classification |
|---|---|---|
| Full wrong digest, END, exit 0 | None | mismatch |
| Wrong digest, cut | Two silent | mismatch |
| Wrong digest, END, exit 255 | Same twice | mismatch |
| Wrong digest, cut | Clean, missing ready mark, or missing directory in separate trials | mismatch in all three |
| Silent | Two silent | no_answer |

A full conflicting digest is evidence even when transport fails. It is sufficient, and a differing prefix also suffices. SH:999–1004 keeps evidence per node. SH:1017 additionally overrides matched, ready_gone, copies_gone and the localhost-only rewritten classification. I verified rewritten by reading. A final mismatch still stops, though its detail may describe only that final mismatch. Without prior evidence the override does nothing. The default guard records failure and exits before discard or merge (SH:971–977,1018–1026,1064–1076,1101–1105). The separate localhost recheck and the apply-on path do not use this override (SH:1164–1189). Keep B208 separate as RF:4752 directs. Its dedicated test and mutant are at `tests/test_b137_fix_r3.py:298–325,415–417`.

**F5 and the hash rule.** A complete digest with an incomplete name cannot establish which input it describes. Treat even the right digest as an unreadable reply. For an ordinary truncated stream the probe emits exactly one SHA or MISSING line per requested name in order (SH:699–706). Counting is sound under that condition. A complete expected name identifies its own file. An inserted or dropped marker can change the inferred slot. The reader preserves trailing newlines and distinguishes a matching open prefix from a terminated short field (SH:713–735). My cut-name, differing-prefix, trailing-space and trailing-newline cases all remained mismatches after a clean retry. The matching one-character prefix followed by a clean reply matched. The tests exercise both files, replacement characters and prefix lengths (`tests/test_b137_fix_r4b.py:79–92`, `tests/test_b137_fix_r4c.py:61–76`).

Narrow the claim at request:208. After two complete right lines, a third marker with one hex character failed. A bare third `S109F_SHA ` cut at EOF followed by a clean retry matched. A duplicate right line or extra MISSING line with END also matched. SH:730 defaults the absent slot to an empty string, which accepts the empty prefix, and handles a complete known name independently of the count. The existing excess-line case supplies one character (`tests/test_b137_fix_r4b.py:92`). None of these three controls showed different bytes. Document the boundary or check slot existence explicitly.

**Ruled rule, C and NUL.** Keep the ruled rule. C would stop a genuine interruption before any differing character, including an empty field. It also loses F5's protection on unmarked full digests unless combined with F5. The risk accepted is a change of history followed by a cut before the first difference and a subsequent clean reply. Under independent uniform hex digits, the conditional chance of agreement through one or two digits is 1/16 or 1/256. Those numbers say nothing about the frequency of that sequence on rigs. I did not run C.

With one NUL inserted at each byte boundary, the Step 3 reader accepted 213/213 otherwise correct replies and reported a digest conflict for 213/213 otherwise conflicting replies. Bash capture precedes both rules (SH:717–725, S2:339–347). Accept this added-byte limit. Replacement of a delimiter can instead destroy framing. The short-prefix loss in that case remains a separate stated limit (request:248–253). I did not repeat the full-run replacement cases.

**Step 2.** I compared the real three-input block with main using fake SSH. Both retained a good rig and a short preamble, and excluded a wrong holdout. Only main retained the rig on either empty-subscript cut, a conflict followed by a correct duplicate, a 64-hex banner or extra short SHA text after READY (main S2:348–369, candidate S2:347–369). The last two can cost capacity on a healthy rig. I found no new way to admit an unchecked rig. The caller removes refused nodes, fails on localhost loss, and passes the verified set to dispatch and collection (S2:394–435,440–448,502–506, `coordinator.py:2594–2613`). Both copies are identical over 158 lines. The change is confined to eleven lines of that block.

**Q9.** The warning now intersects successful re-scores with the discarded rig's own job IDs (SR:166–175,247–257). The three-rig unit case passed with counts 2, 1 and 0 and no list for zero. The mutant removing the intersection was detected (`tests/test_b137_fix_r3.py:349–377,418–419`).

**Q7.** Narrow the sentence once more. With a readable record and successful diagnostics, a handled re-score refusal or stop gives one operator ERROR through the shell or its helper (SC:2119–2136, SH:1152–1161, SR:260–281,369–376). In an isolated continuation with an invalid JSON manifest, I got exit 3 and **two** ERROR lines. SC:1310–1314 raised a handled refusal. The moves helper reopened the same unreadable file and printed its own error before the shell printed the refusal (SR:289–292,365–376, SH:1158–1161). In an ordinary run the manifest has already passed the decision step (SH:1125–1129). This needs a further read failure or change. Also exclude general input errors such as missing jobs or config, which can exit 1 (SC:2048–2054). No scoring result was accepted.

**Item 36 Q0.** Choose **(a)** as a separate B145 change. The lock serializes cooperating starts in one folder (SH:108–117). The old launchers still name the shared file (`run_full_scoring.sh:31–38`, `run_step3_full_scoring_v2.sh:47–54`). I found no evidence of an overlapping live writer. B137 already hashes the exact bytes the coordinator parses, records that hash and compares it on re-score (SC:805–811,954,1230,1328–1331). It lacks an independent generation digest at first dispatch (SH:432–437,850–861). The apply-on merge hashes its own read later (SH:1255–1266,1490–1493). Reuse those reads. Bind the run-specific generation digest to first dispatch, continuation and any merge read. Test a temporary replacement at the first open followed by restoration before the final check. Option (b) misses that case. Option (c) leaves the hash-policy gap. This remains the deferred B145 exposure, independent of B137.

## Additional finding

**2 · NEW · THEORETICAL · NODIR can suppress a full conflict in a complete reply.** I prepended exactly `S109F_NODIR\n` to READY, a complete wrong train line, a right holdout line and END, exit 0. The guard classified it as `copies_gone`. SH:729–730 retains the wrong digest, but SH:737–740 returns before SH:742–748 compares it. Main has the early return too (main SH:737–748), but main stops on copies_gone (main SH:1019,1027–1030). B137 instead discards the remote rig and allows re-score (SH:1019,1107–1112, SR:48,127–135). That consequence is inferred from the caller. It would discard the rig's rows. The defect is missing the required stop on observed other bytes. A conflict from an earlier failed try still won in my control. The probe exits immediately on NODIR (SH:699), so this requires contradictory extra output. Prefer checking for any complete conflicting named digest before returning directory missing. Keep a genuine NODIR-only control.

## Checks and limits

- Verified the package SHA-256, its `SHA256SUMS`, all 20 diff preimage and postimage Git blob prefixes, forward application on current main and reverse application on the review tree with `git apply --check`. Both launchers passed `bash -n`. Neither tree changed during inspection.
- With the torch environment active, 107 selected R3/R4/R4b/R4c tests passed and six additional R3 timing and warning mutants passed their detection checks. I ran the isolated probes above. I read Alpha's end-to-end results in `docs/drafts/b137_r4c_20261223/READY_b137_r4c.md:96–132` and `logs/SUMMARY:4–16` within that folder. I did not repeat full scoring, WATCHER or fleet runs.
- `tests/test_step2_recheck_inputs_s109f.py` passed 42/42 including R-SAME and I-RUNTREE. `tests/test_step2_launcher_c1.py` passed 22/22 and detected 18/18 mutants with its output redirected to a temporary directory.
- On both current main and this package, the combined `test_s57f_step23_fixup.py`, `test_step23_auto_proof.py` and `test_step23_runtree_endpoints_proof.py` result was **62 passed, 3 failed**. The same three checks failed at lines 292, 736 and 609 respectively. Each fixture logged `Operation not permitted` during simulated collection. The expected connection observations were absent (`tests/test_step23_auto_proof.py:115–140`). Those collection checks are **UNAVAILABLE** as positive evidence here.
- I read `~/tfm_worktrees/b137-s2-20261223/results.txt:2–9`, `results2.txt:1–4` and the BASE and NEW reach logs at line 12. Both earlier trees had the same G1.step5_off_log_identical failure, 79/80, and the other five suites reported success. That NEW launcher hashes to `2f9ae89cd1c4f5810e67937a4f95cbbc30321bc4485f87205938edfc964edbd7`, while this candidate hashes to `94a804e0d1432f283470a6b765131eb1fff4db06fe042ab33b7a40724794328e`. They differ inside the reader at S2:335,339,343,347–348,352,354. Exact-candidate B17 and item 4 reach runs are **UNAVAILABLE** in this review. Retain the six-suite comparison on the final bytes in the landing proof. Earlier results do not establish it.
