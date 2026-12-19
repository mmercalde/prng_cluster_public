# X-U34B-CODE · R2 · Team Beta review · 2026-12-18

## Prior record

I checked the R2 request and the R1 exchange, searched the catalog, rulings, proposals, chapter audits, master list, leads, backlog, exchange, U-34 drafts and local owner logs for U-34/U34B, s407a/s408a, B169/B171, thread-start failures, the reaper, observer and frame types. I read the learning-loop section, v6 §§3.5, 4.4, A20/A25, the fix and verification records and the relevant attack sections. I found no additional governing decision missing from the combined R1/R2 record.

- **ALREADY RECORDED** — B37 and B148 (`docs/TODO_CONSOLIDATED.md:280,392`), D3 and the CPU review sequence (`docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:101,318,332`), SR-1 (`docs/TB_RULING_FIELD6_IMPLEMENTATION.md:20-32`), the R1 split, s408a items 1–17 and the stated limits. The observer-start case is already mentioned at `ATTACK_s408a.md:140-141`.
- **NEW** — my checks of the eight fixes and the failure to start the reaper in Q4. **CHANGES A RULING** — none. I correct the scope of my R1 SR-1 assessment below.
- `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:1191-1192,2311-2312` confirms the CPU scope, last fix round, switch-off landing and deferral of remaining enabled issues. That file ends at 2328–2330 on December 16. The December 18 rulings and B168/B169/B171 dispositions are taken from R2:13–16,64–82. Independent verbatim verification of those later rulings is **UNAVAILABLE**. I found no corresponding numbered rows in the main master list I read.
- I did not search rigs, other hosts, external archives, private repositories or live run state. The B160 refit and landing proof are outside this review.

## Review record

Before commit. I read `/home/michael/tfm_worktrees/u34-r2-20261218`, detached at `5250961f3a962200a52f982b7deb94511bf81078`. Main was `59256bdaa4520b7cdd8c84d724705e71462bcd90`. All 12 supplied SHA-256 values at R2:34–44 matched. Request SHA-256 was `1abccecfe49537002276eec0b05f4027502ee64bbc780a9a9aa1c7d9b8cdebe8`.

Main at first read, `git status --porcelain`

```text
?? docs/exchange/to_beta/X-U34B-CODE_R2_ALPHA_REPLY_persistent_workers_code.md
```

<details><summary>Reviewed clone at first read, git status --porcelain</summary>

```text
A  docs/drafts/selfplay_u34_20261210/ATTACK_v6_s352a.md
A  docs/drafts/selfplay_u34_20261210/CHANGES_v5_1_to_v6.md
A  docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v6.md
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s356a_admission_stall_alone.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s356a_revert_each.py.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s356a_revert_summary.json.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s356a_suites_base.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s356a_suites_pkg_final.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s356a_suites_pkg_firstpass.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_revert_each.py.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_revert_summary_lead.json.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_revert_summary_s356a_twelve.json.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_revert_summary_worker.json.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_revert_worker_logs_SHA256SUMS.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_suites_alone_reruns.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_suites_base.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_suites_pkg.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_worker_revert_each.py.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s398a_revert_each.py.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s398a_revert_summary_s356a_twelve.json.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s398a_revert_summary_s365a_lead.json.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s398a_revert_summary_s365a_lead_gitclone_2items.json.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s398a_revert_summary_s365a_worker.json.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s398a_revert_summary_s398a.json.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s403a_f5_pairs.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s403a_mkcopy.sh.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s403a_mutants.py.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s403a_mutants_summary.json.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s407a_mutants.py.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s407a_mutants_summary.json.txt
A  docs/drafts/selfplay_u34_20261210/EVIDENCE_s407a_s403a_mutants_rerun_summary.json.txt
A  docs/drafts/selfplay_u34_20261210/READY_s398a.md
A  docs/drafts/selfplay_u34_20261210/READY_s403a.md
A  docs/drafts/selfplay_u34_20261210/READY_s407a.md
A  docs/drafts/selfplay_u34_20261210/VERIFY_BETA_s405a.md
A  docs/drafts/selfplay_u34_20261210/VERIFY_BETA_s406a.md
A  miner/allocation.py
M  miner/range_miner_coordinator.py
M  miner/range_miner_protocol.py
M  miner/range_miner_worker.py
A  tests/attack_s385a/test_attack_s385a.py
A  tests/attack_s401a/test_attack_s401a.py
M  tests/test_s172_mp1_drain_attribution.py
M  tests/test_s172_phase4_coordinator.py
M  tests/test_s172_r1_drain_remedy.py
A  tests/test_u34b_allocation.py
A  tests/test_u34b_fix3_s407a.py
A  tests/test_u34b_step1.py
A  tests/test_u34b_worker.py
A  tests/verify_s405a/test_verify_s405a.py
A  tests/verify_s406a/test_verify_s406a.py
M  window_optimizer_integration_final.py
?? docs/drafts/selfplay_u34_20261210/ATTACK_s408a.md
?? tests/attack_s408a/
```

</details>

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Existing switch-off traffic | NO OBJECTION | — |
| Q2 · Retry evidence | NO OBJECTION | — |
| Q3 · F4 final allocation record | NO OBJECTION | — |
| Q4 · Refused open and failed start | OBJECTION | LIVE — With U-34 enabled, resource exhaustion can prevent the reaper from starting and leave the listener, threads and SIGTERM handler in place after a refused open. |
| Q5 · Cutoff cause order and renamed figure | NO OBJECTION | — |
| Q6 · Regressions since R1 | NO OBJECTION | — |
| Q7 · B169 reachability | NO OBJECTION | — |
| Q8 · Additional switch-off holds | NO OBJECTION | — |

**I found no additional reason to hold a switched-off landing.** Put the Q4 case in the before-switch-on work under the owner's split. The known SR-1 sequence and the refit proof still apply. This review covers the supplied package against its own base.

A = `miner/allocation.py`, C = `miner/range_miner_coordinator.py`, W = `miner/range_miner_worker.py`, P = `miner/range_miner_protocol.py`, S = `window_optimizer_integration_final.py`. T = `tests/test_u34b_fix3_s407a.py`, TA = `tests/test_u34b_allocation.py`, V5/V6 = `tests/verify_s405a/test_verify_s405a.py` and `tests/verify_s406a/test_verify_s406a.py`. Draft names refer to `docs/drafts/selfplay_u34_20261210/` in the clone. R2 denotes Alpha's request.

## Q1 · Scope of the compatibility claim

I found the same behavior for existing valid peers. With the switch absent and explicitly false, for parallelism 1 and 2, the helper returned None without importing the allocation module (S:1342–1347,3341,4271–4277). The trial passes the keyword only when it holds an allocation (S:2421–2424,2540–2545). C:12979–12984,9655–9672,9738–9745,10808–10818 retain the ordinary listener, eligibility and shutdown. W:2365–2369,3253–3260 and P:95–103 preserve the no-token REGISTER and explicit stop. The token refusal is for an **unbound** socket (C:11856–11876).

There is another observable difference if the question includes inputs outside the existing protocol. I fed the same three new frames to both decoders without an allocation. Base P:221–227 raised ValueError for each. Package P:276–280,306–312 decoded `trial_complete`, `trial_boundary` and `boundary_ack`. A tokenless worker can therefore reach a refusal handler (W:3061–3066,3159–3162,3195–3200,3217–3232,3247–3249). The ordinary coordinator never sends those boundary frames (C:11917–11926,10808–10818). This is consistent with the v6 matrix at 930–937. I would limit the equality claim to existing peer traffic.

## Q2 · Both R1 loss paths closed in scope

The gate hands the failure to the allocation after checking the envelope and before returning the ACK outcome (A:2107–2126,2142–2161). M7 merges on the same failure key (A:1039–1064,1204–1207). INGEST and CLOSED use snapshots carrying the accumulated list, and the report copies it under the same lock (A:1006–1009,1252–1255,1762–1775).

With a stand-in listener, two failures across two trials survived repeated M7 data, INGEST and close exactly once each (T:85–133). I also raised immediately after an accepted carrying ACK without supplying a result. Both files retained one entry and both SHA-256 checks matched. That tests the handoff and persistence directly. I only read the coordinator exception test at V6:188–215. R2:70,80 limits still apply.

## Q3 · F4 and the R1 success marker are separate

**F4 is fixed in the requested scope. The R1 success-marker disagreement remains.** F4 was R1 Q9 finding 4. The reserved tuple becomes `unpromoted_at_close` under the lock before both copies are taken. The reaper waits for the CLOSED job with the remaining time, records its hash or error, then submits the report (A:1762–1797). The ordinary, failed-write and delayed-write checks ran with a stand-in listener (T:157–170,180–189,202–225, V6:446–468). A report can itself be written successfully while reporting a failed final record.

R1 Q4 concerned the report's own `landed_by_deadline` marker. The writer still renames before read-back and can fail after publishing that marker (A:343–355,363–369,381–414,1807–1819). With `--runxfail`, V5:443–456 and 464–480 both left that marker beside an UNAVAILABLE return. V5:490–504 still got an empty error list after the CLOSING write failed. These are B169 Q4a–c, already recorded. I excluded s408a 1 and 11 and the late-cancel limit as requested.

## Q4 · One more enabled failure in the unwind

The ordinary controls worked. If close wins before publication, open disposes of the listener (A:846–887). I kept the exception and a strong reference to the stand-in listener and observed its explicit close, stopped threads and restored handler. I also exercised cancellation just after publication followed by an ordinary exception. With a functioning reaper, the listener closed there too (A:1695–1722). A failed spawn produces `start_failed` and Step 1 refuses the open (A:1598–1607, S:1393–1408). T:340–376 also reaped an earlier sleep process after a second start failed.

**The reaper itself can fail to start.** On the real parallelism refusal, I made only `Thread.start` for `alloc-reaper` raise `RuntimeError("can't start new thread")`. This needs no socket. The original refusal was masked. State was CLOSING, the observer and writer were alive, SIGTERM was still intercepted and there was no outcome. With a stand-in listener, I then made the worker spawn raise EAGAIN. Alone it produced the named refusal and a clean close. With the same reaper-start failure the published listener also remained unclosed. These are injected failures. A shared process/thread limit is a plausible cause for the pair. Its frequency here is **UNAVAILABLE**.

A:817–820,881–887 enters close. A:1627–1640 sets CLOSING before starting the thread. If start raises, A:1650–1670 never reaches cleanup. S:1403–1407 also calls `begin_close` before `close`. Later callers cannot start a replacement from CLOSING. This is distinct from the observer-start failure before the try at A:807–816, already mentioned in s408a item 4 and separately reproduced with the writer still alive.

For B169, preserve the initial error, give the caller a bounded cleanup path if no reaper starts, and ensure listener disposal, writer/observer shutdown and handler restoration survive that failure. Test the parallelism refusal and spawn EAGAIN with the reaper start denied. Keep a reference to the listener through the assertions. Verify that no second caller waits for a thread that never started.

## Q5 · Earliest cause

A:2283–2298,2307–2355 counts distinct qualifying workers at cutoff, then uses the first subsequent loss that made the count insufficient. The R1 sequence now selects 180 s ahead of refusal at 182 and drop at 183 (V5:243–275). With three qualified and two required, losses at 183, 185 and 187 selected 185 (T:401–419). My equal-time checks gave refusal over expiry, expiry over a post-cutoff drop, and refusal or expiry over a cutoff shortage, consistent with v6:517–528. The ambiguous failed-send case stays excluded.

The renamed figure remains cutoff plus the longest per-card window (A:2265–2280, TA:467–477). The 179.5 registration, 182 send and 196 ACK still proceeded (V5:176–196). The pass cap at A:2217–2230 and missing production report of the figure (`ATTACK_s408a.md:222–227`) remain recorded.

## Q6 · R1 positions

I verified all five R1 production hashes against the retained R1 clone. C, W and P match R2 byte for byte. S differs in the start-result hunk at 1393–1402. A:2077–2096,2233–2263 still removes a dropped accepted connection from both counts and requires fresh confirmation for dispatch. TA:1034–1066,1069–1089 passed with the stand-in. I found no regression in R1 Q1 or Q5.

**Correction to R1 Q7.** My two exact gate results stand, but I missed the admission-stall comparison. This is s408a item 9. I reran R-1 and MP-1 and obtained 15 changed / 2 added / 0 removed and 22 / 25 / 0 respectively (`tests/test_s172_r1_drain_remedy.py:2196–2214`, `tests/test_s172_mp1_drain_attribution.py:1489–1511`). Using `tests/test_s172_admission_stall.py:475–487,502–518`, I compared 7b9184a → 5250961 → package separately. U-34 changes four definitions and adds one (C:9443,10961,11828,12314,12709,12797,12979–12980). Two changed names, `_dispatch_pending` and `run_trial_miner`, already differ on base. The B171-first sequence and U-34 provenance in R2:74 match that evidence. This clone lacks that landing edit. Round 3 introduced no further coordinator delta.

## Q7 and Q8 · Landing boundary

I found no production setter enabling U-34 in the Python, JSON or shell files searched. The sweep and slot handling, observer, writer, reaper and ACK gate require an allocation (S:1342–1347,1362–1380, A:806–816,837–845,1432–1446,1538–1539, C:9667–9670,10177–10181,10328–10345). Neither the additional decoder inputs nor a refused REGISTER creates one. The test weaknesses in B169 affect evidence, with no corresponding switch-off runtime path. The cached object at S:2421,4274–4276,4297–4300 would require an earlier enabled study on that object. I found no additional switch-off hold or unrelated finding.

## Verification limits

I activated `~/venvs/torch` and used temporary checks outside the repository. The first mixed pytest run reported 6 passed, 22 failed, 6 xfailed and 4 deselected. The sandbox denied AF_INET socket creation with EPERM. I discarded that run as evidence of socket behavior, including apparent passes that could accept the wrong exception. A separate socket-free selection passed 5/5 (A20, Step 1 hookup, missing staging, held reservations and parallelism refusal). The Step 1 test compares argument names and absence of the allocation keyword (`tests/test_u34b_step1.py:812–822`). I also compared all eight default frame encodings directly with 5250961 and ran the two AST gates above.

With only the allocation module's listener replaced by an in-memory stand-in, 23 selected tests passed, plus the three expected assertion failures rerun separately above. These selections overlap. Real loopback behavior, full suites, GPU and rig evidence, and the refitted landing proof are **UNAVAILABLE** from my checks. I launched no worker or pipeline.
