# X-U34B-CODE R1 · Team Beta review · 2026-12-16

## Prior record

**Finding 1 · ALREADY RECORDED · Governing references omitted from the request's table.** `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:101,318,332` governs the sequence and D3. Explicit shutdown still means zero reconnects. `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:1191-1192` directs a CPU build with all twelve s352a items and a test that fails without each fix. That matters to Q2 and Q8. The same log at 302–311 confirms the 12-11 decisions. My copy ends at the 12-16 11:21 entry (2256–2257). I used the later rulings as supplied in the request at 20–21 and 73–78. Independent verbatim verification of those two later entries is **UNAVAILABLE**.

I searched the catalog, rulings, proposals, chapter audits, master list, backlog, leads, exchange, owner logs and U-34 drafts for U-34/U34B, ACK windows, accepted drops, retry records, close writes and read-back, lock and process reads, outstanding jobs, failed open, SIGTERM restoration, slot resolution and the named code symbols. I read the learning-loop section, R3, v6 §§3.5, 4.1–4.6 and selected gates, s352a's G1/G2, the two READY records and relevant mutant definitions.

- **ALREADY RECORDED** — B37 and B148 (`docs/TODO_CONSOLIDATED.md:276,388`), R3 Q3/Q4 (`docs/exchange/from_beta/X-U34B-DESIGN_R3_BETA_REVIEW.md:66-72`), SR-1 (`docs/TB_RULING_FIELD6_IMPLEMENTATION.md:20-33`), the bounded-pass choice, L1/L2, the stated F1 race, three worker-log limits, Gate 22, G-SCOPE and A25 under load. None of those statuses alone is a new hold.
- **NEW** — the code and the additional failure cases below. **CHANGES A RULING** — none proposed. The earlier budget change was Michael's decision.
- I did not search rigs, external archives or private repositories, inspect live run state, or review the future B160 refit.

## Review record

Before commit, base `5250961f3a962200a52f982b7deb94511bf81078` in both trees. I read the uncommitted package at `/home/michael/tfm_worktrees/u34-land-20261216`. All 13 SHA-256 values match request lines 42–54. The request SHA-256 is `e39e1c7f7e53ba965bbc489100ece9d19c092cd7b40ea0d6eb47c9062fe9512b`.

Main at first read, `git status --porcelain`

```text
?? docs/exchange/to_beta/X-U34B-CODE_R1_ALPHA_REVIEW_REQUEST_persistent_workers_code.md
```

Reviewed clone at first read, `git status --porcelain`

<details><summary>43 lines</summary>

```text
 M miner/range_miner_coordinator.py
 M miner/range_miner_protocol.py
 M miner/range_miner_worker.py
 M tests/test_s172_mp1_drain_attribution.py
 M tests/test_s172_phase4_coordinator.py
 M tests/test_s172_r1_drain_remedy.py
 M window_optimizer_integration_final.py
?? docs/drafts/selfplay_u34_20261210/ATTACK_v6_s352a.md
?? docs/drafts/selfplay_u34_20261210/CHANGES_v5_1_to_v6.md
?? docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v6.md
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s356a_admission_stall_alone.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s356a_revert_each.py.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s356a_revert_summary.json.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s356a_suites_base.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s356a_suites_pkg_final.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s356a_suites_pkg_firstpass.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_revert_each.py.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_revert_summary_lead.json.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_revert_summary_s356a_twelve.json.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_revert_summary_worker.json.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_revert_worker_logs_SHA256SUMS.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_suites_alone_reruns.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_suites_base.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_suites_pkg.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s365a_worker_revert_each.py.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s398a_revert_each.py.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s398a_revert_summary_s356a_twelve.json.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s398a_revert_summary_s365a_lead.json.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s398a_revert_summary_s365a_lead_gitclone_2items.json.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s398a_revert_summary_s365a_worker.json.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s398a_revert_summary_s398a.json.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s403a_f5_pairs.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s403a_mkcopy.sh.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s403a_mutants.py.txt
?? docs/drafts/selfplay_u34_20261210/EVIDENCE_s403a_mutants_summary.json.txt
?? docs/drafts/selfplay_u34_20261210/READY_s398a.md
?? docs/drafts/selfplay_u34_20261210/READY_s403a.md
?? miner/allocation.py
?? tests/attack_s385a/
?? tests/attack_s401a/
?? tests/test_u34b_allocation.py
?? tests/test_u34b_step1.py
?? tests/test_u34b_worker.py
```

</details>

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Default route | NO OBJECTION | — |
| Q2 · Join rule | OBJECTION | LIVE — Under backlog the pass limit can discard an in-time ACK and abort a viable trial. |
| Q3 · Close | OBJECTION | LIVE — A cancel during the startup sweep can finish the only reap before open publishes the listener, leaving it open after close. |
| Q4 · Close report | OBJECTION | LIVE — A second read-back error leaves a success marker on disk while the reaper returns UNAVAILABLE. |
| Q5 · Accepted drop and reconnect | NO OBJECTION | — |
| Q6 · Retry record | OBJECTION | LIVE — An accepted retry can lose its only durable coordinator evidence during normal ingest or an exceptional trial exit. |
| Q7 · SR-1 | NO OBJECTION | — |
| Q8 · Test coverage | SUGGESTION | — |
| Q9 · Other holds | OBJECTION | LIVE — A refused open leaves SIGTERM intercepted, and a failed worker start can be treated as a successful open. |

**I would hold this package before commit.** I found no independent hold on the existing switch-off route. The objections concern the enabled implementation. The disabled default limits exposure.

In the anchors below, A = `miner/allocation.py`, C = `miner/range_miner_coordinator.py`, W = `miner/range_miner_worker.py`, P = `miner/range_miner_protocol.py`, S = `window_optimizer_integration_final.py`. TA, TS and TW are `tests/test_u34b_allocation.py`, `tests/test_u34b_step1.py` and `tests/test_u34b_worker.py`. Draft filenames are relative to `docs/drafts/selfplay_u34_20261210/` in the reviewed clone.

## Q1 · Existing peers

S:1342-1347 returns before allocation setup. S:2414-2417,2535-2542,3331-3335,4264-4271,4290-4293 condition the handoff and cleanup. C:9655-9672,9738-9745,10808-10818,12979-12984 retain ordinary admission and shutdown. W:1974-1986,2365-2369,2744-2757,3255-3260 retain the no-token life cycle. P:95-103,221-280,304-309 default the fields and omit both empty REGISTER keys. A20 compared all eight old frames with fixed time in both directions (TA:680-715). There is an intentional new input case. A token-bearing peer is refused by a coordinator without an allocation (C:11856-11869). I found no change to existing valid peer traffic.

## Q2 · R3's cutoff example is closed. The full rule is not.

The 175 s registration and 181 s ACK proceeded in my gate probe. Qualification uses REGISTER arrival conditional on a successful send. Each send starts the card-specific window (A:1454-1462,1929-1952). The ACK uses its arrival stamp (A:1981-2009). The drain passes maxima keyed by socket (C:10037-10082,10177-10181,10247-10249). I found no cross-socket stamp comparison.

**A stamped ACK still waiting in the queue can lose.** I held an ACK stamped at 189 for a deadline of 190. At 191 I supplied nine budget-ended drains with no later stamp from that connection. The gate expired it and returned `ignored` on delivery, even with an empty stamp map on every pass (A:94,1985-1988,2090-2103). The serve loop can then fail the trial (C:10335-10344). This is separate from L1's stamp-to-put gap. The eight-pass choice is recorded in `READY_s398a.md:86`. The probe establishes the decision given that backlog, not its frequency. The drain has a time budget as well as a count limit (C:10038-10045). A pass count cannot prove that a particular queued ACK was absent. Preserve the bound with evidence of which frames were already queued or in flight at expiry. Test both a queued on-time ACK and a silent peer under the same sustained load.

**Two different bounds.** REGISTER at 179.5, send at 182, ACK at 196 yielded `wait` at 196 and then `accepted`, despite `admission_bound_s() == 195` (A:1933-1944,2138-2142). Keep the full window. Correct the claimed maximum in v6:504-506,841 to account for the send delay and drain policy. G2 already records the reason to use REGISTER arrival (`ATTACK_v6_s352a.md:111-116`).

**Cause order.** With two expected, one accepted at 176, the second registered at 181 and refused at 182, then the first dropped at 183 before the decision. The gate chose the refusal at 182. The shortage existed at 180. A:2157-2179 moves the cutoff candidate to the *latest* post-cutoff loss even when the shortage predates it. Preserve the first shortage time and count at cutoff, then apply later losses in order (v6:510-522).

## Q3 · R3's two specific hazards and the remaining close paths

The original synchronous record-store write and accept-to-inventory gap are addressed. One writer queues storage work (A:287-302,313-344,1587-1597). The listener is nonblocking, and the OPEN check, accept and insertion share the lock (A:835-840,1031-1047, C:9907-9922). The reaper revisits the inventory at A:1630-1644.

**The literal no-I/O rule still fails.** A:1589-1594 calls A:967-974, which holds the lock while A:953 reads two procfs files through A:462-469. Delaying that helper for 460 ms on a 400 ms deadline left the lock held, the stub listener open and no outcome. This was an injected delay. A real procfs stall of that duration is **UNAVAILABLE**. Cache the owner's identity before taking the lock. The timed acquisition at A:1594 cannot bound an earlier blocking acquisition.

**Startup cancellation is a separate live race.** A:790-805 enables cancellation before the sweep and listener publication (A:825-846). I let the real observer and reaper finish during a stubbed sweep. Open then installed a listener. It remained open after `close()` returned CLOSED. A:1539-1550,1604-1629,1572-1576 provide no second reap. Check OPEN while publishing under the same lock. If close won, dispose of the unpublished listener and unwind startup. Test that order explicitly.

## Q4 · F1 does not cover all outcomes

The stated race is real for successful I/O. The wait can also time out before the flag is published, so a final read of a clear flag is no handshake with the waiter (A:404-414,349-355,1674-1696).

I raised `OSError` on **only the second close-report read**, after the real rename. The reaper returned `UNAVAILABLE: OSError: second readback`. The file still contained `landed_by_deadline`. A:363-369 commits before reading, A:393 calls that code before the final flag check, and A:345-355 catches the exception and signals completion. No deadline race is needed. A failed corrective write before the third rename can likewise leave the second version visible. Distinguish first-landing time from verified completion. Keep an unverified report conservative and require affirmative, independently checkable completion evidence before treating it as successful.

I also failed only the CLOSING write. Its job recorded the exception, yet the report said `reap_errors: []` and the outcome was `written`. A:1589-1592 catches submission failures only. A:1661-1666 copies errors before consuming the writer's results (A:345-355). Have the writer carry prior failures into the report in queue order without delaying physical cleanup (v6:900).

## Q5 · The old connection leaves both counts

A:1954-1978,2106-2136 remove a dropped accepted socket from both counts and dispatch. C:10139-10154 handles EOF. A fresh nonquarantined binding gets its own send and window (C:11917-11934). It qualifies immediately subject to the cutoff, then needs its own ACK for cohort and send (C:9738-9745,10405-10406,12335-12345). TA:1044-1064 checks the intermediate counts. I saw both sets empty and dispatch false after dropping the sole accepted socket. The loss stays in the reason as history. The timing defect in Q2 affects that reason, without counting the old socket as live.

## Q6 · A fourth loss path exists

The retry itself is present. Preparation precedes reset (W:3145-3157), the first failure is saved (W:3164-3175,3198-3218), and the next ACK carries it until send returns (W:2442-2445,3222-3252). A:1985-2008,2019-2034,2209-2223 record it after the envelope check, including late and refused ACKs. I found two ways the evidence can then be lost.

1. **No returned record on an exceptional exit, by inspection.** After an accepted carrying ACK, a later threshold-provenance exception is re-raised (C:10716-10718,10740-10755). The `finally` copies M7 to the coordinator's scratch dictionary (C:10775,10910-10914), but control skips the result construction at C:10938-10959. S:2417,2538-2544 never hands that trial to the allocation. This is a failure *after* the retry was received and accepted. It is outside the three limits at `READY_s403a.md:87-90`.
2. **Normal return reaches a record that is overwritten, measured.** I supplied a carrying ACK and verified one cause in TRIAL_RESULT. After successful INGEST the cause was absent. After close it was absent from both JSON files. A:427-435,1118-1134 extract the list, but A:79,230-231,947-975,1164-1166,1590 replace the same path with snapshots omitting it. The returned result has M7 in memory. A:1211-1215 clears the last result on promotion and S:4290-4293 keeps the close outcome. Writer memory is not a durable trial history.

Preserve the received evidence per run before a later exception can bypass it. Include the run, worker, original cause and ACK outcome, and record the SHA-256 of the retained bytes. Test retrieval after ingest, another trial, close and a raised trial. This also addresses v6:900-903 for M7 and the checkpoint record.

## Q7 · Two exact AST comparisons and one file allowlist

I ran both exact gates against the reviewed clone. R-1 returned 15 changed, 2 added, 0 removed. MP-1 returned 22 changed, 25 added, 0 removed. Those counts are relative to their respective historical anchors. The diffs leave both anchors and exact comparisons intact. The new entries for `_serve_register_frame` and `_allocation_reserve_after_commit` name U-34, as does the updated `serve_trial` comment (`tests/test_s172_r1_drain_remedy.py:109,2158-2175,2189-2210`, `tests/test_s172_mp1_drain_attribution.py:98,1426-1431,1447-1453,1482-1510`).

Phase 4 never had a third such comparison. Gate 22 reads porcelain paths and uses the existing subset check. Its additions name U-34 (`tests/test_s172_phase4_coordinator.py:1621-1631,2417-2449`). The two attack directories are collapsed in the status above. Once enumerated as files, their tests are outside the allowlist, as recorded in `READY_s403a.md:119-122`. I did not stage files or treat the untracked result as landing proof.

## Q8 · Tests that can pass despite the failure

| What the check establishes | What still needs a failing control |
|---|---|
| TA:174-199,467-487 check a delayed send, a computed bound and an ACK before that bound. | Drive the actual decision beyond the claimed bound, hold a timely ACK behind nine budget stops and combine a shortage with later losses. |
| TA:333-375,492-499 check the post-fence race, a comment and disabled hooks. The inside hook itself runs **after** insertion (A:1039-1046). | Pause a stub accept before it returns, verify the lock still excludes close through insertion, then check inventory and peer closure. Also block the snapshot identity read. |
| TA:400-414,1050-1064 exercise gate predicates and REGISTER refusal. | Drive C:12335-12345,12358-12368 with a preclaimed stripe and a new unconfirmed socket. Assert zero sends and zero threshold records before its ACK, then exactly one of each. Removing the coordinator's send check leaves direct predicate tests green. |
| `tests/attack_s401a/test_attack_s401a.py:289-318` stalls a rename. The MF1 mutant removes the flag recheck (`EVIDENCE_s403a_mutants.py.txt:33-35`). | Fail the second read-back, then separately fail the corrective rename. Compare the returned outcome and final bytes. Also fail only the asynchronous CLOSING job. |
| TW:693-706,717-728 check wire evidence. TA:1122-1139 constructs the result by hand and reads it before close. TA:1153-1162 stops at the gate. ML3a–e target individual copies (`EVIDENCE_s403a_mutants.py.txt:40-48`). | Follow one carrying ACK through the real result handoff, then verify durable evidence after later writes and after a raised trial. |
| TS:347-357 checks only the close report. TA:723-732 starts from a successful open. TS:37,399-405 uses TA:61-68, which disables SIGTERM installation for the refusal. | Check both files after allowing CLOSING to flush before final disposition. Exercise a real open refusal with the previous handler installed and verify cleanup without calling close from the test first. |

These are coverage gaps in the supplied checks. I did not rerun the mutant campaign.

## Q9 · Additional findings

**Finding 2 · NEW · LIVE — Failed startup does not reliably unwind.** A real `open(n_parallel=2)` refusal in a temporary process left CLOSING, the handler changed and the observer and writer alive. A:796-809,847-850 starts them and joins only the reaper. A:1564-1577 performs cleanup only in close. S:1377-1382,3331-3335,4267-4271 place open outside the relevant cleanup blocks. Separately, a stub spawn raising OSError returned `start_failed` and the allocation admitted the first trial (A:1508-1517,1178-1185). S:1393-1401 ignores the returned row. Unwind every failed open, including a failed start after earlier successes, and preserve the cause (v6:609-613,866,886).

**Finding 3 · NEW · LIVE — One process can clear two unresolved slots.** S:1372-1376,1386-1391 assigns incarnation 1 to every local worker. A:480-494,565-567 matches allocation and incarnation. A:1399-1423 reuses matching results for each start without matching its slot or checking confirmed exit. With two pending slots and a stub search returning one PID once, both addendum rows said `REAPED` and the unresolved map was empty. Even a search error can produce a nonempty list (A:555-558,1415-1420). Resolve only the specific start with affirmative exit evidence. Keep all others unresolved as v6:729-738 requires. This concerns the current refusal rule, separate from B148 recovery.

**Finding 4 · NEW · LIVE — Final allocation state can disagree with the report.** I let the CLOSING write finish during the staging read. The allocation file ended at CLOSING with a reserved tuple, while the report said `unpromoted_at_close`. A:962,1590,1649-1650,1666-1671 takes a shallow list snapshot and changes the tuple later. A:1567-1573 stops the writer before setting CLOSED. Queue immutable state and a final disposition within the deadline, with explicit failure evidence if it cannot be persisted (v6:900,1187).

**Finding 5 · NEW · Resource growth.** After 100 synthetic reserve/result/ingest/promote cycles, I measured 64 visible versions, 401 jobs in `writer._pending`, zero unflushed jobs and 20,601 retained boundary-list entries. TS:368-393 checks the capped list, threads and file descriptors. A:238-245,288-310,348-355,962-977 retains completed jobs with full snapshots in another list. Remove completed jobs from pending and retain bounded summaries. The count is measured. Memory exhaustion was not tested.

## Evidence limits

I activated `~/venvs/torch`, verified hashes and ran `git diff --check`, R-1 `gate_scope_proof`, MP-1 `gate_e2_ast_scope_proof` and 26 selected TA cases (A20, A24, G1, G2, N4, s398a X1–X4 and s403a). A20 passed unmodified. The 25 other cases could not create AF_INET sockets at A:835 (EPERM), so native loopback is **UNAVAILABLE**. With only the allocation module's listener replaced by an inert stub, all 26 selected checks passed. That run exercises gate and record logic only.

I ran the additional clock, storage, cancellation, lifecycle, slot and retention probes described above in a temporary directory. They used real temporary record files, synthetic messages, controlled failures and stub process results. I did not launch a worker, pipeline or fleet, send process signals, use a ledger, or change either source tree. GPU behavior, full integration, the landing proof and the post-B160 package are **UNAVAILABLE** in this review.
